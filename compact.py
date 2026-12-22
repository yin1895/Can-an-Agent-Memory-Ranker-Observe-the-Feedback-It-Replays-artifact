"""Derive a text-free replay stream. Slow regeneration runs against the upstream revision."""
import sys,json,gzip
from pathlib import Path
from collections import Counter
from rank import score,load,tokenize
from reconstruct import connect,PROFILES
import locators

def no_strings(x):
    if isinstance(x,dict):
        for v in x.values():no_strings(v)
    elif isinstance(x,(list,tuple)):
        for v in x:no_strings(v)
    elif not isinstance(x,(bool,int,float,type(None))):
        raise ValueError("unexpected non-numeric payload")

def compact(part):
    data,dense=load(part)
    if not dense:raise RuntimeError("Compute dense scores first")
    s=score(data,dense)
    conn=connect()
    heads=dict(conn.execute("select id,head.ref from 'part_0000?_of_00003.parquet' where head.ref is not null").fetchall())
    observations=locators.samples(conn,part,s)
    pairs=list(locators.pairs(observations,heads))
    conn.close()
    offset=10_000_000*PROFILES.index(part)
    repos={r:i+offset for i,r in enumerate(sorted({a['repo'] for a in s}))}
    sessions={a['sid']:i+offset for i,a in enumerate(s)}
    facts={};slates=[]
    for a in s:
        q=set(tokenize(a["query"]))
        c=dict(repo=repos[a["repo"]],sid=sessions[a["sid"]],pr=1 if a["pr"] is not None else None,
               n=a["n"],mode=int(a["mode"]=="late"),any_vote_call=a["any_vote_call"],
               start=a["start"],finish=a["finish"],
               query=bool(a["query"]),ranks=a["ranks"],items=[],
               scores={k:a["scores"][k] for k in ["dense","bm25","net","decay","path_query"]})
        for item in a['items']:
            words=set(tokenize(item["fact"]));loc=item["spans"]
            key=(a["repo"],item["fact"])
            fid=facts.setdefault(key,len(facts)+offset)
            entry=dict(fact=fid,spans=bool(loc),events=item["events"],votes=item["votes"],
                  history=item["history"],written=item["written"],same_pr=item["same_pr"],
                  shape=[len(q),len(words),len(item["ref"]),len(loc),sum(b-x+1 for _,x,b in loc),len(q&words)])
            c["items"].append(entry)
        slates.append(c)
    for p in pairs:p.update(sid=sessions[p["sid"]],repo=repos[p["repo"]])
    blob=dict(format=1,flow=data["flow"],slates=slates,pairs=pairs,observations=sum(map(len,observations.values())))
    no_strings(blob)
    path=Path("compact7");path.mkdir(exist_ok=True)
    dest=path/(part+".json.gz")
    with dest.open("wb") as f:
        with gzip.GzipFile(filename="",mode="wb",compresslevel=6,fileobj=f,mtime=0) as gz:
            gz.write(json.dumps(blob,separators=(',',':'),allow_nan=False).encode("ascii"))
    print(part,len(slates),len(facts),len(pairs),dest.stat().st_size)
if __name__=="__main__":
    for p in sys.argv[1:]:compact(p)

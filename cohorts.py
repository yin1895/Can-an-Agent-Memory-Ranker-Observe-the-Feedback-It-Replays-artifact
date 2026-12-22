"""Robustness checks on trace boundaries, fact identity, and exposure bias.
Raw phase produces a numeric companion file. Compact phase does not need the text.
"""
import sys,json,gzip
from collections import Counter,defaultdict
from pathlib import Path
from copy import deepcopy
from rank import score,load
from reach import observations,groups
from evaluate import emit,clustered
import verify,repair,joint

def prepare(part):
    from extract import connect,table_path
    from reconstruct import records,unique_call,decode,session_ok,PROFILES
    from compact import no_strings
    c=connect()
    path=table_path(part,"sessions")
    c.execute("""create temp view metadata as
      select lower(coalesce(pull_request_artifact.repository.full_name,workflow_run.repository.full_name)) repo,id
      from read_parquet('part_0000?_of_00003.parquet')""")
    query=f"""select m.repo,count(*) n,count(h.sid) m,count_if(
               not(h.boundary or h.ambiguous or h.unparsed>0 or not h.contiguous or h.ts is null)) z
               from metadata m left join '{path}' h on h.sid=m.id and m.repo=h.repo
               group by m.repo having m.repo is not null and m>0"""
    covered={r:[int(n),int(m),int(g)] for r,n,m,g in c.execute(query).fetchall()}
    data,_=load(part)
    slates=data['slates']
    current={s['repo'] for s in slates}
    for old in PROFILES[:PROFILES.index(part)]:
        assert not current&{z[0] for z in c.execute(f"select distinct repo from '{table_path(old,'sessions')}'").fetchall()}
    by={r.sid:r.repo for r in records(c,"sessions",part)}
    ack=Counter();attempts=Counter()
    for m in records(c,"mem",part,order="sid,ci,k"):
        if not m.f.endswith("vote_memory"):continue
        a=decode(m.arg)
        if a.get("scope") not in ("repository",None) or a.get("category")=="user_preferences":continue
        attempts[by[m.sid]]+=1
        if unique_call(m) and m.z=="Vote recorded successfully.":ack[by[m.sid]]+=1
    c.close()
    numeric=verify.read(Path('compact7')/(part+'.json.gz'))["slates"]
    keyrefs={};keysub={};keys={};extra=[];voted=Counter()
    for s,n in zip(slates,numeric,strict=True):
        r=s["repo"];a=n['repo']
        assert keys.setdefault(r,a)==a
        row=[]
        for it,ni in zip(s['items'],n['items'],strict=True):
            assert it['votes']==ni['votes']
            voted[r]+=len(it["votes"])
            row.append([keyrefs.setdefault((r,it['fact'],it['ref']),len(keyrefs)),
                        keysub.setdefault((r,it['fact'],it['subject']),len(keysub))])
        extra.append(row)
    meta=[]
    assert len(keys)==len(set(keys.values()))
    for r,num in sorted(keys.items()):
        assert voted[r]<=ack[r]<=attempts[r]
        meta.append([num,*covered[r],attempts[r],ack[r],voted[r]])
    blob=dict(repositories=meta,items=extra,version=1)
    no_strings(blob)
    with (Path("compact7")/(part+"-coverage.json.gz")).open("wb") as f:
        with gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0) as z:
            z.write(json.dumps(blob,separators=(',',':')).encode("ascii"))
    return blob

def subsets(S,extra):
    info=extra["repositories"]
    yield "all",S
    for mode in ["present","complete","linked","all_attempts","partial"]:
        repos=set()
        for r,n,m,z,u,a,v in info:
            if dict(present=n==m,complete=n==z,linked=n==z and a==v,
                    all_attempts=n==z and u==v,partial=n!=z)[mode]:repos.add(r)
        yield mode,[s for s in S if s['repo'] in repos]
    for index,tag in enumerate(("fact_and_citations","fact_and_subject")):
        out=[]
        for s,k in zip(S,extra["items"],strict=True):
            items=[dict(it,fact=z[index]) for it,z in zip(s["items"],k,strict=True)]
            out.append(dict(s,items=items))
        yield tag,out
    out=[]
    for s in S:
        items=[dict(it,votes=[dict(sign=1)] if any(z['sign']==1 for z in it['votes']) else []) for it in s['items']]
        out.append(dict(s,items=items))
    yield 'one_upvote_per_item_session',out
    # Remove every positive grant on slates of fewer than five items; still constrain all outputs.
    yield 'no_small_updates',[s if s['n']>=5 else dict(s,items=[dict(it,votes=[]) for it in s["items"]]) for s in S]
    # The scored items are still filtered by slate length. Restrict the ENTIRE timeline to evaluable slates.
    yield 'only_when_competing',[s for s in S if s['n']>3]
def summary(S,tag):
    p=[z for z in observations(S,3,"bm25","lex",0) if z.sign==1]
    net=clustered([(z.repo,int(z.full)-int(z.closed)) for z in p])
    inv=clustered([(z.repo,int(z.invalid)) for z in p if z.full])
    detail=repair.report(S,"bm25",3,"lex")
    return dict(condition=tag,slates=len(S),projects=len(groups(S)),events=len(p),repos=net["repos"],
                full=sum(z.full for z in p),closed=sum(z.closed for z in p),basic=sum(z.basic for z in p),
                invalid=sum(z.invalid for z in p),outside=detail["outside"],minimum=detail["flexible"],
                **{a+"_"+k:arr[k] for a,arr in (("gap",net),("invalid",inv))
                  for k in ("micro","lo","hi","macro","mlo","mhi","loo_min","loo_max")})

def run(folder,S,extra):
    out=[summary(z,t) for t,z in subsets(S,extra)]
    emit(folder,"cohorts",out)
    for r in out[:5]:
        print(r["condition"],*[r[k] for k in ("projects","events","repos","full","closed","invalid","outside","minimum")],flush=True)

if __name__=="__main__":
    for part in sys.argv[1:]:
        extra=prepare(part)
        S=verify.read(Path("compact7")/(part+".json.gz"))["slates"]
        run("results7/"+part,S,extra)

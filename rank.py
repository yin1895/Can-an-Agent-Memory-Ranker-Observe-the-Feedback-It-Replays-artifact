"""Replay logged slates. No missing vote is assigned a negative label."""
import re,math,json,sys,heapq
from pathlib import Path
from datetime import datetime
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=50000)
def tokenize(z):
    return tuple(re.findall(r"[a-z0-9]+",re.sub(r"([a-z])([A-Z])",r"\1 \2",z).lower()))

def bm25(task,documents):
    q=set(tokenize(task))
    docs=[tokenize(x) for x in documents]
    n=len(docs)
    av=max(1e-9,sum(len(x) for x in docs)/n)
    df=Counter(w for d in docs for w in set(d))
    return [sum(math.log((n+1)/(df[w]+.5))*f*2.2/(f+1.2*(.25+.75*len(d)/av))
                for w,f in Counter(d).items() if w in q) for d in docs]

def ranks(scores):
    """Return number strictly above and count tied at the current score."""
    cnt=Counter(scores)
    upper={};n=0
    for v in sorted(cnt,reverse=True):
        upper[v]=n
        n+=cnt[v]
    return [(upper[v],cnt[v]) for v in scores]

def cover(ab,k):
    a,b=ab
    return max(0,min(1,(k-a)/b))

def area(ab,n):
    # Mean coverage from depth 1 through n-1, i.e., within-list percentile.
    return (n-ab[0]-(ab[1]+1)/2)/(n-1) if n>1 else 1.

def rrf(*arrays):
    return [sum(1/(60+a+(b+1)/2) for a,b in tup) for tup in zip(*(ranks(x) for x in arrays))]

def weave(x,y):
    """Deterministic deduplicated round robin. Resolve equal scores by display order."""
    def order(z):return sorted(range(len(z)),key=lambda i:-z[i])
    arr=list(dict.fromkeys(i for pair in zip(order(x),order(y)) for i in pair))
    result=[0]*len(arr)
    for j,i in enumerate(arr):result[i]=-j
    return result

def evidence(it):
    path=[max(r[0],r[2]) for r in it["reads"]]
    line=[max(r[0],r[2]) for r in it["reads"] if r[3]]
    solo=[max(r[0],r[2]) for r in it["reads"] if r[3] and r[4]==1]
    edit=[max(r[0],r[2]) for r in it.get("edits",[])]
    return dict(path=path,line=line,solo=solo,edit=edit)

def closed_events(data):
    """Completion is a conservative visibility boundary, even if the tool returned earlier."""
    w=[(t,sid,r,f,0,pr) for t,r,pr,f,sid in data["writes"]]
    for s in data["slates"]:
        if not s["te"]:continue
        w.extend((s["te"],s["sid"],s["repo"],it["fact"],v["sign"],s["pr"])
                 for it in s["items"] for v in it["votes"])
    return sorted(w,key=lambda x:(x[0],x[1],x[3],x[4]))

def load(part):
    data=json.loads(Path(f"replay-{part}.json").read_text(encoding="utf8"))
    file=Path(f"dense-{part}.json")
    dense=json.loads(file.read_text(encoding="utf8")) if file.exists() else {}
    return data,dense

def score(data,dense):
    events=closed_events(data);j=0
    past=defaultdict(list);writes=defaultdict(list)
    slates=data["slates"]
    clock={t:j for j,t in enumerate(sorted({t for s in slates for t in (s["ts"],s["te"]) if t}))}
    for s in slates:
        t=s["ts"]
        s["start"]=clock[t];s["finish"]=clock.get(s["te"])
        while j<len(events) and events[j][0]<t:
            when,sid,repo,f,sign,pr=events[j]
            if sign:past[repo,f].append((when,sign))
            else:writes[repo,f].append((when,pr))
            j+=1
        items=s["items"]; n=len(items);s["n"]=n
        docs=[it["fact"]+" "+it["ref"] for it in items]
        bm=bm25(s["query"],docs)
        order=list(range(0,-n,-1))
        scores=dict(display=order,bm25=bm,random=[0]*n)
        hist=defaultdict(list)
        for i,it in enumerate(items):
            key=(s["repo"],it["fact"])
            h=past.get(key,());w=writes.get(key,())
            it["history"]=len(h);it["written"]=bool(w)
            it["same_pr"]=any(pr is not None and pr==s["pr"] for _,pr in w)
            it["events"]=evidence(it)
            hist["up"].append(sum(z==1 for _,z in h))
            hist["net"].append(sum(z for _,z in h))
            hist["decay"].append(sum(z*2**(-(datetime.fromisoformat(t)-datetime.fromisoformat(u)).total_seconds()/604800.) for u,z in h))
            hist["recent"].append(w[-1][0] if w else "")
            hist["same_pr"].append(int(it["same_pr"]))
            hist["first"].append(int(not h))
            hist["path_query"].append(sum(p.rsplit("/",1)[-1] in s["query"] for p in set(p for p,_,_ in it["spans"])))
        scores.update(hist)
        scores["path_then_bm"]=[(v,b) for v,b in zip(scores["path_query"],bm)]
        scores["rrf_up_bm"]=rrf(scores["up"],bm)
        scores["rrf_display_bm"]=rrf(order,bm)
        scores["weave"]=weave(order,bm)
        scores["weave_bm"]=weave(bm,order)
        scores["weave_up_bm"]=weave(scores["up"],bm)
        if dense:
            dv=dense[s["sid"]];assert len(dv)==n
            scores["dense"]=dv
            scores["rrf_dense_bm"]=rrf(dv,bm)
            scores["rrf_no_pos"]=rrf(dv,bm,scores["up"])
            scores["rrf_all"]=rrf(dv,bm,scores["up"],order)
        s["ranks"]={k:ranks(z) for k,z in scores.items()}
        s["scores"]=scores
    return slates

def target_records(slates,min_n=5):
    for s in slates:
        if s["n"]<min_n:continue
        for i,it in enumerate(s["items"]):
            ev=it["events"]
            for v in it["votes"]:
                yield ("pos" if v["sign"]==1 else "neg"),s,i,v
            if ev["line"]:
                yield "line",s,i,None
                if not s["any_vote_call"]:yield "silent",s,i,None
                if ev["solo"]:yield "single",s,i,None
            if ev["edit"]:yield "edit",s,i,None

def summarize(part):
    data,dense=load(part);slates=score(data,dense)
    rows=defaultdict(list)
    for label,s,i,v in target_records(slates):rows[label].append((s,i,v))
    for label,l in rows.items():
        print(label,len(l),len(set(s["repo"] for s,_,_ in l)),len(set(s["sid"] for s,_,_ in l)))
        for policy in ("display","up","bm25","dense","net","recent","weave","rrf_all"):
            if policy not in l[0][0]["ranks"]:continue
            z=[(cover(s["ranks"][policy][i],3),area(s["ranks"][policy][i],s["n"])) for s,i,v in l]
            print(policy,*np.mean(z,axis=0).round(3),end=" | ")
        print()
    print("available",len(slates),len([s for s in slates if s["n"]>=5]))
    return slates

if __name__=="__main__":
    for part in sys.argv[1:]:summarize(part)

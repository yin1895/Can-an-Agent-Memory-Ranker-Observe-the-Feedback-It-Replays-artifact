"""Predeclared logged-event metrics, cluster-aware robustness, and trigger comparisons."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import groupby
import sys,json,csv
import numpy as np
from rank import load,score,cover,area,target_records

def emit(folder,name,rows):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    rows=list(rows)
    if not rows:raise ValueError("empty "+name)
    with (folder/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})

def clustered(pairs,reps=3000):
    """Fixed-slate pairs. Resample repositories with replacement, preserving event weights."""
    data=defaultdict(list)
    for repo,v in pairs:data[repo].append(v)
    if not data:return dict(n=0,repos=0,micro="",lo="",hi="",macro="",mlo="",mhi="",loo_min="",loo_max="",largest_share="")
    keys=sorted(data)
    sums=np.array([sum(data[k]) for k in keys],dtype=np.float64)
    counts=np.array([len(data[k]) for k in keys])
    allsum=sums.sum();n=int(counts.sum());m=len(counts)
    rng=np.random.default_rng(20261222)
    means=sums/counts
    ix=rng.integers(m,size=(reps,m))
    micro=allsum/n;macro=means.mean()
    vals=sums[ix].sum(axis=1)/counts[ix].sum(axis=1)
    lo,hi=np.quantile(vals,[.025,.975])
    mlo,mhi=np.quantile(means[ix].mean(axis=1),[.025,.975])
    loo=(allsum-sums)/(n-counts) if m>1 else [np.nan]
    return dict(n=n,repos=m,micro=micro,lo=lo,hi=hi,macro=macro,mlo=mlo,mhi=mhi,
                loo_min=min(loo),loo_max=max(loo),largest_share=counts.max()/n)

def groups(slates,min_n):
    buckets=defaultdict(list)
    for dst,s,i,v in target_records(slates,min_n):
        buckets[dst].append((s,i,v))
    return buckets

def value(s,i,p,k):
    r=s["ranks"][p][i]
    return area(r,s["n"]) if k==0 else cover(r,k)

def dimensions(slates):
    for threshold in (1,5):
        G=[s for s in slates if s["n"]>=threshold]
        for mode in ("any","early","late"):
            H=[s for s in G if mode=="any" or s["mode"]==mode]
            pairs=[(s,it) for s in H for it in s["items"]]
            for label,rows in (("all",pairs),("locator",[(s,it) for s,it in pairs if it["spans"]]),
                               ("line",[(s,it) for s,it in pairs if it["events"]["line"]]),
                               ("edit",[(s,it) for s,it in pairs if it["events"]["edit"]])):
                yield dict(min_n=threshold,mode=mode,group=label,sessions=len({s["sid"] for s,it in rows}),
                     repos=len({s["repo"] for s,it in rows}),items=len(rows),facts=len({(s["repo"],it["fact"]) for s,it in rows}),
                     queries=sum(bool(s["query"]) for s in H),written=sum(it["written"] for s,it in rows),
                     prior_vote=sum(bool(it["history"]) for s,it in rows),
                     any_vote=sum(bool(it["votes"]) for s,it in rows),
                     pos=sum(v["sign"]==1 for s,it in rows for v in it["votes"]),
                     neg=sum(v["sign"]==-1 for s,it in rows for v in it["votes"]))

def curves(slates):
    for low in (1,5):
        for target,L in groups(slates,low).items():
            for pol in slates[0]["ranks"]:
                kmax=max(s["n"] for s,i,v in L)
                # Each event contributes a uniform unit mass across its tied positions.
                keys=sorted(set(s["repo"] for s,i,v in L)); index={r:j for j,r in enumerate(keys)}
                mass=np.zeros((len(keys),kmax));sizes=np.zeros(len(keys))
                pct=np.zeros(len(keys))
                for s,i,v in L:
                    j=index[s["repo"]];sizes[j]+=1
                    a,b=s["ranks"][pol][i]
                    mass[j,a:a+b]+=1/b;pct[j]+=area((a,b),s["n"])
                cdf=mass.cumsum(axis=1)
                assert np.allclose(cdf[:,-1],sizes)
                for k in range(kmax+1):
                    y=pct if k==0 else cdf[:,k-1]
                    yield dict(min_n=low,target=target,policy=pol,depth=k,events=len(L),repositories=len(keys),
                               micro=y.sum()/len(L),macro=(y/sizes).mean())

def paired(slates):
    G=groups(slates,5)
    shared={s["repo"] for s,_,_ in G["pos"]}&{s["repo"] for s,_,_ in G["neg"]}
    for target,L in G.items():
        first=set()
        unique=[]
        for x in L:
            s,i,v=x
            key=(s["sid"],i)
            if key not in first:unique.append(x);first.add(key)
        cc=Counter(s["repo"] for s,i,v in L)
        top=sorted(cc,key=lambda r:(-cc[r],r))
        strata={"all":L,"no_largest":[x for x in L if x[0]["repo"]!=top[0]],
              "no_top3":[x for x in L if x[0]["repo"] not in top[:3]],
              "same_repos":[x for x in L if x[0]["repo"] in shared],
              "early":[x for x in L if x[0]["mode"]=="early"],
              "late":[x for x in L if x[0]["mode"]=="late"],
              "with_task":[x for x in L if x[0]["query"]],"unique":unique,
              "long":[x for x in L if x[0]["n"]>=15],
              "first":[x for x in L if not x[0]["items"][x[1]]["history"]],
              "repeat":[x for x in L if x[0]["items"][x[1]]["history"]]}
        for scope,g in strata.items():
            for p,q in [("up","bm25"),("display","bm25"),("rrf_no_pos","bm25"),("rrf_all","weave"),("dense","bm25"),("up","dense")]:
                if p not in L[0][0]["ranks"] or q not in L[0][0]["ranks"]:continue
                if scope!="all" and (p,q) not in [("up","bm25"),("display","bm25")]:continue
                for k in (3,0):
                    yield dict(target=target,scope=scope,left=p,right=q,depth=k,
                            **clustered([(s["repo"],value(s,i,p,k)-value(s,i,q,k)) for s,i,v in g]))

def votefacts(slates):
    for low in (1,5):
        G=groups(slates,low)
        for target in ("pos","neg"):
            rows=G[target]
            for scope in ("all","locator","early","late","before_first_edit"):
                g=[]
                for s,i,v in rows:
                    it=s["items"][i];ed=it["events"]["edit"]
                    if scope in ("early","late") and s["mode"]!=scope:continue
                    if scope=="locator" and not it["spans"]:continue
                    if scope=="before_first_edit" and any(t<v["t"] for t in ed):continue
                    g.append((s,it,v))
                stats=defaultdict(list)
                for s,it,v in g:
                    e=it["events"];t=v["t"]
                    before=lambda tag:any(x<t for x in e[tag])
                    after=lambda tag:bool(e[tag]) and min(e[tag])>v["end"]
                    same=lambda tag:any(t<=x<=v["end"] for x in e[tag])
                    for name,x in dict(locator=bool(it["spans"]),mentions=v.get("mentions",False),
                          known_write=it["written"],same_pr=it["same_pr"],previous_vote=bool(it["history"]),
                          prior_edit=before("edit"),prior_line=before("line"),prior_path=before("path"),
                          prior_both=before("edit") and before("line"),same_response_edit=same("edit"),
                          later_edit=after("edit"),same_response_line=same("line"),later_line=after("line"),
                          prior_either=before("line") or before("edit"),
                          response_interleave=v["ri"]<v["ci"]).items():
                        stats[name].append((s["repo"],int(x)))
                for metric,arr in stats.items():
                    yield dict(min_n=low,target=target,scope=scope,metric=metric,yes=sum(x for _,x in arr),
                       contributing=len(set(r for r,x in arr if x)),**clustered(arr))

def t0(it,modes):
    return min((t for mode in modes for t in it["events"][mode]),default=None)

def triggers(slates):
    """Charge one prompt per distinct item per session. Only a prompt strictly before the vote earns credit."""
    for low in (1,5):
        S=[s for s in slates if s['n']>=low]; G=groups(S,low)
        base=[(s,i,it) for s in S for i,it in enumerate(s['items'])]
        for modes in (("edit",),("path",),("line",),("solo",),("path","edit"),("line","edit"),("solo","edit")):
            which={(s["sid"],i):t0(it,modes) for s,i,it in base}
            count=sum(x is not None for x in which.values())
            qty=count/len(S)
            for sign in ("pos","neg"):
                logged=G[sign]
                hit=lambda s,i,v: int((t:=which[s["sid"],i]) is not None and t<v["t"])
                paired=[(s["repo"],hit(s,i,v)) for s,i,v in logged]
                yield dict(min_n=low,events="+".join(modes),sign=sign,sessions=len(S),alerts=count,cost=qty,
                      policy="observed_trigger",covered=sum(t for _,t in paired),**clustered(paired))
                # Adjacent static depths are mixed at a common expected cost over all sessions.
                a=0
                cost=lambda k:sum(min(k,s["n"]) for s in S)/len(S)
                while cost(a+1)<qty-1e-12:a+=1
                alpha=(qty-cost(a))/(cost(a+1)-cost(a))
                for pol in S[0]['ranks']:
                    def static(s,i):
                        return (1-alpha)*cover(s['ranks'][pol][i],a)+alpha*cover(s['ranks'][pol][i],a+1)
                    diffs=[(s["repo"],hit(s,i,v)-static(s,i)) for s,i,v in logged]
                    yield dict(min_n=low,events="+".join(modes),sign=sign,sessions=len(S),alerts=count,cost=qty,
                             policy="minus_"+pol,covered=sum(t for _,t in diffs),**clustered(diffs))

def main(part):
    folder="results7/"+part
    data,dense=load(part)
    if not dense:raise RuntimeError("Run dense.py first")
    S=score(data,dense)
    report(part,folder,data["flow"],S)

def report(part,folder,flow,S):
    emit(folder,"flow",[dict(stage=k,n=flow[k]) for k in sorted(flow)])
    for name,fn in (("dimensions",dimensions),("curves",curves),("paired",paired),("votefacts",votefacts),("triggers",triggers)):
        emit(folder,name,fn(S));print(part,name,flush=True)

if __name__=="__main__":
    for part in sys.argv[1:]:main(part)

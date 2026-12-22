"""Exploratory post-hoc checks. Preserve the original 12 policies and all original tables.
Compare full and accept-all to an exactly matched static front end. Separate
learning from any logged row, from only the retrieved keys, or from outputs.
"""
from collections import Counter,defaultdict
from pathlib import Path
from dataclasses import dataclass
import argparse
import closure,hybrid,verify,choices
from aggregate import rows
from evaluate import emit,clustered
from reach import groups

@dataclass(frozen=True)
class Obs:
    repo: int
    position: int
    competing: bool
    static: int
    full: int
    closed: int

def restrict(S,P):
    """Keep the same candidate keys and scores. Only the grant source changes."""
    for s in S:
        a=set(hybrid.eligible(s,P))
        yield dict(s,items=[it if i in a or not it["votes"] else dict(it,votes=[])
                            for i,it in enumerate(s["items"])])

def compare(g,P,alt=False):
    F,C=hybrid.pair(g,P)
    if alt:
        source=list(restrict(g,P))
        F,B=hybrid.pair(source,P)
        # Under this monotone first-stage restriction a closed output is always eligible.
        assert B==C
    else:source=g
    stats,_=hybrid.obstruction(g,P,F,C)
    obs=[]
    for s,L,R in zip(g,F,C,strict=True):
        if s["n"]<5:continue
        keys=hybrid.eligible(s,P)
        for i,item in enumerate(s["items"]):
            for v in item["votes"]:
                if v["sign"]!=1:continue
                obs.append(Obs(s["repo"],i+1,i in keys and len(keys)>P.k,int(i in keys[:P.k]),
                               int(i in L),int(i in R)))
    assert stats["full"]==sum(z.full for z in obs)
    assert stats["closed"]==sum(z.closed for z in obs)
    if alt:
        # Outside now counts only shortlist members excluded by the final step.
        v,_,_,n=hybrid.repair(source,P,F,False)
        stats.update(outside=n,flexible=v)
    return obs,stats

def separate(g,name):
    T=closure.build(g,3,name)
    evidence=[Obs(r,i+1,True,b,f,c) for r,s,i,b,f,c,ok in T.events]
    return evidence,Counter(invalid=sum(f*(1-ok) for r,s,i,b,f,c,ok in T.events),
                            full=sum(x.full for x in evidence),closed=sum(x.closed for x in evidence))

def check(rows_,field,v):
    if int(rows_[field])!=v:raise ValueError((field,rows_[field],v))

def calculate(root,results):
    outcomes=defaultdict(list);records={};invalid=defaultdict(list)
    for part in "ABCD":
        S=verify.read(Path(root)/(part+".json.gz"))["slates"]
        by=groups(S)
        for mode in ["bm25","log","ema"]+[p for p in hybrid.POLICIES if p.label in ("all","width5","HLE","ALF")]:
            simple=isinstance(mode,str)
            for alt in ([False,True] if not simple and mode.label in ("width5","HLE","ALF") else [False]):
                label=mode if simple else mode.label+("_shortlist" if alt else "")
                counts=Counter()
                for g in by:
                    obs,stat=separate(g,mode) if simple else compare(g,mode,alt)
                    outcomes[part,label].extend(obs)
                    invalid[part,label].extend([(g[0]['repo'],1)]*stat['invalid']+
                                      [(g[0]['repo'],0)]*(stat['full']-stat['invalid']))
                    assert 0<=stat['invalid']<=stat['full']
                    counts.update(stat)
                if not alt:
                    if simple:
                        row=next(z for z in rows(results,part,"closure") if z["mode"]==mode and z["warm"]=="0")
                        check(row,"impossible",counts["invalid"])
                        counts["flexible"]=int(row['optional'])
                    else:
                        row=next(z for z in rows(results,part,"hybrid") if z["policy"]==mode.label)
                        check(row,"invalid",counts["invalid"])
                        counts["flexible"]=int(row['flexible'])
                    for field in ["full","closed"]:check(row,field,counts[field])
                    counts["outside"]=int(row["outside"])
                assert counts["flexible"]<=counts["outside"]
                records[part,label]=counts
                print(part,label,*(counts[k] for k in ('full','closed','invalid','flexible','outside')),flush=True)
    return outcomes,records,invalid

def summarize(root,results,out):
    a,r,inv=calculate(root,results)
    tab=[];stats=[]
    for part in ("A","B","C","D","CD","ABCD"):
        for name in (k for p,k in r if p=="A"):
            obs=[x for p in part for x in a[p,name]]
            fail=[z for p in part for z in inv[p,name]]
            agg=sum((r[p,name] for p in part),Counter())
            assert sum(x.full for x in obs)==len(fail)
            row=dict(part=part,policy=name,n=len(obs),static=sum(z.static for z in obs),
                   full=agg["full"],closed=agg["closed"],invalid=agg["invalid"],
                   bound="exact" if name in ("bm25","log","ema") else "lower",
                   minimum=agg["flexible"],outside=agg["outside"],
                   contest=sum(z.competing for z in obs))
            tab.append(row)
            for key,vals in [('full_minus_closed',[(z.repo,z.full-z.closed) for z in obs]),
                             ('full_minus_static',[(z.repo,z.full-z.static) for z in obs]),
                             ('closed_minus_static',[(z.repo,z.closed-z.static) for z in obs]),
                             ('impossible_in_full',fail),
                             ('competing_only',[(z.repo,z.full-z.closed) for z in obs if z.competing]),
                             ('original_first_three',[(z.repo,z.full-z.closed) for z in obs if z.position<=3]),
                             ('original_below_three',[(z.repo,z.full-z.closed) for z in obs if z.position>3])]:
                stats.append(dict(part=part,policy=name,contrast=key,amount=sum(x for _,x in vals),
                                  **clustered(vals)))
            if name.endswith("_shortlist"):
                other=[z for p in part for z in a[p,name.removesuffix("_shortlist")]]
                assert all((x.repo,x.position,x.static,x.closed)==(y.repo,y.position,y.static,y.closed)
                           for x,y in zip(obs,other,strict=True))
                vals=[(x.repo,y.full-x.full) for x,y in zip(obs,other,strict=True)]
                stats.append(dict(part=part,policy=name,contrast="full_minus_shortlist",
                                  amount=sum(x for _,x in vals),**clustered(vals)))
    emit(out,"channels",tab)
    emit(out,"paired_channels",stats)
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact")
    p.add_argument("--results",default="results")
    p.add_argument("--out",default="summary")
    args=p.parse_args()
    summarize(args.data,args.results,args.out)

"""Read-only reconstruction of the Section 4.2 example and position strata.
Only the Python standard library and text-free numeric panels are required.
"""
from pathlib import Path
from collections import Counter,defaultdict
from heapq import heappush,heappop
import argparse
from verify import ranking,read
from attribution import export

def replay(g):
    pending=[];full=Counter();closed=Counter();best={};events=[];example=[]
    A=20001033;B=20000009
    for s in g:
        while pending and pending[0][0]<s['start']:
            end,f,n,c,r=heappop(pending)
            full[f]+=n;closed[f]+=c
            best[f]=min(best.get(f,10**9),r)
        keys=[it['fact'] for it in s['items']]
        ranks=ranking(s)
        def order(h):return sorted(range(s["n"]),key=lambda j:(-h[keys[j]],ranks[j]))
        F=order(full);C=order(closed)
        for i,it in enumerate(s["items"]):
            f=keys[i];n=sum(v["sign"]==1 for v in it["votes"])
            entered=i in F[:3];visible=i in C[:3]
            seed=best.get(f,10**9)
            could=min(seed,ranks[i])<3
            assert not visible or could
            if f in [A,B] and s['repo']==20000092 and s['sid']<=20001564:
                example.append(dict(repo=s['repo'],sid=s['sid'],start=s['start'],finish=s['finish'],
                          fact=f,position=i+1,base=ranks[i]+1,full_rank=F.index(i)+1,
                          closed_rank=C.index(i)+1,full_count=full[f],closed_count=closed[f],
                          positives=n,prior_best=seed+1 if seed<10**9 else ""))
            if n and s['n']>=5:
                events.append(dict(repo=s['repo'],sid=s['sid'],fact=f,position=i+1,units=n,
                    full=int(entered),closed=int(visible),possible=int(could),
                    impossible=int(entered and not could),depth=min(seed,ranks[i])+1))
            if n and s["finish"] is not None:
                heappush(pending,(s["finish"],f,n,n*int(visible),ranks[i]))
    return events,example

def run(data,out):
    records=[];case=[]
    for p in "ABCD":
        by=defaultdict(list)
        for s in read(Path(data)/(p+".json.gz"))["slates"]:by[s["repo"]].append(s)
        for g in by.values():
            entries,sub=replay(g)
            records.extend(dict(part=p,**z) for z in entries);case.extend(sub)
    # P at 20001092 loses to Q despite the better base rank.
    # At 20001564 the membership reverses and the count of Q has not changed.
    lookup={(r["sid"],r["fact"]):r for r in case}
    for sid,f,rank,pos in [(20001092,20001033,4,8),(20001092,20000009,14,3),
                        (20001329,20001033,13,13),(20001564,20001033,5,3),(20001564,20000009,12,5)]:
        z=lookup[sid,f]
        assert z['base']==rank and z['full_rank']==pos
    assert [z['sid'] for z in case if z['positives'] and z['fact']==20001033]==[20001329,20001564]
    assert lookup[20001329,20001033]['positives']==1
    assert lookup[20001564,20001033]['prior_best']==13
    assert lookup[20001092,20000009]['full_count']==lookup[20001564,20000009]['full_count']==1
    table=[]
    for parts in ("A","B","C","D","ABCD"):
        for name,limit in [("first3",True),("later",False)]:
            obs=[x for x in records if x['part'] in parts and (x["position"]<=3)==limit]
            totals={k:sum(z[k]*z["units"] for z in obs) for k in ('full','closed','possible','impossible')}
            row=dict(part=parts,positions=name,positive=sum(z['units'] for z in obs),**totals)
            table.append(row)
            if parts=='ABCD':print(row)
    export(Path(out),'example',case)
    export(Path(out),'events',records)
    export(Path(out),'positions',table)

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact")
    p.add_argument("--out",default="summary")
    a=p.parse_args()
    run(a.data,a.out)

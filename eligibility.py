"""Fixed gate sensitivity for the one-key, one-memory transfer of MemRL retrieval."""
from collections import Counter,defaultdict
from statistics import fmean
import sys
import memrl
from rank import load,score
from evaluate import clustered,emit

GATES=(-1.,.07698489,.20414555,.38)

def gate_info(S,thr,cap,k):
    c=Counter()
    for s in S:
        if s['n']<5:continue
        a=s['scores']['dense']
        allowed=[i for i in sorted(range(s['n']),key=a.__getitem__,reverse=True) if a[i]>=thr][:cap]
        num=len(allowed)
        c.update(slates=1,eligible=num,items=s['n'],empty=int(num==0),contest=int(num>k))
        for i,it in enumerate(s['items']):
            for v in it['votes']:
                if v["sign"]>0:
                    c.update(positives=1,can_enter=int(i in allowed),can_compete=int(i in allowed and num>k))
    return c

def rows(S,reference_ns=None):
    for cap in (5,None):
        for thr in GATES:
            k=5;num=5
            c=gate_info(S,thr,cap,k)
            events=defaultdict(list)
            for j in range(num):
                F,C=[memrl.simulate(S,"hybrid",k,True,.1,thr,4400+j,h,
                            reference_ns if j==0 else None,cap) for h in (True,False)]
                for s,a,b in zip(S,F,C):
                    if s["n"]<5:continue
                    r=s["repo"];sid=s["sid"]
                    events[r,sid,0,0,"lists"].append((int(a!=b),0))
                    for i,it in enumerate(s['items']):
                        for z,v in enumerate(it["votes"]):
                            if v["sign"]>0:events[r,sid,i,z,"pos"].append((int(i in a),int(i in b)))
            for name in ("pos","lists"):
                items=[(repo,fmean(f for f,c in V),fmean(c for f,c in V)) for (repo,_,_,_,z),V in events.items() if z==name]
                assert items
                gaps=[(r,f-b) for r,f,b in items]
                yield dict(keys=cap or "all",k=k,threshold=thr,metric=name,seeds=num,**c,
                     full=fmean(a for _,a,b in items) if name=="pos" else "",
                     closed=fmean(b for _,a,b in items) if name=="pos" else "",**clustered(gaps))

def run(folder,S,check=False):
    out=list(rows(S,memrl.upstream() if check else None))
    emit(folder,"eligibility",out)
    for r in out:
        if r["metric"]=="pos":
            print(r["keys"],r["threshold"],r["contest"],r["can_compete"],r["positives"],
                  *(round(r[k],4) for k in ["full","closed","micro","lo","hi"]),flush=True)

if __name__=="__main__":
    for p in sys.argv[1:]:run("results7/"+p,score(*load(p)),True)

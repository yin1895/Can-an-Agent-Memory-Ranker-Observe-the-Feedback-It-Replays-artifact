"""Joint oracle for maximizing retained logged positive opportunities on one closed path.
This is an offline descriptive upper bound, never an implementable online ranker.
"""
from bisect import bisect_right
from collections import Counter,defaultdict
from itertools import product
import sys,heapq
from rank import score,load
from reach import bases,utility,probe,groups
from evaluate import emit

def prepare(g,k,tie):
    # A slate with no positive label neither updates a positive-only counter nor yields objective.
    J=[s for s in g if any(v['sign']==1 for it in s['items'] for v in it['votes'])]
    starts=[s['start'] for s in J]
    out=[];ids={};last={};future={};seed={}
    for j,s in enumerate(J):
        loc=[ids.setdefault(it["fact"],len(ids)) for it in s["items"]]
        b=bases(s,tie)
        at=len(J) if s["finish"] is None else bisect_right(starts,s["finish"])
        assert at>j
        plus={i:sum(v["sign"]==1 for v in it["votes"]) for i,it in enumerate(s["items"])}
        plus={i:u for i,u in plus.items() if u}
        high=s["n"]>=5
        for i,a in enumerate(loc):
            last[a]=j
            if i in plus and high:future[a]=j
            if i in plus and b[i]<k:seed[a]=min(seed.get(a,len(J)),at)
        out.append((loc,b,at,plus,high))
    return out,last,future,seed

def dynamic(g,k,tie,limit=200000,prune=True,level=None,relax=False):
    assert not relax or level is not None
    J,last,future,seed=prepare(g,k,tie)
    # Every alternative leading to identical active counts and identical scheduled releases
    # can share its suffix. Keep only its greatest prefix value and a maximizing witness.
    table={((),()):(0,())};peak=1;seen=0;branches=0
    for j,(loc,b,at,plus,high) in enumerate(J):
        nxt={}
        for (active,pending),(val,witness) in table.items():
            seen+=1
            h=dict(active);Q=[]
            for release,key,n in pending:
                if release<=j:h[key]=h.get(key,0)+n
                else:Q.append((release,key,n))
            order=sorted(range(len(loc)),key=lambda i:(-h.get(loc[i],0),b[i]))
            hit={i:c for i,c in plus.items() if i in order[:k]}
            if high:
                reward=sum(hit.values())
                if relax and len(order)>k and h.get(loc[order[k]],0)==level:
                    # The saturated prefix always fills all k slots. The relaxed
                    # bound takes its k highest rewards, with no further actions.
                    reward=sum(sorted((c for i,c in plus.items() if h.get(loc[i],0)==level),reverse=True)[:k])
                val+=reward
            # Accepting more votes for a key with no future rewarded occurrence can
            # only hurt other keys. Removing this branch preserves the optimum.
            can=[(i,loc[i],c) for i,c in hit.items() if at<=last[loc[i]] and
                 (not prune or at<=future.get(loc[i],-1))]
            if level is not None:
                # Every original path has a projection keeping just the earliest
                # level releases of each key (not the first level session starts).
                used=h.copy()
                for at0,a,n in Q:used[a]=used.get(a,0)+n
                can=[(i,a,min(c,level-used.get(a,0))) for i,a,c in can if used.get(a,0)<level]
            base=tuple(sorted((key,m) for key,m in h.items() if last[key]>j))
            Q=[p for p in Q if last[p[1]]>j]
            for choice in product(*(range(c+1) for i,a,c in can)):
                branches+=1
                new=tuple(sorted(Q+[(at,a,t) for (_,a,_),t in zip(can,choice) if t]))
                key=base,new
                if key in nxt and nxt[key][0]>=val:continue
                path=witness+tuple((j,i,t) for (i,a,c),t in zip(can,choice) if t)
                nxt[key]=(val,path)
            if len(nxt)>limit:raise OverflowError("exact state cap, switch solver")
        peak=max(peak,len(nxt));table=nxt
    assert len(table)==1
    opt,path=next(iter(table.values()))
    if not relax:verify(J,k,path,opt)
    return opt,peak,seen,branches,path

def verify(J,k,path,expected):
    """Direct replay of every decision in the certificate, independently of state merging."""
    admissions={(t,i):c for t,i,c in path}
    q=[];h=Counter();score=0
    for j,(loc,b,at,plus,high) in enumerate(J):
        while q and q[0][0]<=j:
            _,a,c=heapq.heappop(q);h[a]+=c
        chosen=set(sorted(range(len(loc)),key=lambda i:(-h[loc[i]],b[i]))[:k])
        for i,c in plus.items():
            if i in chosen and high:score+=c
            grant=admissions.pop((j,i),0)
            if grant:
                assert i in chosen and 0<grant<=c
                heapq.heappush(q,(at,loc[i],grant))
    assert not admissions and score==expected

def brute(g,k,tie):
    J,_,_,_=prepare(g,k,tie)
    choices=[(j,i,c) for j,(_,_,_,plus,_) in enumerate(J) for i,c in plus.items()]
    best=0
    for keep in product(*(range(c+1) for _,_,c in choices)):
        votes=defaultdict(list)
        for (j,i,c),n in zip(choices,keep):
            if n:votes[j].append((i,n))
        val=0;history=[]
        for j,(loc,b,at,plus,high) in enumerate(J):
            h=Counter()
            for release,key,amt in history:
                if release<=j:h[key]+=amt
            selected=set(sorted(range(len(loc)),key=lambda i:(-h[loc[i]],b[i]))[:k])
            if any(i not in selected for i,n in votes[j]):break
            if high:val+=sum(plus.get(i,0) for i in selected)
            for i,n in votes[j]:history.append((at,loc[i],n))
        else:best=max(best,val)
    return best

def solve(g,k,tie,limit=200000):
    """A certificate hierarchy. Return as soon as feasible and optimistic rewards agree.
    With cap L the upper pass may reorder saturated ties, the lower pass may not.
    If no pass agrees, remove the cap once every admissible count is covered.
    """
    votes=Counter()
    for s in g:
        for it in s["items"]:votes[it["fact"]]+=sum(v["sign"]==1 for v in it["votes"])
    bound=max(votes.values(),default=0)
    cap=1;peak=0;seen=0;branches=0
    lower=-1;upper=float("inf")
    while True:
        L=dynamic(g,k,tie,limit,level=cap)
        U=L if cap>=bound else dynamic(g,k,tie,limit,level=cap,relax=True)
        assert lower<=L[0]<=U[0]<=upper
        lower=L[0];upper=U[0]
        for item in ([L] if cap>=bound else [L,U]):
            peak=max(peak,item[1]);seen+=item[2];branches+=item[3]
        if lower==upper:
            return lower,peak,seen,branches,L[4],cap
        cap=min(cap*2,bound)

def report(S,k,tie):
    summary=Counter()
    # A constructive lower bound on the exact set of pooled scores. Pick one of
    # two valid policies per independent repository. No claim of online optimality.
    feasible=1
    for h in groups(S):
        pts=[x for x in probe(h,k,tie) if x.sign==1]
        if not pts:continue
        f=sum(x.full for x in pts); c=sum(x.closed for x in pts); possible=sum(x.possible for x in pts)
        v,peak,seen,branches,w,level=solve(h,k,tie)
        assert c<=v<=possible
        feasible=(feasible<<c)|(feasible<<v)
        summary.update(repos=1,events=len(pts),full=f,closed=c,possible=possible,optimum=v,
                       repos_above=int(f>v),excess=max(0,f-v),states=seen,transitions=branches)
        summary["peak"]=max(summary["peak"],peak)
        summary["max_level"]=max(summary["max_level"],level)
        summary["level_one"]+=int(level==1)
    summary["pooled_witness"]=int(bool((feasible>>summary["full"])&1))
    return dict(tie=tie,k=k,**summary)
def run(folder,S):
    rows=[]
    for tie,k in [("bm25",3),("bm25",1),("dense",3),("display",3),("bm25",5)]:
        row=report(S,k,tie);print(row,flush=True);rows.append(row)
    emit(folder,"joint",rows)
if __name__=="__main__":
    for part in sys.argv[1:]:run("results7/"+part,score(*load(part)))

"""Audits for endogenous votes in a fixed, time-ordered memory relation.
For each event, the optimistic replay can reject any other non-warm positive grant.
The sum of reachable events is an upper bound, not necessarily jointly achievable.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib,sys,heapq,math,json
from typing import NamedTuple
from pathlib import Path
from evaluate import clustered,emit
from rank import load,score

class Pulse(NamedTuple):
    repo:int
    sid:int
    item:int
    sign:int
    basic:bool
    full:bool
    closed:bool
    possible:bool
    invalid:bool
    missed:bool
    gain:bool
    prev:bool

def groups(S):
    g=defaultdict(list)
    for s in S:g[s['repo']].append(s)
    return list(g.values())

def basic_order(s,tie):
    if tie=='index_free':
        # Deterministic pseudo-random permutation, independent of rank values and text.
        # Use list size + ordinal of the session in the compact data.
        return sorted(range(s["n"]),key=lambda i:hashlib.sha256(f'B/{s["start"]}/{i}'.encode()).digest())
    return sorted(range(s["n"]),key=lambda i:(s["ranks"][tie][i][0],i))

def bases(s,tie):
    a=basic_order(s,tie);r=[0]*len(a)
    for i,x in enumerate(a):r[x]=i
    return r

def utility(rank,credits,bonus):
    # Negative numbers in second coordinate break ties toward a stronger base rank.
    if bonus=="lex":return credits,-rank
    return credits*int(bonus)-rank,-rank

def probe(g,k,tie="bm25",bonus="lex",warm=0.0):
    full=Counter();closed=Counter();best=Counter();prior=Counter()
    q=[];reserve=math.floor(warm*len(g))
    for j,s in enumerate(g):
        while q and q[0][0]<s["start"]:
            _,_,_,key,qty,c,b,w=heapq.heappop(q)
            full[key]+=qty
            if c:closed[key]+=qty
            if b:best[key]+=qty
            if w:prior[key]+=qty
        r=bases(s,tie);n=len(r);which=range(n)
        keys=[it["fact"] for it in s["items"]]
        def vals(a):return [utility(r[i],a[keys[i]],bonus) for i in which]
        def top(z):return set(sorted(which,key=z.__getitem__,reverse=True)[:k])
        fs=top(vals(full)); cs=top(vals(closed)); floor=vals(prior); bs=top(floor)
        cutoff=min(floor[i] for i in bs); ceiling=vals(best)
        for i,it in enumerate(s["items"]):
            ok=ceiling[i]>=cutoff
            if i in cs:assert ok
            # For cold lexicographic counts the best trajectory has a closed form.
            if bonus=="lex" and not warm:assert ok==(r[i]<k or best[keys[i]]>0)
            if s["n"]>=5 and j>=reserve:
                for v in it["votes"]:
                    yield Pulse(s["repo"],s["sid"],keys[i],v["sign"],i in bs,i in fs,i in cs,ok,
                                i in fs and not ok,i in fs and i not in cs,i not in fs and i in cs,
                                bool(full[keys[i]]))
            amount=sum(v["sign"]==1 for v in it["votes"])
            if amount and s["finish"] is not None:
                w=j<reserve
                heapq.heappush(q,(s["finish"],j,i,keys[i],amount,w or i in cs,w or ok,w))

def observations(S,k,tie,bonus,warm):
    return [z for g in groups(S) for z in probe(g,k,tie,bonus,warm)]

def summaries(rows,k,tie,bonus,warm):
    for label in (1,-1):
        pts=[x for x in rows if x.sign==label]
        num=len(pts)
        for stat in ("basic","full","closed","possible","invalid","missed","gain","full_minus_closed","full_minus_bound","invalid_per_full"):
            arr=[x for x in pts if x.full] if stat=="invalid_per_full" else pts
            def value(x):
                if stat=="full_minus_closed":return int(x.full)-int(x.closed)
                if stat=="full_minus_bound":return int(x.full)-int(x.possible)
                if stat=="invalid_per_full":return int(x.invalid)
                return int(getattr(x,stat))
            vals=[(x.repo,value(x)) for x in arr]
            yield dict(tie=tie,k=k,bonus=bonus,warm=warm,sign=label,stat=stat,total=num,
                       amount=sum(v for r,v in vals),nonzero_repos=len({r for r,v in vals if v}),
                       **clustered(vals,reps=3000 if k in (1,3,5) else 500))

def profile(S):
    for tie in ("bm25","dense","rrf_dense_bm","display","index_free"):
        for k in ((1,2,3,4,5,6,7,8,9,10,15,20) if tie=="bm25" else (1,3,5)):
            for bonus,warm in ([("lex",0),("lex",.25),("lex",.5),(1,0),(3,0),(5,0)] if k==3 and tie in ("bm25","dense") else [("lex",0)]):
                pts=observations(S,k,tie,bonus,warm)
                yield from summaries(pts,k,tie,bonus,warm)

def run(folder,S):
    emit(folder,"reach",profile(S))
    pts=observations(S,3,"bm25","lex",0)
    P=[x for x in pts if x.sign==1]
    print("Reach",len(P),{k:sum(getattr(x,k) for x in P) for k in ("basic","full","closed","possible","invalid")},flush=True)
if __name__=="__main__":
    for p in sys.argv[1:]:run("results7/"+p,score(*load(p)))

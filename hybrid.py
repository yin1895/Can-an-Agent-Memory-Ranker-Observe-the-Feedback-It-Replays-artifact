"""Exact output reconstruction for a deterministic list-normalized Q selector.
The single-event obstruction is sound but incomplete in this class.
No causal claims. One stored memory per retrieved key. No online access or LLM calls.
"""
import random,heapq,sys,math
from collections import Counter,defaultdict
from dataclasses import dataclass
from functools import lru_cache
from bisect import bisect_right
import memrl
from reach import groups
from rank import load,score
from evaluate import emit,clustered

@dataclass(frozen=True)
class Policy:
    label:str
    keys:object
    gate:float
    params:tuple
    k:int=3

POLICIES=[
    Policy("HLE",5,.25,(.1856827586889267,.09407906234264374,-10.)),
    Policy("ALF",5,.62,(.5187,.1203,-10.)),
    Policy("width5",5,-1.,(.31,.1,-.8)),
    Policy("width10",10,-1.,(.31,.1,-.8)),
    Policy("all",None,-1.,(.31,.1,-.8)),
    Policy("gate80",None,.07698489,(.31,.1,-.8)),
    Policy("gate50",None,.20414555,(.31,.1,-.8)),
]

def eligible(s,P):
    sim=s["scores"]["dense"]
    return [i for i in sorted(range(s['n']),key=lambda a:(-sim[a],a)) if sim[i]>=P.gate][:P.keys]

def pair(S,P,ns=None):
    return [memrl.simulate(S,'hybrid',P.k,True,0.,P.gate,4400,x,ns,P.keys,P.params) for x in (True,False)]

def obstruction(S,P,F,C):
    """Enclose every reachable Q using +/- grants from possibly exposed prior items.
    A higher-base item with lower-Q bound >= target upper-Q bound dominates under
    ANY shared nondecreasing Q rescaling. Ties prefer the higher-base item.
    """
    lo=defaultdict(float);hi=defaultdict(float);q=[];ret=[];tot=Counter()
    for j,(s,A,B) in enumerate(zip(S,F,C,strict=True)):
        while q and q[0][0]<s["start"]:
            _,_,_,_,key,z=heapq.heappop(q)
            vector=lo if z<0 else hi
            vector[key]=.7*vector[key]+.3*z
        keys=[(s["repo"],it["fact"]) for it in s["items"]]
        a=eligible(s,P)
        opt=set()
        for pos,i in enumerate(a):
            ceiling=hi[keys[i]]
            if ceiling<P.params[-1]:continue
            dominant=sum(lo[keys[b]]>=ceiling for b in a[:pos])
            if dominant<P.k:opt.add(i)
        assert B<=opt
        if s['n']>=5:tot.update(slates=1,empty=int(not a),competitive=int(len(a)>P.k),change=int(A!=B))
        for i,it in enumerate(s["items"]):
            for vi,v in enumerate(it["votes"]):
                if i in opt and s["finish"] is not None:
                    heapq.heappush(q,(s["finish"],j,i,vi,keys[i],v["sign"]))
                if v["sign"]==1 and s["n"]>=5:
                    tot.update(enter=int(i in a),compete=int(i in a and len(a)>P.k),
                               basic=int(i in a[:P.k]),full=int(i in A),closed=int(i in B),
                               invalid=int(i in A and i not in opt))
                    ret.append((s["repo"],int(i in A)-int(i in B)))
    return tot,ret

def target_query(g,P,A):
    """Index release points. Which grants are hidden is fixed by the target sets."""
    starts=[s['start'] for s in g]
    ids={};last={};panels=[];D=defaultdict(list);uses=defaultdict(list)
    total=0
    for j,(s,w) in enumerate(zip(g,A,strict=True)):
        eligible_ids=eligible(s,P)
        keys=[ids.setdefault(it["fact"],len(ids)) for it in s["items"]]
        # With a floor below -1 the membership of an unfilled list is independent of Q.
        if len(eligible_ids)<=P.k and P.params[-1]<=-1.:
            assert w==set(eligible_ids)
            panels.append(None)
        else:
            k=tuple(keys[i] for i in eligible_ids)
            sim=tuple(s["scores"]["dense"][i] for i in eligible_ids)
            target=frozenset(a for a,i in enumerate(eligible_ids) if i in w)
            panels.append((k,sim,target))
            for f in k:last[f]=j;uses[f].append(j)
        if s["finish"] is None:continue
        at=bisect_right(starts,s["finish"])
        for i,it in enumerate(s["items"]):
            hidden=i not in w
            for vi,v in enumerate(it["votes"]):
                total+=hidden
                D[at].append((s["finish"],j,i,vi,keys[i],v["sign"],hidden))
    # Postpone independent additions until the first query that could read each key.
    # Each update keeps its real chronological order among updates to its own key.
    lazy=defaultdict(list)
    for when,batch in D.items():
        for w in batch:
            queries=uses[w[4]]
            ix=bisect_right(queries,when-1)
            if ix<len(queries):lazy[queries[ix]].append(w)
    return panels,lazy,last,total

def scalar(g,P,A,mandatory=True,limit=100000):
    """Min-plus DP over active Q states. Delayed grants are selected at release,
    which is exact here because membership in each target output is fixed.
    """
    panels,D,last,hidden=target_query(g,P,A)
    if hidden==0:return (0,1,0,0)
    live={():0}
    peak=1;seen=0
    def add(result,key,cost):
        old=result.get(key)
        if old is None or cost<old:result[key]=cost
    rng=random.Random(11)
    for j,p in enumerate(panels):
        for end,t,i,vi,key,z,h in sorted(D[j]):
            if last.get(key,-1)<j:continue
            after={}
            for a,cost in live.items():
                if h or not mandatory:add(after,a,cost)
                new=dict(a)
                new[key]=.7*new.get(key,0.)+.3*z
                add(after,tuple(sorted(new.items())),cost+int(h))
            live=after;peak=max(peak,len(live))
            if peak>limit:raise OverflowError((len(g),j,peak))
        if p is None:continue
        keys,sim,target=p
        cache={};nxt={}
        for a,cost in live.items():
            h=dict(a);vec=tuple(h.get(f,0.) for f in keys)
            if vec not in cache:
                cache[vec]=memrl.decision(sim,vec,"hybrid",P.k,rng,0.,-2.,None,P.params)==target
            if cache[vec]:
                add(nxt,tuple((f,z) for f,z in a if last[f]>j),cost)
        seen+=len(live)
        assert nxt
        live=nxt
    assert len(live)==1 and () in live
    return live[()],peak,seen,hidden
def incumbent(panels,D,P,mandatory=True):
    """Construct a feasible cap using repeated single-event deletions, in two orders."""
    batch=[sorted(D[j]) for j in range(len(panels))]
    base=set(t for rows in batch for t in rows)
    rng=random.Random(1)
    def ok(allowed):
        q=defaultdict(float)
        for row,p in zip(batch,panels):
            for d in row:
                if d in allowed:q[d[4]]=.7*q[d[4]]+.3*d[5]
            if p is None:continue
            keys,sim,t=p
            if memrl.decision(sim,[q[f] for f in keys],"hybrid",P.k,rng,0.,-2.,None,P.params)!=t:return False
        return True
    assert ok(base)
    val=sum(int(a[-1]) for a in base)
    for reverse in [False,True]:
        allowed=base.copy()
        order=sorted(base,reverse=reverse)
        for _ in range(2):
            for el in order:
                if el in allowed and (el[-1] or not mandatory):
                    allowed.remove(el)
                    if not ok(allowed):allowed.add(el)
        val=min(val,sum(int(a[-1]) for a in allowed))
    return val

def repair(g,P,A,mandatory=True,limit=100000):
    try:return scalar(g,P,A,mandatory,min(14000,limit))
    except OverflowError:
        import packed
        panels,D,last,hidden=target_query(g,P,A)
        # One feasible solution for the stricter contract also caps the flexible one.
        cap=incumbent(panels,D,P,True)
        result,peak,seen=packed.solve(panels,D,last,P,mandatory,cap)
        assert result<=cap
        return result,peak,seen,hidden

def summary(S,P,ns=None,optional=False,limit=100000):
    A,B=pair(S,P,ns)
    totals,delta=obstruction(S,P,A,B)
    by=defaultdict(list)
    for s,a,b in zip(S,A,B):by[s["repo"]].append((s,a,b))
    for r,rows in by.items():
        g,F,C=map(list,zip(*rows))
        v,peak,n,hidden=repair(g,P,F,True,limit)
        assert (v==0)==(F==C)
        totals.update(outside=hidden,mandatory=v,affected=int(v>0),states=n)
        totals['peak']=max(totals['peak'],peak)
        if optional:
            opt,pk,_,_=repair(g,P,F,False,limit) if v else (0,1,0,hidden)
            assert opt<=v
            totals.update(optional=opt)
            totals['opt_peak']=max(totals['opt_peak'],pk)
    return dict(policy=P.label,k=P.k,keys=P.keys or 'all',gate=P.gate,
                 **{k:totals[k] for k in ('slates','empty','competitive','change','enter','compete',
                        'basic','full','closed','invalid','outside','mandatory','affected','states','peak')},
                 flexible=totals['optional'] if optional else "",opt_peak=totals["opt_peak"] if optional else "",
                 **clustered(delta))

def run(folder,S,check=False):
    ns=memrl.upstream() if check else None
    out=[]
    for p in POLICIES:
        r=summary(S,p,ns,True);out.append(r)
        print(p.label,*[r[k] for k in ('compete','full','closed','invalid','outside','mandatory','flexible','opt_peak')],flush=True)
    emit(folder,'hybrid',out)
if __name__=="__main__":
    for part in sys.argv[1:]:run('results7/'+part,score(*load(part)),True)

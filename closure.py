"""Fixed top-k set reconstruction as minimum-weight closure.
Separate positive, signed and frozen-prefix updates. No assumption on behavior off the slate.
"""
from bisect import bisect_right
from collections import Counter,defaultdict
from dataclasses import dataclass
from itertools import product
import heapq,math,sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from rank import load,score
from evaluate import emit,clustered
from reach import groups,bases,utility

@dataclass
class Panel:
    nodes:list
    values:list
    target:set
    lower:list
    def chosen(self,x):
        return self.top([x[v] for v in self.nodes])
    def top(self,counts):
        keys=[z[c-l] for z,c,l in zip(self.values,counts,self.lower)]
        return set(sorted(range(len(keys)),key=keys.__getitem__,reverse=True)[:len(self.target)])
@dataclass
class History:
    lo:list
    hi:list
    full:list
    grants:list
    panels:list
    events:list
    raw:int

def scoring(s,mode):
    typ="bm25" if mode in ("bm25","log","signed_log") else "dense"
    r=bases(s,typ)
    if mode in ("bm25","dense"):
        return lambda i,c:(c,-r[i])
    if mode=="ema":
        z=s["scores"]["dense"]
        return lambda i,c:(z[i]+(1.-.7**c),-r[i])
    if mode in ("log","signed_log"):
        z=[a/(1.+a) for a in s["scores"]["bm25"]]
        return lambda i,c:(z[i]+.25*math.copysign(math.log1p(abs(c)),c),-r[i])
    raise KeyError(mode)

def build(g,k,mode,warm=0.,signed=False):
    assert 0<=warm<1 and not (signed and mode=="ema")
    lo=[0];hi=[0];full=[0];grants=[];panels=[];events=[];raw=0
    h=Counter();prior=Counter();closed=Counter();best=Counter();pq=[]
    reserve=math.floor(warm*len(g))
    def release(entry):
        _,j,i,_,key,q,hid,accepted,can=entry
        u=h[key];v=len(full)
        frozen=j<reserve
        lo.append(lo[u]+(q if frozen else min(0,q)))
        hi.append(hi[u]+(q if frozen else max(0,q)))
        full.append(full[u]+q);h[key]=v
        grants.append((u,v,q,hid,frozen,j,i))
        if frozen:prior[key]+=q
        if frozen or accepted:closed[key]+=q
        if frozen or can:best[key]+=q
    for j,s in enumerate(g):
        while pq and pq[0][0]<s["start"]:release(heapq.heappop(pq))
        keys=[it["fact"] for it in s["items"]]
        nodes=[h[z] for z in keys];n=len(keys);ids=range(n)
        value=scoring(s,mode)
        def top(x):return set(sorted(ids,key=x.__getitem__,reverse=True)[:k])
        def values(d):return [value(i,d[a]) for i,a in enumerate(keys)]
        target=top([value(i,full[v]) for i,v in enumerate(nodes)])
        ordinary=top(values(closed))
        prior_scores=values(prior)
        bs=top(prior_scores);cut=min(prior_scores[i] for i in bs)
        if j>=reserve:
            table=[[value(i,c) for c in range(lo[v],hi[v]+1)] for i,v in enumerate(nodes)]
            p=Panel(nodes,table,target,[lo[v] for v in nodes])
            panels.append(p);raw+=len(target)*(n-len(target))
        for i,it in enumerate(s["items"]):
            can=not signed and value(i,best[keys[i]])>=cut
            if not signed and i in ordinary:assert can
            if j>=reserve and n>=5 and not signed:
                for z in it["votes"]:
                    if z["sign"]==1:
                        events.append((s["repo"],s["sid"],i,int(i in bs),int(i in target),int(i in ordinary),int(can)))
            if s["finish"] is not None:
                for z in ((1,-1) if signed else (1,)):
                    q=z*sum(v["sign"]==z for v in it["votes"])
                    if q:heapq.heappush(pq,(s["finish"],j,i,z,keys[i],q,
                           j>=reserve and i not in target,i in ordinary,can))
    while pq:release(heapq.heappop(pq))
    return History(lo,hi,full,grants,panels,events,raw)

def check(T,x,mandatory):
    assert len(x)==len(T.full) and x[0]==0
    assert all(l<=z<=h for l,z,h in zip(T.lo,x,T.hi))
    cost=0
    for u,v,q,hid,frozen,j,i in T.grants:
        delta=x[v]-x[u]
        assert min(q,0)<=delta<=max(q,0)
        if frozen or (mandatory and not hid):assert delta==q
        if hid:cost+=abs(delta)
    for p in T.panels:assert p.chosen(x)==p.target
    return cost

def brute(T,mandatory):
    best=10**9
    opts=[(q,) if frozen or (mandatory and not hid) else range(min(0,q),max(0,q)+1)
          for u,v,q,hid,frozen,j,i in T.grants]
    for row in product(*opts):
        x=[0]
        for (u,*_),d in zip(T.grants,row):x.append(x[u]+d)
        if all(p.chosen(x)==p.target for p in T.panels):
            best=min(best,check(T,x,mandatory))
    return best

class Cut:
    def __init__(self,T):
        self.T=T
        self.start=[];self.n=2;self.hard=set();self.weight=Counter();self.const=0
        for v,(l,h) in enumerate(zip(T.lo,T.hi)):
            self.start.append(self.n);self.n+=h-l
            for c in range(l+2,h+1):self.imply(self.at(v,c),self.at(v,c-1))
        self.n_values=self.n-2
    def at(self,v,c):
        if c<=self.T.lo[v]:return 0    # true
        if c>self.T.hi[v]:return 1     # false
        return self.start[v]+c-self.T.lo[v]-1
    def imply(self,a,b):
        if a!=b and a!=1 and b!=0:
            assert (a,b)!=(0,1)
            self.hard.add((a,b))
    def linear(self,v,a):
        self.const+=self.T.lo[v]*a
        for c in range(self.T.lo[v]+1,self.T.hi[v]+1):self.weight[self.at(v,c)]+=a
    def diff(self,u,v,d):
        # x[v] >= x[u]+d, including x[u]=lo[u].
        for c in range(self.T.lo[u],self.T.hi[u]+1):self.imply(self.at(u,c),self.at(v,c+d))
    def update(self,mandatory):
        for u,v,q,hid,frozen,j,i in self.T.grants:
            fixed=frozen or mandatory and not hid
            self.diff(u,v,q if fixed else min(q,0))
            self.diff(v,u,-q if fixed else -max(q,0))
            if hid:
                sign=1 if q>0 else -1
                self.linear(u,-sign);self.linear(v,sign)
    def pair(self,p):
        for i,u in enumerate(p.nodes):
            if i in p.target:continue
            for j in p.target:
                arr=p.values[j]
                for a,z in enumerate(p.values[i]):
                    b=bisect_right(arr,z)
                    self.imply(self.at(u,p.lower[i]+a),self.at(p.nodes[j],p.lower[j]+b))
    def sweep(self,p):
        # Descending scan. "trigger" means a losing item can have attained at
        # least the current score. One-way implications suffice for auxiliaries.
        if len(p.target)==len(p.nodes):return
        floor=min(p.values[j][0] for j in p.target)
        rows=[(z,i,p.lower[i]+a) for i,arr in enumerate(p.values)
              for a,z in enumerate(arr) if z>=floor]
        trigger=1
        for z,i,c in sorted(rows,reverse=True):
            v=p.nodes[i]
            if i in p.target:
                self.imply(trigger,self.at(v,c+1))
            else:
                a=self.at(v,c)
                if a==0:trigger=0
                elif trigger==1:trigger=a
                elif trigger!=0 and a!=trigger:
                    new=self.n;self.n+=1
                    self.imply(a,new);self.imply(trigger,new)
                    trigger=new
    def solve(self):
        hard=1+sum(abs(z) for z in self.weight.values())
        assert hard<2**31-1
        arcs=Counter({key:hard for key in self.hard})
        offset=self.const
        for i,w in self.weight.items():
            if w>0:arcs[i,1]+=w
            if w<0:arcs[0,i]-=w;offset+=w
        if not arcs:return self.T.lo.copy(),offset
        uv=list(arcs)
        r,c=zip(*uv)
        cap=coo_matrix((np.array([arcs[a] for a in uv],dtype=np.int64),(r,c)),shape=(self.n,self.n)).tocsr()
        assert cap.data.max()<2**31-1
        res=maximum_flow(cap,0,1,method='dinic')
        assert res.flow_value<hard
        residual=cap-res.flow;residual.eliminate_zeros()
        source=set(breadth_first_order(residual,0,directed=True,return_predecessors=False))
        assert 1 not in source and all(b in source or a not in source for a,b in self.hard)
        assert sum(w for (a,b),w in arcs.items() if a in source and b not in source)==res.flow_value
        x=[l+sum(self.at(v,t) in source for t in range(l+1,h+1))
           for v,(l,h) in enumerate(zip(self.T.lo,self.T.hi))]
        return x,int(offset+res.flow_value)

def solve(T,mandatory=False,sweep=True):
    net=Cut(T);net.update(mandatory)
    before=len(net.hard)
    for p in T.panels:
        if sweep:net.sweep(p)
        else:net.pair(p)
    x,cost=net.solve()
    assert cost==check(T,x,mandatory)
    return cost,x,dict(atoms=net.n_values,aux=net.n-2-net.n_values,hard=len(net.hard),
                       compare_edges=len(net.hard)-before)

def summarize(S,mode,k,warm,signed=False):
    stat=Counter();pulses=[]
    for g in groups(S):
        T=build(g,k,mode,warm,signed)
        cost,x,meta=solve(T)
        paid,_,_=solve(T,True)
        pair,_,detail=solve(T,sweep=False)
        outside=sum(abs(q) for _,_,q,h,*_ in T.grants if h)
        assert cost==pair and 0<=cost<=paid<=outside
        stat.update(meta)
        stat.update(repos=1,raw=T.raw,panels=len(T.panels),outside=outside,mandatory=paid,
                    optional=cost,pair_edges=detail["compare_edges"],affected=int(cost>0))
        pulses.extend(T.events)
    if not signed:
        active=[(r,1-ok) for r,s,i,b,f,c,ok in pulses if f]
        stat.update(positive=len(pulses),full=len(active),closed=sum(e[5] for e in pulses),
                    impossible=sum(v for r,v in active))
        detail=clustered(active)
        gap=clustered([(r,f-c) for r,s,i,b,f,c,ok in pulses])
    else:detail=gap={}
    return dict(mode=mode,k=k,warm=warm,signed=int(signed),
        **{k:stat[k] for k in ('repos','raw','panels','outside','mandatory','optional','affected',
                    'atoms','aux','hard','compare_edges','pair_edges')},
        **{k:stat[k] if not signed else "" for k in ('positive','full','closed','impossible')},
        **{p+k:d.get(k,"") for p,d in (("invalid_",detail),("gap_",gap))
              for k in ('repos','micro','lo','hi','macro','mlo','mhi')})

def run(folder,S):
    out=[]
    for mode in ("bm25","dense","log","ema","signed_log"):
        for warm in (0,.5):
            r=summarize(S,mode,3,warm,mode=="signed_log");out.append(r)
            print(mode,warm,*[r[k] for k in ('positive','full','closed','impossible','outside','optional','mandatory','compare_edges','pair_edges')],flush=True)
    emit(folder,"closure",out)
if __name__=="__main__":
    for p in sys.argv[1:]:run("results7/"+p,score(*load(p)))

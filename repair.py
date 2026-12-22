"""Fixed-output replay audit by least feasible counts or minimum-cost potentials.
All tests are on the logged candidate and vote universe. No production behavior is inferred.
"""
import heapq,sys,math,itertools,time
from collections import Counter,defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from reach import groups,bases,utility
from evaluate import emit
from rank import score,load

@dataclass
class Trace:
    y:list                 # potential under all logged grants, including hidden ones
    grants:list            # (previous node, next node, multiplicity, hidden, session, index)
    order:list             # compressed constraints (u,v,w) meaning x[v] >= x[u]+w
    raw:int
    sessions:int
    divergent:int
    truth:list
    bonus:object

def offset(d,bonus):
    if bonus=="lex":return int(d>0)
    # The secondary key favors a smaller base rank.
    return -(-(d+int(d>0))//int(bonus))

def compile_trace(g,k,tie="bm25",bonus="lex",keep_truth=False,signed=False):
    """Coalesce order constraints over pairs of fact versions, not pairs of exposures."""
    y=[0];grants=[];order={};nodes=Counter();queue=[];truth=[];raw=0
    seen=Counter();divergent=0
    upper=[0];lower=[0]
    for j,s in enumerate(g):
        while queue and queue[0][0]<s["start"]:
            end,j0,i,key,qty,hid=heapq.heappop(queue)
            parent=nodes[key];v=len(y)
            y.append(y[parent]+qty)
            upper.append(upper[parent]+max(qty,0));lower.append(lower[parent]+min(qty,0))
            grants.append((parent,v,qty,hid,j0,i))
            nodes[key]=v
            if not hid:seen[key]+=qty
        ranks=bases(s,tie)
        slots=[nodes[it["fact"]] for it in s["items"]]
        n=len(slots);idx=range(n)
        target=set(sorted(idx,key=lambda i:utility(ranks[i],y[slots[i]],bonus),reverse=True)[:k])
        stripped=set(sorted(idx,key=lambda i:utility(ranks[i],seen[s["items"][i]["fact"]],bonus),reverse=True)[:k])
        divergent+=target!=stripped
        if keep_truth:truth.append((slots,ranks,target))
        win={};lose={}
        for i,h in enumerate(slots):
            if i in target:win[h]=max(win.get(h,-1),ranks[i])
            else:lose[h]=min(lose.get(h,n),ranks[i])
        raw+=len(target)*(n-len(target))
        for u,r0 in lose.items():
            for v,r1 in win.items():
                w=offset(r1-r0,bonus)
                assert y[v]-y[u]>=w
                if u==v or w<=lower[v]-upper[u]:continue  # implied by independent bounds
                if w>order.get((u,v),-10**9):order[(u,v)]=w
        for i,it in enumerate(s["items"]):
            amounts=[sum(v["sign"]==1 for v in it["votes"])]
            if signed:amounts.append(-sum(v["sign"]==-1 for v in it["votes"]))
            for amt in amounts:
                if amt and s["finish"] is not None:
                    heapq.heappush(queue,(s["finish"],j,i,it["fact"],amt,int(i not in target)))
    # Events completing after the last start cannot affect any output. Include them
    # in the naive cost denominator while allowing the optimum to omit hidden ones.
    while queue:
        end,j0,i,key,qty,hid=heapq.heappop(queue)
        parent=nodes[key];v=len(y)
        y.append(y[parent]+qty);grants.append((parent,v,qty,hid,j0,i));nodes[key]=v
    return Trace(y,grants,[(u,v,w) for (u,v),w in sorted(order.items())],raw,len(g),divergent,truth,bonus)

def edges(trace,mandatory):
    yield from trace.order
    for u,v,qty,hidden,j,i in trace.grants:
        fixed=mandatory and not hidden
        yield u,v,qty if fixed else min(0,qty)
        yield v,u,-qty if fixed else -max(0,qty)

def audit(trace,x,mandatory):
    assert len(x)==len(trace.y) and x[0]==0
    assert all(isinstance(z,(int,np.integer)) for z in x)
    assert all(x[v]-x[u]>=w for u,v,w in edges(trace,mandatory))
    for slots,ranks,target in trace.truth:
        actual=set(sorted(range(len(slots)),key=lambda i:utility(ranks[i],x[slots[i]],trace.bonus),reverse=True)[:len(target)])
        assert actual==target
    return sum(abs(x[v]-x[u]) for u,v,q,h,j,i in trace.grants if h)

def least(trace):
    """Use the full log as a feasible potential. Shortest-path distances are maximum discounts."""
    assert all(q>0 for u,v,q,h,j,i in trace.grants)
    n=len(trace.y); adj=[[] for _ in range(n)]
    for u,v,w in edges(trace,True):
        slack=trace.y[v]-trace.y[u]-w
        assert slack>=0
        adj[u].append((v,slack))
    dist=[10**15]*n;dist[0]=0;queue=[(0,0)]
    while queue:
        d,u=heapq.heappop(queue)
        if dist[u]!=d:continue
        for v,w in adj[u]:
            if dist[v]>d+w:
                dist[v]=d+w;heapq.heappush(queue,(d+w,v))
    x=[a-d for a,d in zip(trace.y,dist)]
    return audit(trace,x,True),x

def optional(trace,mandatory=False,certificate=False):
    """Incidence LP. Return only after primal feasibility and exact integer dual equality."""
    n=len(trace.y)
    if n==1:return (0,[0],[]) if certificate else (0,[0])
    c=np.zeros(n,dtype=np.int64)
    for u,v,qty,h,_,_ in trace.grants:
        if h:
            direction=1 if qty>0 else -1
            c[u]-=direction;c[v]+=direction
    edge=list(edges(trace,mandatory))
    if not np.any(c):
        x=trace.y if mandatory else None
        if x is not None and not certificate:return audit(trace,x,mandatory),x
    row=[];col=[];val=[];rhs=[]
    for j,(u,v,w) in enumerate(edge):
        if u:row.append(j);col.append(u-1);val.append(1)
        if v:row.append(j);col.append(v-1);val.append(-1)
        rhs.append(-w)
    A=coo_matrix((np.array(val,dtype=np.int64),(row,col)),shape=(len(edge),n-1)).tocsr()
    b=np.array(rhs,dtype=np.int64)
    res=linprog(c[1:],A_ub=A,b_ub=b,bounds=(None,None),method="highs-ds")
    if not res.success:raise AssertionError(res.message)
    x=[0]+np.rint(res.x).astype(np.int64).tolist()
    d=np.rint(res.ineqlin.marginals).astype(np.int64)
    cost=audit(trace,x,mandatory)
    assert np.all(d<=0) and np.array_equal(A.T@d,c[1:]) and int(b@d)==cost
    if certificate:return cost,x,[(u,v,w,-int(a)) for (u,v,w),a in zip(edge,d) if a]
    return cost,x

def brute(trace,mandatory):
    best=10**9
    for bits in itertools.product(*(range(min(0,q),max(0,q)+1) if h or not mandatory else (q,) for u,v,q,h,_,_ in trace.grants)):
        x=[0]
        for (u,v,*_),n in zip(trace.grants,bits):x.append(x[u]+n)
        if all(set(sorted(range(len(slots)),key=lambda i:utility(ranks[i],x[slots[i]],trace.bonus),reverse=True)[:len(target)])==target for slots,ranks,target in trace.truth):
            best=min(best,sum(abs(d) for (_,_,_,h,_,_),d in zip(trace.grants,bits) if h))
    return best

def report(S,tie,k,bonus,signed=False):
    counts=Counter()
    for g in groups(S):
        tr=compile_trace(g,k,tie,bonus,True,signed=signed)
        paid,x=optional(tr,True) if signed else least(tr)
        hidden=sum(abs(q)*h for u,v,q,h,*_ in tr.grants)
        if hidden==0:
            flexible=0
        else:
            if not signed:
                fixed_check,_=optional(tr,True)
                assert paid==fixed_check
            flexible,y=optional(tr,False)
        assert 0<=flexible<=paid<=hidden
        assert bool(paid)==bool(tr.divergent)
        counts.update(repos=1,sessions=tr.sessions,pairs=tr.raw,distinct_constraints=len(tr.order),nodes=len(tr.y)-1,
                   observations=sum(abs(q) for u,v,q,h,*_ in tr.grants),outside=hidden,mandatory=paid,flexible=flexible,
                   contaminated=int(paid>0),unavoidable=int(flexible>0),has_outside=int(hidden>0),
                   strict_gap=int(paid>flexible),stripped_violations=tr.divergent)
        counts['largest_flexible']=max(counts['largest_flexible'],flexible)
    return dict(tie=tie,k=k,bonus=bonus,signed=int(signed),**counts)

def run(folder,S):
    rows=[]
    for tie in ('bm25','dense','display','rrf_dense_bm'):
        for k,bonus in [(1,"lex"),(3,"lex"),(5,"lex")]+([(3,1),(3,3),(3,5)] if tie=="bm25" else []):
            r=report(S,tie,k,bonus);rows.append(r)
            if k==3 and tie=="bm25":print(r,flush=True)
    for tie in ('bm25','dense','display'):
        for k,bonus in [(3,"lex"),(5,"lex"),(3,1),(3,3)]:
            rows.append(report(S,tie,k,bonus,True))
    emit(folder,"repair",rows)
if __name__=="__main__":
    for p in sys.argv[1:]:run("results7/"+p,score(*load(p)))

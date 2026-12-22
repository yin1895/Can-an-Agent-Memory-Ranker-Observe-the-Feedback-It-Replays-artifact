"""Can any time-invariant initial count vector explain the originally reported sets?
We keep the cold full-log sets fixed, then give the reproducing path a free head start
for every single fact, even a fact that does not receive a vote anywhere in the trace.
"""
from collections import Counter
from dataclasses import replace
import itertools,sys
from rank import score,load
from reach import groups,observations
from repair import Trace,optional,compile_trace,least,audit,offset
from evaluate import emit

def free_prefix(g,orig):
    # Shared zero vertices in the primary graph must be split PER FACT, and every
    # previously vacuous comparison must be reconsidered under the new domains.
    keys=list(dict.fromkeys(it['fact'] for s in g for it in s['items']))
    idx={x:i+1 for i,x in enumerate(keys)}
    d=len(idx);y=[0]*(d+1)+orig.y[1:]
    order={(0,i):0 for i in range(1,d+1)}
    truth=[];grants=[]
    def node(v,key):return v+d if v else idx[key]
    for u,v,q,h,j,i in orig.grants:
        f=g[j]["items"][i]["fact"]
        grants.append((node(u,f),v+d,q,h,j,i))
    for s,(slots,ranks,t) in zip(g,orig.truth,strict=True):
        loc=[node(v,it["fact"]) for v,it in zip(slots,s["items"])]
        truth.append((loc,ranks,t))
        for i,a in enumerate(loc):
            if i in t:continue
            for j in t:
                b=loc[j];w=offset(ranks[j]-ranks[i],orig.bonus)
                assert y[b]>=y[a]+w
                order[a,b]=max(order.get((a,b),-10**9),w)
    tr=Trace(y,grants,[(a,b,c) for (a,b),c in sorted(order.items())],
             orig.raw,orig.sessions,orig.divergent,truth,orig.bonus)
    audit(tr,y,False)
    return tr

def greedy(t,reverse=False,allow_skip=False):
    # Start with all grants. Try to delete one unit at a time if every top-k set survives.
    delta=[q for u,v,q,h,*_ in t.grants]
    def expand():
        x=[0]
        for (u,v,*_),a in zip(t.grants,delta,strict=True):x.append(x[u]+a)
        return x
    seq=list(range(len(delta)))
    if reverse:seq.reverse()
    while True:
        changed=False
        for i in seq:
            if not t.grants[i][3] and not allow_skip:continue
            while delta[i]:
                delta[i]-=1
                x=expand()
                if not all(x[v]>=x[u]+w for u,v,w in t.order):
                    delta[i]+=1
                    break
                changed=True
        if not changed:break
    return audit(t,expand(),not allow_skip)

def summary(S,tie,k,clock):
    if clock=="start":
        # A deliberately early sensitivity. Same-start grants still cannot act on each other.
        S=[dict(s,finish=s['start'] if s['finish'] is not None else None) for s in S]
    stats=Counter()
    for g in groups(S):
        pr=compile_trace(g,k,tie,keep_truth=True)
        hid=sum(q*h for _,_,q,h,*_ in pr.grants)
        if not hid:continue
        baseline,_=least(pr)
        opt=optional(pr)[0]
        free=free_prefix(g,pr)
        extra,x=optional(free,False)
        fixed,_=optional(free,True)
        assert 0<=extra<=opt<=baseline and extra<=fixed<=baseline
        early=greedy(pr);late=greedy(pr,True)
        anyskip=min(early,late,greedy(pr,allow_skip=True),greedy(pr,True,True))
        assert min(early,late)>=baseline and anyskip>=opt
        stats.update(hidden=hid,mandatory=baseline,flexible=opt,free_initial=extra,
              free_mandatory=fixed,repos_initial=int(extra>0),repos_cold=int(opt>0),
              forward_delete=early,reverse_delete=late,best_delete=anyskip)
    rows=[r for r in observations(S,k,tie,"lex",0) if r.sign==1]
    return dict(tie=tie,k=k,clock=clock,**stats,events=len(rows),full=sum(r.full for r in rows),
                closed=sum(r.closed for r in rows),invalid=sum(r.invalid for r in rows))

def run(folder,S):
    data=[summary(S,tie,k,clock) for tie,k in [('bm25',3),('dense',3),('bm25',1),('bm25',5)]
          for clock in ('finish','start')]
    emit(folder,'initial',data)
    print(data[0],data[1],flush=True)
if __name__=='__main__':
    for p in sys.argv[1:]:run('results7/'+p,score(*load(p)))

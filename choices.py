"""Exploratory policy comparisons. No held-out performance claim or tuning rule."""
import sys,heapq,itertools,math
from collections import Counter,defaultdict
import memrl
import closure
from reach import groups,bases
from rank import score,load
from evaluate import emit,clustered

def simple(S,name,k):
    static=name.startswith('static_')
    typ=name.partition('_')[2] if static else name
    F=Counter();C=Counter();queue=[]
    out=[]
    for j,s in enumerate(S):
        while queue and queue[0][0]<s['start']:
            _,_,_,key,n,hit=heapq.heappop(queue)
            F[key]+=n
            if hit:C[key]+=n
        keys=[(s['repo'],it["fact"]) for it in s['items']]
        if typ in ('log','ema'):val=closure.scoring(s,typ)
        else:
            r=bases(s,typ)
            def val(i,x):return x,-r[i]
        def winners(ledger):
            return set(sorted(range(s["n"]),key=lambda i:val(i,ledger[keys[i]]),reverse=True)[:k])
        a=winners(F);b=winners(C)
        out.append((a,b))
        if not static and s["finish"] is not None:
            for i,it in enumerate(s['items']):
                n=sum(v['sign']==1 for v in it['votes'])
                if n:heapq.heappush(queue,(s['finish'],j,i,keys[i],n,i in b))
    return out

def policies(S,k):
    # No reward peeking. All rules, normalizations and order fixed for every partition.
    base=('bm25','dense','display','rrf_dense_bm')
    for name in ['static_'+z for z in base]+list(base)+['log','ema']:
        yield name,simple(S,name,k)
    for kind in ('hybrid','utility'):
        A,B=[memrl.simulate(S,kind,k,True,0.,-1.,4400,h) for h in (True,False)]
        yield 'signed_'+kind,list(zip(A,B))

def labels(S):
    arr=defaultdict(list)
    for j,s in enumerate(S):
        if s["n"]<5:continue
        for i,it in enumerate(s['items']):
            for v in it['votes']:
                arr["pos" if v["sign"]==1 else "neg"].append((j,i))
            if not s['any_vote_call']:
                if it['events']['line']:arr["silent_line"].append((j,i))
                if it['events']['solo']:arr["silent_unique"].append((j,i))
                if it['events']['edit']:arr["silent_edit"].append((j,i))
    return arr

def study(S,k):
    labs=labels(S);table=[];flip=[];pairwise=[]
    info=defaultdict(dict)
    for name,out in policies(S,k):
        for label,P in labs.items():
            z=[(S[j]['repo'],int(i in out[j][0]),int(i in out[j][1])) for j,i in P]
            info[label][name]=z
            full=sum(a for r,a,b in z);closed=sum(b for r,a,b in z)
            table.append(dict(k=k,policy=name,metric=label,full=full,closed=closed,
                lost=sum(a>b for r,a,b in z),added=sum(b>a for r,a,b in z),
                **clustered([(r,a-b) for r,a,b in z])))
    for label,D in info.items():
        names=list(D)
        full={n:sum(a for r,a,b in D[n]) for n in names}
        closed={n:sum(b for r,a,b in D[n]) for n in names}
        def show(tab):return '|'.join(n for n in names if tab[n]==max(tab.values()))
        pairflip=0;strict=0
        for x,y in itertools.combinations(names,2):
            d=full[x]-full[y];e=closed[x]-closed[y]
            if d*e<0:pairflip+=1
            if d*e:strict+=1
            if label=="pos":
                pairs=[(r,a-u,b-v) for (r,a,b),(t,u,v) in zip(D[x],D[y],strict=True)]
                u=clustered([(r,a) for r,a,b in pairs])
                v=clustered([(r,b) for r,a,b in pairs])
                w=clustered([(r,a-b) for r,a,b in pairs])
                pairwise.append(dict(k=k,left=x,right=y,n=len(pairs),full=d,closed=e,reversal=int(d*e<0),
                    **{p+'_'+key:stats[key] for p,stats in (("full",u),("closed",v),("gap",w))
                       for key in ("micro","lo","hi","macro","mlo","mhi")}))
        # Best in hindsight. Report both endpoints for tied winners.
        best=[closed[n] for n in names if full[n]==max(full.values())]
        flip.append(dict(k=k,metric=label,n=len(labs[label]),policies=len(names),
                         full_lead=show(full),closed_lead=show(closed),full_max=max(full.values()),
                         closed_max=max(closed.values()),lost_low=max(closed.values())-max(best),
                         lost_high=max(closed.values())-min(best),flips=pairflip,strict_pairs=strict))
    return table,flip,pairwise

def run(folder,S):
    a=[];b=[];c=[]
    for k in (1,3,5):
        U,V,W=study(S,k);a.extend(U);b.extend(V);c.extend(W)
        print([r for r in V if r["metric"]=="pos"],flush=True)
    emit(folder,"selectors",a);emit(folder,"choices",b);emit(folder,"head_to_head",c)
if __name__=="__main__":
    for part in sys.argv[1:]:run("results7/"+part,score(*load(part)))

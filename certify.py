"""Export the schedules, integer potentials, integral matching lower bounds and event witnesses."""
import gzip,json,sys,heapq
from collections import Counter,defaultdict
from pathlib import Path
import repair,initial,joint,verify
from evaluate import emit
from reach import groups,observations,bases

def make_lp(t,mandatory=False):
    if any(h for u,v,n,h,*_ in t.grants):
        cost,x,y=repair.optional(t,mandatory,certificate=True)
    else:cost,x,y=0,t.y,[]
    return dict(cost=cost,potential=x,dual=y)

def missing(g,pts):
    bad={(z.sid,z.item) for z in pts if z.invalid}
    pending=[];seeds={};out=[]
    for s in g:
        while pending and pending[0][0]<s["start"]:
            _,f,rank=heapq.heappop(pending)
            seeds[f]=min(rank,seeds.get(f,10**9))
        ranks=bases(s,"bm25")
        for i,it in enumerate(s['items']):
            f=it['fact'];num=sum(v['sign']>0 for v in it['votes'])
            if num and (s["sid"],f) in bad:
                out.append([s["sid"],i,f,num,ranks[i]+1,seeds[f]])
            if num and s['finish'] is not None:heapq.heappush(pending,(s['finish'],f,ranks[i]+1))
    assert sum(a[3] for a in out)==sum(z.invalid for z in pts)
    return out

def create(S):
    counts=Counter();records=[];dp={0:0};bad=[];tickets=[];summaries=[]
    for j,g in enumerate(groups(S)):
        r=g[0]["repo"];assert type(r) is int
        pts=[z for z in observations(g,3,"bm25","lex",0) if z.sign==1]
        full=sum(z.full for z in pts);basic=sum(z.basic for z in pts)
        possible=sum(z.possible for z in pts);closed=sum(z.closed for z in pts)
        impossible=missing(g,pts)
        tr=repair.compile_trace(g,3,keep_truth=True)
        head=initial.free_prefix(g,tr)
        cold=make_lp(tr);prior=make_lp(head)
        fixed=make_lp(tr,True);fixed_prior=make_lp(head,True)
        assert fixed["cost"]==repair.least(tr)[0]
        assert prior["cost"]<=fixed_prior["cost"]<=fixed["cost"]
        external=sum(n*h for u,v,n,h,*_ in tr.grants)
        best,peak,states,branches,path,level=joint.solve(g,3,"bm25")
        z=[s for s in g if any(v["sign"]==1 for it in s["items"] for v in it["votes"])]
        plan=[[z[t]["sid"],i,a] for t,i,a in path]
        records.append(dict(repo=r,cold=cold,prior=prior,fixed=fixed,fixed_prior=fixed_prior,
                            impossible=impossible,trajectory=plan,level=level))
        dp={**{x+best:b|(1<<j) for x,b in dp.items()},**{x+closed:b for x,b in dp.items()}}
        inv=sum(a[3] for a in impossible)
        counts.update(events=len(pts),basic=basic,possible=possible,full=full,invalid=inv,closed=closed,
            maximum=best,exceed=int(full>best),excess=max(0,full-best),repos=1,minimum=cold['cost'],
            free_initial=prior['cost'],outside=external,fixed=fixed['cost'],fixed_prior=fixed_prior['cost'])
        for sid,i,f,num,rank,old in impossible:
            bad.append(dict(repo=r,sid=sid,index=i,fact=f,quantity=num,current_rank=rank,
                       best_prior_positive_rank=old))
        X=cold['potential']
        for u,v,n,h,t,i in tr.grants:
            if h and X[v]!=X[u]:
                tickets.append(dict(repo=r,sid=g[t]["sid"],index=i,fact=g[t]["items"][i]["fact"],
                               credited=X[v]-X[u],logged=n))
        summaries.append(dict(repo=r,slates=len(g),positive=len(pts),basic=basic,full=full,closed=closed,
            maximum=best,possible=possible,invalid=inv,excess=max(0,full-best),outside=external,
            minimum=cold["cost"],free_initial=prior["cost"],fixed=fixed["cost"],fixed_prior=fixed_prior["cost"],
            peak=peak,states=states,branches=branches,level=level))
    goal=counts["full"]
    chosen=goal if goal in dp else min(dp,key=lambda a:(abs(a-goal),a))
    for j,row in enumerate(records):row["pick"]=int((dp[chosen]>>j)&1)
    counts["pooled"]=chosen
    return dict(format=2,counts=counts,pooled_match=goal in dp,records=records),summaries,bad,tickets

def export(part,S,folder,target):
    doc,rows,bad,tickets=create(S)
    emit(folder,'by_repo',rows);emit(folder,'unreachable',bad);emit(folder,'external',tickets)
    p=Path(target);p.mkdir(parents=True,exist_ok=True)
    path=p/(part+".json.gz")
    with path.open('wb') as f:
        with gzip.GzipFile(fileobj=f,filename='',mode='wb',mtime=0) as z:
            z.write(json.dumps(doc,separators=(',',':'),sort_keys=True).encode("ascii"))
    print(part,verify.check({"slates":S},verify.read(path)),flush=True)
if __name__=="__main__":
    for p in sys.argv[1:]:
        export(p,verify.read(Path("compact7")/(p+".json.gz"))["slates"],"results7/"+p,"cert7")

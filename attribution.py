"""Identify which omitted records require credit in EVERY reconstruction.
Standard library only. This is a post-hoc audit of the primary fixed-set query.
A row groups all positive units at one (repository, session, fact).
"""
from pathlib import Path
from collections import Counter,defaultdict
from heapq import heappush,heappop
import csv,argparse
import verify

def graph(edges,x,dual=()):
    """Nonnegative costs with a feasible potential. A positive dual arc is tight
    throughout the optimal face. Enforce its reverse there, and only there."""
    out=[[] for _ in x]
    for u,v,w in sorted(edges):
        slack=x[v]-x[u]-w
        if slack<0:raise ValueError("infeasible potential")
        out[u].append((v,slack))
    for u,v,w,f in dual:
        assert (u,v,w) in edges and f>0 and x[v]-x[u]==w
        out[v].append((u,0))
    return out

def bound(adj,x,u,v,check=False):
    """Minimum possible x'[v]-x'[u], together with a path proving that bound."""
    queue=[(0,u)];dist={u:0};prev={}
    while queue:
        d,i=heappop(queue)
        if dist[i]!=d:continue
        if i==v:break
        for j,w in adj[i]:
            if j not in dist or d+w<dist[j]:
                dist[j]=d+w;prev[j]=i;heappush(queue,(d+w,j))
    else:raise ValueError("unbounded difference")
    path=[v]
    while path[-1]!=u:path.append(prev[path[-1]])
    if check:
        # Truncate the distances to cover vertices unreachable from u.
        # Anchor by subtracting the discount at the common zero node.
        discount=[min(dist.get(i,d),d) for i in range(len(x))]
        assert all(discount[j]-discount[i]<=w for i,row in enumerate(adj) for j,w in row)
        z=[a-s+discount[0] for a,s in zip(x,discount)]
        assert z[0]==0 and z[v]-z[u]==x[v]-x[u]-d
        assert sum(max(x[b]-x[a]-w for j,w in adj[a] if j==b)
                   for a,b in zip(path[:0:-1],path[-2::-1]))==z[v]-z[u]
    return x[v]-x[u]-d,path[::-1]

def reports(g,record,free):
    data=record["prior" if free else "cold"]
    cost,_,_,_=verify.check_lp(g,data,free)
    edges,grants,y,_,_=verify.stream(g,free)
    x=data["potential"]
    all_graph=graph(edges,x)
    opt_graph=graph(edges,x,data['dual'])
    results=[]
    for u,v,q,h,t,i in grants:
        if not h:continue
        low,path=bound(all_graph,x,u,v,True)
        minimum,path_opt=bound(opt_graph,x,u,v,True)
        neg,_=bound(opt_graph,x,v,u,True)
        assert 0<=low<=minimum<=x[v]-x[u]<=-neg<=q
        def show(nodes):return ' '.join(map(str,nodes))
        results.append(dict(repo=record["repo"],sid=g[t]['sid'],index=i,fact=g[t]['items'][i]['fact'],
                     units=q,unconditional=low,optimal_min=minimum,optimal_max=-neg,
                     witness=x[v]-x[u],any_path=show(path),optimal_path=show(path_opt)))
    assert sum(z['witness'] for z in results)==cost
    return results

def export(folder,name,rows):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(name+".csv")).open("w",encoding="ascii",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)

def run(data,cert,out):
    all_rows=[];summary=[]
    for p in 'ABCD':
        groups=defaultdict(list)
        for s in verify.read(Path(data)/(p+".json.gz"))["slates"]:groups[s["repo"]].append(s)
        records=verify.read(Path(cert)/(p+".json.gz"))["records"]
        assert sorted(groups)==sorted(r['repo'] for r in records)
        for r in records:
            g=groups[r["repo"]]
            if not any(h for _,_,_,h,*_ in verify.stream(g)[1]):continue
            a,b=[reports(g,r,free) for free in (False,True)]
            for aa,bb in zip(a,b,strict=True):
                assert aa['unconditional']>=bb['unconditional']
                assert all(aa[k]==bb[k] for k in ['sid','index','fact','units'])
                for prior,z in enumerate([aa,bb]):
                    all_rows.append(dict(part=p,free_prior=prior,**z))
    for parts in ('A','B','C','D','ABCD'):
        for prior in [0,1]:
            g=[r for r in all_rows if r['part'] in parts and r['free_prior']==prior]
            totals={k:sum(z[k] for z in g) for k in ('units','unconditional','optimal_min','witness','optimal_max')}
            row=dict(part=parts,free_prior=prior,batches=len(g),**totals,
                     positive_batches=sum(z['unconditional']>0 for z in g),
                     all_units_forced=sum(z['unconditional']==z['units'] for z in g),
                     fixed_at_opt=sum(z['optimal_min']==z['optimal_max'] for z in g),
                     never_at_opt=sum(z['optimal_max']==0 for z in g),
                     repos_forced=len({z['repo'] for z in g if z['unconditional']>0}))
            summary.append(row)
            if parts=='ABCD':print(row,flush=True)
    export(Path(out),'outside_ranges',all_rows)
    export(Path(out),'outside_summary',summary)

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact")
    p.add_argument("--cert",default="results/certificates")
    p.add_argument("--out",default="summary")
    a=p.parse_args()
    run(a.data,a.cert,a.out)

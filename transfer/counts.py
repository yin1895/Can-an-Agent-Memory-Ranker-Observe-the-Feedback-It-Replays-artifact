"""Earliest format-independent necessity query on the compact AgentLogs stream.
Report fully forced batches and the number of units in those batches.
"""
import csv,gzip,json,heapq,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import verify
from collections import defaultdict
from bisect import bisect_left

def stream(rows,k=3):
    # A vertex is a specific version, shared until the next known release.
    f=[0]; current=defaultdict(int); events=[]; batches=[]; tests=[]
    times=defaultdict(list)
    def emit(t):
        _,origin,i,x,q,external=heapq.heappop(events)
        u=current[x];v=len(f);f.append(f[u]+q);current[x]=v
        batches.append((u,v,origin,i,q,external,t,x))
    for t,row in enumerate(rows,1):
        while events and events[0][0]<row["start"]:emit(t)
        facts=[x["fact"] for x in row["items"]]
        # BM25, stable in display position.
        order=sorted(range(len(facts)),key=lambda j:-row["scores"]["bm25"][j])
        refs=[current[facts[i]] for i in order]
        ranks=sorted(range(len(order)),key=lambda j:-f[refs[j]])
        for a in ranks[:k]:
            for b in ranks[k:]:
                u,v=refs[b],refs[a]
                diff=int(b<a)
                if f[v]==f[u]+diff:
                    times[facts[order[a]]].append(t)
                    if u!=v:tests.append((u,v,t))
                else:assert f[v]>f[u]+diff
        for idx,j in enumerate(ranks):
            i=order[j]
            q=sum(y["sign"]==1 for y in row["items"][i]["votes"])
            if q and row["finish"] is not None:
                heapq.heappush(events,(row["finish"],t,i,facts[i],q,idx>=k))
    while events:emit(len(rows)+1)
    return f,batches,tests,times

def graph(g,compulsory):
    f,batches,tests,_=g
    adj=[{} for v in f]
    for u,v,d in tests:adj[u].setdefault(v,d)
    for u,v,_,_,_,ext,d,_ in batches:
        adj[v][u]=min(d,adj[v].get(u,d))
        if compulsory and not ext:adj[u][v]=min(d,adj[u].get(v,d))
    return adj

def scc(adj):
    # Iterative Kosaraju. Only zero-slack arcs enter the graph.
    inv=[[] for _ in adj]
    for u,tos in enumerate(adj):
        for v in tos:inv[v].append(u)
    seen=set();order=[]
    for x in range(len(adj)):
        if x in seen:continue
        stack=[x]
        while stack:
            u=stack.pop()
            if u<0:order.append(~u);continue
            if u in seen:continue
            seen.add(u)
            stack.append(~u)
            stack.extend(adj[u])
    label={}
    for x in reversed(order):
        if x in label:continue
        stack=[x]
        while stack:
            v=stack.pop()
            if v in label:continue
            label[v]=x
            stack.extend(inv[v])
    return label

def earliest(adj,start):
    # One minimax pass per active source shared among all queries with that source.
    pending=[(0,start)];found={}
    while pending:
        d,u=heapq.heappop(pending)
        if u in found:continue
        found[u]=d
        for v,t in adj[u].items():
            if v not in found:heapq.heappush(pending,(max(d,t),v))
    return found

def audit(g,compulsory):
    f,batches,_,times=g
    adj=graph(g,compulsory)
    labels=scc(adj)
    paths={}
    for u,v,j,i,q,ext,t,x in batches:
        if not ext:continue
        a=bisect_left(times[x],t)
        single=times[x][a] if a<len(times[x]) else 0
        if labels[u]==labels[v]:
            if u not in paths:paths[u]=earliest(adj,u)
            c=paths[u][v]
            assert c>=single>=t>j
        else:c=0
        yield (j,i,q,single,c)

def by_slack(rows,compulsory):
    # Independent shortest-path check, including positive slack, for the complete trace.
    edges,batches,f,*_=verify.stream(rows)
    if compulsory:edges.update((u,v,q) for u,v,q,ext,_,_ in batches if not ext)
    adj=[{} for v in f]
    for u,v,w in edges:
        cost=f[v]-f[u]-w
        adj[u][v]=min(adj[u].get(v,cost),cost)
    distances={}
    for u,v,q,ext,j,i in batches:
        if not ext:continue
        if u not in distances:
            heap=[(0,u)];values={}
            while heap:
                d,y=heapq.heappop(heap)
                if y in values:continue
                values[y]=d
                for z,l in adj[y].items():
                    if z not in values:heapq.heappush(heap,(d+l,z))
            distances[u]=values
        yield distances[u][v]==0

def run():
    certificates=[]
    for part in "ABCD":
        groups=defaultdict(list)
        with gzip.open((Path("compact") if Path("compact").exists() else Path("../compact"))/(part+".json.gz")) as file:
            for r in json.load(file)["slates"]:groups[r['repo']].append(r)
        for rid,rows in groups.items():
            g=stream(rows)
            flex=list(audit(g,False))
            fixed=list(audit(g,True))
            if not flex:continue
            for mode,result in [(False,flex),(True,fixed)]:
                assert [bool(x[-1]) for x in result]==list(by_slack(rows,mode))
            for (j,i,q,s,c),(j2,i2,q2,s2,h) in zip(flex,fixed):
                assert (j,i,q,s)==(j2,i2,q2,s2)
                assert not c or h and h<=c
                for mandatory,first in [(False,c),(True,h)]:
                    if first:
                        # Rebuild adjacent prefixes with strict release and output comparisons.
                        for end in (first-1,first):
                            a=list(audit(stream(rows[:end]),mandatory))
                            v=next(item[-1] for item in a if item[0]==j and item[1]==i)
                            assert v==(first if end==first else 0)
                certificates.append(dict(part=part,repo=rid,read=j,position=i,quantity=q,
                                        single=s,flexible=c,fixed=h))
        print(part,len(certificates),flush=True)
    assert len(certificates)==873 and sum(r["quantity"] for r in certificates)==882
    assert sum(bool(r["flexible"]) for r in certificates)==555
    assert sum(r["quantity"] for r in certificates if r["flexible"])==557
    with Path("out/counts.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(certificates[0]),lineterminator="\n")
        w.writeheader();w.writerows(certificates)
    for k in ("single","fixed","flexible"):
        print(k,sum(bool(r[k]) for r in certificates),sum(r[k]-r["read"]>10 for r in certificates))
if __name__=="__main__":run()

"""Standalone, standard-library verification of k=3 BM25 replay certificates.
Run without -O. This file does not import the solvers or use network access.
"""
import argparse,heapq,gzip,json
from pathlib import Path
from collections import Counter,defaultdict

def read(path):
    with gzip.open(path,'rt',encoding='ascii') as f:return json.load(f)

def ranking(s):
    ranks=s['ranks']['bm25']
    assert s['n']==len(s['items'])==len(ranks)
    values=s['scores']['bm25']
    o=sorted(range(len(ranks)),key=lambda i:(-values[i],i))
    assert o==sorted(range(len(ranks)),key=lambda i:(ranks[i][0],i))
    r=[0]*len(o)
    for j,i in enumerate(o):r[i]=j
    return r

def stream(g,free=False):
    # A different construction from the optimized solver. Retain all relevant
    # winner/loser inequalities. Check every order, even a redundant one.
    facts=list(dict.fromkeys(it['fact'] for s in g for it in s['items']))
    curr={key:(i+1 if free else 0) for i,key in enumerate(facts)}
    full=[0]*(1+(len(facts) if free else 0))
    inequalities=set((0,j,0) for j in range(1,len(full)))
    grants=[];hits=[];q=[];seeds={};counts=Counter()
    def pay():
        end,j,i,f,n,h,r=heapq.heappop(q)
        u=curr[f];v=len(full);full.append(full[u]+n);curr[f]=v
        grants.append((u,v,n,h,j,i))
        inequalities.add((u,v,0));inequalities.add((v,u,-n))
        seeds[f]=min(r,seeds.get(f,10**9))
    for j,s in enumerate(g):
        assert not j or g[j-1]["start"]<=s["start"]
        while q and q[0][0]<s['start']:pay()
        items=s["items"];r=ranking(s);keys=[it["fact"] for it in items]
        assert len(keys)==len(set(keys))
        chosen=sorted(range(s["n"]),key=lambda i:(-full[curr[keys[i]]],r[i]))
        for a in chosen[:3]:
            for b in chosen[3:]:
                edge=(curr[keys[b]],curr[keys[a]],int(r[b]<r[a]))
                assert full[edge[1]]>=full[edge[0]]+edge[2]
                inequalities.add(edge)
        for i,it in enumerate(items):
            n=sum(t["sign"]==1 for t in it["votes"])
            if n==0:continue
            f=keys[i];inset=i in chosen[:3]
            if s["n"]>=5:
                poss=min(r[i],seeds.get(f,10**9))<3
                counts.update(events=n,full=n*inset,basic=n*(r[i]<3),possible=n*poss)
                if inset and not poss:
                    hits.append([s["sid"],i,f,n,r[i]+1,seeds[f]+1])
                    counts["invalid"]+=n
            if s['finish'] is not None:heapq.heappush(q,(s['finish'],j,i,f,n,not inset,r[i]))
    while q:pay()
    return inequalities,grants,full,hits,counts

def check_lp(g,record,free,mandatory=False):
    edges,grants,full,hits,stats=stream(g,free)
    if mandatory:
        edges.update((u,v,n) for u,v,n,h,t,i in grants if not h)
    x=record['potential'];dual=record['dual']
    assert len(full)==len(x) and x[0]==0 and all(type(v)==int for v in x)
    assert all(x[v]-x[u]>=w for u,v,w in edges)
    c=Counter();cost=0;outside=0
    for u,v,n,h,_,_ in grants:
        if h:
            c[v]+=1;c[u]-=1
            cost+=x[v]-x[u];outside+=n
    balance=Counter();lower=0
    for u,v,w,flow in dual:
        assert (u,v,w) in edges and type(flow)==int and flow>0
        lower+=w*flow
        balance[v]+=flow;balance[u]-=flow
    assert all(c[i]==balance[i] for i in range(len(x)))
    assert cost==lower==record['cost']
    return cost,hits,stats,outside

def admissions(g,plan):
    accept={(sid,i):n for sid,i,n in plan} if plan is not None else {}
    assert plan is None or len(plan)==len(accept)
    pending=[];credit=Counter();score=0
    for s in g:
        while pending and pending[0][0]<s['start']:
            _,f,n=heapq.heappop(pending);credit[f]+=n
        r=ranking(s)
        keys=[x['fact'] for x in s['items']]
        winners=sorted(range(len(keys)),key=lambda i:(-credit[keys[i]],r[i]))[:3]
        for i in winners:
            n=sum(z['sign']==1 for z in s["items"][i]["votes"])
            if s['n']>=5:score+=n
            if s['finish'] is None:continue
            a=accept.pop((s["sid"],i),0) if plan is not None else n
            assert type(a)==int and 0<=a<=n
            if a:heapq.heappush(pending,(s['finish'],keys[i],a))
    assert not accept
    return score

def max_score(g,level=None):
    """Independent upper bound using repeated (release time, fact) grants.
    Levels remove excess grants in order of release. When the retained level
    can be exceeded, allow the highest tier to choose the most rewarding ties.
    """
    if level is not None:
        assert type(level)==int and level>0
        total=Counter(it['fact'] for s in g for it in s['items'] for v in it['votes'] if v['sign']==1)
        if level>=max(total.values(),default=0):level=None
    panels=[];last={};goal={}
    for s in g:
        starts=s["start"]
        keys=[it["fact"] for it in s["items"]]
        n=[sum(z["sign"]==1 for z in it["votes"]) for it in s["items"]]
        if not any(n):continue
        for i,f in enumerate(keys):
            last[f]=len(panels)
            if n[i] and s["n"]>=5:goal[f]=starts
        panels.append((starts,s["finish"],keys,n,ranking(s)))
    dp={():0}
    for t,(now,end,keys,n,order) in enumerate(panels):
        other={}
        for bag,total in dp.items():
            credit=Counter(f for when,f in bag if when<now)
            win=sorted(range(len(keys)),key=lambda i:(-credit[keys[i]],order[i]))[:3]
            if len(keys)>=5:
                heavy=[a for f,a in zip(keys,n) if level and credit[f]==level]
                if len(heavy)>3:total+=sum(sorted(heavy,reverse=True)[:3])
                else:total+=sum(n[i] for i in win)
            old=[(-1 if a<now else a,f) for a,f in bag if last[f]>t]
            used=Counter(key for _,key in bag)
            add=[(end,keys[i]) for i in win if end is not None and goal.get(keys[i],-1)>end
                 for _ in range(n[i] if not level else min(n[i],level-used[keys[i]]))]
            # A grant with no future scored occurrence after its release can be
            # declined. Doing so only weakens a competitor at every later decision.
            for bits in range(1<<len(add)):
                z=tuple(sorted(old+[e for j,e in enumerate(add) if (bits>>j)&1]))
                other[z]=max(other.get(z,-1),total)
        dp=other
    return max(dp.values())

def check(data,certificate,check_max=True):
    if not __debug__:raise RuntimeError("Enable assertions. Run without -O.")
    groups=defaultdict(list)
    for s in data['slates']:groups[s['repo']].append(s)
    counts=Counter()
    assert certificate.get("format")==2
    assert len(groups)==len(certificate["records"])
    assert sorted(groups)==sorted(r['repo'] for r in certificate['records'])
    for r in certificate['records']:
        g=groups[r["repo"]]
        cost,hits,nums,hidden=check_lp(g,r["cold"],False)
        free,*_=check_lp(g,r["prior"],True)
        fixed,*_=check_lp(g,r["fixed"],False,True)
        fixed_prior,*_=check_lp(g,r["fixed_prior"],True,True)
        assert free<=cost<=fixed<=hidden and hits==r["impossible"]
        assert free<=fixed_prior<=fixed
        counts.update(fixed=fixed,fixed_prior=fixed_prior)
        counts.update(nums)
        closed=admissions(g,None)
        best=admissions(g,r["trajectory"])
        assert closed<=best<=nums["possible"]
        if check_max:assert best==max_score(g,r["level"])
        counts.update(repos=1,minimum=cost,free_initial=free,outside=hidden,
            closed=closed,maximum=best,exceed=int(best<nums["full"]),excess=max(0,nums["full"]-best),
            pooled=best if r["pick"] else closed)
    assert counts==Counter(certificate["counts"])
    if certificate["pooled_match"]:assert counts["pooled"]==counts["full"]
    return dict(counts)
def pooled(pairs,goal):
    """Find a subset of whole-repository schedules matching the pooled target."""
    top=sum(b for r,a,b in pairs);drop=top-goal
    if drop<0:return None
    found={0:()}
    for r,a,b in pairs:
        if b>a:
            for d,skip in list(found.items()):
                if d+b-a<=drop:found.setdefault(d+b-a,skip+(r,))
        if drop in found:break
    return found.get(drop)

def combined(data_dir,cert_dir,parts):
    options=[];goal=0;repos=set();facts=set()
    for p in parts:
        data=read(Path(data_dir)/(p+'.json.gz'))
        g=defaultdict(list)
        for s in data["slates"]:g[s["repo"]].append(s)
        assert not repos&set(g);repos.update(g)
        cert=read(Path(cert_dir)/(p+'.json.gz'))
        goal+=cert["counts"]["full"]
        for r in cert["records"]:
            key=r["repo"]
            options.append((key,admissions(g[key],None),admissions(g[key],r['trajectory'])))
    skip=pooled(options,goal)
    actual=sum(c if skip is not None and r in skip else b for r,c,b in options)
    if skip is not None:assert actual==goal
    return dict(full=goal,optimum=sum(b for r,c,b in options),closed=sum(c for r,c,b in options),
                match=skip is not None,all_optimal_except=skip,attained=actual)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='compact')
    p.add_argument('--cert',default='results/certificates')
    p.add_argument('--parts',nargs='+',default=['pilot','A','B','C','D'])
    p.add_argument('--skip-max',action='store_true')
    a=p.parse_args()
    for part in a.parts:
        print(part,check(read(Path(a.data)/(part+'.json.gz')),read(Path(a.cert)/(part+'.json.gz')),not a.skip_max))
    if set("ABCD")<=set(a.parts):print("A-D",combined(a.data,a.cert,list("ABCD")))

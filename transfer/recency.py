"""Exact fixed-output why-provenance for monotone last-touch retrieval."""
from collections import defaultdict, Counter
from dataclasses import dataclass
from heapq import heappush,heappop
from pathlib import Path
from bisect import bisect_right
import json,time,statistics,csv,itertools,random

@dataclass
class Read:
    # Salience, then position in the native retriever's input map.
    scores: dict
    winners: set
    issued: set

def make_reads(b,trace,k=3):
    rows=[]
    for q,logged,ref,*_ in trace:
        docs=dict.fromkeys(range(b["n"]-k,b["n"]),0.)
        docs.update({x:(1.+s)*.5 for x,s in zip(b["ids"][q],b["scores"][q])})
        rows.append(Read({x:(s,-i) for i,(x,s) in enumerate(docs.items())},set(ref),set(logged)))
    return rows

def decay_table(rows,minutes,decay=.01):
    return [(1.-decay)**((j*minutes*60)/3600.) for j in range(len(rows)+1)]

def replay(rows,ages,deleted,limit=None,check=None):
    last={}
    for t,r in enumerate(rows,1):
        if limit is not None and t>limit:break
        def priority(x):
            base,pos=r.scores[x]
            return (base+ages[t-last.get(x,0)],pos)
        top=set(sorted(r.scores,key=priority,reverse=True)[:len(r.winners)])
        if check is not None:assert top==set(check[t-1])
        if top!=r.winners:return t
        for x in r.issued:
            if (t,x) not in deleted:last[x]=t
    return None

def outside(rows):
    return [(t,x) for t,r in enumerate(rows,1) for x in sorted(r.issued-r.winners)]

class Rules:
    """Bodies of size <=2. Node 0 means contradiction, never a real touch."""
    def __init__(self,rows,ages):
        self.touch={}
        self.out=[[]]
        self.rules=0
        self.literals=0
        self.raw=0
        self.pairs=0
        events=defaultdict(list)
        for t,r in enumerate(rows,1):
            def score(x,s):
                base,pos=r.scores[x]
                return (base+ages[t-s],pos)
            losers=r.scores.keys()-r.winners
            self.pairs+=len(losers)*len(r.winners)
            # Later rival touches have higher scores. Stop at the first harmless one.
            for i in sorted(r.winners):
                a=events[i]
                levels=[score(i,0)]+[score(i,s) for s in a]
                suffix={}
                for j in sorted(losers):
                    # All previous writes to j, plus its unremovable initial state.
                    for h in itertools.chain(reversed(events[j]),[0]):
                        rival=score(j,h)
                        if levels[0]>rival:break
                        m=bisect_right(levels,rival)-1
                        assert 0<=m<len(a), (i,j,t,h,"target incompatible with full log")
                        self.raw+=len(a)-m
                        # Intern conjunctions of adjacent suffixes lazily.
                        if m not in suffix:
                            for l in range(len(a)-1,m-1,-1):
                                if l in suffix:continue
                                e=self.touch[a[l],i]
                                if l==len(a)-1:suffix[l]=e
                                else:
                                    suffix[l]=self.node()
                                    self.add(e,suffix[l],t,suffix[l+1])
                        self.add(suffix[m],self.touch[h,j] if h else 0,t)
            for i in sorted(r.issued):
                self.touch[t,i]=self.node()
                events[i].append(t)
    def node(self):
        self.out.append([])
        return len(self.out)-1
    def add(self,u,v,t,other=None):
        self.rules+=1
        self.literals+=1+(other is not None)
        self.out[u].append((v,t,other))
        if other is not None:self.out[other].append((v,t,u))
    def solve(self,banned,witness=False):
        # Earliest derivation: a rule needs its timestamp and every premise.
        heap=[(0,n) for n in sorted({self.touch[k] for k in banned})]
        seen=set()
        while heap:
            d,u=heappop(heap)
            if u in seen:continue
            if u==0:return (d,None) if witness else d
            seen.add(u)
            for v,t,other in self.out[u]:
                if v in seen or (other is not None and other not in seen):continue
                heappush(heap,(max(d,t),v))
        if witness:return None,{k for k,n in self.touch.items() if n in seen}
        return None

def direct(rows,ages,banned,limit=None):
    """Independent fixed point, without precomputed implications."""
    gone=set(banned)
    while True:
        prev={}
        for t,r in enumerate(rows[:limit],1):
            def s(i):
                base,pos=r.scores[i]
                return base+ages[t-prev.get(i,0)],pos
            weak=min(map(s,r.winners))
            wrong=[j for j in r.scores.keys()-r.winners if s(j)>weak]
            if wrong:
                if any(j not in prev for j in wrong):return None
                gone.update((prev[j],j) for j in wrong)
                break
            for i in r.issued:
                if (t,i) not in gone:prev[i]=t
        else:return gone

def brute_tests(n=500):
    rng=random.Random(301)
    for _ in range(n):
        rows=[]; last={}; writes=[]
        ages=decay_table([0]*5,rng.choice([1,60,1440]),rng.choice([0.,.01,.3]))
        for t in range(1,6):
            ids=rng.sample(range(4),rng.randint(2,4))
            pairs={x:(rng.randrange(4)/10,-j) for j,x in enumerate(ids)}
            def s(x):
                val,pos=pairs[x]
                return val+ages[t-last.get(x,0)],pos
            w=set(sorted(ids,key=s,reverse=True)[:rng.randint(1,len(ids)-1)])
            z=set(rng.sample(range(4),rng.randint(0,2)))
            rows.append(Read(pairs,w,z))
            for x in z:
                writes.append((t,x));last[x]=t
        g=Rules(rows,ages)
        # Exhaustively enumerate all possible grant histories, including unseen keys.
        feasible=[]
        for mask in range(1<<len(writes)):
            deleted={x for i,x in enumerate(writes) if mask>>i&1}
            feasible.append((deleted,replay(rows,ages,deleted) or 6))
        for ban in [set(outside(rows)),set(),*[{k} for k in writes]]:
            ans,deleted=g.solve(ban,True)
            ok=[(b,v) for b,v in feasible if ban<=b]
            assert (ans or 6)==max(v for b,v in ok)
            if not ans:assert deleted==set.intersection(*(b for b,v in ok if v==6))
    print(n,"small recency streams verified")

def one(rows,ages,check_full=False):
    ext=outside(rows)
    assert replay(rows,ages,set()) is None
    t0=time.perf_counter()
    g=Rules(rows,ages)
    compile_time=time.perf_counter()-t0
    allbad=g.solve(ext)
    assert (direct(rows,ages,ext) is None)==bool(allbad)
    if allbad:
        assert direct(rows,ages,ext,allbad) is None
        assert direct(rows,ages,ext,allbad-1) is not None
    times=[]
    for _ in range(3):
        t0=time.perf_counter()
        ans=[g.solve([e]) for e in ext]
        times.append(time.perf_counter()-t0)
    # Dropping just one logged write (all others compulsory) can overstate necessity.
    out=Counter()
    began=time.perf_counter()
    for e,c in zip(ext,ans):
        single=replay(rows,ages,{e})
        if c:
            assert single and c>=single>e[0]
            out["forced"]+=1
            out["delayed"]+=c>single
            out["delay_gt10"]+=c-e[0]>10
        if single:out["single"]+=1
    single_time=time.perf_counter()-began
    began=time.perf_counter()
    for e,c in zip(ext,ans):
        if c:
            if check_full:
                assert direct(rows,ages,[e],c) is None
                assert direct(rows,ages,[e],c-1) is not None
        elif check_full:
            _,omit=g.solve([e],True)
            assert e in omit and replay(rows,ages,omit) is None
    return dict(reads=len(rows),external=len(ext),first=allbad or 0,single=out["single"],
                forced=out["forced"],delayed=out["delayed"],lag_gt10=out["delay_gt10"],
                pairs=g.pairs,rules=g.rules,literals=g.literals,expanded=g.raw),ans,(
                compile_time,statistics.median(times),single_time,time.perf_counter()-began)

def run():
    banks={x["name"]:x for x in json.loads(Path("data/banks.json").read_text())}
    traces=json.loads(Path("data/traces.json").read_text())
    results=[]; costs=[]
    for key,log in traces.items():
        bank,w,m=key.split(":")
        rows=make_reads(banks[bank],log)
        a=decay_table(rows,int(m))
        result,dates,timing=one(rows,a,check_full=(w,m)==("4","60"))
        results.append(dict(bank=bank,width=w,minutes=m,**result))
        costs.append([key,*timing])
        print(key,result["external"],result["single"],result["forced"],result["first"],flush=True)
    with Path("out/recency.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(results)
    Path("data/recency-costs.json").write_text(json.dumps(costs))

if __name__=="__main__":
    brute_tests()
    run()

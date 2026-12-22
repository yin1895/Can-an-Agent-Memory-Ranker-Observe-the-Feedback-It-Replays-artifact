"""Strong greedy and SAT baselines for the logged-touch query."""
from pathlib import Path
from time import perf_counter
import csv,random,statistics,platform
from pysat.solvers import Solver
from recency import Rules,outside
from satcheck import samples,clauses

def greedy(ext,ids,hard,order,visible):
    # Use SAT to reconsider all undecided touches after every deletion.
    with Solver(name="g3",bootstrap_with=hard) as oracle:
        if visible:
            for k,u in ids.items():
                if k not in ext:oracle.add_clause([u])
        cost=0
        for k in order:
            u=ids[k]
            if oracle.solve(assumptions=[-u]):oracle.add_clause([-u])
            else:
                oracle.add_clause([u])
                cost+=1
        assert oracle.solve()
        return cost

def policies(rows,ages):
    ext=set(outside(rows))
    ids,hard=clauses(rows,ages)
    g=Rules(rows,ages)
    # Direct deletion changes only the most recent touch until its next refresh.
    # Its score can only fall, so test against the best omitted key.
    last={};single=set()
    for t,r in enumerate(rows,1):
        def s(i,h):
            base,pos=r.scores[i]
            return base+ages[t-h],pos
        top_loser=max(s(i,last.get(i,(0,0))[0]) for i in r.scores.keys()-r.winners)
        for x in r.winners:
            h,prev=last.get(x,(0,0))
            if (h,x) in ext and s(x,prev)<top_loser:single.add((h,x))
        for x in r.issued:last[x]=t,last.get(x,(0,0))[0]
    # Eligibility pool = every visible touch plus any outside one flagged alone.
    fail=g.solve(ext-single)
    a=sorted(ext)
    orders=[a,a[::-1]]+[random.Random(seed).sample(a,len(a)) for seed in range(5)]
    costs=[greedy(ext,ids,hard,o,False) for o in orders]
    fixed=[greedy(ext,ids,hard,o,True) for o in orders]
    return dict(single=len(single),only_single_fails=fail or 0,forward=costs[0],backward=costs[1],
                best_of_seven=min(costs),best_fixed=min(fixed))

def benchmark(datasets):
    times=[]
    for i in range(5):
        for bank,w,m,rows,ages in datasets:
            ext=sorted(outside(rows))
            def horn():
                t0=perf_counter();g=Rules(rows,ages);t1=perf_counter()
                ans={x for x in ext if g.solve([x])}
                return ans,t1-t0,perf_counter()-t1
            def sat():
                t0=perf_counter();ids,hard=clauses(rows,ages)
                with Solver(name="g3",bootstrap_with=hard) as s:
                    t1=perf_counter()
                    ans={x for x in ext if not s.solve(assumptions=[-ids[x]])}
                    return ans,t1-t0,perf_counter()-t1
            if i%2==0:a,b=horn(),sat()
            else:b,a=sat(),horn()
            assert a[0]==b[0]
            times.append(dict(bank=bank,minutes=m,repeat=i,
                        horn_build=a[1],horn_query=a[2],sat_build=b[1],sat_query=b[2]))
    return times

def write(p,rows):
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)

if __name__=="__main__":
    data=list(samples())
    rows=[dict(bank=b,width=w,minutes=m,**policies(r,a)) for b,w,m,r,a in data]
    for x,y in zip(rows,csv.DictReader(open("out/sat.csv")),strict=True):
        assert x["bank"]==y["bank"] and x["minutes"]==y["minutes"]
        assert x["best_of_seven"]>=int(y["minimum"]) and x["best_fixed"]>=int(y["min_fixed"])
    write("out/policies.csv",rows)
    print("policies verified",flush=True)
    records=benchmark(data)
    write("timings.csv",records)
    for m in ["1","60"]:
        for alg in ["horn","sat"]:
            for phase in ["build","query","total"]:
                tt=[sum(r[alg+"_build"]*(phase!="query")+r[alg+"_query"]*(phase!="build")
                    for r in records if r["repeat"]==j and r["minutes"]==m) for j in range(5)]
                print(m,alg,phase,statistics.median(tt))

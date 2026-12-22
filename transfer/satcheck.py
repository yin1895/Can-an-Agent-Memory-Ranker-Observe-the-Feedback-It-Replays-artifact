"""Independent comparator: explicit ORs of eligible touches, incremental SAT, MaxSAT."""
from collections import defaultdict
from pathlib import Path
from recency import Rules, make_reads, outside, replay, decay_table
from pysat.formula import WCNF
from pysat.examples.rc2 import RC2
from pysat.solvers import Solver
from time import perf_counter
import json,csv,statistics

def clauses(rows,ages):
    # Variables are retained *real* writes. No timestamps or suffix nodes in the SAT model.
    past=defaultdict(list)
    ids={}
    hard=set()
    for t,r in enumerate(rows,1):
        def order(i,h):
            base,pos=r.scores[i]
            return (base+ages[t-h],pos)
        for i in sorted(r.winners):
            lowest=order(i,0)
            levels=[(order(i,h),ids[h,i]) for h in past[i]]
            for j in sorted(r.scores.keys()-r.winners):
                for s in [0]+past[j]:
                    rival=order(j,s)
                    if lowest>rival:continue
                    tail=tuple(v for pair,v in levels if pair>rival)
                    assert tail
                    hard.add(((-ids[s,j],) if s else ())+tail)
        for i in sorted(r.issued):
            ids[t,i]=len(ids)+1
            past[i].append(t)
    return ids,sorted(hard)

def optimal(rows,ages,ids,hard,ext,mandatory):
    f=WCNF()
    for c in hard:f.append(list(c))
    for x,id_ in ids.items():
        if x in ext:f.append([-id_],weight=1)
        elif mandatory:f.append([id_])
    with RC2(f) as solver:
        model=solver.compute()
        assert model is not None
        keep={x for x in model if x>0}
        # Unconstrained visible writes beyond the formula's variables may be omitted.
        gone={k for k,u in ids.items() if u not in keep}
        assert replay(rows,ages,gone) is None and solver.cost==len(ext-gone)
        return solver.cost

def batch_sat(ids,hard,ext):
    with Solver(name="g3",bootstrap_with=hard) as oracle:
        return {k for k in sorted(ext) if not oracle.solve(assumptions=[-ids[k]])}

def check(rows,ages):
    ext=set(outside(rows))
    ids,hard=clauses(rows,ages)
    g=Rules(rows,ages)
    a=batch_sat(ids,hard,ext)
    assert {x for x in ext if g.solve([x])}==a
    m=optimal(rows,ages,ids,hard,ext,False)
    assert m>=len(a)
    t=g.solve(ext-a)
    assert bool(t)==(m>len(a))
    for key in sorted(set(g.touch)-ext):
        g.add(g.touch[key],0,key[0])
    fixed=batch_sat(ids,hard+[(ids[k],) for k in ids if k not in ext],ext)
    assert {x for x in ext if g.solve([x])}==fixed
    z=optimal(rows,ages,ids,hard,ext,True)
    assert fixed>=a and z>=m and z>=len(fixed)
    return dict(necessary=len(a),minimum=m,fixed=len(fixed),min_fixed=z,
                first_without_optional=t or 0,distinct_clauses=len(hard),
                distinct_body=sum(len(c)-(c[0]<0) for c in hard))

def samples():
    banks={x["name"]:x for x in json.loads(Path("data/banks.json").read_text())}
    traces=json.loads(Path("data/traces.json").read_text())
    for key,log in traces.items():
        bank,w,m=key.split(":")
        if w!="4" or m not in {"1","60"}:continue
        rows=make_reads(banks[bank],log)
        yield bank,w,m,rows,decay_table(rows,int(m))

if __name__=="__main__":
    results=[]
    for bank,w,m,rows,ages in samples():
        row=dict(bank=bank,width=w,minutes=m,**check(rows,ages))
        print(row,flush=True);results.append(row)
    with Path("out/sat.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(results)

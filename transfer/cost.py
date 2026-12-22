"""Check whether individually forced writes suffice jointly.
Use binary optimization as an offline comparator, with direct output verification.
"""
from collections import defaultdict
from pathlib import Path
from recency import Rules, make_reads, outside, replay, decay_table
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
import json,csv

def best(g,ext,rows,ages):
    # A Boolean for each retained touch and each retained suffix. A suffix node
    # implies retaining one of its children. The other direction is unnecessary:
    # a model may set an unused suffix to zero without changing any actual touch.
    n=len(g.out)
    row=[];col=[];data=[];j=0
    for u,edges in enumerate(g.out):
        for v,t,other in edges:
            if other is not None and u>other:continue
            col.extend([v,u]);row.extend([j,j]);data.extend([1.,-1.])
            if other is not None:col.append(other);row.append(j);data.append(-1.)
            j+=1
    assert j==g.rules
    A=coo_matrix((data,(row,col)),shape=(j,n)).tocsc()
    c=np.zeros(n)
    c[[g.touch[x] for x in ext]]=1.
    lo=np.zeros(n)
    lo[0]=1. # Deleting the unremovable initial state is impossible.
    opt=milp(c,integrality=1,bounds=Bounds(lo,1.),constraints=LinearConstraint(A,-np.inf,0.),options={"mip_rel_gap":0.0})
    assert opt.success and opt.mip_gap==0 and abs(round(opt.fun)-opt.fun)<1e-6
    keep=np.rint(opt.x)
    assert max(A@keep)<=0 and keep[0]==1
    gone={x for x,v in g.touch.items() if not keep[v]}
    assert replay(rows,ages,gone) is None
    assert round(opt.fun)==len(set(ext)-gone)
    return int(round(opt.fun)),set(ext)-gone

def solve(rows,ages):
    g=Rules(rows,ages)
    ext=set(outside(rows))
    necessary={x for x in ext if g.solve([x])}
    minimum,selected=best(g,ext,rows,ages)
    assert necessary<=selected<=ext
    # Only necessary outside touches remain available. Visible touches may be dropped.
    first=g.solve(ext-necessary)
    assert bool(first)==(len(necessary)<minimum)
    for k in set(g.touch)-ext:g.add(g.touch[k],0,k[0])
    fixed={x for x in ext if g.solve([x])}
    min_fixed,sel_fixed=best(g,ext,rows,ages)
    assert necessary<=fixed<=sel_fixed<=ext and minimum<=min_fixed
    return dict(necessary=len(necessary),minimum=minimum,fixed=len(fixed),min_fixed=min_fixed,
                first_without_optional=first or 0)

if __name__=="__main__":
    banks={x["name"]:x for x in json.loads(Path("data/banks.json").read_text())}
    traces=json.loads(Path("data/traces.json").read_text())
    results=[]
    for key,log in traces.items():
        bank,w,m=key.split(":")
        if w!="4" or m not in {"1","60"}:continue
        rows=make_reads(banks[bank],log)
        row=dict(bank=bank,width=w,minutes=m,**solve(rows,decay_table(rows,int(m))))
        print(row,flush=True)
        results.append(row)
    with Path("out/cost.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(results)

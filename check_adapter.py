"""Optional cross-check against pinned, hash-verified upstream selection functions.
Run in an empty scratch directory. Requires network only to fetch the two source files.
Never sends any data and never imports a model or provider.
"""
import argparse,csv,hashlib
from pathlib import Path
import eligibility,hybrid,memrl,verify,sensitivity
from attribution import export

def configs():
    # Deduplicate equivalent tests across the deterministic and stochastic grids.
    standard=(.31,.1,-.8)
    tests={}
    def register(kind,k,signed,eps,threshold,cap=None,params=standard,shortlist=False):
        tests[(kind,k,signed,eps,threshold,cap,params,shortlist)]=None
    for kind in ("utility","hybrid"):
        for k in (1,3,5):
            register(kind,k,True,0.,-1.)
        for k in (3,5):register(kind,k,False,0.,-1.)
        for t in (-1.,.38):register(kind,5,True,.1,t)
    for cap in (5,None):
        for t in eligibility.GATES:register("hybrid",5,True,.1,t,cap)
    for p in hybrid.POLICIES:
        register("hybrid",p.k,True,0.,p.gate,p.keys,p.params)
        if p.label in ("HLE","ALF","width5"):
            register("hybrid",p.k,True,0.,p.gate,p.keys,p.params,True)
    return list(tests)

def audit(root,out,parts):
    source=memrl.upstream()
    tests=configs()
    results=[]
    for p in parts:
        S=verify.read(Path(root)/(p+".json.gz"))["slates"]
        for j,(kind,k,signed,eps,thr,cap,params,short) in enumerate(tests):
            G=list(sensitivity.restrict(S,hybrid.Policy("local",cap,thr,params,k))) if short else S
            for seed in range(4400,4405 if eps else 4401):
                for full in (True,False):
                    selection=memrl.simulate(G,kind,k,signed,eps,thr,seed,full,source,cap,params)
                    assert len(selection)==len(S)
                    digest=hashlib.sha256()
                    for a in selection:
                        digest.update(bytes([len(a)]+sorted(a)))
                    results.append(dict(part=p,selector=kind,k=k,signed=int(signed),epsilon=eps,threshold=thr,
                             keys=cap or 'all',center=params[0],width=params[1],floor=params[2],
                             shortlist=int(short),seed=seed,history="full" if full else "closed",
                             decisions=len(selection),matches=len(selection),output_sha256=digest.hexdigest()))
        out.mkdir(exist_ok=True,parents=True)
        export(out,"adapter_"+p,[z for z in results if z["part"]==p])
        print(p,sum(z["matches"] for z in results if z["part"]==p),"checked",flush=True)
    print("Overall",len(results),"replays",sum(z['matches'] for z in results),"matches",flush=True)

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path(__file__).resolve().parent/"compact")
    p.add_argument("--out",type=Path,default=Path("adapter-check"))
    p.add_argument("--parts",nargs="+",choices=["pilot","A","B","C","D"],default=["pilot","A","B","C","D"])
    a=p.parse_args()
    audit(a.data,a.out,a.parts)

"""Aggregate four disjoint samples. Pilot is deliberately excluded.
No independent session or independent ballot assumption is made for uncertainty.
"""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import csv,sys,math,json,argparse
import verify,reach
from evaluate import emit,clustered

def rows(root,part,dataset):
    with (Path(root)/part/(dataset+".csv")).open("r",encoding="utf8") as f:
        return list(csv.DictReader(f))

def totals(R,columns):
    return {z:sum(int(r[z]) for r in R) for z in columns.split()}

def leaders(T):
    return '|'.join(k for k,x in T.items() if x==max(T.values()))

def contests(results,parts):
    for group in parts+["ABCD","CD"]:
        obs=[r for p in group for r in rows(results,p,"selectors")]
        for k in ("1","3","5"):
            for include in (1,0):
                tab=[r for r in obs if r["metric"]=="pos" and r['k']==k and (include or 'display' not in r["policy"])]
                a=Counter();b=Counter()
                for r in tab:
                    a[r["policy"]]+=int(r["full"])
                    b[r["policy"]]+=int(r["closed"])
                switches=sum((a[x]-a[y])*(b[x]-b[y])<0 for x,y in combinations(a,2))
                scores=[b[k] for k in a if a[k]==max(a.values())]
                yield dict(part=group,k=k,include_order=include,n=sum(int(r["n"]) for r in tab if r["policy"]=="static_bm25"),
                         full_lead=leaders(a),closed_lead=leaders(b),full_best=max(a.values()),closed_best=max(b.values()),
                         gap_low=max(b.values())-max(scores),gap_high=max(b.values())-min(scores),switches=switches)

def incremental(results):
    """Marginal information provided by each query, with original denominators."""
    for parts in ("A","B","C","D","ABCD"):
        records=[{k:int(v) for k,v in r.items()} for p in parts for r in rows(results,p,"by_repo")]
        for label,pred in [("all",lambda r:True),
                           ("no_score",lambda r:r["positive"]==0),
                           ("scored",lambda r:r["positive"]>0),
                           ("tie",lambda r:r["positive"]>0 and r["full"]==r["closed"]),
                           ("higher",lambda r:r["full"]>r["closed"]),
                           ("lower",lambda r:r["full"]<r["closed"])]:
            a=[r for r in records if pred(r)]
            assert all(r["maximum"]<=r["possible"] for r in a)
            yield dict(part=parts,condition=label,repos=len(a),
                       full=sum(z["full"] for z in a),closed=sum(z["closed"] for z in a),
                       impossible=sum(z["invalid"] for z in a),with_impossible=sum(z["invalid"]>0 for z in a),
                       above_event=sum(z["full"]>z["possible"] for z in a),
                       above_path=sum(z["full"]>z["maximum"] for z in a),
                       tighter=sum(z["possible"]>z["maximum"] for z in a),
                       path_only=sum(z["maximum"]<z["full"]<=z["possible"] for z in a),
                       with_cost=sum(z["minimum"]>0 for z in a),
                       with_cost_prior=sum(z["free_initial"]>0 for z in a),
                       minimum=sum(z["minimum"] for z in a),fixed=sum(z["fixed"] for z in a),
                       minimum_prior=sum(z["free_initial"] for z in a),fixed_prior=sum(z["fixed_prior"] for z in a))

def compute(data,results,out,parts=None):
    parts=parts or list("ABCD")
    pth=Path(results)
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    cert=pth/"certificates"
    combined=verify.combined(data,cert,parts)
    (out/"pooled.json").write_text(json.dumps(combined,indent=2)+"\n",encoding="utf8",newline="\n")
    print('pooled',combined,flush=True)
    emit(out,'leadership',contests(results,parts))
    emit(out,'incremental',incremental(results))
    measure=[];pairs=defaultdict(list);subset=defaultdict(list)
    for p in parts:
        d=verify.read(Path(data)/(p+".json.gz"));S=d["slates"]
        meta=verify.read(Path(data)/(p+"-coverage.json.gz"))
        z=verify.read(cert/(p+".json.gz"))['counts']
        r=rows(results,p,"by_repo")
        q=dict(part=p,sessions=d["flow"]["sessions"],slates=len(S),large=sum(s['n']>=5 for s in S),
            items=sum(s['n'] for s in S),**z,
            scored_repos=sum(int(x["positive"])>0 for x in r),
            external_repos=sum(int(x["minimum"])>0 for x in r),
            prior_repos=sum(int(x["free_initial"])>0 for x in r))
        measure.append(q)
        info={r:(n,m,j,u,a,v) for r,n,m,j,u,a,v in meta["repositories"]}
        for group in reach.groups(S):
            r=group[0]["repo"]
            n,m,j,u,a,v=info[r]
            for tie,k,bonus,warm in ([("bm25",k,"lex",0) for k in (1,2,3,4,5,6,7,8,9,10,15,20)]
                            +[(t,3,"lex",0) for t in ("dense","display","rrf_dense_bm","index_free")]
                            +[("bm25",3,"lex",.5),("dense",3,"lex",.5)]):
                for z in reach.probe(group,k,tie,bonus,warm):
                    if z.sign<0:continue
                    pairs[tie,k,warm].append(z)
                    if (tie,k,warm)==("bm25",3,0):
                        if n==j:subset["complete"].append(z)
                        if n==j and a==v:subset["linked"].append(z)
                        if n==j and u==v:subset["all_attempts"].append(z)
                        subset[p].append(z)
    keys=[k for k in measure[0] if k not in ("part","pooled")]
    measure.append(dict(part="ABCD",**{k:sum(r[k] for r in measure) for k in keys},pooled=combined["attained"]))
    emit(out,'primary',measure)
    metrics=[]
    for (tie,k,warm),arr in list(pairs.items())+[((name,3,0),z) for name,z in subset.items()]:
        for name,values in [
            ("full",[(x.repo,int(x.full)) for x in arr]),
            ("basic",[(x.repo,int(x.basic)) for x in arr]),
            ("closed",[(x.repo,int(x.closed)) for x in arr]),
            ("impossible_in_full",[(x.repo,int(x.invalid)) for x in arr if x.full]),
            ("full_minus_closed",[(x.repo,int(x.full)-int(x.closed)) for x in arr]),
            ("lost",[(x.repo,int(x.missed)) for x in arr]),
            ("gained",[(x.repo,int(x.gain)) for x in arr])]:
            metrics.append(dict(slice=tie,k=k,warm=warm,measure=name,amount=sum(v for _,v in values),**clustered(values)))
    emit(out,"uncertainty",metrics)
    for name,index,cols in [
        ("hybrid","policy","slates empty competitive change enter compete basic full closed invalid outside mandatory flexible"),
        ("selectors","k policy metric","n repos full closed lost added"),
        ("cohorts","condition","slates projects events repos full closed basic invalid outside minimum"),
        ("closure","mode warm signed","panels raw outside mandatory optional affected atoms aux hard compare_edges pair_edges"),
        ("initial","tie k clock","hidden mandatory flexible free_initial free_mandatory repos_initial repos_cold forward_delete reverse_delete best_delete events full closed invalid"),
        ("repair","tie k bonus signed","sessions pairs distinct_constraints nodes observations outside mandatory flexible contaminated unavoidable has_outside strict_gap stripped_violations")]:
        grouped=defaultdict(list)
        for p in parts:
            for r in rows(results,p,name):
                ix=tuple(r[k] for k in index.split())
                grouped[ix].append(r)
        emit(out,name,[dict(**dict(zip(index.split(),ix)),**totals(a,cols)) for ix,a in grouped.items()])
    print(measure[-1])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact")
    p.add_argument("--results",default="results")
    p.add_argument("--out",default="summary")
    a=p.parse_args()
    compute(a.data,a.results,a.out)

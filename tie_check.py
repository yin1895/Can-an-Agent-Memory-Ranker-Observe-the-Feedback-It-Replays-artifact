"""Post-hoc check for inherited display-position tie breaking.
Preserves the upstream candidates, rewards, order of sessions and all score values.
Use the direct display-order rules only on the original panels, never on permutations.
"""
from pathlib import Path
from collections import Counter
from random import Random
import argparse
import verify,choices
from evaluate import emit
from aggregate import leaders,rows

def permute(s,seed):
    if seed==0:return s
    order=list(range(s["n"]))
    Random(f"positions/{seed}/{s['sid']}").shuffle(order)
    def shuffle(seq):return [seq[i] for i in order]
    return dict(s,items=shuffle(s['items']),
           ranks={k:shuffle(s["ranks"][k]) for k in ("bm25","dense","display","rrf_dense_bm")},
           scores={k:shuffle(s["scores"][k]) for k in ("bm25","dense")})

def metrics(S):
    obs=choices.labels(S)["pos"]
    a=Counter();b=Counter()
    for name,out in choices.policies(S,3):
        if "display" in name:continue
        a[name]=sum(i in out[j][0] for j,i in obs)
        b[name]=sum(i in out[j][1] for j,i in obs)
    return a,b

def run(root,results,out,seeds):
    scores=[];pool={};ranking=[]
    for part in "ABCD":
        S=verify.read(Path(root)/(part+".json.gz"))["slates"]
        active={S[j]["repo"] for j,i in choices.labels(S)["pos"]}
        S=[s for s in S if s["repo"] in active]
        for z in range(seeds+1):
            a,b=metrics([permute(s,z) for s in S])
            if not z:
                for row in rows(results,part,"selectors"):
                    name=row["policy"]
                    if row["k"]=="3" and row["metric"]=="pos" and name in a:
                        assert (a[name],b[name])==(int(row["full"]),int(row["closed"]))
            pool[part,z]=a,b
            print(part,z,leaders(a),leaders(b),a['bm25']-b['bm25'],flush=True)
    for part in ("A","B","C","D","CD","ABCD"):
        for z in range(seeds+1):
            a,b=[sum((pool[p,z][i] for p in part),Counter()) for i in range(2)]
            for name in a:
                scores.append(dict(part=part,permutation=z,policy=name,full=a[name],closed=b[name],
                                   difference=a[name]-b[name]))
            left=leaders(a);right=leaders(b)
            ranking.append(dict(part=part,permutation=z,full_lead=left,closed_lead=right,
                disjoint=int(set(left.split('|')).isdisjoint(right.split('|'))),
                gap=min(max(b.values())-b[key] for key in left.split('|'))))
    emit(out,"permuted",scores)
    emit(out,"permuted_leaders",ranking)

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact")
    p.add_argument("--results",default="results")
    p.add_argument("--out",default="summary")
    p.add_argument("--seeds",type=int,default=8)
    args=p.parse_args()
    run(args.data,args.results,args.out,args.seeds)

"""Paired exploratory contrasts using the repository as the resampling unit."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse,verify,choices,memrl
from evaluate import clustered,emit
from aggregate import rows

def collect(root,results,out):
    parts=list("ABCD")
    buckets=defaultdict(list);catalog=defaultdict(list)
    for part in parts:
        S=verify.read(Path(root)/(part+".json.gz"))["slates"]
        methods=dict(choices.policies(S,3))
        for label,events in choices.labels(S).items():
            if label not in ("pos","silent_line"):continue
            for left,right in [('signed_hybrid','static_display'),('signed_hybrid','static_bm25'),
                    ('bm25','static_display'),('bm25','static_bm25'),('rrf_dense_bm','static_display'),
                    ('rrf_dense_bm','static_rrf_dense_bm'),('rrf_dense_bm','log')]:
                for j,i in events:
                    f,c=methods[left][j];g,d=methods[right][j]
                    z=(S[j]['repo'],int(i in f)-int(i in g),int(i in c)-int(i in d))
                    for which in (part,"ABCD","CD" if part in "CD" else "AB"):
                        buckets[which,label,left,right].append(z)
        # Recheck the precommitted pilot-gate and nominal transfers using exact settings.
        for cap in (None,5):
            for thr in (-1.,.07698489,.20414555,.38):
                r=next(z for z in rows(results,part,"eligibility") if z["metric"]=='pos' and
                     z["keys"]==str(cap or "all") and float(z["threshold"])==thr)
                catalog[(cap,thr)].append(r)
    comparisons=[]
    for (which,label,left,right),values in buckets.items():
        for replay,f in (("full",lambda a,b:a),("closed",lambda a,b:b),("change",lambda a,b:a-b)):
            pairs=[(repo,f(a,b)) for repo,a,b in values]
            comparisons.append(dict(part=which,metric=label,left=left,right=right,replay=replay,
                amount=sum(a for _,a in pairs),**clustered(pairs)))
    emit(out,"contrasts",comparisons)
    summary=[]
    for (cap,thr),source in catalog.items():
        row={z:sum(int(r[z]) for r in source) for z in
              ("slates","empty","contest","positives","can_enter","can_compete")}
        gains=[sum(round(int(r["n"])*float(r[z])*int(r["seeds"])) for r in source)/5 for z in ("full","closed")]
        summary.append(dict(keys=cap or 'all',threshold=thr,**row,full=gains[0],closed=gains[1],
                      difference=(gains[0]-gains[1])/row["positives"]))
    emit(out,'gate_transfer',summary)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact");p.add_argument("--results",default="results")
    p.add_argument("--out",default="summary")
    a=p.parse_args();collect(a.data,a.results,a.out)

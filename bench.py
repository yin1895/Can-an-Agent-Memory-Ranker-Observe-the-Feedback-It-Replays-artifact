"""Algorithm checks and resource counts for the primary audit. CPU only.
Timing is a diagnostic, not a throughput claim. All entries include each measured
method's own preparation, exclude shared parsing, and validate resulting scores.
"""
import argparse,sys,time,platform
from pathlib import Path
from collections import Counter
from statistics import median
import verify,reach,repair,joint,initial
from evaluate import emit

def informative(g):
    return sum(v["sign"]==1 for s in g if s["n"]>=5 for it in s["items"] for v in it["votes"])

def experiment(S,p,limit=200000):
    g=[h for h in reach.groups(S) if informative(h)]
    events=sum(map(informative,g))
    results=[]
    for impl in ("plain","capped"):
        seen=peak=skips=exact=total=eligible=arcs=0
        start=time.perf_counter()
        for a in g:
            try:
                if impl=='plain':v,m,u,b,_=joint.dynamic(a,3,"bm25",limit)
                else:v,m,u,b,_,_=joint.solve(a,3,"bm25",limit)
            except OverflowError:
                if impl!='plain':raise
                skips+=1;continue
            total+=v;exact+=1;eligible+=informative(a)
            peak=max(peak,m);seen+=u;arcs+=b
        results.append(dict(sample=p,solver=impl,completed=exact,capped_out=skips,total_repos=len(g),
            scored_subset=eligible,total_events=events,score_on_completed=total,
            peak_on_completed=peak,visited_on_completed=seen,branches_on_completed=arcs,
            cap=limit,seconds=time.perf_counter()-start))
    return results

def special(S,p):
    g=max(reach.groups(S),key=informative);r=g[0]['repo']
    tr=repair.compile_trace(g,3,keep_truth=True)
    gold=repair.least(tr)[0]
    records=[]
    for kind,run in [
          ("shortest",lambda:repair.least(tr)[0]),("LP_fixed",lambda:repair.optional(tr,True)[0]),
          ("LP_flexible",lambda:repair.optional(tr,False)[0]),
          ("delete_first",lambda:initial.greedy(tr)),("delete_last",lambda:initial.greedy(tr,True))]:
        times=[]
        for _ in range(3):
            t=time.perf_counter();v=run();times.append(time.perf_counter()-t)
        if kind in ("shortest","LP_fixed"):assert v==gold
        if kind.startswith("delete"):assert v>=gold
        records.append(dict(sample=p,repo=r,slates=len(g),scored=informative(g),solver=kind,
                            reference_fixed=gold,value=v,median_ms=median(times)*1000))
    return records

def run(data,out):
    stats=[];extra=[]
    for p in "ABCD":
        S=verify.read(Path(data)/(p+".json.gz"))["slates"]
        rows=experiment(S,p)
        stats+=rows;extra+=special(S,p)
        print(p,rows,flush=True)
    emit(out,"state_work",stats)
    emit(out,"cost_methods",extra)
    print("Environment",sys.version.split()[0],platform.system(),platform.machine())
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact");p.add_argument("--out",default="diagnostics")
    a=p.parse_args();run(a.data,a.out)

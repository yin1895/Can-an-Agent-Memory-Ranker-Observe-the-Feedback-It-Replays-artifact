"""Regenerate all deterministic pooled tables from the numeric streams and replay outputs."""
import os
for key,value in dict(CUDA_VISIBLE_DEVICES="-1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2").items():
    os.environ[key]=value
import argparse
from pathlib import Path
import aggregate,contrasts,attribution,cases,sensitivity,tie_check

def run(data,results,out):
    if not __debug__:raise RuntimeError("Enable assertions. Run without -O.")
    if Path(results).resolve()==Path(out).resolve():raise ValueError("Use distinct result and summary folders")
    aggregate.compute(data,results,out)
    contrasts.collect(data,results,out)
    attribution.run(data,Path(results)/"certificates",out)
    cases.run(data,out)
    sensitivity.summarize(data,results,out)
    tie_check.run(data,results,out,8)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact")
    p.add_argument("--results",default="check")
    p.add_argument("--out",default="check-summary")
    a=p.parse_args()
    run(a.data,a.results,a.out)

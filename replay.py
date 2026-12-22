"""CPU-only replay of the numeric stream. No network access or deserialization of code."""
from pathlib import Path
import os
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="2"
import json,gzip,argparse
import reach,repair,joint,closure,initial,memrl,eligibility,hybrid,choices,certify,cohorts,verify
from evaluate import report
from locators import summarize
from gates import estimate
import exposure

def unpack(root,part):
    with gzip.open(Path(root)/(part+".json.gz"),"rt",encoding="ascii") as f:blob=json.load(f)
    assert blob["format"]==1
    for s in blob["slates"]:
        s["mode"]="late" if s["mode"] else "early"
    return blob

def run(root,out,parts,core=False):
    train=unpack(root,"pilot")["slates"]
    seen=set()
    for part in parts:
        z=unpack(root,part)
        dest=Path(out)/part
        S=z["slates"]
        repos={s["repo"] for s in S}
        assert not repos&seen
        seen.update(repos)
        if not core:
            report(part,dest,z["flow"],S)
            summarize(dest,z["pairs"])
            exposure.run(dest,S)
            if part!="pilot":estimate(part,train,S,dest)
        else:
            from evaluate import emit
            emit(dest,'flow',[dict(stage=k,n=z["flow"][k]) for k in sorted(z["flow"])])
        for module in (reach,joint,repair,closure,initial,choices,memrl,eligibility,hybrid):
            print(part,module.__name__,flush=True)
            module.run(dest,S)
        cohorts.run(dest,S,verify.read(Path(root)/(part+"-coverage.json.gz")))
        certify.export(part,S,dest,Path(out)/'certificates')
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions. Run without -O.")
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="compact")
    p.add_argument("--out",default="check")
    p.add_argument("--parts",nargs="+")
    p.add_argument("--core",action="store_true",help="Omit earlier exploration of file and line triggers.")
    a=p.parse_args()
    run(a.data,a.out,a.parts or [p for p in ("pilot","A","B","C","D") if (Path(a.data)/(p+".json.gz")).is_file()],a.core)

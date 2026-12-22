"""Post-hoc controlled intervention on reward assignment, never live-agent feedback.
Same five returned by logger, same updater, signed rewards, target depth and features.
"""
import json
from collections import Counter
from pathlib import Path
from random import Random
from types import SimpleNamespace
from systems import Ledger, kernel, sequence, emit, init, score

def run(b,order,kind,seed,ns):
    cfg=ns["RLConfig"](epsilon=0.,topk=3)
    chooser=ns["ValueAwareSelector"](cfg)
    def build():
        mem=Ledger()
        ctl=SimpleNamespace(mem_cubes={"sim":SimpleNamespace(text_mem=mem)})
        return mem, ns["QValueUpdater"](ctl,"sim",cfg,default_cube_id="sim")
    wide,local=build(),build()
    res=Counter()
    for q in order:
        gold=set(b["y"][q])
        ids=b["ids"][q][:5]
        def select(e,k):
            rows=[dict(memory_id=x,similarity=s,metadata=e[0].get(x).metadata)
                  for x,s in zip(ids,b["scores"][q][:5])]
            return set(chooser.select(rows,k)["actions"])
        source=select(wide,5)
        ref=select(wide,3)
        restricted=select(local,3)
        assert set(ids)==source
        init(res,ref,gold)
        score(res,"logged",restricted,gold,ref)
        # Only after both selections, create a single feedback record for each of five IDs.
        y=[int(x in gold) for x in ids]
        if kind=="broadcast":
            y=[max(y)]*len(y)
        if kind=="permuted":
            Random(str(seed)+":"+b["name"]+":"+str(q)).shuffle(y)
        res["positive"]+=sum(y)
        for x,hit in zip(ids,y):
            z=cfg.success_reward if hit else cfg.failure_reward
            wide[1].update(x,z)
            if x in restricted:local[1].update(x,z)
    return res

if __name__=="__main__":
    import csv
    ns=kernel()
    banks=json.loads(Path("data/banks.json").read_text())
    rows=[]
    primary={(r["bank"],int(r["permutation"])):r for r in csv.DictReader(open("out/utility.csv")) if r["width"]=="5"}
    for seed in range(6):
        for b in banks:
            for assignment in ("broadcast","individual","permuted"):
                res=run(b,sequence(b,seed),assignment,seed,ns)
                if assignment=="broadcast":
                    old=primary[b["name"],seed]
                    for key,value in res.items():
                        if key!="positive":assert int(old[key])==value
                rows.append(dict(bank=b["name"],permutation=seed,assignment=assignment,**res))
    emit("credit.csv",rows)
    for a in ("broadcast","individual","permuted"):
        for s in range(6):
            v=[r for r in rows if r["permutation"]==s and r["assignment"]==a]
            print(a,s,*[sum(k[name] for k in v) for name in ("positive","reference","logged","logged_sets")],
                  [r['reference']-r['logged'] for r in v] if s==0 else "")

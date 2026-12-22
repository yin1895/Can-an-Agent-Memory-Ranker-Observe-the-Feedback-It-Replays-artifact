"""Post-hoc sensitivity after examining the fixed hourly and minute runs."""
import json
from pathlib import Path
from systems import emit, sequence, time_run
from recency import Rules, make_reads, decay_table, outside

def run():
    banks=json.loads(Path("data/banks.json").read_text())
    results=[]
    for s in range(6):
        for m in [1,5,15,60]:
            for b in banks:
                r,tr=time_run(b,sequence(b,s),4,m,.01)
                rows=make_reads(b,tr)
                g=Rules(rows,decay_table(rows,m))
                ext=set(outside(rows))
                opt=[g.solve([key]) for key in sorted(ext)]
                for key in set(g.touch)-ext:
                    g.add(g.touch[key],0,key[0])
                fixed=[g.solve([key]) for key in sorted(ext)]
                assert all(not x or (v and v<=x) for x,v in zip(opt,fixed))
                both_zero=sum(not (set(b["y"][q])&(set(ref)|set(local))) and ref!=local for q,_,ref,local,_ in tr)
                results.append(dict(bank=b["name"],seed=s,minutes=m,**r,forced=sum(map(bool,opt)),
                                    fixed=sum(map(bool,fixed)),both_zero=both_zero))
            print(s,m,flush=True)
            emit("sensitivity.csv",results)
if __name__=="__main__":run()

"""Independent reconstruction of native outputs and one concrete counterexample."""
import csv, json
from pathlib import Path
from recency import make_reads, decay_table, Rules, replay, direct, outside

def check():
    data={b["name"]:b for b in json.load(open("data/banks.json"))}
    logs=json.load(open("data/traces.json"))
    for k,trace in logs.items():
        name,w,m=k.split(":")
        rows=make_reads(data[name],trace)
        ages=decay_table(rows,int(m))
        assert replay(rows,ages,set()) is None
        for mode in ("native","shared"):
            last={}
            for t,(r,entry) in enumerate(zip(rows,trace,strict=True),1):
                def score(x):
                    s,p=r.scores[x]
                    return (s+ages[t-last.get(x,0)],p)
                z=set(sorted(r.scores,key=score,reverse=True)[:3])
                assert z==set(entry[3 if mode=="native" else 4])
                for x in z if mode=="native" else z&r.issued:last[x]=t
        if w=="4" and m in {"1","60"}:
            flagged={e for e in outside(rows) if replay(rows,ages,{e})}
            missing=set(outside(rows))-flagged
            first=Rules(rows,ages).solve(missing)
            assert (direct(rows,ages,missing) is None)==bool(first)
            if first:
                assert direct(rows,ages,missing,first) is None
                assert direct(rows,ages,missing,first-1) is not None
    print(len(logs),"logged streams and both target executions match")

    rows=make_reads(data["conv-26"],logs["conv-26:4:60"])
    ages=decay_table(rows,60)
    e1,e2=(2,288),(5,288)
    assert set([e1,e2])<=set(outside(rows))
    assert replay(rows,ages,{e1}) is replay(rows,ages,{e2}) is None
    assert Rules(rows,ages).solve({e1,e2})==6
    assert 288 in rows[5].winners and 247 not in rows[5].winners
    assert all(247 not in r.issued for r in rows[:5])
    assert [(t,288) for t,r in enumerate(rows[:5],1) if 288 in r.issued]==[e1,e2]
    with open("out/sixth.csv","w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["key","last_touch","query6_score"])
        for x,t in [(288,0),(288,2),(288,5),(247,0)]:
            w.writerow([x,t,round(rows[5].scores[x][0]+ages[6-t],8)])
if __name__=="__main__":check()

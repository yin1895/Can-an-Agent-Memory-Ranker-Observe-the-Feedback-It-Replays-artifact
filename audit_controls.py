"""Depth controls and an interval-clock certificate on the compact AgentLogs data.

Only the evaluation mask changes between cohorts. Every prior list supplies
feedback. At a read, minimize a target's count and maximize every rival's
count. This is a sufficient, not necessary, test for a hit under all clocks.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import heapq
import json
from pathlib import Path


def sweep(rows, k, clock):
    full, visible, late = Counter(), Counter(), set()
    queue = []
    for t, row in enumerate(rows):
        while queue and queue[0][0] < row["start"]:
            _, _, x, q, earned, seed = heapq.heappop(queue)
            full[x] += q
            if earned:
                visible[x] += q
            if seed:
                late.add(x)
        keys = [it["fact"] for it in row["items"]]
        q = [sum(v["sign"] > 0 for v in it["votes"]) for it in row["items"]]
        base = sorted(range(len(keys)),key=lambda j:-row["scores"]["bm25"][j])
        f = set(sorted(base,key=lambda j:-full[keys[j]])[:k])
        c = set(sorted(base,key=lambda j:-visible[keys[j]])[:k])
        seed = set(base[:k])
        for i,x in enumerate(keys):
            if not q[i]:
                continue
            if len(keys)>=5:
                yield (len(keys),q[i],i in f,i in c,i in f and i not in seed and x not in late)
            if row["finish"] is not None:
                heapq.heappush(queue,(row[clock],t,x,q[i],i in c,i in seed))


def robust(rows):
    """Independent per-vote release anywhere in [start,finish], including
    a possible release after start for the two votes with no known finish.
    Use strict visibility at later starts, including for simultaneous reads.
    """
    lo, hi, possible_seed = Counter(), Counter(), set()
    early, late = [], []
    for row in rows:
        while early and early[0][0] < row["start"]:
            _,x,q,seed = heapq.heappop(early)
            hi[x] += q
            if seed:
                possible_seed.add(x)
        while late and late[0][0] < row["start"]:
            _,x,q = heapq.heappop(late)
            lo[x] += q
        order = sorted(range(row["n"]),key=lambda j:-row["scores"]["bm25"][j])
        keys = [row["items"][i]["fact"] for i in order]
        for rank,i in enumerate(order):
            q = sum(v["sign"] > 0 for v in row["items"][i]["votes"])
            if not q:
                continue
            x = keys[rank]
            if row["n"]>=5:
                must = sum((hi[y],-j)>(lo[x],-rank) for j,y in enumerate(keys) if x!=y)<3
                cold = sum((lo[y],-j)>(lo[x],-rank) for j,y in enumerate(keys) if x!=y)<3
                blocked = rank>=3 and x not in possible_seed
                assert not must or cold
                yield q, cold, blocked, must
            heapq.heappush(early,(row["start"],x,q,rank<3))
            if row["finish"] is not None:
                assert row["finish"]>=row["start"]
                heapq.heappush(late,(row["finish"],x,q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    summaries, clocks = [], []
    for part in "ABCD":
        groups = defaultdict(list)
        with gzip.open("compact/"+part+".json.gz","rt") as fp:
            for row in json.load(fp)["slates"]:
                assert row["n"] == len(row["items"]) == len({i["fact"] for i in row["items"]})
                g=groups[row["repo"]]
                assert not g or row["start"]>=g[-1]["start"]
                g.append(row)
        for k in [1,3,5,10,15,20]:
            obs=[z for rows in groups.values() for z in sweep(rows,k,"finish")]
            for cohort,nmin in [("all",5),("contested",max(k+1,5)),("common",11)]:
                selected=[z for z in obs if z[0]>=nmin]
                vals=[sum(z[1]*z[i] for z in selected) for i in (2,3,4)]
                summaries.append([part,k,cohort,sum(z[1] for z in selected),*vals])
        e=[z for rows in groups.values() for z in sweep(rows,3,"start")]
        t=[z for rows in groups.values() for z in robust(rows)]
        clocks.append([part,sum(q*f for _,q,f,c,b in e),sum(q*b for _,q,f,c,b in e),
                       sum(q*f for q,f,b,m in t),sum(q*f*b for q,f,b,m in t),
                       sum(q*m for q,f,b,m in t),sum(q*m*b for q,f,b,m in t)])
    for k,cohort in [(item[1],item[2]) for item in summaries if item[0]=="A"]:
        rows=[x[3:] for x in summaries if x[1:3]==[k,cohort]]
        summaries.append(["ABCD",k,cohort,*map(sum,zip(*rows))])
    clocks.append(["ABCD",*map(sum,zip(*(r[1:] for r in clocks)))])
    assert clocks[-1][1:4]==[1453,249,1438]
    assert clocks[-1][4:]==[238,1425,234]
    with open("summary/uncertainty.csv",newline="") as fp:
        ref={(int(r["k"]),r["measure"]):int(r["amount"]) for r in csv.DictReader(fp)
             if r["slice"]=="bm25" and r["warm"]=="0"}
    for part,k,group,n,f,c,i in summaries:
        if part=="ABCD" and group=="all":
            assert n==2282 and [f,c,i]==[ref[k,z] for z in ("full","closed","impossible_in_full")]
    for name,header,data in [
        ("depth_control","part k cohort votes full closed impossible",summaries),
        ("clock_control","part early_hits early_impossible finish_hits finish_hits_always_blocked always_hits always_hits_blocked",clocks)]:
        with (args.out/(name+".csv")).open("w",newline="",encoding="ascii") as fp:
            writer=csv.writer(fp,lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(data)
        for row in data:
            if row[0]=="ABCD":
                print(*row)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()

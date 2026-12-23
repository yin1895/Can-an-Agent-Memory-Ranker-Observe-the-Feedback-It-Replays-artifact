"""Second implementation of the signed output audit, with a replayable schedule.

Only fixed three-result policies in Table 3 are in scope. The minimizer uses
Python scalars and unbounded integer state IDs. It never calls the original
optimizers, the original scoring function, or the vectorized comparator.
"""
import argparse
import csv
import gzip
import heapq
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import fmean, pstdev
from math import hypot, sqrt

# Candidate cap, similarity cutoff, centering, scale and utility floor.
HLE = (5, .25, .1856827586889267, .09407906234264374, -10.)
CONFIG = {"all": (None, -1., .31, .1, -.8), "width5": (5, -1., .31, .1, -.8),
          "HLE": HLE, "HLE_shortlist": HLE, "ALF": (5, .62, .5187, .1203, -10.)}


def eligible(row, par):
    sim = row["scores"]["dense"]
    return sorted((i for i, x in enumerate(sim) if x >= par[1]),
                  key=lambda i: (-sim[i], i))[:par[0]]


def select(sim, q, par):
    avg = fmean(q) if q else 0.
    sd = pstdev(q) if len(q) > 1 else 0.
    if sd <= 1e-9:
        sd = 1.
    def key(i):
        z = min(3., max(-3., (q[i]-avg)/sd))
        return .5*((sim[i]-par[2])/par[3]) + .5*z, sim[i]
    return frozenset(sorted((i for i in range(len(q)) if q[i] >= par[4]),
                            key=key, reverse=True)[:3])


def predicate(sim, want, par):
    # Use an inexpensive screen away from the comparison boundary. With
    # |q| <= 1 and n <= 20 we conservatively rescore small variances,
    # near ties and exact ties with the scalar pstdev used at replay.
    winners = tuple(want)
    others = tuple(i for i in range(len(sim)) if i not in want)
    base = [(v-par[2])/par[3] for v in sim]
    root = sqrt(len(sim))
    floor = par[4]
    def test(q):
        for i in winners:
            if q[i]<floor:
                return False
        if len(winners)<3:
            return all(q[j]<floor for j in others)
        if not others:
            return True
        avg = fmean(q)
        scale = hypot(*(v-avg for v in q))/root
        if scale < 1e-6:
            return select(sim,q,par)==want
        low=1e100
        for i in winners:
            z=(q[i]-avg)/scale
            y=base[i]+(3. if z>3. else -3. if z< -3. else z)
            if y<low:
                low=y
        for i in others:
            if q[i]<floor:
                continue
            z=(q[i]-avg)/scale
            y=base[i]+(3. if z>3. else -3. if z< -3. else z)
            if abs(y-low)<1e-7:
                return select(sim,q,par)==want
            if y>low:
                return False
        return True
    return test


def prepare(g, name):
    par = CONFIG[name]
    todo = []
    values = defaultdict(float)
    pending = defaultdict(list)
    panels, votes, last, targets = [], [], {}, []
    for t, row in enumerate(g):
        while todo and todo[0][0] < row["start"]:
            _, n, x, z, paid = heapq.heappop(todo)
            values[x] = .7*values[x]+.3*z
            pending[x].append((n, z, paid))
        ids = eligible(row, par)
        keys = [row["items"][i]["fact"] for i in ids]
        sim = [row["scores"]["dense"][i] for i in ids]
        want = select(sim, [values[x] for x in keys], par)
        target = {ids[i] for i in want}
        targets.append(target)
        if len(keys)>3 or par[4]>-1.:
            ops = {x: pending.pop(x) for x in keys if x in pending}
            for x in keys:
                last[x] = len(panels)
            panels.append((keys, sim, want, ops))
        if row["finish"] is None:
            continue
        for i, item in enumerate(row["items"]):
            if name == "HLE_shortlist" and i not in ids:
                continue
            for vi, vote in enumerate(item["votes"]):
                paid = int(i not in target)
                heapq.heappush(todo, (row["finish"], len(votes), item["fact"], vote["sign"], paid))
                votes.append((t, i, vi, paid))
    return panels, last, votes, targets


def minimum(g, name):
    """DP over exact scalar values. Carry a bit mask of grants with every cost."""
    par = CONFIG[name]
    panels, last, votes, targets = prepare(g, name)
    if not any(v[3] for v in votes):
        return 0, list(range(len(votes))), votes, targets, 1
    # Each key has its own code book and a disjoint slice of a Python integer.
    # A key with m update opportunities has at most 2**m distinct values.
    sizes = defaultdict(int)
    for _,_,_,ops in panels:
        for x, updates in ops.items():
            sizes[x] += len(updates)
    shift, mask, values, labels = {}, {}, {}, {}
    offset = 0
    for x, size in sizes.items():
        shift[x], mask[x] = offset, ((1 << size)-1) << offset
        values[x], labels[x] = {0: 0.}, {0.: 0}
        offset += size
    # Cost is the high field. Equal-cost schedules break ties by their bit mask.
    unit = 1 << len(votes)
    states = {0: 0}
    peak = 1
    for t, (keys, sim, want, ops) in enumerate(panels):
        for x, updates in ops.items():
            m = mask[x]
            for n,z,paid in updates:
                steps = {}
                price = unit*paid + (1 << n)
                after = states.copy()
                for u,c in states.items():
                    field = u & m
                    if field not in steps:
                        q = .7*values[x][field]+.3*z
                        remap = labels[x].setdefault(q,len(labels[x]) << shift[x])
                        assert remap & m == remap
                        values[x][remap] = q
                        steps[field] = field ^ remap
                    v = u ^ steps[field]
                    old = after.get(v)
                    if old is None or old > c + price:
                        after[v] = c + price
                states = after
                peak = max(peak,len(states))
        test = sum(mask.get(x,0) for x in keys)
        if not test:
            continue
        dead = sum(mask.get(x,0) for x in keys if last[x]==t)
        ok = {}
        keep = {}
        compare = predicate(sim,want,par)
        for u,c in states.items():
            k = u & test
            if k not in ok:
                q = [values[x][k & mask[x]] if x in mask else 0. for x in keys]
                ok[k] = compare(q)
            if ok[k]:
                v = u & ~dead
                old = keep.get(v)
                if old is None or old > c:
                    keep[v] = c
        states = keep
        assert states

    assert list(states)==[0]
    cost, bits = divmod(states[0],unit)
    return cost, [i for i in range(len(votes)) if bits >> i & 1], votes, targets, peak


def project(g, events):
    active = set(events)
    return [dict(row, items=[dict(it, votes=[v for vi,v in enumerate(it["votes"])
                if (t,i,vi) in active]) for i,it in enumerate(row["items"])])
            for t,row in enumerate(g)]


def verify(g, name, answer, upstream):
    """Replay the complete reference feed and the selected grant schedule."""
    cost, plan, votes, targets, _ = answer
    assert len(set(plan))==len(plan) and all(0<=i<len(votes) for i in plan)
    assert sum(votes[i][3] for i in plan)==cost
    par = CONFIG[name]
    for chosen in [votes, [votes[i] for i in plan]]:
        filtered = project(g, [a[:3] for a in chosen])
        if upstream is not None:
            import memrl
            # Pass both histories through the hash-checked upstream selector and updater.
            actual = memrl.simulate(filtered,"hybrid",3,True,0.,par[1],4400,True,
                                    upstream,par[0],par[2:])
        else:
            actual = prepare(filtered, name)[3]
        assert actual==targets, (g[0]["repo"], name)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream",action="store_true")
    ap.add_argument("--parts",default="ABCD")
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path,help="Run a fresh search and save schedules")
    mode.add_argument("--check",type=Path,help="Check saved schedules without optimization")
    args=ap.parse_args()
    upstream=None
    if args.upstream:
        import memrl
        upstream=memrl.upstream()
    with open("summary/channels.csv",encoding="ascii") as f:
        expected={(r["part"],r["policy"]):(int(r["minimum"]),int(r["outside"]),int(r["full"]))
                  for r in csv.DictReader(f)}
    if not args.parts or len(set(args.parts))!=len(args.parts) or set(args.parts)-set("ABCD"):
        ap.error("Use a nonempty subset of ABCD without repetitions")
    saved={}
    if args.check:
        with args.check.open(encoding="ascii",newline="") as f:
            for row in csv.DictReader(f):
                key=(row["sample"],row["policy"],int(row["repo"]))
                assert key[0] in "ABCD" and len(key[0])==1 and key[1] in CONFIG
                assert key not in saved
                if key[0] in args.parts:
                    saved[key]=row
    with (args.output.open("x",encoding="ascii",newline="") if args.output else nullcontext()) as out:
        if out:
            wr=csv.writer(out,lineterminator="\n")
            wr.writerow(["sample","policy","repo","panels","outside","minimum","admissions"])
        for part in args.parts:
            groups=defaultdict(list)
            with gzip.open("compact/"+part+".json.gz","rt") as f:
                for row in json.load(f)["slates"]:
                    groups[row["repo"]].append(row)
            for name in ("width5","HLE","HLE_shortlist","ALF","all"):
                minimum_sum=outside_sum=hits=peak=0
                for repo,g in sorted(groups.items()):
                    if args.check:
                        row=saved.pop((part,name,repo))
                        _,_,votes,targets=prepare(g,name)
                        assert len(g)==int(row["panels"])
                        assert sum(v[3] for v in votes)==int(row["outside"])
                        ans=(int(row["minimum"]),[int(x) for x in row["admissions"].split()],votes,targets,0)
                    else:
                        ans=minimum(g,name)
                    verify(g,name,ans,upstream)
                    cost,plan,votes,targets,size=ans
                    hits += sum(v["sign"]>0 for row,chosen in zip(g,targets) if row["n"]>=5
                                for i in chosen for v in row["items"][i]["votes"])
                    peak=max(peak,size)
                    outside=sum(u[3] for u in votes)
                    outside_sum+=outside
                    minimum_sum+=cost
                    if out:
                        wr.writerow([part,name,repo,len(g),outside,cost," ".join(map(str,plan))])
                print(part,name,minimum_sum,outside_sum,hits,"verified" if args.check else f"peak={peak}",flush=True)
                assert (minimum_sum,outside_sum,hits)==expected[part,name]

    assert not saved


if __name__=="__main__":
    main()

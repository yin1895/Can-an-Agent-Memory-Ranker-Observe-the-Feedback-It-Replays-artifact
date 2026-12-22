"""Post hoc overlap audit for the fixed top-three count replay.

Run in the artifact root: python -B -S supplement/overlap.py
No third-party dependency. Optional --out writes the numeric replay witness.
For H = total hits and I = original hits retained, compute three support
values: max H, max I and max (H + I). Keep all H at the latter optimum.
The one-level relaxation is not assumed tight on arbitrary inputs.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import heapq
import itertools
import json
from pathlib import Path


def load(path):
    with gzip.open(path, "rt", encoding="ascii") as f:
        return json.load(f)["slates"]


def positive(it):
    return sum(v["sign"] == 1 for v in it["votes"])


def top(s, counts):
    # Independently break BM25 ties by the original panel position.
    keys = [x["fact"] for x in s["items"]]
    values = s["scores"]["bm25"]
    return sorted(range(len(keys)), key=lambda i: (-counts[keys[i]], -values[i], i))[:3]


def replay(group, schedule=None):
    """Return dated vote identities, checking eligibility on ALL original panels."""
    history = Counter()
    queue = []
    hits = set()
    grants = set(schedule or ())
    assert schedule is None or len(grants) == len(schedule)
    for s in group:
        while queue and queue[0][0] < s["start"]:
            _, key, n = heapq.heappop(queue)
            history[key] += n
        picked = top(s, history)
        for i, item in enumerate(s["items"]):
            n = positive(item)
            if not n:
                continue
            key = item["fact"]
            slot = (s["sid"], key)
            if len(s["items"]) >= 5 and i in picked:
                hits.update((s["sid"], key, j) for j in range(n))
            if schedule is None:
                use = n
            elif slot in grants:
                assert i in picked and s["finish"] is not None
                grants.remove(slot)
                use = 1
            else:
                use = 0
            if use and s["finish"] is not None:
                heapq.heappush(queue, (s["finish"], key, use))
    assert not grants
    return hits


def prepare(group):
    """Use the packed base ranks here, raw BM25 in the final replay."""
    later, last, rows = {}, {}, []
    history = Counter()
    pending = []
    for s in group:
        votes = {it["fact"]: positive(it) for it in s["items"] if positive(it)}
        if not votes:
            continue
        now, end = s["start"], s["finish"]
        while pending and pending[0][0] < now:
            _, f, n = heapq.heappop(pending)
            history[f] += n
        order = [s["items"][i]["fact"] for i in sorted(
            range(s["n"]), key=lambda i: (s["ranks"]["bm25"][i][0], i))]
        assert len(order) == len(set(order))
        original = set(sorted(order, key=lambda f: -history[f])[:3])
        credit = votes if len(order) >= 5 else {}
        for f in order:
            last[f] = len(rows)
        for f, n in votes.items():
            if end is not None:
                heapq.heappush(pending, (end, f, n))
            if f in credit:
                later[f] = now
        rows.append((now, end, s["sid"], order, votes, credit, original))
    return rows, later, last


def upper(pre, weights):
    """Support bound. A key keeps only the unit released first.

    Once three or more active keys fill the result, all are saturated.
    In that case the optimistic tie order cannot create a new grant.
    """
    rows, later, last = pre
    table = {(): 0}
    for j, (now, end, sid, order, votes, credit, original) in enumerate(rows):
        nxt = {}
        value = {f: n * (weights[0] + weights[1] * int(f in original))
                 for f, n in credit.items()}
        for bag, old in table.items():
            booked = dict(bag)
            hot = [f for f in order if f in booked and booked[f] < now]
            if len(hot) >= 3:
                gain = sum(sorted((value.get(f, 0) for f in hot), reverse=True)[:3])
                choices = []
            else:
                picked = hot + [f for f in order if f not in hot][:3-len(hot)]
                gain = sum(value.get(f, 0) for f in picked)
                choices = [f for f in picked if f in votes and f not in booked and
                           end is not None and later.get(f, -1) > end]
            current = [(f, -1 if at < now else at) for f, at in bag if last[f] > j]
            for size in range(len(choices)+1):
                for choice in itertools.combinations(choices, size):
                    key = tuple(sorted(current + [(f, end) for f in choice]))
                    nxt[key] = max(nxt.get(key, -1), old + gain)
        table = nxt
    return max(table.values())


def insert(table, state, value, h, path):
    """Maximize H+I. At the best value retain one schedule per attainable H."""
    best, traces = table.get(state, (-1, None))
    if value > best:
        table[state] = value, {h: path}
    elif value == best:
        traces.setdefault(h, path)


def feasible(pre):
    rows, later, last = pre
    states = {(): (0, {0: ()})}
    for j, (now, end, sid, order, votes, credit, original) in enumerate(rows):
        nxt = {}
        for state, (value, traces) in states.items():
            booked = dict(state)
            selected = sorted(order, key=lambda f: booked.get(f, now) >= now)[:3]
            h = sum(credit.get(f, 0) for f in selected)
            same = sum(credit.get(f, 0) for f in selected if f in original)
            available = [f for f in selected if f in votes and f not in booked and
                         end is not None and later.get(f, -1) > end]
            old = [(f, at if at >= now else -1) for f, at in state if last[f] > j]
            for flags in itertools.product([False, True], repeat=len(available)):
                take = [f for f, flag in zip(available, flags) if flag]
                after = tuple(sorted(old + [(f, end) for f in take]))
                for score, path in traces.items():
                    new = path + tuple((sid, f) for f in take)
                    insert(nxt, after, value+h+same, score+h, new)
        states = nxt
    assert set(states) == {()}
    return states[()]


def audit(data):
    support = Counter()
    pools = {0: []}
    original_size = 0
    seen = set()
    for p in "ABCD":
        groups = defaultdict(list)
        for s in load(data / (p+".json.gz")):
            groups[s["repo"]].append(s)
        assert seen.isdisjoint(groups)
        seen.update(groups)
        for repo, g in sorted(groups.items()):
            pre = prepare(g)
            if not pre[1]:
                continue
            reference = replay(g)
            original_size += len(reference)
            bound = upper(pre, (1, 1))
            support["H+I"] += bound
            support["H"] += upper(pre, (1, 0))
            support["I"] += upper(pre, (0, 1))
            best, paths = feasible(pre)
            assert best == bound, "Level one did not close the weighted bound"
            nxt = {}
            for h, plan in sorted(paths.items()):
                hits = replay(g, plan)
                assert h == len(hits) and best == h + len(hits & reference)
                for total, parts in pools.items():
                    nxt.setdefault(total+h, parts + [(p, repo, h, best-h, plan)])
            pools = nxt
    front = {h: support["H+I"]-h for h in sorted(pools)}
    assert max(front) == support["H"] and max(front.values()) == support["I"]
    assert original_size in front
    return dict(original_hits=original_size, upper_bounds=dict(support),
                achieved_on_support_line=front, minimum_replacements=original_size-front[original_size],
                witness=pools[original_size])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("compact"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.data)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, separators=(",", ":"))
            f.write("\n")
    print({k: v for k, v in result.items() if k != "witness"})

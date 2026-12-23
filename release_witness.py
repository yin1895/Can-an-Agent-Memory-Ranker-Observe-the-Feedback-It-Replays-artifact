"""Tight lower bounds on individually unreachable full hits under uncertain releases.

Run from the repository root. Reads only the numeric inputs. A vote here is
a positive on a fixed panel. Clock choices do not reorder the panels.
"""
from collections import Counter, defaultdict
from itertools import product
from random import Random
import gzip
import json

# Move these receipts from completion to start. The first schedule moves
# every positive receipt in three whole sessions. The relaxed clock also
# permits moving later receipts ahead of earlier ones in the same session.
ORDERED = {10005390: {300}, 30000790: {231, 232}, 40000375: {30}}
INDEPENDENT = {**ORDERED, 30000713: {147}, 30000773: {170, 171},
               30000774: {129}, 30000775: {122}, 30000776: {161},
               30000777: {263}, 30000778: {709}}


def guaranteed(base, x, certain, active, ordered):
    """Upper-bound each rival's advantage by its own best allowed releases."""
    ahead = 0
    rank = base.index(x)
    for i, y in enumerate(base):
        if y == x:
            continue
        delta = certain[y] - certain[x]
        for events in active:
            if ordered:
                best = current = 0
                for key in events:
                    current += (key == y) - (key == x)
                    best = max(best, current)
                delta += best
            else:
                delta += events.count(y)
        ahead += (delta, -i) > (0, -rank)
    return ahead < 3


def check_prefix_bound():
    """Enumerate all combinations of receipt prefixes in short active sessions."""
    rng = Random(370)
    checked = 0
    for _ in range(500):
        base = rng.sample(range(6), 6)
        x = rng.choice(base)
        certain = Counter(rng.choices(base, k=8))
        active = [rng.choices(base, k=rng.randrange(1, 5)) for _ in range(3)]
        claim = guaranteed(base, x, certain, active, True)
        for lens in product(*(range(len(seq)+1) for seq in active)):
            full = certain.copy()
            for seq, n in zip(active, lens):
                full.update(seq[:n])
            if claim:
                assert x in sorted(base, key=lambda key: -full[key])[:3]
            checked += 1
    return checked


def record(row):
    ids = sorted(range(row["n"]), key=lambda i: -row["scores"]["bm25"][i])
    base = [row["items"][i]["fact"] for i in ids]
    events = sorted((vote["ri"], item["fact"]) for item in row["items"]
                    for vote in item["votes"] if vote["sign"] > 0)
    assert isinstance(row["start"], int)
    assert len({ri for ri, _ in events}) == len(events)
    return row["sid"], row["start"], row["finish"], base, events


def lower_bound(log):
    out = [set(), set()]
    previous = []
    for sid, start, finish, base, events in log:
        if len(base) >= 5 and events:
            certain, active, seeds = Counter(), [], set()
            for _, a, b, keys, votes in previous:
                if a >= start:
                    continue
                seq = [i for _, i in votes]
                seeds.update(set(seq).intersection(keys[:3]))
                if b is not None and b < start:
                    certain.update(seq)
                else:
                    active.append(seq)
            for ri, x in events:
                if x in seeds or x in base[:3]:
                    continue
                for ordered in (False, True):
                    if guaranteed(base, x, certain, active, ordered):
                        out[ordered].add((sid, ri))
        if events:
            previous.append((sid, start, finish, base, events))
    return out


def replay(log, early, offset=0):
    """Count full hits failing the exact individual seed test for this clock."""
    released, blocked, hits = [], set(), set()
    for sid, start, finish, base, events in log:
        if len(base) >= 5 and events:
            seen = [(x, top) for clock, x, top in released if clock < start]
            score = Counter(x for x, _ in seen)
            full = sorted(base, key=lambda x: -score[x])[:3]
            seeds = {x for x, top in seen if top}
            for ri, x in events:
                if x in full:
                    hits.add((sid, ri))
                    if x not in seeds and x not in base[:3]:
                        blocked.add((sid, ri))
        for ri, x in events:
            time = finish
            if ri in early.get(sid, ()):
                time = start + offset
                assert finish is not None and start <= time < finish
            if time is not None:
                released.append((time, x, x in base[:3]))
    return hits, blocked


def main():
    print(check_prefix_bound(), "prefix assignments checked in 500 small instances")
    seen = set()
    total = Counter()
    for part in "ABCD":
        groups = defaultdict(list)
        with gzip.open("compact/"+part+".json.gz", "rt") as f:
            for row in json.load(f)["slates"]:
                rec = record(row)
                sid, _, _, _, votes = rec
                if sid in INDEPENDENT:
                    assert sid not in seen
                    seen.add(sid)
                    assert INDEPENDENT[sid] <= {ri for ri, _ in votes}
                    if sid in ORDERED:
                        assert ORDERED[sid] == {ri for ri, _ in votes}
                groups[row["repo"]].append(rec)
        stats = Counter()
        for log in groups.values():
            assert all(left[1] <= right[1] for left, right in zip(log, log[1:]))
            free, ordered = lower_bound(log)
            hits, blocked = replay(log, {})
            assert free <= ordered <= blocked
            stats.update(finish_hits=len(hits), finish_blocked=len(blocked))
            for name, early, must in (("free", INDEPENDENT, free), ("ordered", ORDERED, ordered)):
                hits, actual = replay(log, early)
                assert actual == must
                # All starts are ordinal integers. A halfway point after each
                # shifted start changes no strict visibility relation.
                if any(row[0] in early for row in log):
                    assert replay(log, early, 0.5) == (hits, actual)
                stats[name+"_hits"] += len(hits)
                stats[name+"_blocked"] += len(actual)
        print(part, dict(stats))
        total.update(stats)
    assert seen == set(INDEPENDENT)
    assert (total["finish_hits"], total["finish_blocked"]) == (1438, 239)
    assert (total["free_hits"], total["ordered_hits"]) == (1435, 1436)
    assert (total["free_blocked"], total["ordered_blocked"]) == (234, 236)
    print("ABCD", dict(total))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()

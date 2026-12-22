"""Check the overlap bounds by enumeration and independently replay the witness.

From the package root run python -B -S supplement/validate.py .
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
import overlap as m


def enumerate_pairs(g, reference, capped=False):
    # This search does not share the active-key representation or pruning
    # rules of either DP. Missing completions produce no credit.
    feasible = set()

    def walk(t, history, h, same):
        if t == len(g):
            feasible.add((h, same))
            return
        s = g[t]
        count = Counter(x for end, x in history if end < s["start"])
        chosen = sorted(s["items"], key=lambda it: -count[it["fact"]])[:3]
        levels = []
        for it in chosen:
            k = it["fact"]
            n = sum(v["sign"] > 0 for v in it["votes"])
            if len(s["items"]) >= 5:
                h += n
                same += sum((s["sid"], k, j) in reference for j in range(n))
            if n and s["finish"] is not None:
                levels.append((k, n))

        def add(i, prior):
            if i == len(levels):
                walk(t+1, prior, h, same)
                return
            k, n = levels[i]
            if capped:
                n = int(all(key != k for _, key in prior))
            for u in range(n+1):
                add(i+1, prior + [(s["finish"], k)]*u)
        add(0, history)
    walk(0, [], 0, 0)
    return feasible


def fixtures(seed=20261222, repeats=500):
    rng = random.Random(seed)
    for _ in range(repeats):
        g = []
        for sid in range(rng.randint(2, 8)):
            n = rng.randint(3, 8)
            keys = rng.sample(range(9), n)
            events = [(rng.choice(keys), rng.choice([-1, 1, 1, 1]))
                      for _ in range(rng.choice([0, 1, 1, 1, 2]))]
            start = 2*sid
            end = None if rng.random() < .07 else start+rng.randint(0, 6)
            items = [dict(fact=f, votes=[dict(sign=z) for k, z in events if f == k]) for f in keys]
            g.append(dict(sid=sid, start=start, finish=end, items=items, n=n,
                          scores={"bm25": list(range(n, 0, -1))},
                          ranks={"bm25": [(j, 1) for j in range(n)]}))
        original = m.replay(g)
        pre = m.prepare(g)
        exact = enumerate_pairs(g, original)
        restricted = enumerate_pairs(g, original, True)
        lower, traces = m.feasible(pre)
        assert lower == max(h+i for h, i in restricted)
        assert lower <= max(h+i for h, i in exact)
        for h, plan in traces.items():
            real = m.replay(g, plan)
            assert len(real) == h and h+len(real & original) == lower
            assert (h, lower-h) in restricted
        for w, v in ((1, 0), (0, 1), (1, 1)):
            assert m.upper(pre, (w, v)) >= max(w*h+v*i for h, i in exact)
    print("Exhaustive checks on", repeats, "short streams passed")


def direct(g, plan):
    # All sessions, no optimistic tie breaks, no pruning and no cap on
    # accumulated counts. Build a multiset of hit identities on each side.
    grants = set(plan)
    assert len(plan) == len(grants)
    full, chosen = Counter(), Counter()
    history = []
    for row in g:
        prior = [(key, n, use) for end, key, n, use in history if end < row["start"]]
        a, b = Counter(), Counter()
        for f, n, use in prior:
            a[f] += n
            b[f] += use
        items = row["items"]
        base = row["scores"]["bm25"]
        def best(values):
            return sorted(range(len(items)), key=lambda i: (-values[items[i]["fact"]], -base[i], i))[:3]
        left = best(a)
        right = best(b)
        for i, item in enumerate(items):
            f = item["fact"]
            event = row["sid"], f
            n = sum(v["sign"] == 1 for v in item["votes"])
            if len(items) >= 5:
                if i in left:
                    full[event] += n
                if i in right:
                    chosen[event] += n
            used = int(event in grants)
            if used:
                assert n > 0 and i in right and row["finish"] is not None
                grants.remove(event)
            if n and row["finish"] is not None:
                history.append((row["finish"], f, n, used))
    assert not grants
    return sum(full.values()), sum(chosen.values()), sum((full & chosen).values())


def check(root):
    cert = json.loads((root/"supplement"/"witness.json").read_text(encoding="utf8"))
    done = set()
    total = [0, 0, 0]
    for part in "ABCD":
        groups = defaultdict(list)
        for s in m.load(root/"compact"/(part+".json.gz")):
            groups[s["repo"]].append(s)
        for p, r, h, i, plan in cert["witness"]:
            if p != part:
                continue
            assert (p, r) not in done
            done.add((p, r))
            a, b, c = direct(groups[r], [tuple(x) for x in plan])
            assert (b, c) == (h, i)
            total = [x+y for x, y in zip(total, [a, b, c])]
        relevant = {k for k, g in groups.items() if any(
            len(s["items"]) >= 5 and any(v["sign"] == 1 for it in s["items"] for v in it["votes"])
            for s in g)}
        assert relevant == {r for p, r in done if p == part}
    assert len(done) == 277 and total == [1438, 1438, 1195]
    assert cert["upper_bounds"]["H+I"] == total[1]+total[2]
    assert cert["minimum_replacements"] == total[0]-total[2] == total[1]-total[2]
    print("Repositories", len(done), "original, replay, intersection", total)
    print("Original hits replaced", total[0]-total[2])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    fixtures()
    check(Path(sys.argv[1] if len(sys.argv)>1 else "."))

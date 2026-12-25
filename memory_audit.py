"""Offline audit of one count-based bank. No solver or package dependencies."""
import argparse
from collections import defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import sys


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True,
                      allow_nan=False, separators=(',', ':'))


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"), object_pairs_hook=unique)


def validate(bank):
    require(isinstance(bank, dict) and set(bank) == {'k', 'min_size', 'panels'},
            "expected k, min_size and panels")
    for key in ['k', 'min_size']:
        require(type(bank[key]) is int and bank[key] > 0, "invalid " + key)
    panels = bank['panels']
    require(isinstance(panels, list) and panels, "empty panel list")
    ids, last = set(), None
    for pos, row in enumerate(panels):
        where = f"panel {pos}"
        require(isinstance(row, dict) and set(row) == {'id','start','finish','items'}, where)
        name, start, end = row['id'], row['start'], row['finish']
        require(isinstance(name, str) and name and name not in ids, where + " id")
        ids.add(name)
        require(type(start) is int and (last is None or last <= start), where + " start")
        last = start
        require(end is None or (type(end) is int and end >= start), where + " finish")
        require(isinstance(row['items'], list) and row['items'], where + " items")
        keys = set()
        for item in row['items']:
            require(isinstance(item, dict) and set(item) == {'key','votes'}, where + " item")
            key, q = item['key'], item['votes']
            require(isinstance(key, str) and key and key not in keys, where + " key")
            require(type(q) is int and q >= 0, where + " votes")
            keys.add(key)


def scan(bank, graph=True):
    """Node 0 is the common initial count. Ignore receipts after the last read."""
    validate(bank)
    k, rows = bank['k'], bank['panels']
    best, seen, slot, pending = {}, defaultdict(int), defaultdict(int), []
    ref, edges, grants = [0], [], []
    result = dict(schema=1, input_sha256=hashlib.sha256(canonical(bank).encode()).hexdigest(),
                  scored_votes=0, full_hits=0, accept_all_hits=0,
                  impossible_full_hits=0, unreachable=[], outside=[], reads=[])
    for t, row in enumerate(rows):
        while pending and pending[0][0] < row['start']:
            _, j, r, key, q, outside, visible = heapq.heappop(pending)
            if key not in best or best[key][0] > r:
                best[key] = (r, rows[j]['id'])
            if visible:
                seen[key] += q
            u, v = slot[key], len(ref)
            slot[key] = v
            ref.append(ref[u] + q)
            if graph:
                edges.extend([(u, v, 0), (v, u, -q)])
                grants.append((u, v, outside, rows[j]['id'], key))
        items = row['items']
        keys = [i['key'] for i in items]
        nodes = [slot[x] for x in keys]
        ranks = range(len(keys))
        full = set(sorted(ranks, key=lambda i: -ref[nodes[i]])[:k])
        live = set(sorted(ranks, key=lambda i: -seen[keys[i]])[:k])
        name = row['id']
        result['reads'].append(dict(id=name, full=sorted(keys[i] for i in full),
                                    accept_all=sorted(keys[i] for i in live)))
        if graph:
            for i in sorted(full):
                for j in ranks:
                    if j not in full:
                        edges.append((nodes[j], nodes[i], int(i > j)))
        for i, item in enumerate(items):
            key, q = keys[i], item['votes']
            if not q:
                continue
            if i not in full:
                result['outside'].append(dict(id=name, key=key, votes=q, finish=row['finish']))
            if row['finish'] is not None:
                heapq.heappush(pending, (row['finish'], t, i+1, key, q, i not in full, i in live))
            if len(items) < bank['min_size']:
                continue
            result['scored_votes'] += q
            result['full_hits'] += q * (i in full)
            result['accept_all_hits'] += q * (i in live)
            prior, source = best.get(key, (None, None))
            if i in full and i >= k and (prior is None or prior > k):
                result['impossible_full_hits'] += q
                result['unreachable'].append(dict(id=name, key=key, votes=q,
                    rank=i+1, prior_rank=prior, prior_id=source))
    c = [0] * len(ref)
    for u, v, outside, _, _ in grants:
        if outside:
            c[u] -= 1
            c[v] += 1
    return result, (ref, edges, grants, c)


def solve(data):
    """Shortest augmenting paths on the dual with nonnegative reference slacks."""
    ref, edges, _, c = data
    n = len(ref)
    s, t = n, n + 1
    adj = [[] for _ in range(n + 2)]
    arcs = []
    demand = sum(max(b, 0) for b in c)

    def arc(u, v, cap, cost):
        adj[u].append(len(arcs))
        adj[v].append(len(arcs)+1)
        arcs.extend([[v, cap, cost], [u, 0, -cost]])

    for u, v, b in edges:
        arc(u, v, demand+1, ref[v]-ref[u]-b)
    for i, b in enumerate(c):
        if b < 0:
            arc(s, i, -b, 0)
        if b > 0:
            arc(i, t, b, 0)
    p = [0] * (n+2)
    while demand:
        dist = [float('inf')] * (n+2)
        prev = [None] * (n+2)
        queue, dist[s] = [(0, s)], 0
        while queue:
            d, u = heapq.heappop(queue)
            if d != dist[u]:
                continue
            if u == t:
                break
            for i in adj[u]:
                v, cap, cost = arcs[i]
                val = d + cost + p[u] - p[v]
                if cap and val < dist[v]:
                    dist[v], prev[v] = val, i
                    heapq.heappush(queue, (val, v))
        require(prev[t] is not None, "dual infeasible")
        p = [z + min(d, dist[t]) for z, d in zip(p, dist)]
        path, v = [], t
        while v != s:
            i = prev[v]
            path.append(i)
            v = arcs[i ^ 1][0]
        delta = min(arcs[i][1] for i in path)
        demand -= delta
        for i in path:
            arcs[i][1] -= delta
            arcs[i ^ 1][1] += delta
    x = [z-p[i]+p[0] for i,z in enumerate(ref)]
    dual = [[j, arcs[2*j+1][1]] for j in range(len(edges)) if arcs[2*j+1][1]]
    return x, dual


def witness(x, grants):
    return [dict(id=name, key=key, units=x[v]-x[u], outside=outside)
            for u,v,outside,name,key in grants if x[v] != x[u]]


def replay(bank, reads, schedule):
    """Check the witness by a second chronological pass without graph nodes."""
    assigned = {(s['id'], s['key']): s for s in schedule}
    require(len(assigned) == len(schedule), "duplicate admission")
    counts, releases = defaultdict(int), []
    for row, expected in zip(bank['panels'], reads, strict=True):
        while releases and releases[0][0] < row['start']:
            _, key, n = heapq.heappop(releases)
            counts[key] += n
        keys = [item['key'] for item in row['items']]
        ranked = sorted(enumerate(keys), key=lambda item: (-counts[item[1]], item[0]))
        winners = {key for _, key in ranked[:bank['k']]}
        require(sorted(winners) == expected['full'], "witness changes a result")
        for item in row['items']:
            key = item['key']
            grant = assigned.pop((row['id'], key), None)
            if grant is None:
                continue
            require(grant['outside'] == (key not in winners), "wrong feedback owner")
            require(0 < grant['units'] <= item['votes'] and row['finish'] is not None,
                    "unavailable feedback")
            heapq.heappush(releases, (row['finish'], key, grant['units']))
    require(not assigned, "unknown source")


def verify(bank, report):
    """No optimizer call. Check the read trace, grant bounds and a matching lower bound."""
    expected, (ref, edges, grants, c) = scan(bank)
    require(isinstance(report, dict) and set(report) == set(expected) | {'certificate'},
            "expected a full audit with certificate")
    require(canonical(expected) == canonical({k: report[k] for k in expected}), "scan mismatch")
    cert = report['certificate']
    require(isinstance(cert, dict) and set(cert) == {'counts','dual','schedule','minimum'},
            "malformed certificate")
    x, dual = cert['counts'], cert['dual']
    require(isinstance(x, list) and len(x) == len(ref) and x[0] == 0 and
            all(type(v) is int for v in x), "invalid node counts")
    require(all(x[v]-x[u] >= b for u,v,b in edges), "infeasible grant or ranking")
    require(isinstance(dual, list), "bad dual")
    bal, lower, last = [0]*len(x), 0, -1
    for entry in dual:
        require(isinstance(entry, list) and len(entry) == 2 and
                all(type(i) is int for i in entry), "bad edge or multiplier")
        i, y = entry
        require(last < i < len(edges) and y > 0, "invalid dual support")
        u,v,b = edges[i]
        bal[u] -= y
        bal[v] += y
        lower += b*y
        last = i
    require(bal == c, "dual imbalance")
    schedule = witness(x, grants)
    require(canonical(schedule) == canonical(cert['schedule']), "incorrect schedule")
    replay(bank, expected['reads'], schedule)
    cost = sum(r['units'] for r in schedule if r['outside'])
    require(type(cert['minimum']) is int and cost == lower == cert['minimum'], "optimality gap")
    return cost


def audit(bank, screen_only=False):
    report, data = scan(bank, not screen_only)
    if not screen_only:
        x, dual = solve(data)
        schedule = witness(x, data[2])
        report['certificate'] = dict(counts=x, dual=dual, schedule=schedule,
            minimum=sum(s['units'] for s in schedule if s['outside']))
        verify(bank, report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='cmd', required=True)
    run = subs.add_parser("audit")
    run.add_argument("input")
    run.add_argument("--out")
    run.add_argument("--screen-only", action="store_true")
    check = subs.add_parser("verify")
    check.add_argument("input")
    check.add_argument("report")
    args = cli.parse_args()
    try:
        bank = read(args.input)
        if args.cmd == 'verify':
            print("Verified minimum outside grants =", verify(bank, read(args.report)))
        else:
            result = audit(bank, args.screen_only)
            out = json.dumps(result, indent=2, sort_keys=True) + '\n'
            if args.out:
                require(Path(args.input).resolve() != Path(args.out).resolve(), "would overwrite input")
                Path(args.out).write_text(out, encoding='utf8', newline='\n')
            else:
                sys.stdout.write(out)
    except (OSError, ValueError, TypeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()

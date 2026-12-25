"""Differential checks using direct enumeration, independent of graph construction."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import random
import unittest
from memory_audit import audit, read, verify


def direct(bank, take):
    pending, trace, cost, invalid = [], [], 0, False
    for row in bank["panels"]:
        counts = {}
        for end, key, units in pending:
            if end is not None and end < row["start"]:
                counts[key] = counts.get(key, 0) + units
        keys = [x["key"] for x in row["items"]]
        shown = sorted(sorted(keys, key=lambda k: -counts.get(k, 0))[:bank["k"]])
        trace.append(shown)
        for item in row["items"]:
            key = item["key"]
            if item["votes"]:
                n = next(take)
                pending.append((row["finish"], key, n))
                if key not in shown:
                    cost += n
                    invalid |= n > 0
    return trace, cost, invalid


class Check(unittest.TestCase):
    def test_small_banks(self):
        rng = random.Random(661)
        for _ in range(120):
            bank = dict(k=rng.choice([1,2,3]), min_size=rng.choice([1,4]), panels=[])
            for t in range(5):
                items = [dict(key=k, votes=0) for k in rng.sample("abcd",rng.randint(2,4))]
                rng.choice(items)["votes"] = rng.randrange(3)
                if t == 0:
                    rng.choice(items)["votes"] = 1
                bank["panels"].append(dict(id=str(t), start=t, finish=rng.choice([t,t+1,None]), items=items))
            caps = [x['votes'] for r in bank['panels'] for x in r['items'] if x['votes']]
            target, best, _ = direct(bank, iter(caps))
            possible = [set() for _ in target]
            for grants in product(*(range(x+1) for x in caps)):
                sets, cost, invalid = direct(bank, iter(grants))
                if sets == target:
                    best = min(best, cost)
                if not invalid:
                    for s, q in zip(possible, sets):
                        s.update(q)
            report = audit(bank)
            self.assertEqual(best, verify(bank, report))
            self.assertEqual([s['full'] for s in report['reads']], target)
            missed = sum(x['votes'] for t,r in enumerate(bank['panels'])
                         for x in r['items'] if len(r['items']) >= bank['min_size']
                         and x['key'] in target[t] and x['key'] not in possible[t])
            self.assertEqual(missed, report['impossible_full_hits'])
            self.assertEqual(audit(bank, True), {k:v for k,v in report.items() if k!='certificate'})

    def test_tamper_and_boundary(self):
        bank = read(Path(__file__).parent/'examples'/'bank.json')
        good = audit(bank)
        self.assertEqual(verify(bank, good), 1)
        self.assertEqual(good['impossible_full_hits'], 1)
        for k, x in [('dual', []), ('schedule', []), ('minimum', 0), ('counts', [0])]:
            bad = deepcopy(good)
            bad['certificate'][k] = x
            with self.assertRaises(ValueError):
                verify(bank, bad)
        bank['panels'][0]['finish'] = bank['panels'][1]['start']
        self.assertEqual(audit(bank)['certificate']['minimum'], 0)
        with self.assertRaises(ValueError):
            verify(bank, good)
        bank['panels'][0]['items'][0]['key'] = 'B'
        with self.assertRaises(ValueError):
            audit(bank)


if __name__ == '__main__':
    unittest.main()

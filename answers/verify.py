"""Check paired endpoints, exact annotation identity, and stored deletion witnesses."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import csv
import json
import sys

if not __debug__:
    sys.exit("Run without -O")
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent/'results'


def read(pattern):
    rows = {}
    for f in sorted(root.glob(pattern)):
        for line in f.read_text(encoding='utf8').splitlines():
            r = json.loads(line)
            key = r['bank'], r['i']
            assert key not in rows
            rows[key] = r
    return rows


trace = read('retrieval.jsonl')
sample = {k:r for k,r in trace.items() if r['test']}
assert len(trace) == 1527 and len(sample) == 300
assert list(Counter(k[0] for k in sample).values()) == [30]*10
assert sum(len(r['gold']) for r in trace.values()) == 2329
base = read('cold-*.jsonl')
for k, r in base.items():
    assert {j:v for j,v in r.items() if j != 'pred'} == sample[k]
for arm, hits, score in [('shadow',515,20.905347),('restricted',542,24.093307),
                         ('own',550,22.916985),('static',547,21.825737)]:
    assert sum(len(set(r['ids'][arm]) & set(r['gold'])) for r in trace.values()) == hits
    assert round(sum(r['pred'][arm]['f1'] for r in base.values())/3, 6) == score

records = {}
for target in csv.DictReader((Path(__file__).parent/'comparison.csv').read_text().splitlines()):
    source, tag = target['source'],target['reward']
    rows = read(source+'-*.jsonl')
    records[tag] = rows if source != 'loc' else base
    assert rows.keys() == sample.keys()
    prefix = '' if tag == 'evidence' else tag + '_'
    a,b = prefix+'own',prefix+'shadow'
    changes = Counter()
    banks = set()
    for k, row in rows.items():
        x,y = (set(row['ids'][arm]) for arm in (a,b))
        gold = set(sample[k]['gold'])
        assert len(x) == len(y) == 3
        live,shadow = (row['pred'][arm] for arm in (a,b))
        if x == y:
            assert live == shadow
        changed = abs(live['f1']-shadow['f1']) > 1e-10
        same = x != y and (x & gold) == (y & gold)
        changes.update(n=1, different_context_same_gold_ids=int(same),
                       f1_changed=int(changed), inputs=int(x!=y),
                       answers=int(live['answer']!=shadow['answer']),
                       wins=int(live['f1']>shadow['f1']+1e-10))
        if changed and same:
            banks.add(k[0])
            changes['f1_changed_same_gold_ids'] += 1
            changes['of_these_nonempty' if x & gold else 'of_these_both_miss'] += 1
    changes['banks_with_such_changes'] = len(banks)
    for key in list(target)[2:]:
        assert int(target[key]) == changes[key], (source,tag,key)
    if source == 'cold':
        assert [changes[x] for x in ('inputs','answers','wins')] == [149,67,24]
    print(source,tag,"F1 changes",changes['f1_changed'],"same evidence",
          changes['f1_changed_same_gold_ids'])

doc = json.loads((root/'witnesses.json').read_text())
targets = {k:set() for k in doc['counts']}
example = False
for d in doc['changes']:
    mode = d['mode']
    key = (d['bank'], d['read_idx'])
    old = (d['bank'], d['write_idx'])
    assert old[1] < key[1]
    prefix = '' if mode == 'evidence' else mode+'_'
    src = (trace if not prefix else records[mode])[old]
    assert d['turn'] not in src['ids'][prefix+'shadow']
    r = records[mode][key]
    for side, arm in [('before',prefix+'shadow'),('after',d['observed_in'])]:
        assert d[side] == r['ids'][arm]
        assert d[side+'_f1'] == r['pred'][arm]['f1']
    assert d['before_f1'] != d['after_f1']
    targets[mode].add(key)
    if (mode, key, old[1], d['turn']) == ('evidence', ('conv-44',61), 52, 471):
        assert 13 in set(src['gold']) & set(src['ids']['shadow'])
        assert d['reward'] == 1 and (d['before_q'], d['after_q']) == (.1,0.)
        assert d['before'] == [13,471,473] and d['after'] == [13,15,473]
        assert r['gold'] == [15]
        for arm, text in [('shadow','unknown'), (d['observed_in'],'eagles')]:
            assert r['pred'][arm]['answer'] == sha256(text.encode()).hexdigest()
        example = True
assert example and len(targets['evidence']) == 21
assert all(len(q) == doc['counts'][mode]['f1_can_change'] for mode,q in targets.items())
print("Paired rows, deletion endpoints and example hashes verified.")

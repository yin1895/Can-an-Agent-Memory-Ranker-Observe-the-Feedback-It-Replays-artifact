"""Map the frozen AgentLogs evaluation splits to the public JSON schema."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import sys
from memory_audit import audit

if not __debug__:
    sys.exit("Run without -O")


def banks(path):
    with gzip.open(path, 'rt', encoding='ascii') as source:
        rows = json.load(source)['slates']
    groups = defaultdict(list)
    for s in rows:
        indices = sorted(range(s['n']), key=lambda i: (-s['scores']['bm25'][i], i))
        items = [dict(key=str(s['items'][i]['fact']),
                      votes=sum(v['sign']==1 for v in s['items'][i]['votes'])) for i in indices]
        groups[s['repo']].append(dict(id=str(s['sid']), start=s['start'],
                                      finish=s['finish'], items=items))
    for repo, panels in groups.items():
        yield repo, dict(k=3, min_size=5, panels=sorted(panels,key=lambda x:x['start']))


if __name__ == '__main__':
    total = Counter()
    for part in 'ABCD':
        for repo, bank in banks(Path('compact') / (part+'.json.gz')):
            report = audit(bank)
            total.update(banks=1, panels=len(bank['panels']), full=report['full_hits'],
                         visible=report['accept_all_hits'], votes=report['scored_votes'],
                         impossible=report['impossible_full_hits'],
                         outside=sum(x['votes'] for x in report['outside']),
                         minimum=report['certificate']['minimum'])
    print(dict(total))
    assert total == dict(banks=1981, panels=21437, full=1438, visible=1160, votes=2282,
                         impossible=239, outside=882, minimum=586)

"""One-write counterfactuals with all remaining writes and their timestamps fixed.
A logged top-five slate is the entire candidate pool, so omitting a write never changes
the future top-five presentations in this experiment (ordered by record index).
"""
import json,sys
from pathlib import Path
from collections import defaultdict,Counter
from types import SimpleNamespace
from loco import tr,K
from summarize import read
def test(mode,output):
    cfg=K['RLConfig'](epsilon=0.,topk=3)
    chooser=K['ValueAwareSelector'](cfg)
    def qvalue(entries,skip=None):
        ledger=tr['Ledger']()
        stub=SimpleNamespace(mem_cubes={'sim':SimpleNamespace(text_mem=ledger)})
        up=K['QValueUpdater'](stub,'sim',cfg,default_cube_id='sim')
        value=0.
        for j,reward,omitted in entries:
            if j!=skip:value=up.update(1,reward)
        return value
    rows={(r['bank'],r['i']):r for r in read('retrieval.jsonl')}
    endpoints={(r['bank'],r['i']):r for r in read('cold-*.jsonl' if mode=='evidence' else 'reward-*.jsonl')}
    prefix='' if mode=='evidence' else mode+'_'
    assert len(endpoints)==300
    counts=Counter()
    for b in json.load(open('data/banks.json')):
        history=defaultdict(list)
        for i,gold in enumerate(b['y']):
            key=b['name'],i
            row=rows[key]; scored=endpoints.get(key)
            if mode!='evidence' and not scored:continue
            ids=b['ids'][i][:5]
            def select(override=None):
                vals={j:qvalue(history[j]) for j in ids}
                if override is not None:vals[override[0]]=override[1]
                c=[dict(memory_id=j,similarity=sim,metadata={'q_value':vals[j]}) for j,sim in zip(ids,b['scores'][i][:5])]
                return sorted(chooser.select(c,3)['actions'])
            original=select()
            assert original==(row if mode=='evidence' else scored)['ids'][prefix+'shadow']
            counts['queries']+=1
            if scored:
                counts['scored']+=1
                match={tuple(v):a for a,v in scored['ids'].items() if a.startswith(prefix) and len(v)==3}
                flags=set()
                for j in ids:
                    for old_t,reward,omitted in history[j]:
                        if not omitted:continue
                        counts['earlier_outside_on_current_candidates']+=1
                        newq=qvalue(history[j],old_t)
                        changed=select((j,newq))
                        if original==changed:continue
                        flags.add('retrieval_can_change')
                        condition=match.get(tuple(changed))
                        if condition is None:continue
                        flags.add('observed_alternative')
                        before=scored['pred'][prefix+'shadow']
                        after=scored['pred'][condition]
                        delta=after['f1']-before['f1']
                        if before['answer']!=after['answer']:flags.add('answer_can_change')
                        if abs(delta)>1e-12:
                            flags.add('f1_can_change')
                            flags.add('increase_possible' if delta>0 else 'decrease_possible')
                            output.append(dict(mode=mode,bank=b['name'],write_idx=old_t,read_idx=i,turn=j,reward=reward,before_q=qvalue(history[j]),after_q=newq,before=original,after=changed,observed_in=condition,before_f1=before['f1'],after_f1=after['f1']))
                counts.update(flags)
            if mode=='evidence':reward=1. if set(ids)&set(gold) else -1.
            else:
                f=scored['pred'][prefix+'source']['f1']
                reward=2*f-1 if mode=='scaled' else (1. if f==1 else -1.)
            for j in ids:history[j].append((i,reward,j not in original))
    return dict(counts)
if __name__=='__main__':
    out=[]
    summary={m:test(m,out) for m in ('evidence','scaled','perfect')}
    Path('witnesses.json').write_text(json.dumps(dict(counts=summary,changes=out),indent=2)+'\n')
    print(summary)

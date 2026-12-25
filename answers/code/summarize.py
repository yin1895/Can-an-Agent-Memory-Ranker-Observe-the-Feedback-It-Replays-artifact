"""Numeric-only paired results. Run in directory with frozen outputs, no network or model needed."""
import json,math,itertools,re,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
def read(name):
    return [json.loads(l) for x in sorted(Path().glob(name)) for l in x.read_text().splitlines()]
def ci(a):return np.percentile(a,[2.5,97.5]).round(6).tolist()
def pairs(y,a,b,groups):
    d=np.array([r['pred'][a]['f1']-r['pred'][b]['f1'] for r in y])
    x=np.array([d[[r['bank']==g for r in y]].mean() for g in groups])
    assert np.isclose(d.mean(),x.mean())
    rng=np.random.default_rng(20261223)
    trials=np.array(list(itertools.product([-1.,1.],repeat=10)))@x/len(x)
    p=float(np.mean(np.abs(trials)+1e-12>=abs(x.mean())))
    return dict(delta_points=round(100*d.mean(),6),cluster_ci=ci(100*rng.choice(x,(20000,len(x))).mean(axis=1)),signflip=p,leave_one_out=[round(float(t)*100,5) for t in [min((x.sum()-x)/9),max((x.sum()-x)/9)]],win=int(sum(d>1e-12)),loss=int(sum(d< -1e-12)),positive_banks=int(sum(x>1e-12)),negative_banks=int(sum(x< -1e-12)),delta_by_bank=(x*100).round(6).tolist(),changed_inputs=sum(r['ids'][a]!=r['ids'][b] for r in y),changed_answers=sum(r['pred'][a]['answer']!=r['pred'][b]['answer'] for r in y))
def summarize(glob='loc-*.jsonl'):
    r=read('retrieval.jsonl');y=read(glob)
    key=lambda v:(v['bank'],v['i'])
    y.sort(key=key)
    sample={key(v):v for v in r if v['test']}
    assert len(r)==1527 and len(sample)==300==len(y)==len({key(v) for v in y})
    groups=sorted({v['bank'] for v in r})
    assert len(groups)==10 and all(sum(v['bank']==g for v in y)==30 for g in groups)
    out=dict(groups=groups,questions=len(r),sample=len(y),gold=sum(len(v['gold']) for v in r),arms={},pairs={})
    count=0;empty=0;cap=0
    for v in y:
        assert {k:v[k] for k in v if k!='pred'}==sample[key(v)]
        unique={p['prompt']:p for p in v['pred'].values()}
        assert len(unique)==len({tuple(c) for c in v['ids'].values()})
        assert all(p==unique[p['prompt']] for p in v['pred'].values())
        count+=len(unique)
        empty+=sum(p['empty'] for p in unique.values())
        cap+=sum(p['end']=='length' for p in unique.values())
    out.update(distinct_per_item_prompts=count,empty=empty,at_cap=cap)
    for a in ('shadow','restricted','own','static'):
        hit=lambda v:len(set(v['gold'])&set(v['ids'][a]))
        out['arms'][a]=dict(hits=sum(map(hit,r)),sample_hits=sum(map(hit,y)),sample_any_gold=sum(hit(v)>0 for v in y),f1=round(100*np.mean([v['pred'][a]['f1'] for v in y]),6),positive_f1=sum(v['pred'][a]['f1']>0 for v in y),exact_f1=sum(v['pred'][a]['f1']==1 for v in y))
    for a,b in [('own','shadow'),('restricted','shadow'),('own','restricted'),('own','static'),('shadow','static'),('restricted','static')]:
        out['pairs'][a+'-'+b]=pairs(y,a,b,groups)
    rev=read('repeat-*.jsonl')
    assert len(rev)==20 and len({key(d) for d in rev})==20
    main={key(d):d for d in y}
    assert all(sum(v['bank']==g for v in rev)==2 for g in groups)
    audit=Counter()
    for d in rev:
        r=main[key(d)]
        assert r['ids']==d['ids']
        for a,p in d['pred'].items():
            ref=r['pred'][a]
            assert p['prompt']==ref['prompt']
            audit['conditions']+=1
            audit['different_normalized']+=int(p['answer']!=ref['answer'])
            audit['different_scores']+=int(p['f1']!=ref['f1'])
    out['reverse_order_reset_check']=dict(audit)
    return out
def closed(matched=False):
    rows=read('matched-*.jsonl' if matched else 'reward-*.jsonl')
    ref={(r['bank'],r['i']):r for r in read('cold-*.jsonl')}
    assert len(rows)==300 and set(ref)=={(r['bank'],r['i']) for r in rows}
    rows.sort(key=lambda v:(v['bank'],v['i']))
    groups=sorted({r['bank'] for r in rows})
    checks=Counter()
    if matched:base={(v['bank'],v['i']):v['pred']['scaled_source'] for v in read('reward-*.jsonl')}
    for r in rows:
        prior=ref[r['bank'],r['i']]
        seen={tuple(ids):prior['pred'][arm] for arm,ids in prior['ids'].items()}
        for a,ids in r['ids'].items():
            p=r['pred'][a]
            if tuple(ids) in seen:
                assert p==seen[tuple(ids)]
                checks['repeated_presentations']+=1
            else:
                checks['additional_presentations']+=1
            seen[tuple(ids)]=p
            if a.endswith('static'):assert ids==prior['ids']['static']
            checks['at_cap']+=int(p['end']=='length')
            checks['empty']+=int(p['empty'])
        if not matched:assert r['pred']['scaled_source']==r['pred']['perfect_source']
        else:
            assert r['pred']['matched_source']==base[r['bank'],r['i']]
    out={'checks':dict(checks)}
    for mode in (('matched',) if matched else ('scaled','perfect')):
        v=[{**r,'pred':{k[len(mode)+1:]:p for k,p in r['pred'].items() if k.startswith(mode+'_')},'ids':{k[len(mode)+1:]:p for k,p in r['ids'].items() if k.startswith(mode+'_')}} for r in rows]
        scores={a:round(100*np.mean([r['pred'][a]['f1'] for r in v]),6) for a in v[0]['pred']}
        tests={a+'-'+b:pairs(v,a,b,groups) for a,b in [('own','shadow'),('restricted','shadow'),('own','restricted'),('own','static'),('shadow','static'),('restricted','static')]}
        out[mode]=dict(scores=scores,pairs=tests)
    return out
def uncertainty(y):
    banks=sorted({r['bank'] for r in y})
    arms=['shadow','own','restricted','static']
    arr=np.array([[100*np.mean([r['pred'][a]['f1'] for r in y if r['bank']==g]) for a in arms] for g in banks])
    def stats(x):
        return dict(shadow_below_own_above=float(((x[:,0]<x[:,3])&(x[:,1]>x[:,3])).mean()),shadow_below_restricted_above=float(((x[:,0]<x[:,3])&(x[:,2]>x[:,3])).mean()))
    rng=np.random.default_rng(20261223)
    return dict(ordered_banks=banks,arms=arms,by_bank=arr.round(6).tolist(),leave_one_out=stats((arr.sum(axis=0)-arr)/9),bootstrap=stats(arr[rng.integers(0,10,size=(20000,10))].mean(axis=1)))
if __name__=='__main__':
    results={}
    results['locomo']=summarize()
    results['cold']=summarize('cold-*.jsonl')
    results['order_check']=uncertainty(read('cold-*.jsonl'))
    orig={(d['bank'],d['i']):d['pred'] for d in read('loc-*.jsonl')}
    changes=Counter()
    for row in read('cold-*.jsonl'):
        mismatch=False
        for a,p in row['pred'].items():
            r=orig[row['bank'],row['i']][a]
            assert p['prompt']==r['prompt']
            changes['f1_changed']+=int(p['f1']!=r['f1'])
            changes['answer_changed']+=int(p['answer']!=r['answer'])
            mismatch=mismatch or p['f1']!=r['f1']
        changes['questions_f1_changed']+=int(mismatch)
    results['cold_vs_original']=dict(changes)
    results['qa_reward']=closed()
    results['matched_evidence']=closed(True)
    Path('summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Checked 300 paired LoCoMo questions in all conditions.')

"""Controlled transfer using the published paper's retrieval setup and the pinned LoCoMo scoring code."""
import ast, os, re, csv, sys, random, json, hashlib, time, string, regex
import numpy as np
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
from nltk.stem import PorterStemmer
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def functions(path,names,scope):
    for node in ast.parse(Path(path).read_text()).body:
        if getattr(node,'name',None) in names:
            exec('from __future__ import annotations\n'+ast.unparse(node),scope)
    return scope
assert sha(Path("locomo_eval.py").read_text())=='8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd'
ev=functions("locomo_eval.py",['normalize_answer','f1_score','f1','eval_question_answering'],dict(globals(),ps=PorterStemmer(),print=lambda *x:None))
tr=functions("transfer/systems.py",['kernel','Ledger','mem_run','init','score'],globals().copy())
K=tr['KERNEL']=tr['kernel']()
def dataset():
    raw=json.loads(Path('data/locomo10.json').read_text())
    banks=json.loads(Path('data/banks.json').read_text())
    ref={(r['bank'],int(r['width'])):r for r in csv.DictReader(open('transfer/reference/utility.csv')) if int(r['permutation'])==0}
    for b,c in zip(banks,raw,strict=True):
        assert b['name']==c['sample_id']
        conv=c['conversation']
        idx={}
        lines=[]
        for ss in sorted(int(k.split('_')[1]) for k,v in conv.items() if k.startswith('session_') and isinstance(v,list)):
            session='session_'+str(ss)
            for row in conv[session]:
                idx[row['dia_id']]=len(lines)
                lines.append(str(conv[session+'_date_time'])+' | '+row['speaker']+': '+row['text'])
        qa=[r for r in c['qa'] if int(r['category']) in (1,2,3,4) and r.get('evidence') and set(r['evidence'])<=idx.keys()]
        assert b['y']==[sorted({idx[z] for z in r['evidence']}) for r in qa]
        for width in [3,5]:
            result=tr['mem_run'](b,range(len(qa)),width)
            if (b['name'],width) in ref:
                row=ref[b['name'],width]
                assert all(int(row[k])==v for k,v in result.items())
            if width==3: assert result['live_sets']==result['logged_sets']==0
        cfg=K['RLConfig'](epsilon=0.,topk=3)
        choose=K['ValueAwareSelector'](cfg)
        def build():
            mem=tr['Ledger']()
            stub=SimpleNamespace(mem_cubes={'sim':SimpleNamespace(text_mem=mem)})
            return mem,K['QValueUpdater'](stub,'sim',cfg,default_cube_id='sim')
        logger,live,shared=build(),build(),build()
        chosen=set(random.Random('20261223/'+b['name']).sample(range(len(qa)),30))
        metrics=Counter()
        for i,r in enumerate(qa):
            ids=b['ids'][i][:5]
            def select(engine,k):
                rows=[dict(memory_id=j,similarity=s,metadata=engine[0].get(j).metadata) for j,s in zip(ids,b['scores'][i][:5])]
                return set(choose.select(rows,k)['actions'])
            def update(engine,items,hits):
                for j in sorted(items):engine[1].update(j,cfg.success_reward if hits else cfg.failure_reward)
            gold=set(b['y'][i])
            shadow,source,own,restricted=select(logger,3),select(logger,5),select(live,3),select(shared,3)
            assert shadow<=source
            tr['init'](metrics,shadow,gold)
            for label,selection in [('live',own),('logged',restricted),('static',set(ids[:3]))]:
                tr['score'](metrics,label,selection,gold,shadow)
            choices=dict(shadow=sorted(shadow),own=sorted(own),restricted=sorted(restricted),static=sorted(ids[:3]))
            yield dict(bank=b['name'],i=i,test=i in chosen,category=r['category'],ids=choices,gold=sorted(gold)),r,lines
            update(logger,source,source&gold)
            update(shared,restricted&source,source&gold)
            update(live,own,own&gold)
        assert all(result[k]==v for k,v in metrics.items())
def generate():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('-1','')
    from llama_cpp import Llama
    shard,total,threads=map(int,sys.argv[1:4])
    import fcntl
    lock=open(f'loc-{shard}.lock','w')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
    if Path(f'loc-{shard}.jsonl').exists() and len(Path(f'loc-{shard}.jsonl').read_text().splitlines())==300//total:return
    llm=Llama(model_path='model.gguf',n_threads=threads,n_threads_batch=threads,n_ctx=2048,n_batch=512,n_gpu_layers=0,verbose=False,seed=20261223)
    output=Path(f'loc-{shard}.jsonl')
    done={(r['bank'],r['i']) for r in map(json.loads,output.read_text().splitlines())} if output.exists() else set()
    for pos,(d,r,lines) in enumerate(x for x in dataset() if x[0]['test']):
        if pos%total!=shard or (d['bank'],d['i']) in done:continue
        start=time.time()
        def prompt(inds):
            return ('<|im_start|>system\nAnswer the question from the dated conversation excerpts. Give just the shortest correct answer, with no explanation. For multiple answers, separate them with commas. Use absolute dates for time questions. If the answer is unknown, reply Unknown.<|im_end|>\n<|im_start|>user\n'+'\n'.join(lines[j] for j in inds)+'\nQuestion: '+r['question']+'<|im_end|>\n<|im_start|>assistant\n')
        cache={}
        d['pred']={}
        for arm,sel in d['ids'].items():
            x=prompt(sel)
            if x not in cache:
                ans=llm(x,temperature=0.,max_tokens=32,stop=['<|im_end|>','\n'])
                out=ans['choices'][0]['text'].strip()
                score=ev['eval_question_answering']([dict(r,prediction=out)])[0][0]
                cache[x]=dict(prompt=sha(x),answer=sha(ev['normalize_answer'](out)),f1=float(score),end=ans['choices'][0]['finish_reason'],tokens=ans['usage']['completion_tokens'],empty=not bool(out))
            d['pred'][arm]=cache[x]
        with output.open('a') as f:f.write(json.dumps(d)+'\n')
        print(pos,d['bank'],d['i'],len(cache),round(time.time()-start,2),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:generate()
    else:
        records=[d for d,_,_ in dataset()]
        Path('retrieval.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in records))
        print(len(records),sum(d['test'] for d in records),sum(len(set(tuple(x) for x in d['ids'].values())) for d in records if d['test']))

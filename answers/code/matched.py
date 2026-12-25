"""Evidence reward control on the same ten independent 30-query deployments. Only sampled questions read or change memory."""
from loco import *
from llama_cpp import Llama
from collections import defaultdict
def run(s):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('-1','')
    # Scores are memoized only for the exact same question, ordered IDs and complete prompt hash.
    # Never load unscored future answers into state or the model input.
    cached={}
    for file in sorted(Path().glob('cold-*.jsonl'))+sorted(Path().glob('reward-*.jsonl')):
        for line in file.read_text().splitlines():
            if not line.endswith('}'):continue
            row=json.loads(line)
            for a,v in row['pred'].items():cached[row['bank'],row['i'],v['prompt']]=v
    model=Llama(model_path='model.gguf',n_threads=4,n_threads_batch=4,n_ctx=2048,n_batch=512,n_gpu_layers=0,verbose=False,seed=20261223)
    b=json.loads(Path('data/banks.json').read_text())[s]
    name=b['name']
    dest=Path(f'matched-{s}.jsonl')
    done=[json.loads(line) for line in dest.read_text().splitlines()] if dest.exists() else []
    cfg=K['RLConfig'](epsilon=0.,topk=3)
    select=K['ValueAwareSelector'](cfg)
    def build():
        ledger=tr['Ledger']()
        stub=SimpleNamespace(mem_cubes={'sim':SimpleNamespace(text_mem=ledger)})
        return ledger,K['QValueUpdater'](stub,'sim',cfg,default_cube_id='sim')
    states={mode:[build(),build(),build()] for mode in ['matched']}
    tasks=[v for v in dataset() if v[0]['bank']==name and v[0]['test']]
    assert len(tasks)==30
    for pos,(d,r,lines) in enumerate(tasks):
        tic=time.time()
        i=d['i']
        if pos<len(done):
            assert done[pos]['i']==i
            for v in done[pos]['pred'].values():cached[name,i,v['prompt']]=v
        ids=b['ids'][i][:5]
        def pick(state,k):
            choices=[dict(memory_id=j,similarity=sim,metadata=state[0].get(j).metadata) for j,sim in zip(ids,b['scores'][i][:5])]
            return sorted(select.select(choices,k)['actions'])
        def update(state,chosen,reward):
            for j in sorted(chosen):state[1].update(j,reward)
        def answer(inds):
            x=('<|im_start|>system\nAnswer the question from the dated conversation excerpts. Give just the shortest correct answer, with no explanation. For multiple answers, separate them with commas. Use absolute dates for time questions. If the answer is unknown, reply Unknown.<|im_end|>\n<|im_start|>user\n'+'\n'.join(lines[j] for j in inds)+'\nQuestion: '+r['question']+'<|im_end|>\n<|im_start|>assistant\n')
            key=name,i,sha(x)
            if key not in cached:
                model.reset()
                ans=model(x,temperature=0.,max_tokens=32,stop=['<|im_end|>','\n'])
                out=ans['choices'][0]['text'].strip()
                score=ev['eval_question_answering']([dict(r,prediction=out)])[0][0]
                cached[key]=dict(prompt=sha(x),answer=sha(ev['normalize_answer'](out)),f1=float(score),end=ans['choices'][0]['finish_reason'],tokens=ans['usage']['completion_tokens'],empty=not bool(out))
            return cached[key]
        res=dict(bank=name,i=i,category=d['category'],pred={},ids={})
        for mode,(logger,own,shared) in states.items():
            picks=dict(source=pick(logger,5),shadow=pick(logger,3),own=pick(own,3),restricted=pick(shared,3),static=sorted(ids[:3]))
            assert picks['source']==sorted(ids)
            if pos==0:assert picks['shadow']==picks['own']==picks['restricted']==picks['static']
            res['ids'].update({mode+'_'+a:v for a,v in picks.items()})
            scores={a:answer(sel) for a,sel in picks.items()}
            res['pred'].update({mode+'_'+a:v for a,v in scores.items()})
            def reward(arm):return 1. if set(picks[arm])&set(d['gold']) else -1.
            wide=reward('source')
            update(logger,picks['source'],wide)
            update(shared,set(picks['restricted'])&set(picks['source']),wide)
            update(own,picks['own'],reward('own'))
        if pos<len(done):
            assert res==done[pos]
        else:
            with dest.open('a') as f:f.write(json.dumps(res)+'\n')
            print(name,pos,i,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]))

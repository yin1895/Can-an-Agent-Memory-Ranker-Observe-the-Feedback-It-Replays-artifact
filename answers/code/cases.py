"""Cold rerun for two selected examples, chosen to illustrate opposite directions."""
from loco import *
from summarize import read
from llama_cpp import Llama
assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('-1','')
llm=Llama(model_path='model.gguf',n_threads=4,n_threads_batch=4,n_ctx=2048,n_batch=512,n_gpu_layers=0,verbose=False,seed=20261223)
recs={(r['bank'],r['i']):r for r in read('cold-*.jsonl')}
for d,r,lines in dataset():
    key=d['bank'],d['i']
    if key not in [('conv-44',61),('conv-43',122)]:continue
    print(*key,r['question'],r['answer'],d['gold'])
    for a in ('shadow','static' if key[0]=='conv-44' else 'own'):
        inds=d['ids'][a]
        x=('<|im_start|>system\nAnswer the question from the dated conversation excerpts. Give just the shortest correct answer, with no explanation. For multiple answers, separate them with commas. Use absolute dates for time questions. If the answer is unknown, reply Unknown.<|im_end|>\n<|im_start|>user\n'+'\n'.join(lines[j] for j in inds)+'\nQuestion: '+r['question']+'<|im_end|>\n<|im_start|>assistant\n')
        prior=recs[key]['pred'][a]
        assert sha(x)==prior['prompt']
        llm.reset()
        raw=llm(x,temperature=0.,max_tokens=32,stop=['<|im_end|>','\n'])
        ans=raw['choices'][0]['text'].strip()
        assert sha(ev['normalize_answer'](ans))==prior['answer']
        f=ev['eval_question_answering']([dict(r,prediction=ans)])[0][0]
        assert f==prior['f1']
        print(a,inds,ans,f)

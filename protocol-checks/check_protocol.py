"""Check two public evaluation code paths without invoking any model.
Use Python 3.11. Optional argument points at a local directory containing
exp/ and ace/ checkouts, otherwise pinned source files are read from GitHub.
This is a controlled counterexample, never a re-score of the original papers.
"""
import ast, json, random, sys, hashlib, urllib.request
from pathlib import Path
from types import SimpleNamespace as NS
from functools import partial
from typing import Dict, List
from contextlib import redirect_stdout
from io import StringIO
PINS = {
  "exp": [
    "LeapLabTHU/ExpeL",
    "e41ec9a24823e7b560c561ab191441b56d9bcefc",
    {
      "agent/expel.py": "7db4e1be3c16dfca589eb2e194cfb4604be224dab32a04f7f03c4529b1dfcf74",
      "agent/react.py": "a0b8f6c2652bedfaa1442cafd0f22f8f6e050b5daf3355041df532d9a8adb552",
      "utils.py": "5b7ee915b8f4aa53c6f4162a19834a663030b679178001c86129afb05211a82b",
      "eval.py": "c6aa51d72d09e011666ea66baf2f5538eb71dda0dabfdc18d6278220cc3c5449",
      "insight_extraction.py": "3f6851932d6031ac43353e6428412069d6df53c3ecb08fcfb681c0dd8de10f3e"
    }
  ],
  "ace": [
    "ace-agent/ace",
    "82709de050e1db6e6ef2f07bcb0393560b94992a",
    {
      "ace/ace.py": "70f7af3ff9088498afa8d6939c5e142cd8b0046179516ee336c57586b92ec914",
      "ace/core/reflector.py": "fe5ae8fb006fd16fdef7b8e7ad38dc746195a4bf0a366a82e69c473c9982b811",
      "ace/prompts/reflector.py": "72b343ce2781531dac2fd765543410b6abfc4817c39078dd4f83187c4d217e9c",
      "eval/finance/data_processor.py": "ba20c128d6deefb63d8246d5e300bc07a26e9bb1e0170734fb9b193eb41a4621"
    }
  ]
}
from functools import lru_cache
import time


@lru_cache(maxsize=None)
def source(key):
    folder,name=key.split('/',1)
    repo,sha,digests=PINS[folder]
    if len(sys.argv)>1:
        data=(Path(sys.argv[1])/key).read_bytes()
    else:
        url='https://raw.githubusercontent.com/'+repo+'/'+sha+'/'+name
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=20) as response:
                    data=response.read()
                break
            except OSError:
                if attempt==2:raise
                time.sleep(2**attempt)
    if hashlib.sha256(data).hexdigest()!=digests[name]:
        raise ValueError('Source hash mismatch for '+key)
    return data.decode('utf-8')


def load(key):
    return ast.parse(source(key))


def selected(path,names,ns):
    for node in load(path).body:
        if isinstance(node,ast.ClassDef):
            node.body=[n for n in node.body if getattr(n,'name',None) in names]
            if not node.body: continue
            node.bases=[]
        elif getattr(node,'name','') not in names:continue
        exec('from __future__ import annotations\n'+ast.unparse(node),ns)
def const(path,tag):
    return next(ast.literal_eval(n.value) for n in ast.walk(load(path)) if isinstance(n,ast.Assign)
                and isinstance(n.targets[0],ast.Name) and n.targets[0].id==tag)
def expel():
    # Same four eligible-format items; all pass the token budget. Request three
    # examples to make selection independent of search ordering in the initial run.
    class Index:
        @staticmethod
        def from_documents(docs,emb):
            return NS(similarity_search=lambda q,k:docs[:k])
    ns=dict(globals(),FAISS=Index,Document=NS,Trajectory=lambda **kw:NS(steps=['x'],thoughts=[],actions=[],**kw))
    selected('exp/utils.py',{'get_env_name_from_task','get_split_eval_idx_list'},ns)
    selected('exp/agent/react.py',{'load_checkpoint'},ns)
    selected('exp/agent/expel.py',{'setup_vectorstore','update_dynamic_prompt_components'},ns)
    tasks=['task'+str(i) for i in range(4)]
    hist={t:[NS(trajectory='success_'+t,task=t,reflections=[])] for t in tasks}
    checkpoint=dict(task2idx={t:i for i,t in enumerate(tasks)},tasks=[dict(env_name='hotpotqa') for t in tasks],
                    benchmark_name='hotpotqa',succeeded_trial_history=hist,failed_trial_history={t:[] for t in tasks})
    random.seed(4)
    heldout,train=ns['get_split_eval_idx_list'](checkpoint,2)
    assert all('succeeded_trial_history' not in const('exp/'+f,'no_load_list') for f in ('eval.py','insight_extraction.py'))
    def test(restrict):
        obj=ns['ExpelAgent']()
        ns['ReactAgent'].load_checkpoint(obj,checkpoint,no_load_list=const('exp/eval.py','no_load_list'))
        if restrict:
            obj.succeeded_trial_history={t:r for t,r in hist.items() if checkpoint['task2idx'][t] in train}
        obj.__dict__.update(task=tasks[heldout[0]],all_fewshots=[],training=False,reranker='none',fewshot_strategy='task_similarity',
            remove_task_suffix=lambda x:x,identifier=lambda x:'observation',message_splitter=lambda s:[s],message_step_splitter=lambda *a:None,
            step_stripper=lambda t,step_type:t,token_counter=len,env=NS(env_name='hotpotqa'),num_fewshots=3,
            max_fewshot_tokens=1024,buffer_retrieve_ratio=20,embedder=None,testing=False,reflections=[],
            prompt_history=[NS(content='original')],log_history=lambda **kw:'text',fewshots=['original'])
        obj.update_dynamic_prompt_components()
        content=obj.prompt_history[0].content
        return [i for i,t in enumerate(tasks) if 'success_'+t in content]
    initial,clean=test(False),test(True)
    assert heldout[0] not in initial and heldout[1] in initial and set(clean)==set(train)
    return dict(current=heldout[0],evaluation=heldout,training=train,original_prompt_ids=initial,filtered_prompt_ids=clean)
def ace():
    prompts=[]
    def call(client,provider,model,prompt,**kw):
        prompts.append(prompt)
        return '{"bullet_tags":[]}',{}
    ns=dict(globals(),timed_llm_call=call,log_bullet_usage=lambda *a,**k:None,
            get_playbook_stats=lambda p:{},extract_playbook_bullets=lambda *a:'empty',
            extract_answer=lambda x:x,count_tokens=len,
            REFLECTOR_PROMPT_NO_GT=const('ace/ace/prompts/reflector.py','REFLECTOR_PROMPT_NO_GT'))
    selected('ace/ace/ace.py',{'_train_single_sample'},ns)
    selected('ace/ace/core/reflector.py',{'reflect','_extract_bullet_tags'},ns)
    selected('ace/eval/finance/data_processor.py',{'_formula_answer_is_correct','answer_is_correct'},ns)
    r=ns['Reflector']()
    r.__dict__.update(api_client=None,api_provider=None,model=None,max_tokens=100)
    a=ns['ACE']()
    a.__dict__.update(generator=NS(generate=lambda **kw:('812345',[],{})),reflector=r,playbook='',next_global_id=0,
                      use_bulletpoint_analyzer=False,curator=NS(curate=lambda **kw:('',0,[],{})))
    d=ns['DataProcessor']()
    d.task_name='formula'
    cfg=dict(max_num_rounds=3,curator_frequency=1,token_budget=1000,use_json_mode=True,no_ground_truth=True)
    def run(label):
        prompts.clear()
        with redirect_stdout(StringIO()):
            a._train_single_sample(dict(question='same input',context='fixed',target=label),d,'test',1,1,None,None,cfg,1)
        assert all('912345' not in p for p in prompts)
        return [p.split('**Environment Feedback:**')[1].strip().splitlines()[0] for p in prompts]
    same,other=run('812345'),run('912345')
    assert len(same)==1 and len(other)==3 and same[0]!=other[0]
    return dict(same_prediction_correct_label=same,same_prediction_incorrect_label=other)
if __name__=='__main__':
    print(json.dumps({'ExpeL':expel(),'ACE':ace()},indent=2))

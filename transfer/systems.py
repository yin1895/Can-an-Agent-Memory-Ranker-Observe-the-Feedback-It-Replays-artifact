"""Run a live retriever with a deterministic clock and MemRL's reviewed kernels.
QA evidence is used for the score and, in MemRL only, the post-decision reward.
"""
import datetime as dt, json, csv, random, hashlib, inspect
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import langchain_classic.retrievers.time_weighted_retriever as tw
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

class Bank(VectorStore):
    """Read-only exact top 100 from the deterministic encoder. IDs index the bank."""
    def __init__(self,b):
        self.b=b
        self.docs=[Document(page_content=str(i),metadata={"buffer_idx":i}) for i in range(b["n"])]
    def similarity_search_with_relevance_scores(self,query,*,k,**kw):
        i=int(query)
        assert k==100
        return [(self.docs[j],(1.+s)*.5) for j,s in zip(self.b["ids"][i],self.b["scores"][i])]
    def similarity_search(self,*args,**kw): raise NotImplementedError
    @classmethod
    def from_texts(cls,*args,**kw): raise NotImplementedError

class Clock(dt.datetime):
    tick=dt.datetime(2000,1,1)
    @classmethod
    def now(cls,tz=None):return cls.tick

def score(row,label,pred,gold,ref):
    hits=pred & gold
    row[label]+=len(hits)
    row[label+"_sets"]+=int(pred!=ref)
    row[label+"_lost"]+=len((ref & gold)-hits)
    row[label+"_gained"]+=len(hits-ref)
    row[label+"_tied"]+=int(pred!=ref and len(hits)==len(gold&ref))

def init(row,ref,gold):
    row["questions"]+=1
    row["labels"]+=len(gold)
    row["reference"]+=len(ref&gold)

def time_run(b,order,width,minutes,decay,target=3):
    store=Bank(b)
    epoch=dt.datetime(2000,1,1)
    def build(k):
        docs=[Document(page_content=str(i),metadata=dict(buffer_idx=i,last_accessed_at=epoch)) for i in range(b["n"])]
        return tw.TimeWeightedVectorStoreRetriever(vectorstore=store,memory_stream=docs,k=k,decay_rate=decay)
    logger,actual,shared=build(width),build(target),build(target)
    def invoke(r,q,k):
        r.k=k
        return {d.metadata["buffer_idx"] for d in r.invoke(str(q))}
    result=Counter()
    trace=[]
    def state(r,i):
        return r.memory_stream[i].metadata["last_accessed_at"]
    # Scope the clock override to the retriever module. Leave ranking and writes intact.
    with patch.object(tw,"datetime",SimpleNamespace(datetime=Clock)):
        for step,q in enumerate(order,1):
            Clock.tick=epoch+dt.timedelta(minutes=minutes*step)
            gold=set(b["y"][q])
            def shadow(r):
                # Same physical store, restored immediately after the target read.
                before=[d.metadata["last_accessed_at"] for d in r.memory_stream]
                selection=invoke(r,q,target)
                for i in selection:
                    assert state(r,i)==Clock.tick
                    r.memory_stream[i].metadata["last_accessed_at"]=before[i]
                return selection
            ref=shadow(logger)
            logged=invoke(logger,q,width)
            local=invoke(actual,q,target)
            common=shadow(shared)
            for i in common & logged:shared.memory_stream[i].metadata["last_accessed_at"]=Clock.tick
            assert all(state(logger,i)==Clock.tick for i in logged)
            assert all(state(actual,i)==Clock.tick for i in local)
            init(result,ref,gold)
            for label,pred in [("live",local),("logged",common),("static",set(b["ids"][q][:target]))]:
                score(result,label,pred,gold,ref)
            result["outside"]+=len(logged-ref)
            result["unlogged"]+=len(ref-logged)
            trace.append([q,sorted(logged),sorted(ref),sorted(local),sorted(common)])
            if width==target:assert ref==local==common==logged
            if decay==0:assert ref==local==common
    return result,trace

def kernel():
    # Same verified MemRL definitions as the original artifact, without importing MemOS.
    raw=Path("data/value_driven.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="994a27154e78bdfdad07018b795c22c68e26ad30a41c67da7276c75cd85f563b"
    v=raw.decode().splitlines(True)
    ns={}
    exec(compile("".join(v[14:20]+v[24:220]),"MemRL:pinned","exec"),ns)
    return ns
class Ledger:
    def __init__(self):self.items={}
    def get(self,key):return self.items.setdefault(key,SimpleNamespace(metadata={},memory=""))
    def update(self,key,data):self.items[key].metadata=data["metadata"]
def mem_run(b,order,width,target=3,cap=5):
    ns=KERNEL
    cfg=ns["RLConfig"](epsilon=0.,topk=target)
    choose=ns["ValueAwareSelector"](cfg)
    def build():
        mem=Ledger()
        stub=SimpleNamespace(mem_cubes={"sim":SimpleNamespace(text_mem=mem)})
        return mem,ns["QValueUpdater"](stub,"sim",cfg,default_cube_id="sim")
    logger,live,share=build(),build(),build()
    res=Counter()
    for q in order:
        gold=set(b["y"][q])
        def select(engine,k):
            rows=[dict(memory_id=x,similarity=s,metadata=engine[0].get(x).metadata)
                  for x,s in zip(b["ids"][q][:cap],b["scores"][q][:cap])]
            return set(choose.select(rows,k)["actions"])
        def update(engine,items,hits):
            reward=cfg.success_reward if hits else cfg.failure_reward
            for x in sorted(items):engine[1].update(x,reward)
        ref=select(logger,target)
        source=select(logger,width)
        local=select(live,target)
        restricted=select(share,target)
        assert ref<=source
        init(res,ref,gold)
        res["outside"]+=len(source-ref)
        res["reference_success"]+=bool(ref&gold)
        res["source_success"]+=bool(source&gold)
        for label,pred in [("live",local),("logged",restricted),("static",set(b["ids"][q][:target]))]:
            score(res,label,pred,gold,ref)
            res[label+"_success"]+=bool(pred&gold)
        update(logger,source,source&gold)
        update(share,restricted&source,source&gold)
        update(live,local,local&gold)
        if width==target:assert ref==local==restricted
    return res

def sequence(b,seed):
    idx=list(range(len(b["y"])))
    if seed:random.Random(str(seed)+":"+b["name"]).shuffle(idx)
    return idx

def emit(name,rows):
    with (Path("out")/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader(); w.writerows(rows)

if __name__=="__main__":
    assert hashlib.sha256(Path(tw.__file__).read_bytes()).hexdigest()=="a2a4f0960423f788424212df4c1b62929452b69f55b4c9f6d12ac96aade7d6f6"
    KERNEL=kernel()
    banks=json.loads(Path("data/banks.json").read_text())
    times=[];mems=[];traces={}
    for seed in range(6):
        for w,m,d in ([(4,60,0.01)] if seed else [(4,60,0.01),(3,60,0.01),(4,60,0.),(8,60,0.01),(4,1,0.01),(4,1440,0.01)]):
            total=Counter()
            for b in banks:
                res,t=time_run(b,sequence(b,seed),w,m,d)
                times.append(dict(bank=b["name"],permutation=seed,width=w,minutes=m,decay=d,**res));total.update(res)
                if d and not seed:
                    traces[b["name"]+":"+str(w)+":"+str(m)]=t
            print("Time",seed,w,m,d,dict(total),flush=True)
            emit("time.csv",times)
            Path("data/traces.json").write_text(json.dumps(traces))
        for w in ([5] if seed else [5,3,4]):
            total=Counter()
            for b in banks:
                res=mem_run(b,sequence(b,seed),w)
                mems.append(dict(bank=b["name"],permutation=seed,width=w,**res));total.update(res)
            print("Mem",seed,w,dict(total),flush=True)
            emit("utility.csv",mems)

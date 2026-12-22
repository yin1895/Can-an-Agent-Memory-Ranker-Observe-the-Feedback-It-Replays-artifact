"""Replay two MemRL decision paths on the *same* observed slates. No CUDA or model downloads.
The optional upstream cross-check loads only reviewed definitions at a pinned, hash-checked revision.
Raw trace text is never executed, imported or passed to the upstream code.
"""
from pathlib import Path
from types import SimpleNamespace as NS
from collections import Counter,defaultdict
from statistics import fmean,pstdev
import math,random,sys,json,heapq,logging,hashlib,inspect
from rank import score,load
from evaluate import emit,clustered

REV="c1b322ca43de36ddf64c6712f89d0095bfc35ce0"
HASH={"value_driven":"994a27154e78bdfdad07018b795c22c68e26ad30a41c67da7276c75cd85f563b",
      "memory_service":"252ad7b09d1a53f9e6d6dc925b9b85b9bff1d9cc1bb4ea184dad8de890e363c3"}

def lines(name):
    import requests
    f=Path("mrl-"+name+".txt")
    if not f.exists():
        u=f"https://raw.githubusercontent.com/MemTensor/MemRL/{REV}/memrl/service/{name}.py"
        z=requests.get(u,timeout=60)
        z.raise_for_status()
        f.write_bytes(z.content)
    raw=f.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASH[name]:raise ValueError("upstream file changed")
    return raw.decode("utf8").splitlines(keepends=True)

class Ledger:
    def __init__(self):self.items={}
    def get(self,key):return self.items.setdefault(key,NS(metadata={},memory=""))
    def update(self,key,data):self.items[key].metadata=data["metadata"]

def upstream():
    import statistics
    v=lines("value_driven"); m=lines("memory_service")
    # The definitions are identical to the pinned repo. MOS storage, provider
    # and retry plumbing are local fixtures. Avoid importing the MemOS stack.
    header="".join(v[14:20])
    definitions="".join(v[24:220])
    code=header+"\n"+definitions+"\nclass LocalQuery:\n"+"".join(m[1238:1506])
    namespace=dict(math=math,statistics=statistics,logger=logging.getLogger("replay"),
                   extract_task_id=lambda x:None,get_embedding_with_retry=lambda fn,x:fn(x))
    exec(compile(code,"MemRL-pinned-fragment","exec"),namespace)
    return namespace

def reference(S,upstream_ns,kind,k,signed,epsilon,threshold,seed,cap=None,params=(.31,.10,-.8)):
    """Use a numeric key for every (repo, fact), with a fresh per-slate cosine input."""
    g=upstream_ns
    rng=g['random']
    rng.seed(seed)
    cfg=g['RLConfig'](topk=k,alpha=.3,epsilon=epsilon,gamma=0.,q_init_pos=0.,recency_boost=0.)
    cfg.q_min_threshold=params[2]
    store=Ledger()
    ctl=NS(mem_cubes={"sim":NS(text_mem=store)})
    up=g["QValueUpdater"](ctl,"local",cfg,default_cube_id="sim")
    chooser=g["ValueAwareSelector"](cfg)
    obj=g["LocalQuery"]()
    obj.rl_config=cfg
    obj.embedding_provider=NS(embed=lambda xs:[[1.,0.] for _ in xs])
    obj.weight_sim=.5;obj.weight_q=.5;obj.sim_norm_mean=params[0];obj.sim_norm_std=params[1]
    obj.use_z_score_normalization=True;obj.dedup_by_task_id=False
    uid={};q=[]
    for j,s in enumerate(S):
        while q and q[0][0]<s["start"]:
            _,_,_,_,key,z=heapq.heappop(q);up.update(key,float(z))
        keys=[uid.setdefault((s['repo'],it["fact"]),len(uid)+1) for it in s["items"]]
        sim=s["scores"]["dense"]
        if kind=='utility':
            C=[dict(memory_id=x,similarity=a,metadata=store.get(x).metadata) for x,a in zip(keys,sim) if a>=threshold]
            picked=chooser.select(C,k)["actions"]
        else:
            # [1,0] and [cos,sin] give precisely the recorded cosine, without raw prompt copies.
            obj.dict_memory={x:[x] for x in keys}
            obj.query_embeddings={x:[a,math.sqrt(max(0.,1.-a*a))] for x,a in zip(keys,sim)}
            obj._q_cache={x:store.get(x).metadata.get("q_value",0.) for x in keys}
            obj._mem_cache={x:store.get(x) for x in keys}
            got=obj.retrieve_query("local",k=cap or len(keys),threshold=threshold)
            picked=(got[0] if isinstance(got,tuple) else got)["actions"]
        chosen={i for i,x in enumerate(keys) if x in picked}
        full=yield chosen
        if s["finish"] is None:continue
        for i,it in enumerate(s["items"]):
            if not full and i not in chosen:continue
            for vi,v in enumerate(it["votes"]):
                if v['sign']==1 or signed:heapq.heappush(q,(s["finish"],j,i,vi,keys[i],v["sign"]))

def decision(scores,qs,kind,k,rng,epsilon,threshold,cap=None,params=(.31,.10,-.8)):
    center,width,floor=params
    pairs=[(i,q,scores[i]) for i,q in enumerate(qs) if scores[i]>=threshold]
    if cap is not None:
        assert kind=="hybrid"
        pairs=sorted(pairs,key=lambda r:r[2],reverse=True)[:cap]
    if not pairs:return set()
    if kind=="utility":
        action=sorted([r for r in pairs if r[1]>=floor],key=lambda r:(r[1],r[2]),reverse=True)
    else:
        qs=[p[1] for p in pairs]
        avg=fmean(qs);dev=pstdev(qs) if len(qs)>1 else 1.
        if dev<=1e-9:dev=1.
        def val(r):return .5*((r[2]-center)/width)+.5*max(-3.,min(3.,(r[1]-avg)/dev)),r[2]
        action=sorted([r for r in pairs if r[1]>=floor],key=val,reverse=True)
    if not action:return set()
    if rng.random()<epsilon:action=rng.sample(action,min(len(action),k))
    return {r[0] for r in action[:k]}

def simulate(S,kind,k,signed,epsilon,threshold,seed,full,reference_ns=None,cap=None,params=(.31,.10,-.8)):
    official=reference(S,reference_ns,kind,k,signed,epsilon,threshold,seed,cap,params) if reference_ns else None
    rng=random.Random(seed);q=[];state=defaultdict(float);out=[];c=0
    for j,s in enumerate(S):
        while q and q[0][0]<s["start"]:
            _,_,_,_,key,z=heapq.heappop(q)
            state[key]=.7*state[key]+.3*z
        keys=[(s["repo"],it["fact"]) for it in s["items"]]
        selected=decision(s["scores"]["dense"],[state[key] for key in keys],kind,k,rng,epsilon,threshold,cap,params)
        if official:
            ref=next(official) if j==0 else official.send(full)
            if selected!=ref:raise AssertionError((kind,j,selected,ref))
        out.append(selected)
        if s["finish"] is None:continue
        for i,it in enumerate(s["items"]):
            if not full and i not in selected:continue
            for vi,v in enumerate(it["votes"]):
                if v["sign"]==1 or signed:
                    heapq.heappush(q,(s["finish"],j,i,vi,keys[i],v["sign"]))
    return out

def rows(S,reference_ns=None):
    for kind in ("utility","hybrid"):
        for k,signed,eps,thr in ((3,False,0.,-1.),(5,False,0.,-1.),(3,True,0.,-1.),
                 (5,True,0.,-1.),(5,True,.1,-1.),(5,True,.1,.38)):
            trials=range(5) if eps else range(1)
            events=defaultdict(list)
            for n in trials:
                # Seed 0 checked against upstream, all seeds use the same adapter.
                F,C=[simulate(S,kind,k,signed,eps,thr,4400+n,h,reference_ns if n==0 else None) for h in (True,False)]
                for s,a,b in zip(S,F,C):
                    if s['n']<5:continue
                    r=s["repo"];sid=s['sid']
                    events[r,sid,0,0,0].append((int(a!=b),int(a!=b)))
                    for i,it in enumerate(s['items']):
                        for j,v in enumerate(it['votes']):
                            events[r,sid,i,j,v['sign']].append((i in a,i in b))
            for sign in (1,-1,0):
                items=[(repo,fmean(f for f,c in V),fmean(c for f,c in V)) for (repo,_,_,_,z),V in events.items() if z==sign]
                gap=[(r,f-c if sign else f) for r,f,c in items]
                yield dict(selector=kind,k=k,signed=int(signed),epsilon=eps,threshold=thr,seeds=len(trials),
                     metric="list_difference" if sign==0 else ("pos" if sign==1 else "neg"),
                     full=fmean(a for _,a,b in items) if sign else "",
                     closed=fmean(b for _,a,b in items) if sign else "",**clustered(gap))

def run(folder,S,check=False):
    data=list(rows(S,upstream() if check else None))
    emit(folder,"memrl",data)
    print("MemRL",len(S),"reference" if check else "compact",len(data),flush=True)
    for r in data:
        if r['metric']=='pos':print(r['selector'],r['k'],r['signed'],r['epsilon'],r['threshold'],*(round(r[z],3) for z in ['full','closed','micro','lo','hi']))
if __name__=="__main__":
    for part in sys.argv[1:]:run("results7/"+part,score(*load(part)),check=True)

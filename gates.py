"""Matched-cost alert frontiers with time-respecting, issue-time and event-time controls.
The label is occurrence of a recorded vote. No semantic correctness labels are inferred.
"""
import os,sys,json,math
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
from collections import defaultdict
import numpy as np
from rank import load,score,area,tokenize
from evaluate import emit,clustered
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

INF=10**12

def examples(S,mode="static",with_position=True):
    rows=[]; labels=[]; ids=[]; times=[]; voteids=[]; signs=[]; repos=[]; origins=[]; ends=[]
    item_id=0
    for s in S:
        if s["n"]<5:continue
        q=set(tokenize(s['query'])) if isinstance(s['query'],str) else None
        for i,it in enumerate(s["items"]):
            scores=s["scores"];ranks=s["ranks"]
            if q is None:
                nq,nwords,nref,nloc,nlines,common=it["shape"]
            else:
                words=set(tokenize(it['fact']))
                loc=it["spans"]
                nq,nwords,nref,nloc,nlines,common=len(q),len(words),len(it["ref"]),len(loc),sum(b-a+1 for _,a,b in loc),len(q&words)
            ts=it["events"]
            path,line,edit=[min(ts[z],default=INF) for z in ("path","line","edit")]
            points={"static":[-1],"file":[-1,path,edit],"line":[-1,path,line,edit]}[mode]
            def log(x):return math.log1p(max(0,x))
            x=[s["n"],log(nq),log(nwords),log(nref),nloc,
               log(nlines),float(s["mode"]=="late"),
               common/max(1,nwords),common/max(1,nq),int(s["pr"] is not None),
               int(it['written']),int(it["same_pr"]),log(it['history']),scores["dense"][i],
               log(scores["bm25"][i]),scores["net"][i],scores["decay"][i],scores["path_query"][i]]
            for key in ("up","recent","bm25","dense","rrf_dense_bm","rrf_no_pos"):
                x.extend([area(ranks[key][i],s["n"]),int(ranks[key][i][0]==0)])
            if with_position:
                x.extend([i,1/(1+i),area(ranks['rrf_all'][i],s["n"]),area(ranks['display'][i],s["n"])])
            origins.append((s,i,path,line,edit))
            for v in it["votes"]:
                voteids.append(item_id);ends.append(v["t"]);signs.append(v["sign"]);repos.append(s["repo"])
            for t in sorted(set(points)-{INF}):
                features=[]
                if mode!="static":features.extend([int(t>=path),int(t>=edit)])
                if mode=="line":features.append(int(t>=line))
                rows.append(x+features)
                labels.append([int(any(v["t"]>t and v["sign"]==z for v in it["votes"])) for z in (1,-1)])
                ids.append(item_id);times.append(t)
            item_id+=1
    return dict(X=np.asarray(rows,float),Y=np.asarray(labels,int),ids=np.asarray(ids,int),
                times=np.asarray(times,int),vid=np.asarray(voteids,int),dead=np.asarray(ends,int),
                sign=np.asarray(signs,int),repo=repos,origin=origins,items=item_id,
                sessions=sum(s["n"]>=5 for s in S))

def learn(train,test,alg):
    predictions=[]
    for k in (0,1):
        if alg=="logistic":
            model=make_pipeline(StandardScaler(),LogisticRegression(C=0.25,max_iter=400,random_state=42))
        else:
            model=HistGradientBoostingClassifier(max_iter=60,learning_rate=.065,max_leaf_nodes=7,
                min_samples_leaf=45,l2_regularization=3,early_stopping=False,random_state=42)
        y=train['Y'][:,k]
        model.fit(train["X"],y)
        prob=model.predict_proba(test["X"])[:,1]
        predictions.append(prob/max(y.mean(),1e-9))
    return predictions

def temporal(test,p):
    """No lookahead. Full path max gives cost; max strictly before each vote gives coverage."""
    agg=np.full(test["items"],-np.inf)
    np.maximum.at(agg,test["ids"],p)
    starts=np.searchsorted(test["ids"],test["vid"],side="left")
    stops=np.searchsorted(test["ids"],test["vid"],side="right")
    seen=np.asarray([max(p[a:b][test["times"][a:b]<t],default=-np.inf) for a,b,t in zip(starts,stops,test["dead"])])
    return agg,seen

def prefix(test,policy):
    z=np.array([-s["ranks"][policy][i][0]-(s["ranks"][policy][i][1]-1)/2 for s,i,_,_,_ in test['origin']])
    return z,z[test['vid']]

def fixed(test,rule):
    def match(s,i,path,line,edit):
        bm=s["ranks"]["bm25"][i][0]
        if rule=="view":return path
        if rule=="edit":return edit
        if rule=="line":return line
        if rule=="view_or_edit":return min(path,edit)
        if rule=="line_or_edit":return min(line,edit)
        if rule=="file_bm3":return min(path,edit) if bm<3 else INF
        if rule=="line_bm3":return min(line,edit) if bm<3 else INF
        if rule=="named":return -1 if s['scores']['path_query'][i] else INF
        raise KeyError(rule)
    times=np.array([match(*args) for args in test["origin"]])
    return (times<INF).astype(float),(times[test["vid"]]<test["dead"]).astype(float)

def at_cost(a,b,count):
    # Randomize between two global threshold policies, not between rows after seeing labels.
    if count<=0:return np.zeros(len(b))
    if count>=len(a):return np.isfinite(b).astype(float)
    ix=int(math.ceil(count))-1
    pivot=-np.partition(-a,ix)[ix]
    beta=(count-int((a>pivot).sum()))/int((a==pivot).sum())
    assert -1e-8<=beta<=1+1e-8
    return (b>pivot).astype(float)+beta*(b==pivot)

def estimate(part,trainS=None,testS=None,folder=None):
    if part=="pilot":raise ValueError("Scoring must use unseen repositories")
    if trainS is None:trainS=score(*load('pilot'))
    if testS is None:testS=score(*load(part))
    if part!="pilot":assert not ({s['repo'] for s in trainS}&{s['repo'] for s in testS})
    base=examples(testS)
    rates={};events={}
    for mode in ("static","file","line"):
        for position in (True,False):
            train=examples(trainS,mode,position)
            test=examples(testS,mode,position)
            assert np.array_equal(base["vid"],test["vid"])
            for alg in (["logistic","gbt"] if mode=="static" else ["gbt"]):
                key=mode+"_"+alg+("" if position else "_blind")
                up,dn=learn(train,test,alg)
                rates[key]=temporal(test,up+dn)
                if position:
                    for suffix,p in (("pos",up),("neg",dn)):
                        rates[key+"_"+suffix]=temporal(test,p)
    for pol in ("rrf_all","rrf_no_pos","bm25","display","up","dense","path_then_bm"):
        rates["level_"+pol]=prefix(base,pol)
    for rule in ("view","edit","line","view_or_edit","line_or_edit","file_bm3","line_bm3","named"):
        a,b=fixed(base,rule);cnt=int(a.sum())
        events[rule]=(cnt,b)
    output=[];comparisons=[]
    settings={f"{k:g}":base["sessions"]*k for k in [.05,.10,.20,.25,.3,.4,.5,.6,.75,1,1.5,2,3]}
    for k,(n,b) in events.items():settings[k]=n
    for cost_name,cost in settings.items():
        out={name:at_cost(a,b,cost) for name,(a,b) in rates.items()}
        if cost_name in events:out["trigger_"+cost_name]=events[cost_name][1]
        for key,b in out.items():
            pos=b[base["sign"]==1];neg=b[base["sign"]==-1]
            output.append(dict(setting=cost_name,alerts=cost,per_session=cost/base["sessions"],method=key,
                pos_n=len(pos),neg_n=len(neg),pos=pos.mean(),neg=neg.mean(),balanced=(pos.mean()+neg.mean())/2))
        if cost_name not in ["line","line_or_edit","view","edit","0.25","0.5","1","2"]:continue
        pairs=[("line_gbt","file_gbt"),("file_gbt","static_gbt"),("line_gbt","static_gbt"),
               ("line_gbt_blind","static_gbt_blind"),("static_gbt","static_logistic")]
        if cost_name in events:pairs.extend([("trigger_"+cost_name,other) for other in ("static_gbt","file_gbt","line_gbt","static_logistic","static_gbt_blind")])
        for left,right in pairs:
            for label,sign in (("pos",1),("neg",-1)):
                vals=[(repo,v) for repo,v,z in zip(base["repo"],out[left]-out[right],base["sign"]) if z==sign]
                comparisons.append(dict(setting=cost_name,left=left,right=right,sign=label,**clustered(vals)))
    folder=folder or "results7/"+part
    emit(folder,"frontier",output);emit(folder,"gated_comparisons",comparisons)
    print(part,len(trainS),len(testS),base["items"],len(base["vid"]),flush=True)
    for r in output:
        if r["setting"]=="line" and r["method"] in ("static_logistic","static_gbt","file_gbt","line_gbt","trigger_line"):
            print(r["method"],round(r["per_session"],3),round(r["pos"],3),round(r["neg"],3),flush=True)

if __name__=="__main__":
    for name in sys.argv[1:]:estimate(name)

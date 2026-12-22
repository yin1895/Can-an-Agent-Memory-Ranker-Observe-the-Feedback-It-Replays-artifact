"""Logged visibility and a masked-feedback replay. No change to the original slates."""
from collections import defaultdict,Counter
import heapq,sys
from bisect import bisect_right
from pathlib import Path
from rank import load,score
from evaluate import emit,clustered

def follow(S):
    by_repo=defaultdict(list); by_fact=defaultdict(list)
    for s in S:
        by_repo[s["repo"]].append(s["start"])
        for it in s["items"]:by_fact[s["repo"],it["fact"]].append(s["start"])
    for a in (by_repo,by_fact):
        for v in a.values():v.sort()
    for sign in (1,-1):
        data=defaultdict(list);first=set()
        for s in S:
            if s["finish"] is None:continue
            r=s["repo"];t=s["finish"]
            n=len(by_repo[r])-bisect_right(by_repo[r],t)
            if not n:continue
            for it in s["items"]:
                key=r,it["fact"]
                if not any(v["sign"]==sign for v in it["votes"]):continue
                if key in first:continue
                first.add(key)
                m=len(by_fact[key])-bisect_right(by_fact[key],t)
                for threshold in (1,5,10):
                    if n>=threshold:data[threshold].append((r,int(m>0)))
        for k,L in data.items():
            yield dict(direction=sign,later_slates_at_least=k,seen_again=sum(t for r,t in L),**clustered(L))

def replay(S,depth,tie):
    hist=Counter();masked=Counter();queue=[];out=defaultdict(list)
    for sid,s in enumerate(S):
        while queue and queue[0][0]<s["start"]:
            _,_,__,key,positive,observable=heapq.heappop(queue)
            hist[key]+=positive
            if observable:masked[key]+=positive
        r=s["repo"];items=s["items"]
        keys=[(r,it["fact"]) for it in items]
        secondary=(s["ranks"]["bm25"] if tie=="bm25" else s["ranks"]["display"])
        def take(h):
            idx=sorted(range(s["n"]),key=lambda i:(-h[keys[i]],secondary[i][0],i))
            return set(idx[:depth])
        a=take(hist);b=take(masked)
        if s["n"]>=5:
            out["different"].append((r,float(a!=b)))
            out["fraction_changed"].append((r,1-len(a&b)/min(depth,len(items))))
        for i,it in enumerate(items):
            u=sum(v["sign"]==1 for v in it["votes"])
            if u and s["finish"] is not None:heapq.heappush(queue,(s["finish"],sid,i,keys[i],u,i in b))
            if s["n"]<5:continue
            for v in it["votes"]:
                sign="pos" if v["sign"]==1 else "neg"
                out[sign+"_all_history"].append((r,int(i in a)))
                out[sign+"_filtered_history"].append((r,int(i in b)))
                out[sign+"_difference"].append((r,int(i in a)-int(i in b)))
    for metric,pairs in out.items():yield dict(tie=tie,k=depth,metric=metric,**clustered(pairs))

def run(folder,S):
    emit(folder,"follow",follow(S))
    emit(folder,"feedback_mask",(x for tie in ("display","bm25") for k in (1,3,5) for x in replay(S,k,tie)))
if __name__=="__main__":
    for part in sys.argv[1:]:run("results7/"+part,score(*load(part)))

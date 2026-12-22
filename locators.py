"""Physical address diagnostics from two returned observation windows.
No assertion of semantic entailment, repository ancestry or authoritative Git state.
"""
from collections import Counter,defaultdict
from reconstruct import records,grouper,same_view,LINE,connect
from evaluate import emit,clustered
from rank import load,cover,score
import sys

def hits(lines,snippet):
    starts=[]
    for i,text in lines.items():
        if text==snippet[0] and all(lines.get(i+k)==x for k,x in enumerate(snippet)):
            starts.append(i)
            if len(starts)>1:break
    return starts

def samples(conn,part,slates):
    a={s["sid"]:s for s in slates}
    out=defaultdict(list)
    for sid,g in grouper(conn,"views",part,"sid,ri,k"):
        if sid not in a:continue
        s=a[sid];by=defaultdict(list);used=set()
        for i,it in enumerate(s["items"]):
            for path,lo,hi in it["spans"]:
                if hi-lo<=100:by[path].append((i,lo,hi))
        for v in g:
            if v.ri is None or min(v.ri,v.turn_start)<=s["display_i"]:continue
            vv=same_view(v,s["root"])
            if not vv:continue
            path,runs=vv
            if path not in by:continue
            visible={int(x[1]):x[2] for x in LINE.finditer(v.z)}
            for i,lo,hi in by[path]:
                loc=(i,path,lo,hi)
                if loc in used:continue
                if not all(k in visible for k in range(lo,hi+1)):continue
                piece=tuple(visible[k] for k in range(lo,hi+1))
                if len(''.join(''.join(piece).split()))<40 or sum(bool(x.strip()) for x in piece)<2:continue
                if any(x.strip() in ("...","…","[truncated]") for x in piece):continue
                if len(hits(visible,piece))!=1:continue
                used.add(loc);it=s["items"][i];at=max(v.ri,v.turn_end)
                key=s["repo"],it["fact"],path,lo,hi
                out[key].append((s,i,at,piece,visible))
    return out

def pairs(data,heads):
    for (repo,fact,path,lo,hi),obs in data.items():
        hist=[]
        for s,i,at,text,lines in sorted(obs,key=lambda x:(x[0]["ts"],x[0]["sid"])):
            prior=[x for x in hist if x[0]["te"] and x[0]["te"]<s["ts"]]
            hist.append((s,i,at,text,lines))
            if not prior:continue
            prev,j,then,old,_=max(prior,key=lambda x:(x[0]["te"],x[0]["sid"]))
            changed=old!=text
            where=hits(lines,old)
            shifted=changed and len(where)==1
            it=s['items'][i]
            earlier_write=any(k<=at for k in it["events"]["edit"])
            prev_write=any(k<=then for k in prev["items"][j]["events"]["edit"])
            all_pr=prev["pr"] is not None and s["pr"] is not None
            votes=it["votes"]; after=[v for v in votes if at<v["t"]]
            yield dict(repo=repo,sid=s["sid"],i=i,changed=changed,shifted=shifted,
                       shift=abs(where[0]-lo) if shifted else 0,
                       same_pr=all_pr and prev['pr']==s['pr'],other_pr=all_pr and prev['pr']!=s['pr'],
                       same_head=bool(heads.get(s['sid'])) and heads.get(prev['sid'])==heads.get(s['sid']),
                       clean=not (earlier_write or prev_write),
                       any_vote=bool(votes),no_calls=not s["any_vote_call"],
                       subsequent=bool(after),pos=any(v['sign']==1 for v in after),
                       neg=any(v['sign']==-1 for v in after),
                       long=(hi-lo+1)>=5,many=s["n"]>=5)

def summaries(pairs):
    collapsed={}
    for p in pairs:
        key=p["sid"],p["i"]
        if key not in collapsed:collapsed[key]=p.copy()
        else:
            for var in ["changed","shifted","subsequent","pos","neg"]:
                collapsed[key][var] |= p[var]
    for scope in ("all","same_pr","other_pr","same_head","clean","no_calls","long","many","item"):
        arr=(list(collapsed.values()) if scope=="item" else
             [p for p in pairs if scope=="all" or p[scope]])
        for status in ("all","changed","shifted","unchanged"):
            sub=[p for p in arr if status=="all" or (not p["changed"] if status=="unchanged" else p[status])]
            for metric in ("changed","shifted","any_vote","subsequent","pos","neg","no_calls"):
                yield dict(scope=scope,status=status,metric=metric,
                           yes=sum(int(x[metric]) for x in sub),**clustered([(p["repo"],int(p[metric])) for p in sub]))

def run(part):
    folder="results7/"+part
    data,dense=load(part);s=score(data,dense)
    conn=connect()
    heads=dict(conn.execute("select id,head.ref from 'part_0000?_of_00003.parquet' where head.ref is not null").fetchall())
    out=samples(conn,part,s)
    P=list(pairs(out,heads))
    print(part,"observation windows",sum(map(len,out.values())),"keys",len(out),"pairs",len(P),
          "different",sum(p["changed"] for p in P),"relocated",sum(p["shifted"] for p in P))
    summarize(folder,P)
    conn.close()

def summarize(folder,P):
    emit(folder,"locator",summaries(P))
    sizes=Counter(p["shift"] for p in P if p["shifted"])
    emit(folder,"displacements",[dict(absolute_lines=k,n=sizes[k]) for k in sorted(sizes)])

if __name__=="__main__":
    for p in sys.argv[1:]:run(p)

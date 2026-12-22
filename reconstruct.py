"""Construct local replay slates and observable evidence labels without executing any log text."""
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from extract import connect, table_path
from itertools import groupby
import re,json,sys

PROBLEM=re.compile(r"(?ms)^<problem_statement>[ \t]*\n?(.*?)^</problem_statement>[ \t]*$")
HEADER=re.compile(r'(?m)^## Repository memories for \x60([^\n\x60]+)\x60[ \t]*$')
ITEM=re.compile(r"(?m)^\*\*(.+?)\*\*\n- Fact: (.+)\n- Citations: (.+)$")
ROOT=re.compile(r"<repository_context>\s*I've cloned the repository in the directory (/[^\s]+)")
INTRO=re.compile(r"(?im)^(?:<memories>)?(?:The following are recent memories|Recent memories from earlier)")
CITE=re.compile(r"(?<![A-Za-z0-9_./@+~:=-])([A-Za-z0-9_./@+-]+):(?:L)?([1-9]\d{0,6}(?:-(?:L)?[1-9]\d{0,6})?(?:,\s*L?[1-9]\d{0,6}(?:-L?[1-9]\d{0,6})?)*)(?![0-9A-Za-z_/-])")
LINE=re.compile(r"(?m)^([1-9][0-9]{0,6})[.] ([^\n]*)$")
NAMED={"Dockerfile","Makefile","LICENSE","README","CMakeLists.txt","Gemfile","Procfile","Jenkinsfile"}
PROFILES=("pilot","A","B","C","D")

def decode(s):
    try:
        z=json.loads(s or "{}")
        return z if isinstance(z,dict) else {}
    except ValueError:
        return {}

def relative(path,root):
    if not isinstance(path,str) or not path or "\\" in path:return None
    if path.startswith("/"):
        if not root or not path.startswith(root+"/"):return None
        path=path[len(root)+1:]
    if path.startswith("./"):path=path[2:]
    if path.startswith("/") or ".." in path.split("/") or not path:return None
    return str(PurePosixPath(path))

def spans(ref,root):
    out=[]
    for raw,loc in CITE.findall(ref):
        path=relative(raw,root)
        if not path or not (path in NAMED or "/" in path or "." in path):continue
        if not any(x.isalpha() for x in path):continue
        for r in loc.split(","):
            both=r.strip().replace('L','').split('-')
            lo,hi=int(both[0]),int(both[-1])
            if 1<=lo<=hi:out.append((path,lo,hi))
    return list(dict.fromkeys(out))

def returned_intervals(z):
    """Actual returned line numbers, not the requested start/end. Omit missing runs."""
    if not z or not LINE.match(z):return []
    runs=[]
    for m in LINE.finditer(z):
        n=int(m[1])
        if not m[2].strip() or m[2].strip() in ("...","…","[truncated]"):continue
        if runs and n<=runs[-1][1]:return []
        if runs and runs[-1][1]+1==n:runs[-1][1]=n
        else:runs.append([n,n])
    return runs

def context(z,repo):
    early="If you come across a memory that you're able to verify and that you find useful, use the vote_memory tool" in z
    late="When a relevant memory is verified, call vote_memory" in z
    if not (early or late):return "no_vote_instructions"
    if early and late:return "two_instructions"
    matches=list(PROBLEM.finditer(z))
    if len(matches)!=1:return "no_task"
    q=matches[0].group(1).strip()
    z=z[matches[0].end():]
    h=list(HEADER.finditer(z))
    if len(h)!=1:return "no_unique_repo"
    if h[0].group(1).lower()!=repo:return "different_repo"
    if not INTRO.search(z[:h[0].start()]):return "missing_intro"
    block=z[h[0].end():]
    sl=re.split(r'(?m)^## User memories for |</memories>',block,maxsplit=1)
    items=ITEM.findall(sl[0])
    if not items or len(items)!=len(re.findall(r"(?m)^- Fact: ",sl[0])):return "unparsed_items"
    facts=[a[1].strip() for a in items]
    if len(facts)!=len(set(facts)):return "duplicate_fact"
    user=set(x[1].strip() for x in ITEM.findall(sl[1])) if len(sl)>1 else set()
    return q,items,user,("early" if early else "late")

def records(c,table,part,where="true",order="sid"):
    path=table_path(part,table)
    res=c.execute(f"select * from '{path}' where {where} order by {order}")
    names=[x[0] for x in res.description]
    while batch:=res.fetchmany(1024):
        for row in batch:yield SimpleNamespace(**dict(zip(names,row)))

def session_ok(x):
    return x.repo and x.ts and not(x.boundary or x.ambiguous or x.unparsed or not x.contiguous)

def to_sec(x):
    return x.isoformat(timespec="microseconds") if x else None

def grouper(c,table,part,order):
    return groupby(records(c,table,part,order=order),lambda r:r.sid)

def unique_call(m):
    return m.ds==m.args==m.fs==m.cnt==1

def same_view(v,root):
    if not unique_call(v) or not v.z:return None
    path=relative(decode(v.arg).get("path"),root)
    if not path:return None
    nums=returned_intervals(v.z)
    if not nums:return None
    return path,nums

def changed_files(r,root):
    """Only accepted tool receipt formats. Ignore shell commands and partial failures."""
    z=(r.z or "").strip()
    if not unique_call(r):return []
    if r.f=="apply_patch":
        m=re.fullmatch(r"Modified ([1-9][0-9]*) file\(s\): (.+)",z)
        if not m or int(m[1])!=len(m[2].split(", ")):return []
        paths=m[2].split(", ")
    elif r.f=="edit":
        m=re.fullmatch(r"File (.+) updated with changes[.]",z)
        paths=[m[1]] if m else []
    elif r.f=="create":
        m=re.fullmatch(r"Created file (.+) with [0-9]+ characters[.]?",z)
        paths=[m[1]] if m else []
    else:return []
    return list(dict.fromkeys(x for path in paths if (x:=relative(path,root))))

def pipeline(part):
    c=connect()
    cnt=Counter()
    prev=set()
    for pp in PROFILES[:PROFILES.index(part)]:
        prev.update(r[0] for r in c.execute(f"select distinct repo from '{table_path(pp,'sessions')}'").fetchall())
    ss={}
    for r in records(c,"sessions",part):
        cnt["sessions"]+=1
        if r.repo in prev:cnt["prior_repo_sessions"]+=1;continue
        if not session_ok(r):cnt["incomplete_or_unassigned"]+=1;continue
        ss[r.sid]=r
    cnt["complete"]=len(ss)
    cnt["repositories"]=len(set(x.repo for x in ss.values()))
    slates={}
    for sid,g in grouper(c,"ctx",part,"sid,i"):
        user=list(g)
        if sid not in ss:continue
        cnt["contexts"]+=1
        if len(user)!=1:cnt["multiple_contexts"]+=1;continue
        z=user[0].z.replace("\r\n","\n")
        data=context(z,ss[sid].repo)
        if isinstance(data,str):cnt[data]+=1;continue
        q,items,prefs,mode=data
        root=ROOT.search(z)
        root=root[1].rstrip("/") if root else None
        if root is None:cnt['missing_root']+=1
        x=ss[sid]
        slate=dict(sid=sid,repo=x.repo,pr=x.pr,ts=to_sec(x.ts),te=to_sec(x.te),mode=mode,model=x.model,
                   query=q,root=root,display_i=user[0].i,items=[],preferences=prefs,any_vote_call=False)
        for sub,f,ref in items:
            slate["items"].append(dict(subject=sub.strip(),fact=f.strip(),ref=ref.strip(),spans=spans(ref,root),votes=[],reads=[]))
        slates[sid]=slate
    cnt['parsed_slates']=len(slates)
    cnt['parsed_items']=sum(len(s['items']) for s in slates.values())
    writes=[]
    for m in records(c,"mem",part,order="sid,ci,k"):
        kind="vote" if m.f.endswith("vote_memory") else "store"
        cnt[kind+"_call_copies"]+=m.copies
        cnt[kind+"_calls"]+=1
        if m.sid not in ss:cnt[kind+"_outside"]+=1;continue
        if kind=="vote" and m.sid in slates:slates[m.sid]["any_vote_call"]=True
        if not unique_call(m) or m.z!=("Vote recorded successfully." if kind=="vote" else "Memory stored successfully."):
            cnt[kind+"_no_unique_success"]+=1;continue
        cnt[kind+"_ack"]+=1
        a=decode(m.arg)
        if a.get("scope") not in ("repository",None) or a.get("category")=="user_preferences":
            cnt[kind+"_personal"]+=1;continue
        fact=(a.get("fact") or "").strip()
        if not fact:cnt[kind+"_empty"]+=1;continue
        if kind=="store":
            x=ss[m.sid]
            if x.te:writes.append([to_sec(x.te),x.repo,x.pr,fact,m.sid])
            continue
        s=slates.get(m.sid)
        if not s:cnt["vote_no_slate"]+=1;continue
        if m.turn_start<=s["display_i"] or a.get("direction") not in ("upvote","downvote"):
            cnt["vote_bad_turn"]+=1;continue
        if fact in s["preferences"] and not a.get("scope"):cnt["vote_ambiguous_scope"]+=1;continue
        ix=next((it for it in s["items"] if it["fact"]==fact),None)
        if ix is None:cnt["vote_not_exact"]+=1;continue
        ix["votes"].append(dict(sign=1 if a["direction"]=="upvote" else -1,
                                t=m.turn_start,end=m.turn_end,ci=m.ci,ri=m.ri))
        cnt["linked_"+a["direction"]]+=1
    cnt["completed_writes"]=len(writes)
    for s in slates.values():s.pop("preferences")
    for sid,g in grouper(c,"views",part,"sid,ri,k"):
        if sid not in slates:continue
        s=slates[sid]; by=defaultdict(list)
        for j,it in enumerate(s["items"]):
            for path,lo,hi in it["spans"]:by[path].append((j,lo,hi))
        for v in g:
            cnt["view_calls"]+=1
            if v.ri is None or v.ri<=s["display_i"] or v.turn_start<=s["display_i"]:continue
            vv=same_view(v,s["root"])
            if not vv:continue
            cnt["view_numbered"]+=1
            path,runs=vv
            if path not in by:continue
            cnt["view_cited_paths"]+=1
            touched=set()
            for j,lo,hi in by[path]:
                if any(b>=lo and a<=hi for a,b in runs):touched.add(j)
            for j in sorted(set(j for j,_,_ in by[path])):
                s["items"][j]["reads"].append([v.ri,v.turn_start,v.turn_end,j in touched,len(touched)])
    for sid,g in grouper(c,"changes",part,"sid,ri,k"):
        if sid not in slates:continue
        s=slates[sid]
        for op in g:
            if op.ri is None or min(op.ri,op.turn_start)<=s["display_i"]:continue
            cnt["tracked_change_calls"]+=1
            paths=changed_files(op,s["root"])
            if paths:cnt["successful_change_calls"]+=1
            for it in s["items"]:
                if any(p in paths for p,_,_ in it["spans"]):
                    it.setdefault("edits",[]).append([op.ri,op.turn_start,op.turn_end])
    # Broad filename comparison in tool inputs/outputs, never a proof of semantics.
    ignored=('vote_memory','store_memory','report_progress','report_intent','run_setup','reply_to_comment')
    for sid,g in grouper(c,"extra",part,"sid,ri,k"):
        if sid not in slates:continue
        s=slates[sid]
        rows=[r for r in g if r.ri is not None and r.ri>s["display_i"] and not any(w in r.f for w in ignored)]
        for it in s["items"]:
            if not it['votes']:continue
            names={p.rsplit('/',1)[-1] for p,_,_ in it['spans']}
            for v in it['votes']:
                v["mentions"]=any(r.ri<v["t"] and r.turn_start<v["t"] and
                   any(name in (r.arg or '') or name in (r.z or '') for name in names) for r in rows)
    c.close()
    ballot=[s for s in slates.values() if any(it["votes"] for it in s["items"])]
    cnt["sessions_with_linked_vote"]=len(ballot)
    cnt["repeated_ballots"]=sum(max(0,len(it["votes"])-1) for s in ballot for it in s["items"])
    out=dict(flow=cnt,writes=writes,slates=sorted(slates.values(),key=lambda r:(r["ts"],r["sid"])))
    Path("replay-"+part+".json").write_text(json.dumps(out,ensure_ascii=False),encoding="utf8")
    print(part,json.dumps(dict(cnt),sort_keys=True),flush=True)
    return out

if __name__=="__main__":
    for part in sys.argv[1:]:pipeline(part)

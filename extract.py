"""Build local working tables from pinned public logs. Never evaluate a log as code."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import groupby
import duckdb as db
import json,re,argparse,sys,csv
from download import sample, listing, targets, digest, REV

def table_path(part,key):
    return f"fb7-{part}-{key}.parquet"

def connect():
    c=db.connect()
    c.execute("set threads=4")
    c.execute("set memory_limit='5GB'")
    c.execute("set preserve_insertion_order=false")
    return c

def extract(part):
    entries=listing()
    sources={}
    for key,f in targets(part):
        sha=entries[key]["sha256"]
        if f.stat().st_size!=entries[key]["size"] or digest(f)!=sha:raise ValueError(str(f))
        sources[f.name]=sha
    Path("verified-"+part+".json").write_text(json.dumps(sources,indent=2),encoding="utf8")
    c=connect()
    def q(s):return c.execute(s)
    def write(key,sql):
        q(f"copy ({sql}) to '{table_path(part,key)}' (format parquet,compression zstd)")
    indexes=sorted(sample(part))
    files=[f"ag{i}.parquet" for i in indexes]
    q(f"create temp view src as select * from read_parquet({files!r},filename=true)")
    # Drop every first/last session at an outer shard boundary, even if it might be complete.
    q("""create temp table sizes as
    select filename,session.id sid,min(entry_index) mi,max(entry_index) ma,count(*) n,
           count(distinct entry_index) nd,min(file_row_number) st,max(file_row_number) en,
           count_if(not parsed) unparsed from read_parquet("""+repr(files)+""", filename=true,file_row_number=true)
    group by filename,session.id""")
    q("create temp table edge(sid varchar)")
    for i in indexes:
        for d,by in [(-1,"st"),(1,"en desc")]:
            if i+d not in indexes:
                q(f"insert into edge select sid from sizes where filename='ag{i}.parquet' order by {by} limit 1")
    q("""create temp table sessions as with sz as
      (select sid, min(mi) mi,max(ma) ma,sum(n)::bigint n,sum(nd) nd,sum(unparsed)::bigint unparsed
       from sizes group by sid)
      select sz.sid,lower(coalesce(pull_request_artifact.repository.full_name,workflow_run.repository.full_name)) repo,
          pull_request_artifact.number pr,created_at ts,completed_at te,state,sz.n,sz.unparsed,
          sz.sid in (select sid from edge) boundary,
          mi=0 and ma+1=sz.n and nd=sz.n contiguous,
          coalesce(lower(pull_request_artifact.repository.full_name)<>lower(workflow_run.repository.full_name),false) ambiguous,
          model from sz left join read_parquet('part_0000?_of_00003.parquet') t on sz.sid=t.id""")
    write("sessions","select * from sessions order by sid")
    # Store only the first-class user contexts containing a memory block for each session.
    q("""create temp table ctx as select session.id sid,entry_index i,
          array_to_string(list_transform(data.content,lambda v:v.text),chr(10)) z
          from src where data.role='user' and data.agentId is null and
          (contains(z,'- Fact:') or contains(z,'vote_memory') or contains(z,'## Repository memories'))""")
    write("ctx","select * from ctx order by sid,i")
    q("""create temp table streams as select session.id sid,entry_index i,data.id did,
        data.agentId aid, data.choices[1].delta.tool_calls calls
        from src where data.id is not null""")
    q("""create temp table inv as with a as
       (select sid,i,did,aid,unnest(calls) x from streams)
       select sid,i,did,aid,x.id k,x.function_name f,x.function_arguments a from a
       where x.id is not null and x.function_name is not null""")
    q("""create temp table need as select distinct sid from ctx
        union select sid from inv where f ilike '%vote_memory' or f ilike '%store_memory'""")
    q("""create temp table calls as
        with model_turn as (select sid,did,min(i) first_i,max(i) last_i from streams
                             where aid is null group by sid,did)
        select a.sid,a.k,min(i) ci, max(i) last_ci, count(*) copies,
           arg_min(f,i) f,arg_min(a,i) arg, min(first_i) turn_start, max(last_i) turn_end,
           count(distinct a.did) ds, count(distinct a.a) args, count(distinct f) fs
        from inv a join model_turn b on a.sid=b.sid and a.did=b.did
        where a.aid is null and a.sid in (select sid from need)
        group by a.sid,a.k""")
    # Extract the payload as text. No shell, code or paths from traces are executed.
    q("""create temp table replies as
        select session.id sid,entry_index ri,data.tool_call_id k,
          array_to_string(list_transform(data.content,lambda v:v.text),chr(10)) z
        from src where data.role='tool' and data.agentId is null and
         session.id in (select sid from need)""")
    q("""create temp view paired as
        select a.*,r.ri,r.z,r.cnt from calls a left join
        (select sid,k,min(ri) ri,arg_min(z,ri) z,count(*) cnt from replies group by sid,k) r
        using(sid,k)""")
    write("mem","""select * from paired where f ilike '%vote_memory' or f ilike '%store_memory' order by sid,ci,k""")
    write("views","""select sid,k,ci,turn_start,turn_end,ri,arg,z,cnt,ds,args,fs from paired
           where f='view' and sid in (select sid from ctx) order by sid,ri,k""")
    write("changes","""select sid,k,ci,turn_start,turn_end,ri,f,z,cnt,ds,args,fs from paired
           where f in ('apply_patch','edit','create') and sid in (select sid from ctx) order by sid,ri,k""")
    write("extra","""select sid,k,ci,turn_start,turn_end,ri,f,arg,z from paired
           where sid in (select sid from calls where f ilike '%vote_memory')
           and f not ilike '%vote_memory' and f not ilike '%store_memory' order by sid,ri,k""")
    for key in ("sessions","ctx","mem","views","changes","extra"):
        f=table_path(part,key)
        print(key,q(f"select count(*),count(distinct sid) from '{f}'").fetchall()[0],Path(f).stat().st_size)
    c.close()

if __name__=="__main__":
    for part in sys.argv[1:]:extract(part)

"""Pinned, public AgentLogs shards. Run from local scratch, outside the paper folder."""
import argparse, concurrent.futures, hashlib, json, os, time, pathlib, requests
from pathlib import Path

REV = "26d873c4774c19038b3bfe53acf5931bf5d5798f"
NAME = "risenlab/agentlogs"
BASE = "https://huggingface.co/datasets/" + NAME + "/resolve/" + REV + "/"
PILOT = [0,99,100,101,201,301,302,303,406,407,408,502,503,504]
def sample(part):
    if part == "pilot":
        return PILOT
    groups = [i for i in range(0,503,3) if not set(range(i,i+3)).intersection(PILOT)]
    groups.sort(key=lambda i:hashlib.sha256(f"E1:{i}".encode("ascii")).digest())
    n = {"A":0, "B":1, "C":2, "D":3}[part]
    return [j for i in groups[n*16:n*16+16] for j in range(i,i+3)]

def listing():
    f = Path("agentlogs-"+REV+".json")
    if not f.exists():
        r = requests.get(f"https://huggingface.co/api/datasets/{NAME}/revision/{REV}?blobs=true",timeout=45)
        r.raise_for_status()
        j = r.json()
        if j["sha"] != REV:
            raise ValueError("Dataset revision mismatch")
        f.write_text(json.dumps({k["rfilename"]:k["lfs"] for k in j["siblings"] if "lfs" in k}),encoding="utf8")
    return json.loads(f.read_text(encoding="utf8"))

def targets(part):
    for i in range(3):
        f = f"part_{i:05d}_of_00003.parquet"
        yield "agent_sessions/"+f, Path(f)
    for i in sample(part):
        yield f"agent_session_logs/part_{i:05d}_of_00505.parquet",Path(f"ag{i}.parquet")

def digest(f):
    with f.open("rb") as z:
        return hashlib.file_digest(z,"sha256").hexdigest()

def fetch(pair, entries):
    key,f = pair
    ref=entries[key]
    if f.exists():
        if f.stat().st_size!=ref["size"] or digest(f)!=ref["sha256"]:
            raise ValueError(f"Please check existing file {f}")
        return f
    for retry in range(4):
        if retry and f.exists() and f.stat().st_size==ref["size"] and digest(f)==ref["sha256"]:
            return f
        tmp=f.with_suffix(".part7")
        try:
            with requests.get(BASE+key,stream=True,timeout=(20,100)) as r:
                r.raise_for_status()
                with tmp.open("wb") as z:
                    for b in r.iter_content(1<<20):
                        z.write(b)
            if tmp.stat().st_size!=ref["size"] or digest(tmp)!=ref["sha256"]:
                raise ValueError("Incomplete download")
            tmp.replace(f)
            return f
        except (requests.RequestException, ValueError) as exc:
            print("retry", f.name, type(exc).__name__, retry+1,flush=True)
            if retry==3: raise RuntimeError("Could not verify "+str(f)) from None
            time.sleep(2**(1+retry))

def acquire(part,concurrency=3):
    entries=listing()
    jobs=list(targets(part))
    print(part, sample(part), "MB", sum(entries[key]["size"] for key,_ in jobs)//10**6,flush=True)
    t=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        fs=[pool.submit(fetch, pair, entries) for pair in jobs]
        for i,future in enumerate(concurrent.futures.as_completed(fs)):
            f=future.result()
            print(i+1,f.name,round(time.perf_counter()-t,2),flush=True)
    return {f.name:entries[key]["sha256"] for key,f in jobs}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=["pilot","A","B","C","D"])
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    Path("verified-"+a.part+".json").write_text(json.dumps(acquire(a.part,a.workers),indent=2),encoding="utf8")

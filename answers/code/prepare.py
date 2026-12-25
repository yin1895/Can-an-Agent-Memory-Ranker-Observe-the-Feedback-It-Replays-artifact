"""Fetch and verify pinned upstream files. Run inside a clean CPU workspace."""
import hashlib,json,shutil,urllib.request,urllib.parse,time,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def hashfile(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(job):
    url,dest,sha=job
    if not dest.exists():
        if '--check' in sys.argv or url is None:raise FileNotFoundError(str(dest))
        dest.parent.mkdir(exist_ok=True,parents=True)
        part=dest.with_suffix(dest.suffix+'.part')
        for i in range(3):
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'NativeMemoryAudit'})
                with urllib.request.urlopen(req,timeout=120) as r,open(part,'wb') as out:
                    shutil.copyfileobj(r,out)
                if hashfile(part)!=sha:raise ValueError(str(part))
                part.replace(dest)
                break
            except Exception:
                if i==2:raise
                time.sleep(i+1)
    if hashfile(dest)!=sha:raise ValueError(str(dest))
def main():
    lock=json.loads(Path('sources.lock.json').read_text())
    jobs=[]
    for label,doc in lock.items():
        for name,sha in doc['files'].items():
            if label=='transfer':
                jobs.append((None,Path('transfer')/name,sha));continue
            dest=Path('locomo_eval.py') if label=='locomo' else Path('src')/label/name
            url='https://raw.githubusercontent.com/{}/{}/{}'.format(doc['repo'],doc['commit'],urllib.parse.quote(name))
            jobs.append((url,dest,sha))
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(fetch,jobs))
    print('Verified',len(jobs),'source files and snapshots')
    model=os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')+'/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf'
    fetch((model,Path('model.gguf'),'626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d'))
    print('Verified Qwen weights')
if __name__=='__main__':main()

"""Download public, versioned materials into ignored storage. Check bytes before use."""
from pathlib import Path
from hashlib import sha256
import requests
from requests.adapters import HTTPAdapter
import os

def fetch():
    target=Path("data")
    target.mkdir(exist_ok=True)
    Path("out").mkdir(exist_ok=True)
    hf=os.environ.get("HF_ENDPOINT","https://huggingface.co").rstrip("/")
    base=hf+"/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
    raw="https://raw.githubusercontent.com/"
    files=[
        (raw+"snap-research/locomo/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json",
         "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"),
        (base+"onnx/model.onnx","6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
        (base+"tokenizer.json","be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
        (raw+"MemTensor/MemRL/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/value_driven.py",
         "994a27154e78bdfdad07018b795c22c68e26ad30a41c67da7276c75cd85f563b")]
    client=requests.Session()
    client.mount("https://",HTTPAdapter(max_retries=2))
    for url,digest in files:
        f=target/url.rsplit("/",1)[-1]
        temp=f.with_suffix(f.suffix+".part")
        if not f.exists():
            with client.get(url,stream=True,timeout=(12,90)) as response,temp.open("wb") as out:
                response.raise_for_status()
                for chunk in response.iter_content(1024*1024):
                    out.write(chunk)
        actual=f if f.exists() else temp
        if sha256(actual.read_bytes()).hexdigest()!=digest:raise ValueError("Check bytes for "+str(actual))
        if actual==temp:temp.replace(f)
        print("Verified",f,flush=True)
if __name__=="__main__":fetch()

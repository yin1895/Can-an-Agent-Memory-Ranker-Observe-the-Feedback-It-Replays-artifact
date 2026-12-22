"""Candidate scoring with CPU MiniLM. Downloads the public model only if absent."""
from pathlib import Path
import time,hashlib,sys,json,requests,os
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TOKENIZERS_PARALLELISM']='false'
MODEL='https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/'
ONNX='model_quint8_avx2.onnx'
def fetch(path):
    f=Path(path)
    if not f.exists():
        u=MODEL+('onnx/' if path==ONNX else '')+path
        r=requests.get(u,timeout=180)
        r.raise_for_status()
        f.write_bytes(r.content)
    return hashlib.sha256(f.read_bytes()).hexdigest()

class MiniLM:
    def __init__(self):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        assert fetch(ONNX) == 'b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'
        assert fetch('tokenizer.json') == 'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037'
        options = ort.SessionOptions()
        options.intra_op_num_threads = 5
        self.session = ort.InferenceSession(ONNX, options, providers=['CPUExecutionProvider'])
        self.tok = Tokenizer.from_file('tokenizer.json')
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=256)

    def encode(self, texts):
        import numpy as np
        seqs = [e.ids for e in self.tok.encode_batch(texts)]
        order = sorted(range(len(seqs)), key=lambda i:len(seqs[i]))
        result = np.empty((len(texts), 384), dtype=np.float32)
        start = time.monotonic()
        for off in range(0, len(order), 32):
            ix = order[off:off+32]
            ids = np.zeros((len(ix), len(seqs[ix[-1]])), dtype=np.int64)
            for j, i in enumerate(ix):
                ids[j, :len(seqs[i])] = seqs[i]
            mask = (ids != 0).astype(np.int64)
            h = self.session.run(None, dict(input_ids=ids, attention_mask=mask,
                                           token_type_ids=np.zeros_like(mask)))[0]
            vecs = (h * mask[:, :, None].astype('float32')).sum(axis=1)
            result[ix] = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
            if off % 4096 == 0:
                print(off, len(texts), round(time.monotonic()-start, 2), flush=True)
        assert np.isfinite(result).all()
        return result

def dense(part):
    data=json.loads(Path("replay-"+part+".json").read_text(encoding="utf8"))
    slates=data["slates"]
    texts={}
    def ix(t):
        return texts.setdefault(t,len(texts))
    pairs=[(ix(x["query"]),[ix(it["fact"]+" "+it["ref"]) for it in x["items"]]) for x in slates]
    print(part,len(pairs),len(texts),flush=True)
    t=time.perf_counter()
    model=MiniLM()
    vecs=model.encode(list(texts))
    scores={s["sid"]:(vecs[ids]@vecs[q]).tolist() for s,(q,ids) in zip(slates,pairs)}
    print("elapsed",round(time.perf_counter()-t,1),"provider",model.session.get_providers(),flush=True)
    Path("dense-"+part+".json").write_text(json.dumps(scores),encoding="utf8")

if __name__=="__main__":
    for part in sys.argv[1:]:dense(part)

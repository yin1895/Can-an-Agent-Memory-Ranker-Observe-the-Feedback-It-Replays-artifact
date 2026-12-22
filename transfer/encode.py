"""Prepare a fixed independent memory bank. No answers enter retrieval."""
import hashlib, json, pathlib
import numpy as np
import onnxruntime as rt
from tokenizers import Tokenizer

source = pathlib.Path("data")
def pinned(name, digest):
    path = source/name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Check source file: " + name)
    return path

def encode():
    path = pinned("locomo10.json","79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4")
    tok = Tokenizer.from_file(str(pinned("tokenizer.json","be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037")))
    tok.enable_truncation(max_length=256)
    tok.enable_padding()
    opt=rt.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    model=rt.InferenceSession(str(pinned("model.onnx","6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452")),opt,providers=["CPUExecutionProvider"])
    def embeddings(lines):
        parts=[]
        for start in range(0,len(lines),32):
            b=tok.encode_batch(lines[start:start+32])
            mask=np.array([t.attention_mask for t in b],np.int64)
            inputs={"input_ids":np.array([t.ids for t in b],np.int64),
                    "attention_mask":mask,"token_type_ids":np.zeros_like(mask)}
            reps=model.run(None,inputs)[0]
            vec=(reps*mask[:,:,None]).sum(axis=1)/mask.sum(axis=1)[:,None]
            parts.append(vec/np.linalg.norm(vec,axis=1,keepdims=True))
        return np.concatenate(parts)
    out=[]
    for c in json.loads(path.read_text("utf8")):
        convo=c["conversation"]
        turns=[row for n in sorted(int(k.split("_")[1]) for k,v in convo.items() if k.startswith("session_") and isinstance(v,list)) for row in convo["session_"+str(n)]]
        index={v["dia_id"]:i for i,v in enumerate(turns)}
        assert len(index)==len(turns)
        docs=[v["speaker"]+": "+v["text"] for v in turns]
        qa=[v for v in c["qa"] if int(v["category"]) in [1,2,3,4] and v.get("evidence") and set(v["evidence"])<=index.keys()]
        y=[sorted({index[e] for e in v["evidence"]}) for v in qa]
        sim=embeddings([v["question"] for v in qa]) @ embeddings(docs).T
        assert np.isfinite(sim).all()
        ids=np.argsort(-sim,axis=1,kind="stable")[:,:100]
        out.append(dict(name=c["sample_id"],n=len(turns),y=y,ids=ids.tolist(),
                        scores=np.take_along_axis(sim,ids,axis=1).round(6).tolist()))
        print(c["sample_id"],len(turns),len(qa),sum(map(len,y)),flush=True)
    pathlib.Path("data/banks.json").write_text(json.dumps(out,separators=(",",":")))
if __name__=="__main__":encode()

"""Strict byte-for-byte replay comparison. Pure Python, never rewrites files."""
from pathlib import Path
import argparse,hashlib

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def inventories(folder):
    p=Path(folder)
    if not p.is_dir():raise FileNotFoundError(str(p))
    return {x.relative_to(p).as_posix():digest(x) for x in sorted(p.rglob('*'))
            if x.is_file() and x.name.endswith(('.csv','.json','.json.gz'))}

def compare(expected,actual):
    l=inventories(expected);r=inventories(actual)
    if not l:raise RuntimeError("Reference inventory is empty")
    if Path(expected).resolve()==Path(actual).resolve():raise ValueError("Use distinct folders")
    dif=[k for k in sorted(l.keys()|r.keys()) if l.get(k)!=r.get(k)]
    if dif:
        for k in dif:
            print("missing" if k not in r else "extra" if k not in l else "different",k)
        raise RuntimeError(f"{len(dif)} differences. Investigate version, numeric or solver differences.")
    print(str(actual),len(l),"files, all bytes match")

def manifest(folder):
    root=Path(folder).resolve()
    lines=(root/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    if not lines:raise RuntimeError("Manifest empty")
    for line in lines:
        sha,name=line.split("  ",1)
        f=(root/name).resolve()
        if not f.is_relative_to(root) or not f.is_file() or digest(f)!=sha:
            raise ValueError("File mismatch: "+name)
    print(len(lines),"manifest entries match")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",default="check")
    p.add_argument("--summary",default="check-summary")
    p.add_argument("--manifest",action="store_true",help="Only verify the bundled files")
    a=p.parse_args()
    if a.manifest:manifest(".")
    else:
        compare("results",a.results)
        compare("summary",a.summary)

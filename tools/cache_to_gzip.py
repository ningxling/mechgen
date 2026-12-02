# -*- coding: utf-8 -*-
"""缓存转 gzip（节点免 zstandard）。用法: python cache_to_gzip.py <src> <dst>"""
import sys, pickle, gzip
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3.precompute import read_cache
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
buf = []; idx = 0; n = 0
def flush():
    global buf, idx
    if not buf:
        return
    with gzip.open(dst / f"cache-{idx:05d}.pkl.gz", "wb") as f:
        for r in buf:
            pickle.dump(r, f, protocol=4)
    print(f"  gzip 分片 {idx} {len(buf)} 条")
    idx += 1; buf = []
for rec in read_cache(src):
    buf.append(rec); n += 1
    if len(buf) >= 2000:
        flush()
flush()
print(f"完成 {n} 条 {idx} 分片 -> {dst}")
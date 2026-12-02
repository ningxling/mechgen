# -*- coding: utf-8 -*-
"""备节点训练资产：vocab/weights pickle + 缓存转 gzip（节点免 zstandard/rdkit 读原始数据）。"""
import sys, pickle, gzip
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3.train import fit_vocab, fit_class_weights
from mechgen.p3.precompute import read_cache

DATA = ROOT / "data" / "flower_minimized_v1"
OUT = ROOT / ".tmp"
OUT.mkdir(exist_ok=True)
vocab = fit_vocab(str(DATA), "train")
weights = fit_class_weights(str(DATA), "train", vocab)
with open(OUT / "vocab_weights.pkl", "wb") as f:
    pickle.dump({"vocab": vocab, "weights": weights}, f, protocol=4)
print("vocab_weights.pkl", vocab.content_hash(), "weights keys", list(weights.keys()))

# 缓存转 gzip
src = ROOT / "data" / "p3_cache_gpu_trial"
dst = OUT / "cache_gz"; dst.mkdir(exist_ok=True)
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
print(f"缓存转 gzip 完成 {n} 条 {idx} 分片 -> {dst}")
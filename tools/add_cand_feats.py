# -*- coding: utf-8 -*-
"""给已有缓存增补 cand_feats（②ranker 批打分用），免重跑模型/beam。读 zst/gz -> 写 gz。"""
import sys, pickle, gzip
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3.precompute import read_cache
from mechgen.p3.ranker import Ranker
from mechgen.p3.train_batched import CachedCand
from mechgen.p2.schema import dict_to_delta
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
    idx += 1; buf = []
for rec in read_cache(src):
    ck = rec["inputs"]["cores"][0]["keys"]
    cands = [CachedCand(dict_to_delta(cd), v, sig) for cd, v, sig in rec["candidates"]]
    rec["cand_feats"] = Ranker.cand_feats(cands, ck)
    buf.append(rec); n += 1
    if len(buf) >= 2000:
        flush()
flush()
print(f"增补 cand_feats 完成 {n} 条 {idx} 分片 -> {dst}")
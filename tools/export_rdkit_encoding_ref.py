# -*- coding: utf-8 -*-
"""导出本地 RDKit 编码参考，供跨架构节点一致性审计。"""
import argparse, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import features as F
from mechgen.p3.precompute import read_cache

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--vocab-weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=64)
a = ap.parse_args()
with open(a.vocab_weights, "rb") as f:
    vocab = pickle.load(f)["vocab"]
plain, stereo = [], []
for rec in read_cache(Path(a.cache)):
    g = dict_to_graph(rec["g_t"])
    out = F.graph_to_tensors(g, vocab)
    item = {"chain_id": rec["chain_id"], "step": rec["step"], "g_t": rec["g_t"],
            "expected": {k: out[k] for k in ("node_x_cat", "node_x_num", "node_num_mask",
                                              "edge_index", "edge_x_cat", "core", "bond_core")}}
    if g.stereo_bonds or g.stereo_atoms or g.bond_dirs:
        if len(stereo) < a.limit // 2:
            stereo.append(item)
    elif len(plain) < a.limit // 2:
        plain.append(item)
    if len(plain) >= a.limit // 2 and len(stereo) >= a.limit // 2:
        break
items = (plain + stereo)[:a.limit]
with open(a.out, "wb") as f:
    pickle.dump(items, f, protocol=4)
print(f"exported {len(items)} graphs (stereo={len(stereo)}) -> {a.out}")

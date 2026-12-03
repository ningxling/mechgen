# -*- coding: utf-8 -*-
"""节点执行：本地参考 vs 节点 RDKit 编码逐项一致性检查。"""
import argparse, pickle, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rdkit
from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import features as F

ap = argparse.ArgumentParser()
ap.add_argument("--reference", required=True)
ap.add_argument("--vocab-weights", required=True)
a = ap.parse_args()
with open(a.reference, "rb") as f:
    items = pickle.load(f)
with open(a.vocab_weights, "rb") as f:
    vocab = pickle.load(f)["vocab"]
fail = []
print("rdkit", rdkit.__version__, "vocab", vocab.content_hash(), "graphs", len(items))
import time
for i, item in enumerate(items):
    print("GRAPH_START", i, item["chain_id"], item["step"], flush=True)
    t0 = time.time()
    g = dict_to_graph(item["g_t"])
    got = F.graph_to_tensors(g, vocab); exp = item["expected"]
    print("GRAPH_DONE", i, round(time.time() - t0, 3), "s", flush=True)
    for key in ("node_x_cat", "node_num_mask", "edge_index", "edge_x_cat", "core", "bond_core"):
        same = np.array_equal(got[key], exp[key]) if isinstance(exp[key], np.ndarray) else got[key] == exp[key]
        if not same:
            fail.append((i, item["chain_id"], item["step"], key))
    if not np.allclose(got["node_x_num"], exp["node_x_num"], rtol=0, atol=1e-6, equal_nan=True):
        fail.append((i, item["chain_id"], item["step"], "node_x_num"))
print(f"{len(items)*7-len(fail)} 通过 / {len(fail)} 失败")
if fail:
    print("FAILURES", fail[:20])
    sys.exit(1)
print("RDKIT_ENCODING_IDENTICAL")

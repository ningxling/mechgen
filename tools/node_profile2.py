import sys, time, pickle, types, gzip
from pathlib import Path
sys.path.insert(0, "/workspace/proj")
import torch
from mechgen.p3 import batching as B, propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from mechgen.p2.schema import dict_to_graph, dict_to_delta
print("有_pairs_vectorized?", hasattr(P, "_pairs_vectorized"), " forward_batched?", hasattr(R.Ranker, "forward_batched"))
dev = torch.device("cuda")
vw = pickle.load(open("/workspace/proj/vocab_weights.pkl", "rb"))
enc = Encoder(vw["vocab"], d_model=128, n_layers=4).to(dev)
prop = P.Proposer(128).to(dev); rank = R.Ranker(128).to(dev)
# 计时 gzip 读 64 条
t = time.time()
recs = []
with gzip.open("/workspace/proj/data/p3_cache_gz_t2/cache-00000.pkl.gz", "rb") as f:
    for _ in range(64):
        recs.append(pickle.load(f))
print(f"gzip读64条: {(time.time()-t)*1000:.0f}ms  有cand_feats? {'cand_feats' in recs[0]}  targets? {'targets' in recs[0]}")
samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in recs]
records = [{"g_t": dict_to_graph(r["g_t"]), "gold_delta": dict_to_delta(r["gold_delta"]),
            "cur_keys": r["inputs"]["cores"][0]["keys"], "targets": r["targets"]} for r in recs]
feats = [r["cand_feats"] for r in recs]
def sync(): torch.cuda.synchronize()
for _ in range(2):
    b = B.collate(samples); eo = enc(b); po = prop(eo, b)
    L.proposal_loss_batched(po, b, records, vw["weights"]); rank.forward_batched(eo, feats)
sync()
T = {}
for it in range(3):
    t = time.time(); b = B.collate(samples); T["collate"] = T.get("collate", 0) + time.time() - t
    sync(); t = time.time(); eo = enc(b); sync(); T["encoder"] = T.get("encoder", 0) + time.time() - t
    t = time.time(); po = prop(eo, b); sync(); T["proposer"] = T.get("proposer", 0) + time.time() - t
    t = time.time(); pl = L.proposal_loss_batched(po, b, records, vw["weights"]); sync(); T["prop_loss"] = T.get("prop_loss", 0) + time.time() - t
    t = time.time(); sl = rank.forward_batched(eo, feats); sync(); T["ranker_batch"] = T.get("ranker_batch", 0) + time.time() - t
    t = time.time(); (pl + sl[0].sum() * 0).backward(); sync(); T["backward"] = T.get("backward", 0) + time.time() - t
print("=== 新组件每批耗时(ms, batch64) ===")
for k, v in T.items():
    print(f"  {k}: {v/3*1000:.1f}ms")
print(f"  总计: {sum(T.values())/3*1000:.1f}ms")
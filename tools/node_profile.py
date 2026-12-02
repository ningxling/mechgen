import sys, time, pickle, types
from pathlib import Path
sys.path.insert(0, "/workspace/proj")
import torch
from mechgen.p3 import batching as B, propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from mechgen.p2.schema import dict_to_graph, dict_to_delta
dev = torch.device("cuda")
vw = pickle.load(open("/workspace/proj/vocab_weights.pkl", "rb"))
enc = Encoder(vw["vocab"], d_model=128, n_layers=4).to(dev)
prop = P.Proposer(128).to(dev); rank = R.Ranker(128).to(dev)
recs = list(read_cache(Path("/workspace/proj/data/p3_cache_gz_t")))[:64]
samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in recs]
records = [{"g_t": dict_to_graph(r["g_t"]), "gold_delta": dict_to_delta(r["gold_delta"]),
            "cur_keys": r["inputs"]["cores"][0]["keys"], "targets": r["targets"]} for r in recs]
def sync():
    torch.cuda.synchronize()
# warmup
for _ in range(2):
    b = B.collate(samples); eo = enc(b); po = prop(eo, b)
    L.proposal_loss_batched(po, b, records, vw["weights"])
sync()
T = {}
for it in range(3):
    b = B.collate(samples)
    sync(); t = time.time(); eo = enc(b); sync(); T["encoder"] = T.get("encoder", 0) + time.time() - t
    t = time.time(); po = prop(eo, b); sync(); T["proposer"] = T.get("proposer", 0) + time.time() - t
    t = time.time(); pl = L.proposal_loss_batched(po, b, records, vw["weights"]); sync(); T["prop_loss"] = T.get("prop_loss", 0) + time.time() - t
    nh = eo["node_h"]; nvb = eo["node_view"]; nsb = eo["node_sample"]; nptr = b["node_ptr"]
    t = time.time()
    rs = torch.zeros((), device=dev)
    for s, rec in enumerate(recs):
        sl = slice(int(nptr[s]), int(nptr[s + 1]))
        loc = {"node_h": nh[sl], "node_view": nvb[sl], "node_sample": torch.zeros_like(nsb[sl]), "pool": eo["pool"][s:s+1]}
        from mechgen.p3.train_batched import CachedCand
        cands = [CachedCand(dict_to_delta(cd), v, sig) for cd, v, sig in rec["candidates"]]
        sc = rank(loc, [cands], [records[s]["cur_keys"]])[0]
        gi = next((i for i, c in enumerate(cands) if c.valid and c.sig == rec["gold_next_sig"]), None)
        rs = rs + L.rank_loss(sc, gi)["loss"]
    sync(); T["ranker_loop"] = T.get("ranker_loop", 0) + time.time() - t
    t = time.time(); (pl + rs / len(recs)).backward(); sync(); T["backward"] = T.get("backward", 0) + time.time() - t
print("=== 每批组件耗时(ms, 3次平均, batch64) ===")
for k, v in T.items():
    print(f"  {k}: {v/3*1000:.1f}ms")
print(f"  总计: {sum(T.values())/3*1000:.1f}ms")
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
recs = list(read_cache(Path("/workspace/proj/data/p3_cache_gz_t2")))[:128]
samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in recs]
records = [{"g_t": dict_to_graph(r["g_t"]), "gold_delta": dict_to_delta(r["gold_delta"]),
            "cur_keys": r["inputs"]["cores"][0]["keys"], "targets": r["targets"]} for r in recs]
feats = [r["cand_feats"] for r in recs]
params = list(enc.parameters()) + list(prop.parameters()) + list(rank.parameters())
opt = torch.optim.Adam(params, lr=1e-3)
def step(amp):
    b = B.collate(samples); opt.zero_grad()
    if amp:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            eo = enc(b); po = prop(eo, b)
            pl = L.proposal_loss_batched(po, b, records, vw["weights"])
            sl = rank.forward_batched(eo, feats)
            loss = pl + sl[0].float().sum() * 0
        loss.backward()
    else:
        eo = enc(b); po = prop(eo, b)
        pl = L.proposal_loss_batched(po, b, records, vw["weights"])
        sl = rank.forward_batched(eo, feats)
        loss = pl + sl[0].sum() * 0
        loss.backward()
    opt.step(); torch.cuda.synchronize()
try:
    for _ in range(2): step(True)
    t = time.time()
    for _ in range(3): step(True)
    ta = (time.time() - t) / 3
    print(f"AMP fp16 可用! 每批(128) {ta*1000:.0f}ms")
except Exception as e:
    print(f"AMP 失败: {type(e).__name__}: {str(e)[:120]}")
    ta = None
for _ in range(2): step(False)
t = time.time()
for _ in range(3): step(False)
tf = (time.time() - t) / 3
print(f"FP32 每批(128) {tf*1000:.0f}ms")
if ta:
    print(f"AMP 提速 {tf/ta:.2f}x")
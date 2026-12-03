# -*- coding: utf-8 -*-
"""全量训练前轻量验收：持久缓存 + warm-start 模型 + 真实 batch 前向反向。"""
import argparse, itertools, json, os, pickle, sys, types
from pathlib import Path
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/workspace/proj")
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", default="")
ap.add_argument("--vocab-weights", default="")
a = ap.parse_args()
root = Path(a.root); sys.path.insert(0, str(root))
from mechgen.p3.precompute import read_cache
from mechgen.p3.train_batched import batch_loss, iter_batches_stream
from mechgen.p3.encoder import Encoder
from mechgen.p3 import propose as P, ranker as R

report = {"root": str(root), "caches": {}}
vocab_path = Path(a.vocab_weights) if a.vocab_weights else root / "vocab_weights.pkl"
with open(vocab_path, "rb") as f:
    vw = pickle.load(f)
report["vocab_hash"] = vw["vocab"].content_hash()
assert report["vocab_hash"] == "3c24f31d08f31a7f", report["vocab_hash"]
for stem, split in (("full", "train"), ("val", "val"), ("test", "test")):
    name = f"p3_cache_{stem}_ep28_b128p128"; d = root / "data" / name
    man = json.loads((d / "precompute_manifest.json").read_text(encoding="utf-8"))
    shards = list(d.glob("cache-*.pkl.zst"))
    assert man["steps"] > 0 and len(shards) == man["shards"], (name, len(shards), man["shards"])
    for rec in itertools.islice(read_cache(d), 4):
        assert "gold_delta" not in rec["inputs"] and "gold_next" not in rec["inputs"]
        cands = rec["candidates"]; ff = rec["cand_feats"]
        assert {len(ff[k]) for k in ("edit_idx", "stat", "valid")} == {len(cands)}
        assert all(v and sig is not None for _d, v, sig in cands)
        ncur = len(rec["inputs"]["cores"][0]["keys"])
        assert rec["targets"]["pair_matrix"].shape == (ncur, ncur)
    report["caches"][split] = {"path": name, "steps": man["steps"], "shards": len(shards), "first4_ok": True}

# 流式读取有界 shuffle：验证该 split 中完整记录的子集，不预载全量
small = list(itertools.islice(iter_batches_stream(root / "data" / "p3_cache_val_ep28_b128p128", 16, 2021, 64), 1))[0]
assert len(small) == 16
ckpt_path = root / "data" / "p3_trial128_best" / "ckpt_ep28.pt"
man = json.loads((ckpt_path.parent / "train_manifest.json").read_text(encoding="utf-8"))
dev = torch.device(a.device)
if a.device == "cuda":
    assert torch.cuda.is_available(), "CUDA unavailable"
    report["gpu"] = torch.cuda.get_device_name(0)
enc = Encoder(vw["vocab"], d_model=man["d_model"], n_layers=man["n_layers"]).to(dev)
prop = P.Proposer(man["d_model"]).to(dev); rank = R.Ranker(man["d_model"]).to(dev)
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"]); rank.load_state_dict(ck["rank"])
loss, st = batch_loss(enc, prop, rank, small, vw["weights"], dev)
loss.backward()
assert torch.isfinite(loss.detach()) and st["steps"] == 16, (loss, st)
report.update({"model": {"d_model": man["d_model"], "n_layers": man["n_layers"], "init_epoch": ck["epoch"]},
               "batch_size": st["steps"], "loss": float(loss.detach().cpu()),
               "gold_hit": st["gold_hit"], "avg_cand": st["avg_cand"],
               "shuffle_buffer_verified": 64, "passed": True})
mem = Path("/sys/fs/cgroup/memory.max")
if mem.exists():
    report["cgroup_memory_max"] = int(mem.read_text().strip())
out = Path(a.out) if a.out else root / "preflight_gpu.json"
tmp = out.with_suffix(out.suffix + ".tmp")
tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
os.replace(tmp, out)
print(json.dumps(report, ensure_ascii=False))
print("PREFLIGHT_PASS")

# -*- coding: utf-8 -*-
"""GPU 兼容 smoke（租卡后第一步）：验 device 上 encoder 前向反向 + B-lite beam + 批训练一步。

BI-V150S(Iluvatar CoreX) / A100(CUDA) 均用此验。通过才长租；失败回退 A100。
本地无 CUDA 时 --device cpu 亦可跑（验逻辑）。
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3 import batching as B, propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder
from mechgen.p3.beam_gpu import generate_candidates_gpu
from mechgen.p3.train import fit_vocab, iter_samples, fit_class_weights
from mechgen.p3.train_batched import batch_loss
from mechgen.p2.schema import dict_to_graph


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_minimized_v1"))
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    print(f"torch {torch.__version__}  device={dev}")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            print("[FAIL] CUDA 不可用"); return 1
        print(f"GPU: {torch.cuda.get_device_name(0)}  显存 {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    vocab = fit_vocab(a.data, "train", 300)
    weights = fit_class_weights(a.data, "train", vocab, 300)
    enc = Encoder(vocab, d_model=a.d_model, n_layers=a.n_layers).to(dev)
    prop = P.Proposer(a.d_model).to(dev); rank = R.Ranker(a.d_model).to(dev)
    items = list(iter_samples(a.data, "train", vocab, 4))
    samples = [s for s, _ in items]
    b = B.collate(samples)
    # 1. encoder+proposer+ranker 前向反向
    t = time.time()
    eo = enc(b); po = prop(eo, b)
    loss = torch.zeros((), device=dev)
    for s, (sample, g_t) in enumerate(items):
        sl = P.slice_prop_out(po, s, b)
        bs = B.collate([sample])
        loss = loss + L.proposal_loss(sl, sample.gold_delta, sample.inputs["cores"][0]["keys"], bs, g_t, weights)
    loss.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    print(f"[OK] 前向反向 loss={loss.item():.4f} 用时{(time.time()-t)*1000:.0f}ms")
    # 2. B-lite beam（device）
    sample, g_t = items[0]
    bs = B.collate([sample]); eo1 = enc(bs); po1 = prop(eo1, bs)
    t = time.time()
    cands = generate_candidates_gpu(po1, bs, g_t, sample.inputs["cores"][0]["keys"], device=a.device)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    print(f"[OK] B-lite beam 候选{len(cands)} 用时{(time.time()-t)*1000:.0f}ms")
    # 3. 批训练一步（缓存格式模拟）
    from mechgen.p3.train_batched import CachedCand
    from mechgen.p2.schema import graph_to_dict, delta_to_dict
    recs = []
    for sample, g_t in items:
        bs = B.collate([sample]); eo1 = enc(bs); po1 = prop(eo1, bs)
        cs = generate_candidates_gpu(po1, bs, g_t, sample.inputs["cores"][0]["keys"], device=a.device)
        recs.append({"inputs": sample.inputs, "kind": sample.kind, "g_t": graph_to_dict(g_t),
                     "gold_delta": delta_to_dict(sample.gold_delta),
                     "gold_next_sig": sample.gold_next.signature(),
                     "candidates": [(delta_to_dict(c.delta), bool(c.valid),
                                     c.next_state.signature() if c.next_state else None) for c in cs]})
    opt = torch.optim.Adam(list(enc.parameters()) + list(prop.parameters()) + list(rank.parameters()), lr=1e-3)
    opt.zero_grad()
    bl, st = batch_loss(enc, prop, rank, recs, weights, dev)
    bl.backward(); opt.step()
    print(f"[OK] 批训练一步 loss={bl.item():.4f} gold{st['gold_hit']}/{st['steps']}")
    print("=" * 56)
    print("GPU smoke 通过 —— 可长租训练")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
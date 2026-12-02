# -*- coding: utf-8 -*-
"""P3 编码器 smoke 测试（T12 数值健康）：真实小批前向+反向。"""
from __future__ import annotations
import sys
import traceback
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import features as F, batching as B
from mechgen.p3.encoder import Encoder

DATA = ROOT / "data" / "flower_minimized_v1"


def build_batch(n=4):
    graphs = []
    samples_meta = []
    for rec in read_split(str(DATA), "val"):
        if rec.get("status") == "ok" and rec.get("graph0") and (rec.get("deltas") or []):
            g0 = dict_to_graph(rec["graph0"])
            d0 = dict_to_delta(rec["deltas"][0])
            nxt, probs = C.apply_checked(g0, d0, strict_valence=False)
            if nxt is not None and not probs:
                graphs.append(g0)
                samples_meta.append((rec["chain_id"], g0, d0, nxt))
                if len(samples_meta) >= n:
                    break
    vocab = F.FeatureVocab().fit(graphs)
    samples = [B.make_sample(cid, 0, "original", g0, g0, nxt, None, vocab,
                             gold_delta=d0, gold_next=nxt)
               for cid, g0, d0, nxt in samples_meta]
    return B.collate(samples), vocab


def main():
    checks = []

    def check(name, fn):
        try:
            fn(); checks.append((name, True)); print(f"  [OK] {name}")
        except Exception as e:
            checks.append((name, False)); print(f"  [FAIL] {name}: {e}"); traceback.print_exc()

    torch.manual_seed(0)
    batch, vocab = build_batch(4)
    enc = Encoder(vocab)

    def forward_health():
        enc.eval()
        with torch.no_grad():
            out = enc(batch)
        h = out["node_h"]; pool = out["pool"]
        N = batch["node_x_cat"].shape[0]
        assert h.shape == (N, 128), f"node_h 形状 {h.shape}"
        assert pool.shape == (4, 3, 128), f"pool 形状 {pool.shape}"
        assert torch.isfinite(h).all(), "node_h 含 NaN/Inf"
        assert torch.isfinite(pool).all(), "pool 含 NaN/Inf"
    check("前向形状正确 + 无 NaN/Inf", forward_health)

    def backward_health():
        enc.train()
        out = enc(batch)
        loss = out["pool"].sum() + out["node_h"].pow(2).mean()
        loss.backward()
        n_grad = 0
        for p in enc.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "梯度含 NaN/Inf"
                n_grad += 1
        assert n_grad > 0, "无梯度"
    check("反向梯度有限且流通", backward_health)

    def determinism():
        enc.eval()
        with torch.no_grad():
            o1 = enc(batch)["node_h"]
            o2 = enc(batch)["node_h"]
        assert torch.allclose(o1, o2, atol=1e-6), "eval 前向不确定"
    check("eval 前向确定性", determinism)

    def empty_edge():
        # 单原子无键样本不崩
        g = C.Graph(atoms={"m1": C.Atom(elem="C")}, bonds={})
        v = F.FeatureVocab().fit([g])
        s = B.make_sample("t", 0, "original", g, g, g, None, v)
        b = B.collate([s])
        e = Encoder(v); e.eval()
        with torch.no_grad():
            out = e(b)
        assert torch.isfinite(out["node_h"]).all()
    check("无键单原子样本不崩", empty_edge)

    print("\n" + "=" * 56)
    print(f"{sum(v for _, v in checks)} 通过 / {sum(not v for _, v in checks)} 失败")
    print("=" * 56)
    return 0 if all(v for _, v in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""B-lite 审计：GPU beam（device=cpu 验逻辑）候选集 == Python generate_candidates。"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3 import batching as B, propose as P, candidate as K
from mechgen.p3.beam_gpu import generate_candidates_gpu
from mechgen.p3.encoder import Encoder
from mechgen.p3.train import fit_vocab, iter_samples

DATA = ROOT / "data" / "flower_minimized_v1"


def main():
    torch.manual_seed(0)
    vocab = fit_vocab(str(DATA), "train", 300)
    enc = Encoder(vocab, d_model=48, n_layers=2); prop = P.Proposer(48)
    ck = torch.load(ROOT / "data" / "p3_small_fixed" / "ckpt_ep6.pt", map_location="cpu", weights_only=False)
    enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"]); enc.eval(); prop.eval()
    samples = list(iter_samples(str(DATA), "train", vocab, 20))
    match = 0; tp = tg = 0.0; jac = []
    with torch.no_grad():
        for sample, g_t in samples:
            b = B.collate([sample]); eo = enc(b); po = prop(eo, b)
            ck_ = sample.inputs["cores"][0]["keys"]
            t = time.time(); cp = P.generate_candidates(po, b, g_t, ck_); tp += time.time() - t
            t = time.time(); cg = generate_candidates_gpu(po, b, g_t, ck_, device="cpu"); tg += time.time() - t
            kp = set(K.canonical_delta_key(c.delta) for c in cp)
            kg = set(K.canonical_delta_key(c.delta) for c in cg)
            inter = len(kp & kg); union = len(kp | kg)
            jac.append(inter / union if union else 1.0)
            if kp == kg:
                match += 1
    n = len(samples)
    print(f"候选集完全一致: {match}/{n}")
    print(f"平均 Jaccard: {sum(jac)/n:.4f}")
    print(f"耗时 Python {tp/n*1000:.0f}ms vs B-lite(cpu) {tg/n*1000:.0f}ms")
    ok = (sum(jac) / n) > 0.98
    print("=" * 56)
    print("通过（Jaccard>0.98）" if ok else "失败（候选集漂移）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""P3 整模型集成 smoke：encoder→proposer→候选→ranker→losses→反向（clean 流程，无注入）。"""
from __future__ import annotations
import sys
import traceback
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import features as F, batching as B, candidate as K
from mechgen.p3 import propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder

DATA = ROOT / "data" / "flower_minimized_v1"


def build_samples(n=6):
    graphs, items = [], []
    for rec in read_split(str(DATA), "val"):
        if rec.get("status") == "ok" and rec.get("graph0") and (rec.get("deltas") or []):
            g0 = dict_to_graph(rec["graph0"])
            d0 = dict_to_delta(rec["deltas"][0])
            nxt, probs = C.apply_checked(g0, d0, strict_valence=False)
            if nxt is not None and not probs:
                graphs.append(g0)
                items.append((rec["chain_id"], g0, d0, nxt))
                if len(items) >= n:
                    break
    vocab = F.FeatureVocab().fit(graphs)
    samples = [B.make_sample(cid, 0, "original", g0, g0, nxt, None, vocab,
                             gold_delta=d0, gold_next=nxt)
               for cid, g0, d0, nxt in items]
    return samples, items, vocab


def main():
    checks = []

    def check(name, fn):
        try:
            fn(); checks.append((name, True)); print(f"  [OK] {name}")
        except Exception as e:
            checks.append((name, False)); print(f"  [FAIL] {name}: {e}"); traceback.print_exc()

    torch.manual_seed(0)
    samples, items, vocab = build_samples(6)
    enc = Encoder(vocab); prop = P.Proposer(); rank = R.Ranker()
    models = [enc, prop, rank]

    def no_leak():
        for s in samples:
            assert "gold_delta" not in s.inputs and "gold_next" not in s.inputs
            assert s.gold_delta is not None  # 标签在样本对象，不在 inputs
    check("T5 gold 隔离（inputs 无 gold）", no_leak)

    def pipeline():
        total = torch.zeros(())
        n_rank_used = 0; n_cands = 0
        for s, (cid, g_t, d0, nxt) in zip(samples, items):
            b = B.collate([s])
            eo = enc(b)
            po = prop(eo, b)
            ck = s.inputs["cores"][0]["keys"]
            cands = P.generate_candidates(po, b, g_t, ck)
            n_cands += len(cands)
            scores = rank(eo, [cands], [ck])[0]
            gi = L.find_gold_idx(cands, nxt)
            rl = L.rank_loss(scores, gi)
            n_rank_used += int(rl["used"])
            pl = L.proposal_loss(po, d0, ck, b, g_t)
            total = total + rl["loss"] + pl
        assert torch.isfinite(total), "总损失 NaN/Inf"
        total.backward()
        ng = 0
        for m in models:
            for p in m.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), "梯度 NaN/Inf"
                    ng += 1
        assert ng > 0, "无梯度"
        print(f"     候选总数 {n_cands}，rank 损失启用 {n_rank_used}/6（clean 集含金标才启用）")
    check("整模型前向+反向（clean 流程，梯度有限）", pipeline)

    def oracle_separate():
        # Oracle 注入只走独立路径，source=oracle，不进主排序
        cid, g_t, d0, nxt = items[0]
        oc = K.inject_gold_oracle(g_t, nxt)
        assert oc.source == "oracle" and oc.valid
    check("Oracle 注入独立路径（source=oracle）", oracle_separate)

    print("\n" + "=" * 56)
    print(f"{sum(v for _, v in checks)} 通过 / {sum(not v for _, v in checks)} 失败")
    print("=" * 56)
    return 0 if all(v for _, v in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

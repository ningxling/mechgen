# -*- coding: utf-8 -*-
"""P3 beam 提议器测试：多编辑组合机制 + 候选规模/合法率 + 金标召回。"""
from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import features as F, batching as B, candidate as K
from mechgen.p3 import propose as P, losses as L
from mechgen.p3.encoder import Encoder

DATA = ROOT / "data" / "flower_minimized_v1"


def build(n=12):
    graphs, items = [], []
    for rec in read_split(str(DATA), "val"):
        if rec.get("status") == "ok" and rec.get("graph0") and (rec.get("deltas") or []):
            g0 = dict_to_graph(rec["graph0"])
            d0 = dict_to_delta(rec["deltas"][0])
            nxt, probs = C.apply_checked(g0, d0, strict_valence=False)
            if nxt is not None and not probs:
                graphs.append(g0); items.append((g0, d0, nxt))
                if len(items) >= n:
                    break
    vocab = F.FeatureVocab().fit(graphs)
    samples = [B.make_sample(f"c{i}", 0, "original", g0, g0, nxt, None, vocab,
                             gold_delta=d0, gold_next=nxt)
               for i, (g0, d0, nxt) in enumerate(items)]
    return samples, items, vocab


def main():
    torch.manual_seed(0)
    samples, items, vocab = build(12)
    enc = Encoder(vocab); prop = P.Proposer()
    enc.eval(); prop.eval()
    sizes = Counter(); n_cand = 0; n_valid = 0; n_multi = 0; recall = 0
    gold_sizes = Counter()
    with torch.no_grad():
        for s, (g_t, d0, nxt) in zip(samples, items):
            b = B.collate([s])
            eo = enc(b); po = prop(eo, b)
            ck = s.inputs["cores"][0]["keys"]
            cands = P.generate_candidates(po, b, g_t, ck)
            n_cand += len(cands)
            for c in cands:
                na, nb = c.delta.size()
                sizes[na + nb] += 1
                if c.valid:
                    n_valid += 1
                if na + nb >= 2:
                    n_multi += 1
            gi = L.find_gold_idx(cands, nxt)
            recall += int(gi is not None)
            gold_sizes[d0.size()[0] + d0.size()[1]] += 1
    print(f"样本 {len(samples)}")
    print(f"候选总数 {n_cand}（均 {n_cand/len(samples):.1f}/步），合法 {n_valid}，多编辑(Δ≥2) {n_multi}")
    print(f"候选 Δ 规模分布: {dict(sorted(sizes.items()))}")
    print(f"金标 Δ 规模分布: {dict(sorted(gold_sizes.items()))}")
    print(f"金标召回（未训练）: {recall}/{len(samples)}")
    ok = n_cand > 0 and n_multi > 0 and n_valid > 0
    print("✓ beam 多编辑组合机制正常" if ok else "✗ 机制异常")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

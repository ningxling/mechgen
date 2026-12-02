# -*- coding: utf-8 -*-
"""P3 独立单步评测（规范§6.3，三类指标严格分开）。

1. Proposal Recall@K：不注入，clean 池（组合→apply→去重）gold 覆盖率 @32/64/128。
2. Oracle Rank@K：允许注入，仅排序器诊断（不进主指标/选模）。
3. End-to-end Hit@k：不注入，gold 自然生成且排名 ≤ k（主指标）。
附：候选数、非法率、去重率、截断率。clean 流程用于选模。
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p3 import features as F, batching as B, candidate as K
from mechgen.p3 import propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder
from mechgen.p3.train import iter_samples, fit_vocab


def load_model(ckpt_path: Path, data_dir: str, vocab_chains: int = 300):
    # 确定性重拟合 vocab（与 train 同源同序），避免 JSON 键类型失配
    vocab = fit_vocab(data_dir, "train", vocab_chains)
    man_path = ckpt_path.parent / "train_manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        d_model = man["d_model"]; n_layers = man.get("n_layers", 4)
    else:
        d_model, n_layers = 128, 4
    enc = Encoder(vocab, d_model=d_model, n_layers=n_layers)
    prop = P.Proposer(d_model); rank = R.Ranker(d_model)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"]); rank.load_state_dict(ck["rank"])
    enc.eval(); prop.eval(); rank.eval()
    return enc, prop, rank, vocab


def evaluate(data_dir: str, ckpt_path: Path, split: str = "val",
             limit_chains: int = 64, ks=(1, 5, 10), pool_ks=(32, 64, 128),
             max_actions: int = 8) -> Dict[str, Any]:
    enc, prop, rank, vocab = load_model(ckpt_path, data_dir)
    n = 0
    prop_recall = {k: 0 for k in pool_ks}
    oracle_rank = {k: 0 for k in ks}
    e2e_hit = {k: 0 for k in ks}
    n_cand_tot = 0; n_illegal = 0; n_raw = 0; n_dedup = 0; n_trunc = 0
    with torch.no_grad():
        for sample, g_t in iter_samples(data_dir, split, vocab, limit_chains):
            b = B.collate([sample])
            eo = enc(b); po = prop(eo, b)
            ck = sample.inputs["cores"][0]["keys"]
            cands = P.generate_candidates(po, b, g_t, ck, max_actions=max_actions)
            n += 1; n_cand_tot += len(cands)
            n_illegal += sum(not c.valid for c in cands)
            gs = sample.gold_delta.size()[0] + sample.gold_delta.size()[1]
            if gs > max_actions:
                n_trunc += 1  # §5.3：金标超 max_actions 被截断，须报告
            valid = [c for c in cands if c.valid]
            # Proposal Recall@K（clean，不注入）
            gi = L.find_gold_idx(cands, sample.gold_next)
            for K_ in pool_ks:
                if gi is not None and gi < K_:
                    prop_recall[K_] += 1
            # End-to-end Hit@k（clean 排序，不注入）
            scores = rank(eo, [cands], [ck])[0]
            if gi is not None and scores.numel():
                order = torch.argsort(scores, descending=True).tolist()
                gold_rank = order.index(gi) + 1
                for k in ks:
                    if gold_rank <= k:
                        e2e_hit[k] += 1
            # Oracle Rank@K（注入，仅诊断）
            oc = K.inject_gold_oracle(g_t, sample.gold_next)
            oracle_pool = cands + [oc]
            ogi = len(oracle_pool) - 1
            oscores = rank(eo, [oracle_pool], [ck])[0]
            if oscores.numel():
                oorder = torch.argsort(oscores, descending=True).tolist()
                orank = oorder.index(ogi) + 1
                for k in ks:
                    if orank <= k:
                        oracle_rank[k] += 1
    res = {
        "samples": n,
        "proposal_recall@K": {str(k): round(prop_recall[k] / max(n, 1), 4) for k in pool_ks},
        "oracle_rank@K_diagnostic": {str(k): round(oracle_rank[k] / max(n, 1), 4) for k in ks},
        "end_to_end_hit@k": {str(k): round(e2e_hit[k] / max(n, 1), 4) for k in ks},
        "avg_candidates": round(n_cand_tot / max(n, 1), 1),
        "illegal_rate": round(n_illegal / max(n_cand_tot, 1), 4),
        "max_actions": max_actions,
        "gold_truncation_rate": round(n_trunc / max(n, 1), 4),
    }
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_minimized_v1"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit-chains", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = evaluate(a.data, Path(a.ckpt), a.split, a.limit_chains)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

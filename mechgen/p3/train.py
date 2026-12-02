# -*- coding: utf-8 -*-
"""P3 训练 driver（独立单步训练，clean 流程不注入 gold）。

规范§6.3：主排序 listwise 仅 clean 集含金标时启用；无金标保留提议辅助损失。
用户决策1：只训练 original 步（bridge 排除）。决策2：键级+电荷+自由基。
流式有界内存；定期检查点（可回滚）；实验日志。CPU 最小闭环可跑，全量训练待 GPU。
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List

import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import features as F, batching as B, candidate as K
from mechgen.p3 import propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder


def iter_samples(data_dir: str, split: str, vocab: F.FeatureVocab,
                 limit_chains: int = 0) -> Iterator[B.StepSample]:
    n = 0
    for rec in read_split(data_dir, split):
        if limit_chains and n >= limit_chains:
            break
        if rec.get("status") != "ok" or not rec.get("graph0"):
            continue
        dds = rec.get("deltas") or []
        if not dds:
            continue
        g0 = dict_to_graph(rec["graph0"])
        states = [g0]; cur = g0; ok = True
        deltas = []
        for dd in dds:
            d = dict_to_delta(dd)
            nxt, probs = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                ok = False; break
            states.append(nxt); cur = nxt; deltas.append((d, dd.get("kind", "original")))
        if not ok or len(states) < 2:
            continue
        g_target = states[-1]
        cond = rec.get("conditions")
        emitted = False
        for step, (d, kind) in enumerate(deltas):
            if kind != "original":
                continue
            g_t = states[step]; gold_next = states[step + 1]
            yield (B.make_sample(rec["chain_id"], step, kind, g_t, g0, g_target,
                                 cond, vocab, gold_delta=d, gold_next=gold_next,
                                 terminal_label=(step == len(deltas) - 1)), g_t)
            emitted = True
        if emitted:
            n += 1


def fit_vocab(data_dir: str, split: str, n_chains: int = 300) -> F.FeatureVocab:
    graphs = []
    for i, rec in enumerate(read_split(data_dir, split)):
        if i >= n_chains:
            break
        if rec.get("graph0"):
            graphs.append(dict_to_graph(rec["graph0"]))
    return F.FeatureVocab().fit(graphs)


def step_loss(enc, prop, rank, sample: B.StepSample, g_t: C.Graph):
    b = B.collate([sample])
    eo = enc(b); po = prop(eo, b)
    ck = sample.inputs["cores"][0]["keys"]
    cands = P.generate_candidates(po, b, g_t, ck)
    scores = rank(eo, [cands], [ck])[0]
    gi = L.find_gold_idx(cands, sample.gold_next)
    rl = L.rank_loss(scores, gi)
    pl = L.proposal_loss(po, sample.gold_delta, ck, b, g_t)
    return rl["loss"] + pl, {"rank_used": int(rl["used"]), "n_cand": len(cands),
                             "gold_hit": int(gi is not None)}


def train(data_dir: str, out_dir: str, split: str = "train",
          limit_chains: int = 128, epochs: int = 2, batch_size: int = 8,
          lr: float = 1e-3, d_model: int = 128, log_every: int = 20,
          ckpt_every: int = 1) -> Dict[str, Any]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    vocab = fit_vocab(data_dir, split)
    (out / "vocab.json").write_text(json.dumps(
        {f: m for f, m in vocab.maps.items()}, ensure_ascii=False), encoding="utf-8")
    enc = Encoder(vocab, d_model=d_model); prop = P.Proposer(d_model); rank = R.Ranker(d_model)
    params = list(enc.parameters()) + list(prop.parameters()) + list(rank.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    hist = []
    for ep in range(epochs):
        enc.train(); prop.train(); rank.train()
        t0 = time.time(); agg = {"loss": 0.0, "rank_used": 0, "n": 0, "gold_hit": 0, "n_cand": 0}
        batch_loss = torch.zeros(()); nb = 0
        for sample, g_t in iter_samples(data_dir, split, vocab, limit_chains):
            loss, m = step_loss(enc, prop, rank, sample, g_t)
            batch_loss = batch_loss + loss
            agg["loss"] += float(loss.detach()); agg["rank_used"] += m["rank_used"]
            agg["gold_hit"] += m["gold_hit"]; agg["n_cand"] += m["n_cand"]; agg["n"] += 1
            nb += 1
            if nb >= batch_size:
                opt.zero_grad(); batch_loss.backward(); opt.step()
                batch_loss = torch.zeros(()); nb = 0
            if agg["n"] % log_every == 0:
                print(f"  ep{ep} step{agg['n']} loss{agg['loss']/agg['n']:.4f} "
                      f"rank启用{agg['rank_used']}/{agg['n']} gold命中{agg['gold_hit']}", flush=True)
        if nb > 0:
            opt.zero_grad(); batch_loss.backward(); opt.step()
        rec = {"epoch": ep, "steps": agg["n"], "loss": agg["loss"] / max(agg["n"], 1),
               "rank_used": agg["rank_used"], "gold_hit": agg["gold_hit"],
               "avg_cand": agg["n_cand"] / max(agg["n"], 1), "seconds": round(time.time() - t0, 1)}
        hist.append(rec)
        print(f"epoch {ep}: {rec}", flush=True)
        if (ep + 1) % ckpt_every == 0:
            torch.save({"enc": enc.state_dict(), "prop": prop.state_dict(),
                        "rank": rank.state_dict(), "epoch": ep}, out / f"ckpt_ep{ep}.pt")
    (out / "train_history.json").write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"epochs": hist}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_minimized_v1"))
    ap.add_argument("--out", default=str(ROOT / "data" / "p3_train_minloop"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit-chains", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args(argv)
    train(a.data, a.out, a.split, a.limit_chains, a.epochs, a.batch_size, a.lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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


def _iter_record(rec: Dict[str, Any], vocab: F.FeatureVocab):
    """处理单条链记录，yield 每个 original 步 (sample, g_t)。"""
    if rec.get("status") != "ok" or not rec.get("graph0"):
        return
    dds = rec.get("deltas") or []
    if not dds:
        return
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
        return
    g_target = states[-1]
    cond = rec.get("conditions")
    for step, (d, kind) in enumerate(deltas):
        if kind != "original":
            continue
        g_t = states[step]; gold_next = states[step + 1]
        yield (B.make_sample(rec["chain_id"], step, kind, g_t, g0, g_target,
                             cond, vocab, gold_delta=d, gold_next=gold_next,
                             terminal_label=(step == len(deltas) - 1)), g_t)


def iter_samples(data_dir: str, split: str, vocab: F.FeatureVocab,
                 limit_chains: int = 0, sample_chains: int = 0, seed: int = 0):
    """流式 yield (sample, g_t)。sample_chains>0 时链级蓄水池随机抽样（代表性子集）。"""
    if sample_chains > 0:
        import random
        rng = random.Random(seed)
        reservoir = []; seen = 0
        for rec in read_split(data_dir, split):
            if rec.get("status") != "ok" or not rec.get("graph0") or not (rec.get("deltas") or []):
                continue
            seen += 1
            if len(reservoir) < sample_chains:
                reservoir.append(rec)
            else:
                j = rng.randint(0, seen - 1)
                if j < sample_chains:
                    reservoir[j] = rec
        for rec in reservoir:
            yield from _iter_record(rec, vocab)
        return
    n = 0
    for rec in read_split(data_dir, split):
        if limit_chains and n >= limit_chains:
            break
        emitted = False
        for item in _iter_record(rec, vocab):
            yield item; emitted = True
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


def step_loss(enc, prop, rank, sample: B.StepSample, g_t: C.Graph, weights=None):
    b = B.collate([sample])
    eo = enc(b); po = prop(eo, b)
    ck = sample.inputs["cores"][0]["keys"]
    cands = P.generate_candidates(po, b, g_t, ck)
    scores = rank(eo, [cands], [ck])[0]
    gi = L.find_gold_idx(cands, sample.gold_next)
    rl = L.rank_loss(scores, gi)
    pl = L.proposal_loss(po, sample.gold_delta, ck, b, g_t, weights)
    return rl["loss"] + pl, {"rank_used": int(rl["used"]), "n_cand": len(cands),
                             "gold_hit": int(gi is not None)}


def fit_class_weights(data_dir: str, split: str, vocab: F.FeatureVocab,
                      n_chains: int = 300) -> Dict[str, Any]:
    """T11/§6.4：类别权重只由 train 统计拟合（金标/非金标比），写 manifest。"""
    a_tot = a_gold = c_gold = 0
    b_tot = b_gold = new_bond = 0
    for sample, g_t in iter_samples(data_dir, split, vocab, n_chains):
        ck = sample.inputs["cores"][0]["keys"]
        ga = {k for (k, c, r, nh) in sample.gold_delta.atom_changes}
        gb = {(min(i, j), max(i, j)) for (i, j, o) in sample.gold_delta.bond_changes}
        gold_atoms = set(ga)
        for (i, j, o) in sample.gold_delta.bond_changes:
            gold_atoms.add(i); gold_atoms.add(j)
            if g_t.bonds.get((i, j), g_t.bonds.get((j, i), 0)) == 0 and o > 0:
                new_bond += 1
        a_tot += len(ck); a_gold += len(ga); c_gold += len(gold_atoms)
        ev = sample.inputs["edge_view"]
        b_tot += int((ev == 0).sum())
        b_gold += sum(1 for (i, j) in gb if (i, j) in g_t.bonds or (j, i) in g_t.bonds)

    def clamp(x):
        return round(max(1.0, min(x, 50.0)), 3)
    return {
        "atom": clamp(a_tot / max(a_gold, 1)),
        "bond": clamp(b_tot / max(b_gold, 1)),
        "pair": clamp(b_tot / max(new_bond, 1)),
        "center_pos": clamp((a_tot - c_gold) / max(c_gold, 1)),
        "_train_stats": {"atoms": a_tot, "gold_atoms": a_gold, "center_gold": c_gold,
                         "bonds": b_tot, "gold_bonds": b_gold, "new_bonds": new_bond,
                         "n_chains": n_chains, "split": split},
    }


def train(data_dir: str, out_dir: str, split: str = "train",
          limit_chains: int = 128, epochs: int = 2, batch_size: int = 8,
          lr: float = 1e-3, d_model: int = 48, n_layers: int = 2,
          log_every: int = 20, ckpt_every: int = 1, seed: int = 0) -> Dict[str, Any]:
    torch.manual_seed(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    vocab = fit_vocab(data_dir, split)
    weights = fit_class_weights(data_dir, split, vocab)
    # manifest：维度 + train 拟合权重（T11：val/test 不得改变这些）
    manifest = {"d_model": d_model, "n_layers": n_layers, "heads": 4, "seed": seed,
                "class_weights": weights, "vocab_hash": vocab.content_hash(),
                "split": split, "limit_chains": limit_chains}
    (out / "train_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    enc = Encoder(vocab, d_model=d_model, n_layers=n_layers)
    prop = P.Proposer(d_model); rank = R.Ranker(d_model)
    params = list(enc.parameters()) + list(prop.parameters()) + list(rank.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    hist = []
    for ep in range(epochs):
        enc.train(); prop.train(); rank.train()
        t0 = time.time(); agg = {"loss": 0.0, "rank_used": 0, "n": 0, "gold_hit": 0, "n_cand": 0}
        batch_loss = torch.zeros(()); nb = 0
        for sample, g_t in iter_samples(data_dir, split, vocab, limit_chains):
            loss, m = step_loss(enc, prop, rank, sample, g_t, weights)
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
    ap.add_argument("--d-model", type=int, default=48, help="小闭环基线48；全量训练128/256")
    ap.add_argument("--n-layers", type=int, default=2, help="小闭环基线2；全量4/6")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    train(a.data, a.out, a.split, a.limit_chains, a.epochs, a.batch_size, a.lr,
          d_model=a.d_model, n_layers=a.n_layers, seed=a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

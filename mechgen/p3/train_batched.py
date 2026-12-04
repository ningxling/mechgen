# -*- coding: utf-8 -*-
"""P3 批处理训练：读预计算缓存（纯 torch，无 RDKit），编码器批处理 + 提议/排序按样本切片。

候选池离线预计算（RDKit 只跑一次），训练循环只做 torch 前向/反向 → GPU 友好。
正确性：编码器批安全（MP 边样本内/cross-attn 逐样本）；提议 pair 头跨样本会错配，故按样本切片。
"""
from __future__ import annotations
import argparse
import json
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List

import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import batching as B, propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from mechgen.p3.train import fit_vocab, fit_class_weights


class CachedCand:
    __slots__ = ("delta", "valid", "sig")

    def __init__(self, delta, valid, sig):
        self.delta = delta; self.valid = valid; self.sig = sig


def iter_batches(cache_dir: Path, batch_size: int):
    buf = []
    for rec in read_cache(cache_dir):
        buf.append(rec)
        if len(buf) >= batch_size:
            yield buf; buf = []
    if buf:
        yield buf


def preload_cache(cache_dir: Path) -> List[Dict]:
    """一次性解压+反序列化全部缓存入 RAM（节点大内存），免每 epoch 重复 gzip 解压。"""
    return list(read_cache(Path(cache_dir)))


def iter_batches_mem(records: List[Dict], batch_size: int, epoch_seed: int):
    """内存缓存按 epoch 种子 shuffle 分批（确定性，保 resume 逐位等价）。"""
    g = torch.Generator().manual_seed(epoch_seed)
    order = torch.randperm(len(records), generator=g).tolist()
    buf = []
    for i in order:
        buf.append(records[i])
        if len(buf) >= batch_size:
            yield buf; buf = []
    if buf:
        yield buf


def iter_batches_stream(cache_dir: Path, batch_size: int, epoch_seed: int, shuffle_buffer: int = 2048):
    """有界 RAM 流式读取 + 确定性 buffer shuffle，避免全量缓存 preload 越过节点内存上限。"""
    import random
    rng = random.Random(epoch_seed)
    pool = []; out = []
    for rec in read_cache(Path(cache_dir)):
        pool.append(rec)
        if len(pool) > shuffle_buffer:
            out.append(pool.pop(rng.randrange(len(pool))))
            if len(out) >= batch_size:
                yield out; out = []
    rng.shuffle(pool)
    for rec in pool:
        out.append(rec)
        if len(out) >= batch_size:
            yield out; out = []
    if out:
        yield out


def _save_json_atomic(path: Path, value: Any):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _save_history_atomic(path: Path, history: List[Dict]):
    """每个 epoch 原子落盘，避免末班机时/异常终止丢失已完成的监控历史。"""
    _save_json_atomic(path, history)


def batch_loss(enc, prop, rank, batch: List[Dict], weights, device):
    samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in batch]
    b = B.collate(samples)
    eo = enc(b)
    po = prop(eo, b)  # 批安全提议器：一次批前向（GPU 全速）
    nh = eo["node_h"]; nvb = eo["node_view"]; nsb = eo["node_sample"]; nptr = b["node_ptr"]
    records = []
    for r in batch:
        rec = {"g_t": dict_to_graph(r["g_t"]), "gold_delta": dict_to_delta(r["gold_delta"]),
               "cur_keys": r["inputs"]["cores"][0]["keys"]}
        if "targets" in r:
            rec["targets"] = r["targets"]
        records.append(rec)
    pl_mean = L.proposal_loss_batched(po, b, records, weights)  # 一次批量化提议损失
    rank_sum = torch.zeros((), device=device)
    gold_hit = 0; rank_used = 0; ncand = 0
    # ② ranker 跨样本一次批打分（有预计算 cand_feats 时）
    feats = [r.get("cand_feats") for r in batch]
    scores_list = rank.forward_batched(eo, feats) if all(f is not None for f in feats) else None
    for s, rec in enumerate(batch):
        ck = records[s]["cur_keys"]
        cands = [CachedCand(dict_to_delta(cd), v, sig) for (cd, v, sig) in rec["candidates"]]
        ncand += len(cands)
        gi = next((i for i, c in enumerate(cands)
                   if c.valid and c.sig is not None and c.sig == rec["gold_next_sig"]), None)
        if scores_list is not None:
            scores = scores_list[s]
        else:
            sl = slice(int(nptr[s]), int(nptr[s + 1]))
            loc = {"node_h": nh[sl], "node_view": nvb[sl],
                   "node_sample": torch.zeros_like(nsb[sl]), "pool": eo["pool"][s:s + 1]}
            scores = rank(loc, [cands], [ck])[0]
        rl = L.rank_loss(scores, gi)
        rank_sum = rank_sum + rl["loss"]
        gold_hit += int(gi is not None); rank_used += int(rl["used"])
    total = pl_mean + rank_sum / len(batch)
    return total, {"gold_hit": gold_hit, "rank_used": rank_used,
                   "steps": len(batch), "avg_cand": ncand / len(batch)}


def val_metric(enc, prop, rank, val_cache: str, device, ks=(1, 5, 10), limit: int = 2000):
    """缓存 val 快速评估（无 RDKit）：proposal recall + e2e hit@k（ranker 排序金标）。"""
    enc.eval(); prop.eval(); rank.eval()
    n = 0; recall = 0; hit = {k: 0 for k in ks}
    with torch.no_grad():
        for batch in iter_batches(Path(val_cache), 32):
            samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in batch]
            b = B.collate(samples); eo = enc(b)
            nptr = b["node_ptr"]; nh = eo["node_h"]; nvb = eo["node_view"]; nsb = eo["node_sample"]
            feats = [r.get("cand_feats") for r in batch]
            scores_batch = rank.forward_batched(eo, feats) if all(f is not None for f in feats) else None
            for s, rec in enumerate(batch):
                if limit > 0 and n >= limit:
                    break
                sl = slice(int(nptr[s]), int(nptr[s + 1]))
                loc = {"node_h": nh[sl], "node_view": nvb[sl],
                       "node_sample": torch.zeros_like(nsb[sl]), "pool": eo["pool"][s:s + 1]}
                ck = rec["inputs"]["cores"][0]["keys"]
                cands = [CachedCand(dict_to_delta(cd), v, sig) for cd, v, sig in rec["candidates"]]
                gi = next((i for i, c in enumerate(cands)
                           if c.valid and c.sig is not None and c.sig == rec["gold_next_sig"]), None)
                n += 1
                if gi is None:
                    continue
                recall += 1
                scores = scores_batch[s] if scores_batch is not None else rank(loc, [cands], [ck])[0]
                if scores.numel():
                    order = torch.argsort(scores, descending=True).tolist()
                    gr = order.index(gi) + 1
                    for k in ks:
                        if gr <= k:
                            hit[k] += 1
    return {"val_samples": n, "val_proposal_recall": round(recall / max(n, 1), 4),
            "val_e2e_hit": {str(k): round(hit[k] / max(n, 1), 4) for k in ks}}


def train(cache_dir: str, data_dir: str, out_dir: str, split: str = "train",
          epochs: int = 8, batch_size: int = 16, lr: float = 1e-3,
          d_model: int = 48, n_layers: int = 2, seed: int = 0, device: str = "cpu",
          log_every: int = 20, ckpt_every: int = 1, val_cache: str = "", val_every: int = 1,
          resume: str = "", lr_schedule: str = "cosine", vocab_weights: str = "",
          preload: bool = False, init_weights: str = "", shuffle_buffer: int = 0,
          use_corr: bool = False):
    torch.manual_seed(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    if vocab_weights:
        import pickle
        with open(vocab_weights, "rb") as f:
            vw = pickle.load(f)
        vocab = vw["vocab"]; weights = vw["weights"]
        print(f"加载预计算 vocab/weights（{vocab_weights}），跳过原始数据拟合", flush=True)
    else:
        vocab = fit_vocab(data_dir, split)
        weights = fit_class_weights(data_dir, split, vocab)
    enc = Encoder(vocab, d_model=d_model, n_layers=n_layers, use_correspondence=use_corr).to(dev)
    prop = P.Proposer(d_model).to(dev); rank = R.Ranker(d_model).to(dev)
    params = list(enc.parameters()) + list(prop.parameters()) + list(rank.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = None
    if lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    elif lr_schedule == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(epochs // 3, 1), gamma=0.5)
    start_ep = 0; history = []
    if init_weights:
        assert not resume, "--init-weights 与 --resume 语义不同，禁止同时使用"
        init = torch.load(init_weights, map_location="cpu", weights_only=False)
        if use_corr:
            # 旧 checkpoint 没有 corr.*：只允许缺这一组参数，其余必须逐项对上
            miss, unexp = enc.load_state_dict(init["enc"], strict=False)
            assert not unexp and all(k.startswith("corr.") for k in miss), (miss, unexp)
        else:
            enc.load_state_dict(init["enc"])
        prop.load_state_dict(init["prop"]); rank.load_state_dict(init["rank"])
        print(f"warm-start 仅加载模型权重（新 optimizer/lr/epoch 起点）: {init_weights}", flush=True)
    hist_path = out / "train_history.json"
    if resume and hist_path.exists():
        try:
            history = json.loads(hist_path.read_text(encoding="utf-8"))
            if not isinstance(history, list):
                history = []
        except (OSError, json.JSONDecodeError):
            history = []
    if resume:
        # RNG 状态必须留在 CPU；map_location=dev 会把 ByteTensor 搬到 CUDA 导致 set_rng_state 报错
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"]); rank.load_state_dict(ck["rank"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if sched is not None and "sched" in ck:
            sched.load_state_dict(ck["sched"])
        if "rng" in ck:
            torch.set_rng_state(ck["rng"].cpu())
        if dev.type == "cuda" and "cuda_rng" in ck:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start_ep = ck.get("epoch", -1) + 1
        history = [h for h in history if int(h.get("epoch", -1)) < start_ep]
        print(f"续训自 {resume}，起始 epoch {start_ep}", flush=True)
    if preload and shuffle_buffer > 0:
        raise ValueError("preload 与 shuffle_buffer 互斥：全量请使用有界流式 buffer")
    # 训练初始即有 manifest；后续每个 epoch 原子更新，供中途评估/接管
    man = {"d_model": d_model, "n_layers": n_layers, "heads": 4, "seed": seed, "device": device,
           "class_weights": weights, "vocab_hash": vocab.content_hash(), "batch_size": batch_size,
           "cache_dir": cache_dir, "mode": "batched_cached", "lr_schedule": lr_schedule,
           "init_weights": init_weights, "use_corr": use_corr, "preload": preload, "shuffle_buffer": shuffle_buffer,
           "resume": resume, "epochs_total": epochs,
           "current_epoch": start_ep - 1, "state": "initialized"}
    _save_json_atomic(out / "train_manifest.json", man)
    mem = None
    if preload:
        t0 = time.time()
        mem = preload_cache(Path(cache_dir))
        print(f"预载缓存入 RAM：{len(mem)} 条，用时 {time.time()-t0:.1f}s", flush=True)
    for ep in range(start_ep, epochs):
        enc.train(); prop.train(); rank.train()
        agg = {"loss": 0.0, "gold_hit": 0, "rank_used": 0, "steps": 0, "avg_cand": 0.0}; nb = 0
        t0 = time.time()
        if mem is not None:
            batch_it = iter_batches_mem(mem, batch_size, seed * 100000 + ep)
        elif shuffle_buffer > 0:
            batch_it = iter_batches_stream(Path(cache_dir), batch_size, seed * 100000 + ep, shuffle_buffer)
        else:
            batch_it = iter_batches(Path(cache_dir), batch_size)
        for bi, batch in enumerate(batch_it):
            opt.zero_grad()
            loss, st = batch_loss(enc, prop, rank, batch, weights, dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            agg["loss"] += loss.detach().item(); agg["gold_hit"] += st["gold_hit"]; agg["rank_used"] += st["rank_used"]
            agg["steps"] += st["steps"]; agg["avg_cand"] += st["avg_cand"]; nb += 1
            if (bi + 1) % log_every == 0:
                print(f"  ep{ep} batch{bi+1} loss{agg['loss']/nb:.4f} gold{agg['gold_hit']}/{agg['steps']}", flush=True)
        if sched is not None:
            sched.step()
        rec = {"epoch": ep, "loss": agg["loss"] / nb, "gold_hit": agg["gold_hit"],
               "rank_used": agg["rank_used"], "steps": agg["steps"],
               "avg_cand": agg["avg_cand"] / nb, "lr": opt.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1)}
        if val_cache and (ep + 1) % val_every == 0:
            rec.update(val_metric(enc, prop, rank, val_cache, dev))
        history.append(rec)
        _save_history_atomic(out / "train_history.json", history)
        print(f"ep{ep} loss{rec['loss']:.4f} gold命中{rec['gold_hit']}/{rec['steps']} "
              f"rank启用{rec['rank_used']} lr{rec['lr']:.2e} 用时{rec['seconds']}s"
              + (f" val召回{rec.get('val_proposal_recall')}" if val_cache else ""), flush=True)
        if (ep + 1) % ckpt_every == 0:
            torch.save({"enc": enc.state_dict(), "prop": prop.state_dict(), "rank": rank.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict() if sched else None,
                        "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                        "epoch": ep}, out / f"ckpt_ep{ep}.pt")
        man["current_epoch"] = ep
        man["state"] = "completed" if ep + 1 >= epochs else "training"
        _save_json_atomic(out / "train_manifest.json", man)
    _save_history_atomic(out / "train_history.json", history)
    man["state"] = "completed"
    _save_json_atomic(out / "train_manifest.json", man)
    return history


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_minimized_v1"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=48)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--val-cache", default="", help="缓存 val 集，训练中快速监控召回")
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--resume", default="", help="检查点续训（恢复 optimizer/lr/epoch）")
    ap.add_argument("--init-weights", default="", help="warm-start（仅模型权重，全新 optimizer/lr/epoch）")
    ap.add_argument("--lr-schedule", default="cosine", choices=["cosine", "step", "none"])
    ap.add_argument("--vocab-weights", default="", help="预计算 vocab/weights pickle（节点免读原始数据）")
    ap.add_argument("--preload", action="store_true", help="预载缓存入 RAM + 每 epoch 种子 shuffle（仅限小缓存/确认内存足够）")
    ap.add_argument("--shuffle-buffer", type=int, default=0, help="有界内存流式 shuffle buffer（全量建议 2048）")
    ap.add_argument("--use-corr", action="store_true",
                    help="Encoder 使用 current↔target 原子对应（corr_current_target）；默认关闭以兼容旧 checkpoint")
    a = ap.parse_args(argv)
    train(a.cache, a.data, a.out, a.split, a.epochs, a.batch_size, a.lr,
          a.d_model, a.n_layers, a.seed, a.device, val_cache=a.val_cache,
          val_every=a.val_every, resume=a.resume, lr_schedule=a.lr_schedule,
          vocab_weights=a.vocab_weights, preload=a.preload, init_weights=a.init_weights,
          shuffle_buffer=a.shuffle_buffer, use_corr=a.use_corr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

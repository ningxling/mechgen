# -*- coding: utf-8 -*-
"""CoverageRanker 的真实 train-cache 小训练与严格 epoch resume。

默认只训练 edit_proj / prefix_score / feature_scale；Encoder 与旧 score 冻结。
所有 epoch 数据顺序由局部 RNG 决定，checkpoint 自包含 history/config/RNG。
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import pickle
import random
import sys
import time
import types
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mechgen.p3 import batching as B
from mechgen.p3 import coverage as V
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from mechgen.p3.ranker import Ranker


@dataclass
class TrainConfig:
    cache: str
    out: str
    init_ckpt: str
    vocab_weights: str
    split: str = "train"
    epochs: int = 1
    batch_size: int = 4
    lr: float = 1e-3
    d_model: int = 128
    n_layers: int = 4
    seed: int = 0
    device: str = "cpu"
    max_records: int = 0
    max_steps_per_epoch: int = 0
    max_prefix_pairs: int = 16
    full_weight: float = 1.0
    prefix_weight: float = 1.0
    grad_clip: float = 5.0
    lr_schedule: str = "cosine"
    shuffle_buffer: int = 0
    num_threads: int = 1
    resume: str = ""
    init_weights: str = ""


def _atomic_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _cache_provenance(cache: Path, vocab_hash: str) -> Dict[str, Any]:
    path = cache / "precompute_manifest.json"
    if not path.exists():
        raise ValueError(f"训练缓存缺少 split 证明: {path}")
    man = json.loads(path.read_text(encoding="utf-8"))
    if man.get("split") != "train":
        raise ValueError(f"禁止用 val/test 训练：cache manifest split={man.get('split')!r}")
    if man.get("vocab_hash") != vocab_hash:
        raise ValueError("缓存与 vocab_weights 的 vocab hash 不一致")
    return {"manifest": str(path), "split": man["split"],
            "vocab_hash": man["vocab_hash"], "source": man.get("source"),
            "precompute_ckpt": man.get("ckpt")}


def load_vocab_weights(path: str):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if "vocab" not in obj:
        raise KeyError("vocab_weights 缺少 vocab")
    return obj["vocab"]


def build_models(vocab, init_ckpt: str, d_model: int, n_layers: int,
                 device: torch.device) -> Tuple[Encoder, V.CoverageRanker]:
    enc = Encoder(vocab, d_model=d_model, n_layers=n_layers).to(device)
    rank = Ranker(d_model).to(device)
    with open(init_ckpt, "rb") as f:
        ck = torch.load(f, map_location="cpu", weights_only=False)
    enc.load_state_dict(ck["enc"], strict=True)
    rank.load_state_dict(ck["rank"], strict=True)
    cov = V.CoverageRanker(rank).to(device)
    return enc, cov


def configure_trainable(enc: Encoder, cov: V.CoverageRanker):
    """返回 [(name,param)]，白名单之外的参数连 requires_grad 都不保留。"""
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    cov.train()
    allowed = []
    for name, p in cov.named_parameters():
        yes = (name.startswith("edit_proj.") or name.startswith("prefix_score.")
               or name == "feature_scale")
        p.requires_grad_(yes)
        if yes:
            allowed.append((name, p))
    cov.score.eval()
    if not allowed or any(n.startswith("score.") for n, _p in allowed):
        raise AssertionError("CoverageRanker trainable 白名单错误")
    return allowed


def _iter_records(cache: Path, max_records: int) -> Iterator[Dict[str, Any]]:
    for i, rec in enumerate(read_cache(cache)):
        if max_records and i >= max_records:
            break
        yield rec


def iter_epoch_batches(cache: Path, batch_size: int, epoch_seed: int,
                       max_records: int = 0, shuffle_buffer: int = 0
                       ) -> Iterator[List[Dict[str, Any]]]:
    """有界流式读取；shuffle 只使用 epoch 局部 Random，不碰 Python 全局 RNG。"""
    if batch_size <= 0:
        raise ValueError("batch_size 必须 >0")
    rng = random.Random(epoch_seed)
    pool: List[Dict[str, Any]] = []
    out: List[Dict[str, Any]] = []

    def emit(rec):
        out.append(rec)
        if len(out) >= batch_size:
            ans = list(out)
            out.clear()
            return ans
        return None

    for rec in _iter_records(cache, max_records):
        if shuffle_buffer > 0:
            pool.append(rec)
            if len(pool) > shuffle_buffer:
                ans = emit(pool.pop(rng.randrange(len(pool))))
                if ans is not None:
                    yield ans
        else:
            ans = emit(rec)
            if ans is not None:
                yield ans
    if shuffle_buffer > 0:
        rng.shuffle(pool)
        for rec in pool:
            ans = emit(rec)
            if ans is not None:
                yield ans
    if out:
        yield list(out)


def encode_cache_batch(enc: Encoder, views: Sequence[Dict[str, Any]], enc_out_required=True):
    """输入仅来自白名单生成视图，标签对象不传入 collate/Encoder。"""
    samples = [types.SimpleNamespace(inputs=v["inputs"], kind=v["kind"]) for v in views]
    batch = B.collate(samples)
    with torch.no_grad():
        enc_out = enc(batch)
    return enc_out


def prepare_cache_batch(records: Sequence[Dict[str, Any]], seed: int,
                        max_prefix_pairs: int):
    views = [V.model_view_from_cache(r) for r in records]
    prepared = []
    for s, (rec, view) in enumerate(zip(records, views)):
        labels = V.labels_from_cache(rec)
        prepared.append(V.prepare_training_sample(
            view, labels, sample=s, seed=seed, max_prefix_pairs=max_prefix_pairs))
    return views, prepared


def _finite_loss_value(x: Optional[torch.Tensor]) -> Optional[float]:
    if x is None:
        return None
    value = float(x.detach().item())
    if not torch.isfinite(torch.tensor(value)):
        raise ValueError("loss 含 NaN/Inf")
    return value


def train_epoch(enc: Encoder, cov: V.CoverageRanker, opt: torch.optim.Optimizer,
                allowed, records_iter: Iterable[List[Dict[str, Any]]], cfg: TrainConfig,
                epoch: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    enc.eval()
    cov.train()
    cov.score.eval()
    step_history: List[Dict[str, Any]] = []
    skipped: Counter = Counter()
    batches = 0
    skipped_opt = 0
    zero_grad_steps = 0
    for batch_records in records_iter:
        batches += 1
        opt.zero_grad(set_to_none=True)
        _views, prepared = prepare_cache_batch(batch_records, cfg.seed + epoch,
                                                cfg.max_prefix_pairs)
        enc_out = encode_cache_batch(enc, _views)
        result = V.coverage_batch_loss(cov, enc_out, prepared,
                                       cfg.full_weight, cfg.prefix_weight)
        skipped.update(result["skipped"])
        loss = result["loss"]
        if loss is None:
            skipped_opt += 1
            continue
        loss_value = _finite_loss_value(loss)
        full_value = _finite_loss_value(result["full_loss"])
        prefix_value = _finite_loss_value(result["prefix_loss"])
        loss.backward()
        finite_grad = True
        sq = torch.zeros((), device=loss.device)
        nonzero_grad = False
        for _name, p in allowed:
            if p.grad is None:
                continue
            if not torch.isfinite(p.grad).all():
                finite_grad = False
                break
            sq = sq + p.grad.detach().pow(2).sum()
            nonzero_grad = nonzero_grad or bool(torch.count_nonzero(p.grad.detach()).item())
        if not finite_grad:
            raise ValueError("coverage 梯度含 NaN/Inf")
        grad_norm = float(sq.sqrt().item())
        if not nonzero_grad or grad_norm <= 0.0:
            zero_grad_steps += 1
            skipped_opt += 1
            opt.zero_grad(set_to_none=True)
            continue
        torch.nn.utils.clip_grad_norm_([p for _n, p in allowed], cfg.grad_clip)
        before = [p.detach().clone() for _n, p in allowed]
        opt.step()
        changed = sum(int(not torch.equal(a, p.detach())) for a, (_n, p) in zip(before, allowed))
        if changed == 0:
            raise RuntimeError("非零梯度 optimizer.step 后参数零更新，拒绝记为有效训练")
        new14 = cov.prefix_score[0].weight.detach()[:, 4 * cov.d_model:]
        feature_scale_value = float(cov.feature_scale.detach().item())
        new14_nonzero = int(torch.count_nonzero(new14).item())
        lr = float(opt.param_groups[0]["lr"])
        step_history.append({
            "epoch": epoch, "batch": batches - 1,
            "optimizer_step": len(step_history),
            "loss": loss_value, "full_loss": full_value, "prefix_loss": prefix_value,
            "grad_norm": grad_norm, "changed_parameters": changed, "lr": lr,
            "feature_scale": feature_scale_value, "prefix_new14_nonzero": new14_nonzero,
            "full_used": int(result["full_used"]), "prefix_pairs": int(result["prefix_pairs"]),
            "pos_gt_neg": int(result["pos_gt_neg"]),
            "skipped": result["skipped"],
        })
        if cfg.max_steps_per_epoch and len(step_history) >= cfg.max_steps_per_epoch:
            break
    if not step_history:
        raise RuntimeError(f"epoch {epoch} 无有效优化 step；skipped={dict(skipped)}，zero_grad={zero_grad_steps}")
    def avg(key):
        vals = [x[key] for x in step_history if x[key] is not None]
        return sum(vals) / len(vals) if vals else None
    total_pairs = sum(x["prefix_pairs"] for x in step_history)
    summary = {
        "epoch": epoch, "batches_seen": batches,
        "optimizer_steps": len(step_history), "skipped_optimizer_steps": skipped_opt,
        "zero_grad_steps": zero_grad_steps,
        "loss": avg("loss"), "full_loss": avg("full_loss"), "prefix_loss": avg("prefix_loss"),
        "full_used": sum(x["full_used"] for x in step_history),
        "prefix_pairs": total_pairs,
        "pos_gt_neg": sum(x["pos_gt_neg"] for x in step_history),
        "prefix_pos_gt_neg_ratio": (sum(x["pos_gt_neg"] for x in step_history) / total_pairs
                                    if total_pairs else None),
        "mean_grad_norm": avg("grad_norm"),
        "feature_scale": feature_scale_value, "prefix_new14_nonzero": new14_nonzero,
        "skipped": dict(skipped), "steps": step_history,
    }
    return summary, step_history


def _move_optimizer_state(opt: torch.optim.Optimizer, device: torch.device):
    for state in opt.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _save_checkpoint(path: Path, enc: Encoder, cov: V.CoverageRanker,
                     opt: torch.optim.Optimizer, sched, epoch: int, history,
                     cfg: TrainConfig, vocab_hash: str, provenance: Dict[str, Any]):
    payload = {
        "epoch": int(epoch), "enc": enc.state_dict(), "coverage": cov.state_dict(),
        "opt": opt.state_dict(), "sched": sched.state_dict() if sched is not None else None,
        "rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "config": asdict(cfg), "vocab_hash": vocab_hash,
        "init_ckpt": str(Path(cfg.init_ckpt).resolve()), "history": history,
        "cache_provenance": provenance,
        "trainable": ["edit_proj", "prefix_score", "feature_scale"],
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_coverage_weights(path: str, cov: V.CoverageRanker) -> Dict[str, Any]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "coverage" not in ck:
        raise KeyError("init_weights 必须是 CoverageRanker checkpoint（缺 coverage）")
    cov.load_state_dict(ck["coverage"], strict=True)
    return ck


def _check_resume_config(ck: Dict[str, Any], cfg: TrainConfig):
    # 恢复训练必须保持数据/优化口径；仅 out、总 epochs、resume/init_weights 可变化。
    keys = ("cache", "init_ckpt", "vocab_weights", "split", "batch_size", "lr",
            "d_model", "n_layers", "seed", "device", "max_records", "max_steps_per_epoch",
            "max_prefix_pairs", "full_weight", "prefix_weight", "grad_clip", "lr_schedule",
            "shuffle_buffer", "num_threads")
    old = ck.get("config") or {}
    bad = [f"{k}: {old.get(k)!r} != {getattr(cfg, k)!r}" for k in keys if old.get(k) != getattr(cfg, k)]
    if bad:
        raise ValueError("resume 配置不一致: " + "; ".join(bad))


def train(cfg: TrainConfig) -> Dict[str, Any]:
    if cfg.split != "train":
        raise ValueError("CoverageRanker 仅允许 split=train")
    if cfg.resume and cfg.init_weights:
        raise ValueError("resume 与 init_weights 语义不同，禁止同时使用")
    if cfg.epochs <= 0 or cfg.num_threads != 1:
        raise ValueError("epochs 必须>0，严格复当前实现要求 num_threads=1")
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("请求 CUDA 但当前不可用")
    dev = torch.device(cfg.device)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    vocab = load_vocab_weights(cfg.vocab_weights)
    vocab_hash = vocab.content_hash()
    provenance = _cache_provenance(Path(cfg.cache), vocab_hash)
    enc, cov = build_models(vocab, cfg.init_ckpt, cfg.d_model, cfg.n_layers, dev)
    if cfg.init_weights:
        # 仅模型权重；不读取旧 epoch/opt/sched/RNG/history。
        _load_coverage_weights(cfg.init_weights, cov)
    allowed = configure_trainable(enc, cov)
    opt = torch.optim.Adam([p for _n, p in allowed], lr=cfg.lr)
    if cfg.lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
    elif cfg.lr_schedule == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(cfg.epochs // 3, 1), gamma=0.5)
    elif cfg.lr_schedule == "none":
        sched = None
    else:
        raise ValueError(f"未知 lr_schedule: {cfg.lr_schedule}")
    start_epoch = 0
    history: List[Dict[str, Any]] = []
    if cfg.resume:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        _check_resume_config(ck, cfg)
        if ck.get("vocab_hash") != vocab_hash:
            raise ValueError("resume vocab_hash 不一致")
        enc.load_state_dict(ck["enc"], strict=True)
        cov.load_state_dict(ck["coverage"], strict=True)
        if "opt" not in ck or "sched" not in ck or "rng" not in ck or "cuda_rng" not in ck:
            raise KeyError("resume checkpoint 必须包含 opt/sched/rng/cuda_rng")
        opt.load_state_dict(ck["opt"])
        _move_optimizer_state(opt, dev)
        if sched is not None:
            if ck["sched"] is None:
                raise ValueError("scheduler 配置与 checkpoint 不一致")
            sched.load_state_dict(ck["sched"])
        elif ck["sched"] is not None:
            raise ValueError("checkpoint 有 scheduler，但新任务为 none")
        torch.set_rng_state(ck["rng"].cpu())
        random.setstate(ck["python_rng"])
        if dev.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start_epoch = int(ck["epoch"]) + 1
        history = list(ck["history"])
        if [int(x["epoch"]) for x in history] != list(range(start_epoch)):
            raise ValueError("checkpoint history 不是连续 0..epoch")
    if start_epoch >= cfg.epochs:
        raise ValueError(f"没有新 epoch：start={start_epoch}, epochs={cfg.epochs}")
    t0 = time.time()
    for ep in range(start_epoch, cfg.epochs):
        records = iter_epoch_batches(Path(cfg.cache), cfg.batch_size,
                                     epoch_seed=cfg.seed * 1000003 + ep,
                                     max_records=cfg.max_records,
                                     shuffle_buffer=cfg.shuffle_buffer)
        summary, _steps = train_epoch(enc, cov, opt, allowed, records, cfg, ep)
        lr_before = float(opt.param_groups[0]["lr"])
        if sched is not None:
            sched.step()
        summary["lr_before_schedule"] = lr_before
        summary["lr"] = float(opt.param_groups[0]["lr"])
        history.append(summary)
        _atomic_json(out / "train_history.json", history)
        _save_checkpoint(out / f"ckpt_ep{ep}.pt", enc, cov, opt, sched, ep, history,
                         cfg, vocab_hash, provenance)
        print(f"ep{ep} steps={summary['optimizer_steps']} loss={summary['loss']:.6f} "
              f"full={summary['full_loss']} prefix={summary['prefix_loss']} "
              f"grad={summary['mean_grad_norm']:.6f} lr={summary['lr']:.6g}", flush=True)
    manifest = {
        "config": asdict(cfg), "vocab_hash": vocab_hash, "init_ckpt": cfg.init_ckpt,
        "cache_provenance": provenance, "start_epoch": start_epoch,
        "last_epoch": history[-1]["epoch"], "epochs_in_checkpoint_history": len(history),
        "trainable": ["edit_proj", "prefix_score", "feature_scale"],
        "frozen": ["Encoder", "Ranker.score"],
        "wall_seconds_run": time.time() - t0,
        "note": "真实小训练只证明训练/保存/续训闭环，不是 coverage 提升证据。",
    }
    _atomic_json(out / "train_manifest.json", manifest)
    return {"history": history, "manifest": manifest,
            "last_checkpoint": str(out / f"ckpt_ep{history[-1]['epoch']}.pt")}


def load_for_inference(checkpoint: str, vocab_weights: str, device: str = "cpu"):
    """仅加载保存的模型；不恢复 opt/epoch/RNG，供 save-load 数值审计。"""
    vocab = load_vocab_weights(vocab_weights)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    enc = Encoder(vocab, d_model=cfg["d_model"], n_layers=cfg["n_layers"]).to(device)
    # 完整 coverage state 随后 strict 覆盖；不需要旧训练 optimizer 或 init checkpoint。
    cov = V.CoverageRanker(Ranker(cfg["d_model"])).to(device)
    enc.load_state_dict(ck["enc"], strict=True)
    cov.load_state_dict(ck["coverage"], strict=True)
    enc.eval(); cov.eval()
    return enc, cov, ck


def _config_from_args(a) -> TrainConfig:
    return TrainConfig(cache=a.cache, out=a.out, init_ckpt=a.init_ckpt,
                       vocab_weights=a.vocab_weights, split=a.split, epochs=a.epochs,
                       batch_size=a.batch_size, lr=a.lr, d_model=a.d_model,
                       n_layers=a.n_layers, seed=a.seed, device=a.device,
                       max_records=a.max_records, max_steps_per_epoch=a.max_steps_per_epoch,
                       max_prefix_pairs=a.max_prefix_pairs, full_weight=a.full_weight,
                       prefix_weight=a.prefix_weight, grad_clip=a.grad_clip,
                       lr_schedule=a.lr_schedule, shuffle_buffer=a.shuffle_buffer,
                       num_threads=a.num_threads, resume=a.resume, init_weights=a.init_weights)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "p3_cache_full_ep28_b128p128"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-ckpt", default=str(ROOT / "data" / "p3_full128_results" / "ckpt_ep0.pt"))
    ap.add_argument("--vocab-weights", default=str(ROOT / ".tmp" / "vocab_weights.pkl"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--max-prefix-pairs", type=int, default=16)
    ap.add_argument("--full-weight", type=float, default=1.0)
    ap.add_argument("--prefix-weight", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--lr-schedule", choices=["cosine", "step", "none"], default="cosine")
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--num-threads", type=int, default=1)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-weights", default="")
    a = ap.parse_args(argv)
    result = train(_config_from_args(a))
    print(json.dumps({"last_checkpoint": result["last_checkpoint"],
                      "last": result["history"][-1]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

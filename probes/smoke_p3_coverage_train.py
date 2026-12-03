# -*- coding: utf-8 -*-
"""真实 train 缓存 CoverageRanker 小训练：8 step + 保存/加载 + 2 step resume。"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import traceback
from typing import Any, Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3 import train_coverage as T

CACHE = ROOT / "data" / "p3_cache_full_ep28_b128p128"
INIT = ROOT / "data" / "p3_full128_results" / "ckpt_ep0.pt"
VOCAB = ROOT / ".tmp" / "vocab_weights.pkl"
OUT = ROOT / ".tmp" / "coverage_smoke_train"


def finite(x):
    return x is not None and math.isfinite(float(x))


def state_equal(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]):
    assert set(a) == set(b)
    for key in a:
        assert torch.equal(a[key], b[key]), f"save-load漂移: {key}"


def flatten_steps(history):
    return [step for epoch in history for step in epoch["steps"]]


def audit_steps(steps, expected, label):
    assert len(steps) == expected, f"{label}真实优化step {len(steps)} != {expected}"
    for step in steps:
        assert finite(step["loss"]), step
        assert finite(step["full_loss"]), f"{label} full loss缺失/非finite: {step}"
        assert finite(step["prefix_loss"]), f"{label} prefix loss缺失/非finite: {step}"
        assert finite(step["grad_norm"]) and step["grad_norm"] > 0, step
        assert step["changed_parameters"] > 0, step
        assert finite(step["feature_scale"]), step
        assert step["full_used"] > 0 and step["prefix_pairs"] > 0, step
    assert steps[0]["prefix_new14_nonzero"] > 0, f"{label}第一个真实step后新增14列仍全零"


def aggregate_skipped(history):
    total = Counter()
    for epoch in history:
        total.update(epoch.get("skipped", {}))
        total["skipped_optimizer_steps"] += int(epoch.get("skipped_optimizer_steps", 0))
        total["zero_grad_steps"] += int(epoch.get("zero_grad_steps", 0))
    return dict(total)


def main() -> int:
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    failures = []
    details: Dict[str, Any] = {}

    def check(name, fn):
        try:
            value = fn()
            if value is not None:
                details[name] = value
            checks.append({"name": name, "passed": True})
            print(f"  [OK] {name}", flush=True)
            return True
        except Exception as exc:
            failure = {"name": name, "error": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc()}
            checks.append({"name": name, "passed": False, "error": failure["error"]})
            failures.append(failure)
            print(f"  [FAIL] {name}: {failure['error']}", flush=True)
            traceback.print_exc()
            return False

    cfg = T.TrainConfig(
        cache=str(CACHE), out=str(OUT / "initial"), init_ckpt=str(INIT), vocab_weights=str(VOCAB),
        split="train", epochs=2, batch_size=4, lr=1e-3, d_model=128, n_layers=4,
        seed=17, device="cpu", max_records=16, max_steps_per_epoch=4,
        max_prefix_pairs=8, full_weight=1.0, prefix_weight=1.0, grad_clip=5.0,
        lr_schedule="cosine", shuffle_buffer=0, num_threads=1)
    initial = None

    def real_training():
        nonlocal initial
        initial = T.train(cfg)
        steps = flatten_steps(initial["history"])
        audit_steps(steps, 8, "initial")
        man = initial["manifest"]
        assert man["cache_provenance"]["split"] == "train"
        assert man["trainable"] == ["edit_proj", "prefix_score", "feature_scale"]
        assert man["frozen"] == ["Encoder", "Ranker.score"]
        assert all(epoch["optimizer_steps"] == 4 for epoch in initial["history"])
        return {"optimizer_steps": len(steps),
                "losses": [x["loss"] for x in steps],
                "full_losses": [x["full_loss"] for x in steps],
                "prefix_losses": [x["prefix_loss"] for x in steps],
                "grad_norms": [x["grad_norm"] for x in steps],
                "changed_parameters": [x["changed_parameters"] for x in steps],
                "feature_scale_after_step": [x["feature_scale"] for x in steps],
                "prefix_new14_nonzero_after_step": [x["prefix_new14_nonzero"] for x in steps],
                "skipped": aggregate_skipped(initial["history"]),
                "manifest": man}
    trained = check("真实train缓存2 epochs×4 optimizer steps，full/prefix/grad均有限且非零", real_training)

    def save_load():
        assert initial is not None
        final_path = Path(initial["last_checkpoint"])
        direct = torch.load(final_path, map_location="cpu", weights_only=False)
        enc, cov, loaded = T.load_for_inference(str(final_path), str(VOCAB))
        state_equal(direct["enc"], enc.state_dict())
        state_equal(direct["coverage"], cov.state_dict())
        assert loaded["history"] == initial["history"]
        assert loaded["epoch"] == 1
        for key in ("opt", "sched", "rng", "cuda_rng", "config", "vocab_hash", "init_ckpt"):
            assert key in direct, key
        new14 = direct["coverage"]["prefix_score.0.weight"][:, 4 * 128:]
        assert torch.count_nonzero(new14).item() > 0
        return {"checkpoint": str(final_path), "history_epochs": len(loaded["history"]),
                "vocab_hash": loaded["vocab_hash"],
                "feature_scale": float(direct["coverage"]["feature_scale"]),
                "prefix_new14_nonzero": int(torch.count_nonzero(new14)),
                "prefix_new14_abs_max": float(new14.abs().max())}
    if trained:
        check("checkpoint保存/加载state与history不漂，审计字段齐全", save_load)

    # 短 resume 保持原数据/优化口径，仅延长总 epoch 数。
    def equivalent_resume():
        assert initial is not None
        resume_cfg = replace(cfg, out=str(OUT / "resumed"), epochs=3,
                             resume=initial["last_checkpoint"])
        resumed = T.train(resume_cfg)
        assert len(resumed["history"]) == 3
        assert resumed["history"][:2] == initial["history"]
        new_steps = flatten_steps(resumed["history"][2:])
        audit_steps(new_steps, 4, "resume")
        ck = torch.load(resumed["last_checkpoint"], map_location="cpu", weights_only=False)
        assert ck["epoch"] == 2 and ck["history"] == resumed["history"]
        assert ck["sched"]["last_epoch"] == 3
        return {"new_optimizer_steps": len(new_steps),
                "new_losses": [x["loss"] for x in new_steps],
                "new_grad_norms": [x["grad_norm"] for x in new_steps],
                "history_preserved": True,
                "scheduler_last_epoch": ck["sched"]["last_epoch"],
                "feature_scale_after_step": [x["feature_scale"] for x in new_steps],
                "prefix_new14_nonzero_after_step": [x["prefix_new14_nonzero"] for x in new_steps],
                "skipped": aggregate_skipped(resumed["history"][2:]),
                "checkpoint": resumed["last_checkpoint"]}
    if trained:
        check("从真实epoch1 checkpoint短resume：history保留并新增4个有效step", equivalent_resume)

    passed = sum(x["passed"] for x in checks)
    failed = len(checks) - passed
    summary = {
        "passed": passed, "failed": failed, "checks": checks, "failures": failures,
        "details": details, "cache": str(CACHE), "init_ckpt": str(INIT),
        "vocab_weights": str(VOCAB), "config": initial["manifest"]["config"] if initial else None,
        "note": "8+4个真实更新只验证训练闭环；未声称coverage提升。",
    }
    # resumed 的 config/history 另存于其 checkpoint 与 train_manifest.json。
    report_path = OUT / "smoke_results.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 64, flush=True)
    print(f"{passed} 通过 / {failed} 失败；报告 {report_path}", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

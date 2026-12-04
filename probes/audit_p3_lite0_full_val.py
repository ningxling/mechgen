# -*- coding: utf-8 -*-
"""全量Lite-0 val与流式内存/断点产物验收；不重新生成、不改变gold。"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3.precompute import read_cache
from probes import lite0_stream_select as stream
from probes.probe_p3_diverse_ab import _paired_delta


def exact_binomial(gains, losses):
    n = gains + losses
    if not n:
        return 1.0, 0.0
    kmax = min(gains, losses)
    logs = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            - n * math.log(2.0) for k in range(kmax + 1)]
    mx = max(logs)
    logp = min(0.0, math.log(2.0) + mx + math.log(sum(math.exp(x - mx) for x in logs)))
    return math.exp(logp), logp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", default=str(ROOT / "data/p3_lite0_score_first_ep2_val41745.json"))
    ap.add_argument("--profile", default=str(ROOT / "data/p3_lite0_fullval_profile.json"))
    args = ap.parse_args(argv)
    p = Path(args.result)
    result = json.loads(p.read_text(encoding="utf-8"))
    progress = Path(result["progress"])
    if not progress.is_absolute():
        progress = ROOT / progress
    parsed = [json.loads(x) for x in progress.read_text(encoding="utf-8").splitlines() if x]
    assert parsed[0]["config"] == result["config"]
    rows = parsed[1:]
    n = len(rows)
    assert n == result["n"] == 41745
    assert len({x["cache_index"] for x in rows}) == n
    cfg = result["config"]
    assert cfg["stride"] == 1 and cfg["limit"] == n and cfg["pool"] == 128
    assert cfg["max_actions"] == 8 and cfg["top_edits"] == 96 and cfg["threads"] == 1
    assert cfg["original_ranker_forward_direct"] and not cfg["gold_injection"]
    assert not cfg["coverage_checkpoint_used"]
    assert hashlib.sha256(Path(cfg["ckpt"]).read_bytes()).hexdigest() == cfg["ckpt_sha256"]
    assert hashlib.sha256((ROOT / "probes/probe_p3_lite0_score_first.py").read_bytes()).hexdigest() == cfg["probe_sha256"]
    assert result["selection"]["cache_steps_verified"] == n
    assert result["selection"]["grid_positions"] == list(range(n))
    for i, x in enumerate(rows):
        assert x["sample_i"] == x["cache_index"] == i
        assert x["model_stats"]["scored_completed"] == x["completed_unique"]
        assert x["raw_completed"] >= x["completed_unique"] >= 0
        assert 0 <= x["model_stats"]["apply_checked"] <= x["completed_unique"]
        assert 0 <= x["raw_n"] <= 128 and 0 <= x["model_n"] <= 128
        assert x["replay_equal"] is True
        if x["apply_first_checked"] is not None:
            assert x["apply_first_signatures_equal"] is True
            assert x["apply_first_checked"] >= x["model_stats"]["apply_checked"]
    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    assert profile["success"] and profile["mode"] == "stream_real_generation"
    assert profile["memory_limit_gb"] == 8.0
    assert profile["original_probe_sha256"] == cfg["probe_sha256"]
    max_peak = max(profile["initial"]["peak_working_set_mb"],
                   profile["final"]["peak_working_set_mb"],
                   *(x["memory"]["peak_working_set_mb"] for x in profile["memory_samples"]))
    assert max_peak < 8 * 1024, f"内存峰值超过保护线: {max_peak}"
    baseline = [bool(x["raw_hit"]) for x in rows]
    model = [bool(x["model_hit"]) for x in rows]
    paired = _paired_delta(baseline, model, [True] * n, 20261204, 5000)
    assert paired == result["paired"]
    exact_p, log_p = exact_binomial(paired["new_hit_vs_baseline"], paired["lost_hit_vs_baseline"])

    def group_stats(fn):
        idx = [i for i, x in enumerate(rows) if fn(x)]
        gain = sum(model[i] and not baseline[i] for i in idx)
        loss = sum(baseline[i] and not model[i] for i in idx)
        return {"n": len(idx), "new_hit": gain, "lost_hit": loss,
                "delta_pp": round(100 * sum(model[i] - baseline[i] for i in idx) / max(len(idx), 1), 4)}
    groups = {name: group_stats(fn) for name, fn in (("step0", lambda x: x["step"] == 0),
              ("step_gt0", lambda x: x["step"] > 0),
              ("new_bond", lambda x: x["gold_new_bond"]),
              ("no_new_bond", lambda x: not x["gold_new_bond"]),
              ("delta_size4", lambda x: x["gold_delta_size"] == 4),
              ("delta_size6", lambda x: x["gold_delta_size"] == 6))}
    for name, sub in groups.items():
        assert sub["delta_pp"] == result["groups"][name]["delta_pp"], name

    # 生成结束之后读取标签做多键分析，不是候选生成的gold注入
    bond_buckets = {1: [], 2: [], 3: [], 4: [], ">4": []}
    for i, rec in enumerate(read_cache(cfg["cache"])):
        nb = len(rec["gold_delta"].get("bond") or [])
        bucket = nb if nb <= 4 else ">4"
        assert i == rows[i]["cache_index"]
        bond_buckets[bucket].append((baseline[i], model[i]))
        if (i + 1) % 512 == 0:
            stream.process_memory(8.0)
        if i + 1 == n:
            break
    bond_groups = {}
    for k, pairs in bond_buckets.items():
        gain = sum(m and not b for b, m in pairs)
        loss = sum(b and not m for b, m in pairs)
        bond_groups[str(k)] = {"n": len(pairs), "new_hit": gain, "lost_hit": loss,
                               "delta_pp": round(100 * sum(int(m) - int(b) for b, m in pairs) / max(len(pairs), 1), 4)}
    assert sum(x["n"] for x in bond_groups.values()) == n

    timings = {}
    for key in ("shared_ms", "raw_ms", "model_ms"):
        a = np.asarray([x[key] for x in rows], dtype=np.float64)
        timings[key] = {"mean": float(a.mean()), "p50": float(np.quantile(a, 0.5)),
                        "p95": float(np.quantile(a, 0.95)), "p99": float(np.quantile(a, 0.99))}
    cost = {key: result["cost"][key] for key in ("raw_apply_mean", "score_first_apply_mean",
            "scored_completed_mean", "completed_unique_mean", "apply_first_mean_on_first16")}
    cost["score_vs_raw_apply_ratio"] = cost["score_first_apply_mean"] / cost["raw_apply_mean"]
    audit = {"passed": True, "n": n, "unique_consecutive_cache_indices": True,
             "complete_grid_no_duplicate": True, "code_and_checkpoint_hash_match": True,
             "stream_peak_working_set_mb": max_peak, "memory_limit_gb": 8.0,
             "profile_seconds": profile["seconds"], "overall": result["overall"],
             "paired": paired, "mcnemar_exact_two_sided_p": exact_p,
             "mcnemar_log_two_sided_p": log_p,
             "groups": groups, "bond_change_groups": bond_groups,
             "cost": cost, "timing": timings,
             "scope": "全量val、单步候选pool覆盖，非固定缓存历史分数，非完整机理路径或P4"}
    out = p.with_name(p.stem + "_audit.json")
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FULL_VAL_LITE0_AUDIT PASSED")
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

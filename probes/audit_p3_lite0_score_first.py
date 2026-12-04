# -*- coding: utf-8 -*-
"""Lite-0 score-first 819步逐项产物对账与精确配对统计。"""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.probe_p3_diverse_ab import _paired_delta


def main():
    result_path = ROOT / "data/p3_lite0_score_first_ep2_val819.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    progress = Path(result["progress"])
    if not progress.is_absolute():
        progress = ROOT / progress
    parsed = [json.loads(x) for x in progress.read_text(encoding="utf-8").splitlines() if x]
    assert parsed[0]["config"] == result["config"]
    rows = parsed[1:]
    n = result["n"]
    assert n == len(rows) == result["selection"]["n"] == 819
    assert len({x["cache_index"] for x in rows}) == n
    for pos in result["selection"]["grid_positions"]:
        assert isinstance(pos, int) and 0 <= pos < result["selection"]["stride_grid_n"]
    expected_codes = hashlib.sha256((ROOT / "probes/probe_p3_lite0_score_first.py").read_bytes()).hexdigest()
    assert result["config"]["probe_sha256"] == expected_codes
    ckpt_hash = hashlib.sha256(Path(result["config"]["ckpt"]).read_bytes()).hexdigest()
    assert ckpt_hash == result["config"]["ckpt_sha256"]
    assert result["config"]["original_ranker_forward_direct"]
    for i, x in enumerate(rows):
        assert x["sample_i"] == i
        pos = result["selection"]["grid_positions"][i]
        assert x["cache_index"] == result["selection"]["start"] + pos * result["selection"]["stride"]
        assert x["completed_unique"] == x["model_stats"]["scored_completed"]
        assert x["raw_completed"] >= x["completed_unique"] >= 0
        assert 0 <= x["raw_n"] <= 128 and 0 <= x["model_n"] <= 128
        assert 0 <= x["model_stats"]["apply_checked"] <= x["completed_unique"]
        assert x["replay_equal"] is True
        if x["apply_first_checked"] is not None:
            assert x["apply_first_signatures_equal"] is True
            assert x["apply_first_checked"] >= x["model_stats"]["apply_checked"]
        if x["native_signatures_equal"] is not None:
            assert x["native_signatures_equal"] is True
    native_hits = [bool(x["raw_hit"]) for x in rows]
    model_hits = [bool(x["model_hit"]) for x in rows]
    paired = _paired_delta(native_hits, model_hits, [True] * n, 20261204, 5000)
    assert paired == result["paired"]
    gains, losses = paired["new_hit_vs_baseline"], paired["lost_hit_vs_baseline"]
    discordant = gains + losses
    exact_p = min(1.0, 2.0 * math.ldexp(float(sum(math.comb(discordant, k)
                    for k in range(min(gains, losses) + 1))), -discordant)) if discordant else 1.0

    strata = {}
    for name, fn in (("step0", lambda x: x["step"] == 0),
                     ("step_gt0", lambda x: x["step"] > 0),
                     ("new_bond", lambda x: x["gold_new_bond"]),
                     ("no_new_bond", lambda x: not x["gold_new_bond"]),
                     ("delta_size4", lambda x: x["gold_delta_size"] == 4),
                     ("delta_size6", lambda x: x["gold_delta_size"] == 6)):
        idx = [i for i, x in enumerate(rows) if fn(x)]
        gains_s = sum(model_hits[i] and not native_hits[i] for i in idx)
        losses_s = sum(native_hits[i] and not model_hits[i] for i in idx)
        strata[name] = {"n": len(idx), "new_hit": gains_s, "lost_hit": losses_s,
                        "delta_pp": round(100 * sum(model_hits[i] - native_hits[i] for i in idx) / max(len(idx), 1), 4)}

    raw_apply = sum(x["raw_stats"]["apply_checked"] for x in rows) / n
    late_apply = sum(x["model_stats"]["apply_checked"] for x in rows) / n
    first = [x for x in rows if x["apply_first_checked"] is not None]
    pre_mean = sum(x["apply_first_checked"] for x in first) / len(first)
    late_first_mean = sum(x["model_stats"]["apply_checked"] for x in first) / len(first)
    cost = {"raw_apply_mean": raw_apply, "score_first_apply_mean": late_apply,
            "score_first_vs_raw_apply_ratio": late_apply / raw_apply,
            "model_ms_vs_raw_finalize_ratio": result["cost"]["model_ms_mean"] / result["cost"]["raw_ms_mean"],
            "shared_prefix_ms_mean": result["cost"]["shared_ms_mean"],
            "first16_apply_first_mean": pre_mean,
            "first16_score_first_mean": late_first_mean,
            "first16_apply_reduction_ratio": pre_mean / late_first_mean,
            "scored_completed_mean": result["cost"]["scored_completed_mean"],
            "note": "apply-first均值只基于实际执行的前16个819网格样本，不外推为819全量before/after"}
    checks = result["audit"]
    assert checks["native_equivalence_n"] == 8
    assert checks["apply_first_equivalence_n"] == 16
    assert checks["replay_equal_n"] == n
    assert checks["max_original_vs_coverage_score_diff"] == 0.0
    assert result["config"]["pool"] == 128 and not result["config"]["gold_injection"]
    audit = {"passed": True, "n": n, "data_rows_unique": True,
             "code_and_checkpoint_hash_verified": True,
             "pool_and_completed_cost_consistent": True,
             "paired": paired, "mcnemar_exact_two_sided_p_unrounded": exact_p,
             "strata": strata, "cost": cost,
             "notes": ["强控制：同completed源、原Ranker.forward、无gold注入、pool=128、signature去重", "不把819步在线结果称为固定缓存全量val/test或完整机理成功率", "不把一组新模型prefix训练效果混入本次Ranker重排收益"]}
    out = result_path.with_name(result_path.stem + "_audit.json")
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("LITE0_819_ARTIFACT_AUDIT PASSED")
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

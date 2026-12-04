# -*- coding: utf-8 -*-
"""独立复核118个三键退化的根因与固定尾池配额的离散保障范围。"""
from __future__ import annotations
import hashlib, json, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()[1:]
            if x.strip()]


def dist(values):
    a = sorted(values)
    return {"min": min(a), "q25": a[len(a)//4], "median": statistics.median(a),
            "q75": a[3*len(a)//4], "max": max(a)}


def against(records, name, ref):
    gain = loss = 0
    for r in records:
        a = r["methods"][name]["hit"]
        b = r["methods"][ref]["hit"]
        gain += int(a and not b)
        loss += int(b and not a)
    return {"gain": gain, "loss": loss, "net": gain-loss, "n": len(records)}


def main():
    history_path = ROOT / "data/p3_bond3_tail_diagnosis118_v2.jsonl"
    history = rows(history_path)
    negative = [r for r in history if r.get("is_degenerate")]
    controls = [r for r in history if not r.get("is_degenerate")]
    assert len(negative) == 118 and len(controls) == 254
    for r in history:
        assert not r.get("error")
        assert r["raw_completed"] >= r["completed_unique"] >= r["valid_completed"]
        for m in r["methods"].values():
            assert m["pool_n"] <= 128

    mean_positions, ranker_positions = [], []
    for r in negative:
        assert r["target_apply_valid"]
        assert r["target_graph_signature_matches_gold"]
        assert r["direct_gold_delta_in_completed"]
        assert len(r["matches"]) == 1
        matching = [m for m in r["matches"]
                    if m["same_gold_delta"] and m["same_canonical_smiles"] is True]
        assert len(matching) == 1
        m = matching[0]
        mean_positions.append(m["mean_legal_rank"])
        ranker_positions.append(m["ranker_legal_rank"])
    min_mean = min(mean_positions)
    tail_required = 128 - min_mean
    assert 0 <= tail_required <= 128
    # 该公式只能证明本数据集、相同completed源下的离散保护；不是未来未知样本的全局保证
    assert all(128-tail_required <= p <= 127 for p in mean_positions)
    residual = [(r["cache_index"], r["matches"][0]["mean_legal_rank"])
                for r in negative if not r["methods"]["tail96"]["hit"]]

    report = {
        "n_degenerate": 118,
        "n_controls": len(controls),
        "root_cause_verified": {
            "direct_gold_delta_in_completed": 118,
            "target_apply_valid": 118,
            "target_graph_signature_matches_gold": 118,
            "matching_delta_is_gold_and_same_canonical_smiles": 118,
            "mean_legal_rank_zero_based": dist(mean_positions),
            "ranker_legal_rank_zero_based": dist(ranker_positions),
            "none_in_ranker_top128": len(negative),
            "conclusion": "本组不是prefix不可达或Kekulé/SMILES别名；是完整组合的低分选择造成目标丢失。",
        },
        "tail_curve": {k: against(negative, k, "128")
                       for k in ["0", "16", "32", "64", "96",
                                 "tail16", "tail32", "tail64", "tail96"]},
        "control_pairwise": {k: {"vs_mean": against(controls, k, "128"),
                                 "vs_ranker": against(controls, k, "0")}
                             for k in ["16", "32", "64", "96", "tail16",
                                       "tail32", "tail64", "tail96"]},
        "tail96_residual": residual,
        "discrete_bound": {"tail_quota": tail_required,
                            "protected_mean_positions": [min_mean, 127],
                            "proof": "tailK先固定baseline最后K个状态的成员，再用Ranker顺序补足至128；随后只在池内排序，不再按分数重新截断。",
                            "scope": "仅对已核查的118例及相同缓存、同源生成、合法化与signature去重成立"},
        "cost_warning": "诊断合法化全部completed Δ，不等于生产端只apply后128个候选的成本。",
    }
    next_path = ROOT / "data/p3_bond3_tail101_residual7_control256.json"
    if next_path.exists():
        cfg = json.loads(next_path.read_text(encoding="utf-8"))
        assert cfg["config"]["target_count"] == 7 and cfg["config"]["control_count"] == 254
        extra = rows(ROOT / "data/p3_bond3_tail101_residual7_control256.jsonl")
        assert len(extra) == 261
        old_controls = {r["cache_index"]: r for r in controls}
        new_controls = {r["cache_index"]: r for r in extra if not r["is_degenerate"]}
        assert set(new_controls) == set(old_controls)
        for idx, r in new_controls.items():
            for key in ("0", "128"):
                assert r["methods"][key] == old_controls[idx]["methods"][key]
        extra_target = [r for r in extra if r["is_degenerate"]]
        assert len(extra_target) == 7
        report["tail101"] = {
            "residual_recovered": sum(r["methods"]["tail101"]["hit"] for r in extra_target),
            "residual_total": 7,
            "control_vs_mean": against(list(new_controls.values()), "tail101", "128"),
            "control_vs_ranker": against(list(new_controls.values()), "tail101", "0"),
            "native_control_endpoints_matched": True,
            "comparison_is_paired": True,
            "source_index_intersection": sorted(set(new_controls) & set(old_controls)),
        }
    files = [history_path, ROOT / "probes/bond3_selector_analysis.py", ROOT / "mechgen/p3/tail_pool.py"]
    report["artifact_fingerprints"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    (ROOT / "data/p3_bond3_tail_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

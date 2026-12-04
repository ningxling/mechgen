# -*- coding: utf-8 -*-
"""合并4个Lite-0 worker：只验收cache_index并集，避免重写不同slice身份。"""
from __future__ import annotations
import argparse, hashlib, json, os, statistics
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3.precompute import read_cache
from probes import lite0_stream_select as stream
from probes.audit_p3_lite0_full_val import stable_paired_delta as _paired_delta

N = 41745


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-root", default=str(ROOT / ".tmp"))
    ap.add_argument("--prefix", default="lite0_parallel_full_")
    ap.add_argument("--parent", default=str(ROOT / "data/p3_lite0_fullval_parent_checkpoint.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/p3_lite0_score_first_ep2_val41745_merged.json"))
    ap.add_argument("--profile-out", default=str(ROOT / "data/p3_lite0_fullval_parallel_profile.json"))
    args = ap.parse_args(argv)
    profile_out = Path(args.profile_out).resolve()
    if profile_out.exists():
        raise FileExistsError(f"并行组profile已存在，拒绝覆盖: {profile_out}")
    parent = Path(args.parent).resolve()
    outline_root = Path(args.out).resolve()
    output_rows_path = outline_root.with_suffix(".jsonl")
    if outline_root.exists() or output_rows_path.exists():
        raise FileExistsError("最终合并结果已存在，拒绝覆盖；需要新路径")
    if parent in (outline_root, output_rows_path):
        raise ValueError("不得覆盖原parent快照")
    parent_header = read_jsonl(parent)[0]["config"]
    assert parent_header["stride"] == 1 and parent_header["limit"] == N
    parent_sha = sha256(parent)

    by_id = {}
    worker_meta = []
    memory_peaks = []
    parent_counts = set()
    partial_tails = set()
    for wid in range(4):
        expected = (N - wid + 3) // 4
        base = Path(args.worker_root) / f"{args.prefix}w{wid}"
        result_path = base.with_suffix(".json")
        profile_path = base.with_name(base.name + "_profile.json")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        p = profile["parent_partition"]
        config = result["config"]
        assert config["limit"] == expected and config["stride"] == 4
        assert result["n"] == expected
        assert profile["success"] and profile["mode"] == "mod_worker_resume"
        assert profile["runtime_function_pointers_restored"] is True
        actual = profile["actual_parameters"]
        assert actual["worker_id"] == wid and actual["num_workers"] == 4
        assert actual["start"] == wid and actual["stride"] == 4
        assert profile["per_worker_memory_limit_gb"] == 1.75
        assert result["selection"]["start"] == wid and result["selection"]["stride"] == 4
        assert result["selection"]["n"] == expected
        assert result["selection"]["cache_steps_verified"] == N
        assert p["worker_id"] == wid and p["num_workers"] == 4
        assert Path(p["parent_path"]) == parent
        assert p["parent_sha256_including_partial"] == parent_sha
        assert p["parent_snapshot_stable_during_partition"] is True
        assert p["native_control_rows"] == 2 and p["apply_first_control_rows"] == 4
        assert result["audit"]["native_equivalence_n"] == 2
        assert result["audit"]["apply_first_equivalence_n"] == 4
        for key, value in parent_header.items():
            if key not in ("limit", "stride"):
                assert config[key] == value, (wid, key)
        assert p["worker_config"] == config
        parent_counts.add(p["parent_rows_complete"])
        partial = json.dumps(p["partial_tail"], sort_keys=True)
        partial_tails.add(partial)
        memory_peaks.append(profile["peak_working_set_mb"])
        local_seen = set()
        lines = read_jsonl(result["progress"])
        assert lines[0]["type"] == "config" and lines[0]["config"] == config
        assert len(lines) == expected + 1, (wid, len(lines), expected)
        for row in lines[1:]:
            cache_index = row["cache_index"]
            assert 0 <= cache_index < N and cache_index % 4 == wid, (wid, cache_index)
            if cache_index >= p["parent_rows_complete"]:
                ordinal = row["sample_i"]
                assert 0 <= ordinal < len(result["selection"]["grid_positions"])
                global_expected = wid + result["selection"]["grid_positions"][ordinal] * 4
                assert global_expected == cache_index, (wid, ordinal, global_expected, cache_index)
                row = dict(row)
                row["worker_id"] = wid
                row["worker_sample_i"] = ordinal
                row["sample_i"] = cache_index
            else:
                # 从parent复制的历史保持原值；partition已验证serial sample_i与cache index一致
                assert row["sample_i"] == cache_index, (wid, cache_index, row["sample_i"])
                row = dict(row)
                row["worker_id"] = "sequential_or_copied"
                row["worker_sample_i"] = row["sample_i"]
            assert cache_index not in by_id and cache_index not in local_seen, (wid, cache_index)
            assert row["replay_equal"] is True
            assert row["completed_unique"] == row["model_stats"]["scored_completed"]
            assert 0 <= row["model_stats"]["apply_checked"] <= row["completed_unique"]
            assert 0 <= row["raw_n"] <= 128 and 0 <= row["model_n"] <= 128
            by_id[cache_index] = row
            local_seen.add(cache_index)
        assert len(local_seen) == expected
        worker_meta.append({"worker_id": wid, "n": expected,
                            "start_cache_index": min(local_seen),
                            "end_cache_index": max(local_seen),
                            "parent_raw": str(result_path), "progress": str(result["progress"]),
                            "profile": str(profile_path),
                            "seconds": result["seconds"],
                            "peak_working_set_mb": profile["peak_working_set_mb"],
                            "source_worker_sha256": profile["worker_sha256"],
                            "config_file_sha256": sha256(result_path),
                            "profile_sha256": sha256(profile_path)})
    assert partial_tails == {next(iter(partial_tails))}
    assert parent_counts == {next(iter(parent_counts))}
    expected_indices = list(range(N))
    assert sorted(by_id) == expected_indices, "分片合并有缺失或非法id"
    rows = [by_id[i] for i in expected_indices]
    baseline = [bool(x["raw_hit"]) for x in rows]
    model = [bool(x["model_hit"]) for x in rows]
    paired = _paired_delta(baseline, model, [True] * N, 20261204, 5000)
    _, selection = stream.select_records(N, N, N, 1, 0, limit_gb=8.0)
    checks = {"native_equivalence_n": sum(x["native_signatures_equal"] is True for x in rows),
              "apply_first_equivalence_n": sum(x["apply_first_signatures_equal"] is True for x in rows),
              "replay_equal_n": sum(x["replay_equal"] for x in rows),
              "max_original_vs_coverage_score_diff": max(x["max_original_vs_adapter_score_diff"] or 0.0 for x in rows)}
    assert checks["native_equivalence_n"] == 8
    assert checks["apply_first_equivalence_n"] == 16
    assert checks["replay_equal_n"] == N
    assert checks["max_original_vs_coverage_score_diff"] == 0.0

    def summ():
        return {key: {"n": sum(x[key] for x in rows),
                      "recall": round(sum(x[key] for x in rows) / N, 4)}
                for key in ("raw_hit", "model_hit")}
    groups = {}
    for name, fn in (("step0", lambda x: x["step"] == 0),
                     ("step_gt0", lambda x: x["step"] > 0),
                     ("new_bond", lambda x: x["gold_new_bond"]),
                     ("no_new_bond", lambda x: not x["gold_new_bond"]),
                     ("delta_size4", lambda x: x["gold_delta_size"] == 4),
                     ("delta_size6", lambda x: x["gold_delta_size"] == 6)):
        sub = [x for x in rows if fn(x)]
        groups[name] = {"n": len(sub), "raw_hit": sum(x["raw_hit"] for x in sub),
                        "model_hit": sum(x["model_hit"] for x in sub),
                        "delta_pp": round(100 * sum(x["model_hit"] - x["raw_hit"] for x in sub) / max(len(sub), 1), 4)}
    result = {"config": parent_header, "selection": selection, "n": N,
              "overall": summ(), "paired": paired, "groups": groups,
              "cost": {"raw_apply_mean": statistics.fmean(x["raw_stats"]["apply_checked"] for x in rows),
                       "score_first_apply_mean": statistics.fmean(x["model_stats"]["apply_checked"] for x in rows),
                       "scored_completed_mean": statistics.fmean(x["model_stats"]["scored_completed"] for x in rows),
                       "completed_unique_mean": statistics.fmean(x["completed_unique"] for x in rows),
                       "raw_completed_mean": statistics.fmean(x["raw_completed"] for x in rows),
                       "apply_first_mean_on_first16": statistics.fmean(x["apply_first_checked"] for x in rows if x["apply_first_checked"] is not None),
                       "shared_ms_mean": statistics.fmean(x["shared_ms"] for x in rows),
                       "raw_ms_mean": statistics.fmean(x["raw_ms"] for x in rows),
                       "model_ms_mean": statistics.fmean(x["model_ms"] for x in rows)},
              "audit": checks, "workers": worker_meta,
              "parent_checkpoint": {"path": str(parent), "sha256": parent_sha,
                                    "valid_prefix_steps": next(iter(parent_counts)),
                                    "partial_tail": json.loads(next(iter(partial_tails)))},
              "memory": {"per_worker_limit_gb": 1.75,
                         "sum_of_independent_worker_peaks_mb": sum(memory_peaks),
                         "peak_advisory_total_gb": 7.0,
                         "note": "峰值分别来自独立进程profile；逐项求和是峰值的保守上界，不是精确同时刻峰值"},
              "progress": str(output_rows_path.relative_to(ROOT)),
              "limits": ["fixed stride网格在线单步覆盖，不是固定缓存历史结果", "原Ranker+score-first；未使用CoverageRanker小训练权重或prefix新模型", "不是完整机理路径/P4", "总seconds含审计；各worker时长分开报告"]}
    assert sum(x["n"] for x in worker_meta) == N
    out_path = outline_root
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined_profile = {"success": True, "mode": "parallel_worker_resume_group",
                        "per_worker_memory_limit_gb": 1.75,
                        "num_workers": 4,
                        "original_probe_sha256": parent_header["probe_sha256"],
                        "seconds": max(w["seconds"] for w in worker_meta),
                        "seconds_source": "max recorded main-processing seconds among four workers; not a CPU-time sum",
                        "workers": worker_meta,
                        "parent_checkpoint": result["parent_checkpoint"]}
    for path, obj in ((out_path, result),
                      (output_rows_path, {"config": parent_header, "records": rows}),
                      (profile_out, combined_profile)):
        temp = path.with_suffix(path.suffix + ".tmp")
        if path.suffix == ".jsonl":
            content = [json.dumps({"type": "config", "config": parent_header}, ensure_ascii=False)]
            content.extend(json.dumps(row, ensure_ascii=False) for row in rows)
            temp.write_text("\n".join(content) + "\n", encoding="utf-8")
        else:
            temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, path)
    print("LITE0_FULL_VAL_MERGE_PASSED")
    print(json.dumps({"out": str(out_path), "profile_out": str(profile_out),
                      "n": N, "overall": result["overall"],
                      "memory": result["memory"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

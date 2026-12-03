# -*- coding: utf-8 -*-
"""固定缓存最终产物与CoverageRanker架构交付的联合验收（不训练、不改模型）。"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3 import train_coverage as T


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = ROOT / "data" / "p3_full128_results"
    hist = json.loads((p / "train_history.json").read_text(encoding="utf-8"))
    man = json.loads((p / "train_manifest.json").read_text(encoding="utf-8"))
    best_meta = json.loads((p / "best_checkpoint.json").read_text(encoding="utf-8"))
    assert [x["epoch"] for x in hist] == [0, 1, 2]
    assert all(x["steps"] == 335580 and x["gold_hit"] == 151561 and x["rank_used"] == 151561 for x in hist)
    assert man["d_model"] == 128 and man["n_layers"] == 4
    assert man["preload"] is False and man["shuffle_buffer"] == 2048
    assert man["init_weights"].endswith("ckpt_ep28.pt")
    epoch = best_meta["metrics"]["epoch"]
    assert best_meta["source"] == f"ckpt_ep{epoch}.pt"
    assert epoch == hist.index(max(hist, key=lambda x: (x["val_e2e_hit"]["5"], x["val_e2e_hit"]["10"], x["val_e2e_hit"]["1"], x["val_proposal_recall"], -x["loss"])))
    assert best_meta["sha256"] == sha(p / "best_checkpoint.pt") == sha(p / best_meta["source"])
    ck = torch.load(p / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["epoch"] == epoch
    assert {"enc", "prop", "rank", "opt", "sched", "rng", "cuda_rng"} <= set(ck)
    assert ck["enc"]["cross.norm.weight"].shape[0] == 128
    assert len({int(k.split(".")[1]) for k in ck["enc"] if k.startswith("layers.")}) == 4
    reports = {}
    for split, expected in (("val", 41745), ("test", 41961)):
        data = json.loads((p / f"eval_{split}_best.json").read_text(encoding="utf-8"))
        assert data["overall"]["val_samples"] == expected
        assert data["eval_limit"] == 0 and data["single_pass_metrics"]
        assert data["model_metadata"] == {"d_model": 128, "n_layers": 4, "source": "train_manifest"}
        assert data["ckpt"].endswith("best_checkpoint.pt") and f"p3_cache_{split}_" in data["cache"]
        cm = json.loads((ROOT / data["cache"] / "precompute_manifest.json").read_text(encoding="utf-8"))
        assert cm["split"] == split and cm["steps"] == expected
        assert cm["vocab_hash"] == man["vocab_hash"] == "3c24f31d08f31a7f"
        assert cm["max_pool"] == 128 and cm["beam_width"] == 128
        for field in ("step", "kind", "delta_size", "bond_changes", "new_bond", "stereo_gold", "candidate_count"):
            groups = [g for k, g in data["stratified"].items() if k.startswith(field + "=")]
            assert groups and sum(g["samples"] for g in groups) == expected, (split, field)
            assert all(g["samples"] >= 0 for g in groups)
        overall = data["overall"]
        h = overall["val_e2e_hit"]
        assert 0 <= h["1"] <= h["5"] <= h["10"] <= overall["val_proposal_recall"] <= 1
        reports[split] = {"n": expected, **overall,
                          "seconds": data["seconds"],
                          "conditional_hit_given_candidate": {k: round(h[str(k)] / overall["val_proposal_recall"], 6) for k in (1, 5, 10)},
                          "all_strata_count_complete": True}
    log = (p / "pipeline.log").read_text(encoding="utf-8")
    assert "FINAL_EVAL_DONE" in log and "PIPELINE_DONE" in log
    cov_dir = ROOT / "data" / "p3_coverage_smoke"
    smoke = json.loads((cov_dir / "smoke_results.json").read_text(encoding="utf-8"))
    assert smoke["passed"] == 3 and smoke["failed"] == 0 and not smoke["failures"]
    cov_ck = torch.load(cov_dir / "ckpt_ep2.pt", map_location="cpu", weights_only=False)
    assert cov_ck["epoch"] == 2 and len(cov_ck["history"]) == 3
    assert sum(x["optimizer_steps"] for x in cov_ck["history"]) == 12
    assert cov_ck["cache_provenance"]["split"] == "train"
    assert cov_ck["coverage"]["feature_scale"].item() > 1
    new14_nonzero = int(torch.count_nonzero(cov_ck["coverage"]["prefix_score.0.weight"][:, 512:]).item())
    assert new14_nonzero > 0
    enc, cov, saved = T.load_for_inference(str(cov_dir / "ckpt_ep2.pt"), str(ROOT / ".tmp" / "vocab_weights.pkl"))
    assert not enc.training and not cov.training
    result = {"baseline_complete": True, "selected_epoch": epoch, "best_sha256": sha(p / "best_checkpoint.pt"),
              "full_reports": reports, "log_pipeline_done": True,
              "coverage_architecture_and_smoke_complete": True,
              "coverage_smoke": {"initial_optimizer_steps": 8, "resume_optimizer_steps": 4,
                                "scale": saved["coverage"]["feature_scale"].item(),
                                "new14_nonzero": new14_nonzero,
                                "not_a_validated_coverage_improvement": True},
              "limits": ["固定缓存与新在线去重候选池不能直接混比", "CoverageRanker小训练不等于已提高总体覆盖率", "prefix批量性能与CUDA尚未正式验收"]}
    out = p / "result_audit.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINAL_BASELINE_AND_COVERAGE_ARCHITECTURE_AUDIT PASSED")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

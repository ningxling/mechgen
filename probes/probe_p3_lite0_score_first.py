# -*- coding: utf-8 -*-
"""Lite-0低成本验证：同一份completed-Δ，mean vs 原始Ranker先打分再合法化。

不训练模型，不用gold做生成/过滤，最终合法化和signature去重后再计命中。
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time, types
from pathlib import Path
from unittest.mock import patch
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import batching as B, candidate as K
from mechgen.p3 import coverage_beam as CB, propose as P, ranker as R
from mechgen.p3.beam_gpu import generate_candidates_gpu
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from probes.probe_p3_diverse_ab import _paired_delta, _select_records, _sigs


class _OriginalRankerScorer:
    """只把原Ranker适配到score_many接口，不经过CoverageRanker的新head。
    valid=True仅为mask，不是合法声明；最终池仍由beam逐一合法化。
    """
    def __init__(self, ranker):
        self.ranker = ranker

    def score_many(self, enc_out, items):
        groups = {}
        for pos, item in enumerate(items):
            if not item["eos"]:
                raise ValueError("Lite-0原Ranker适配器只给完整Δ打分，不用于prefix")
            groups.setdefault(int(item["sample"]), []).append((pos, item))
        out = enc_out["pool"].new_empty(len(items))
        for sample_id, group in groups.items():
            cur_keys = group[0][1]["cur_keys"]
            assert all(item["cur_keys"] == cur_keys for _pos, item in group)
            proxy = [K.CandidateStep(delta=item["delta"], next_state=None, valid=True)
                     for _pos, item in group]
            scores = self.ranker(enc_out, [proxy], [cur_keys])[0]
            assert scores.numel() == len(group)
            for (pos, _item), score in zip(group, scores):
                out[pos] = score
        return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "data/p3_full128_results/best_checkpoint.pt"))
    ap.add_argument("--cache", default=str(ROOT / "data/p3_cache_val_ep28_b128p128"))
    ap.add_argument("--vocab-weights", default=str(ROOT / ".tmp/vocab_weights.pkl"))
    ap.add_argument("--cache-size", type=int, default=41745)
    ap.add_argument("--stride", type=int, default=51)
    ap.add_argument("--limit", type=int, default=819)
    ap.add_argument("--score-batch-size", type=int, default=4096)
    ap.add_argument("--native-checks", type=int, default=8)
    ap.add_argument("--apply-first-checks", type=int, default=16)
    ap.add_argument("--out", required=False)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "data" / f"p3_lite0_score_first_ep2_val{a.limit}.json"
    progress = out.with_suffix(".jsonl")
    if not a.resume and (out.exists() or progress.exists()) and not a.overwrite:
        raise FileExistsError(f"结果已存在；避免覆盖，请用新路径或 --overwrite: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    import pickle
    with open(a.vocab_weights, "rb") as f:
        vocab = pickle.load(f)["vocab"]
    config = {"ckpt": str(Path(a.ckpt).resolve()),
              "ckpt_sha256": hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest(),
              "vocab_hash": vocab.content_hash(),
              "cache": str(Path(a.cache).resolve()), "cache_size": a.cache_size,
              "stride": a.stride, "limit": a.limit, "pool": 128, "beam": 128,
              "max_actions": 8, "top_edits": 96, "device": "cpu", "threads": 1,
              "prefix": "shared_raw_mean", "completion": "raw_mean_vs_original_ranker_forward",
              "original_ranker_forward_direct": True,
              "dedup": "next_state.signature", "score_first": True,
              "coverage_checkpoint_used": False, "gold_injection": False}
    cache_manifest = json.loads((Path(a.cache) / "precompute_manifest.json").read_text(encoding="utf-8"))
    assert cache_manifest["split"] == "val" and cache_manifest["steps"] == a.cache_size
    assert cache_manifest["vocab_hash"] == config["vocab_hash"]
    assert cache_manifest["max_pool"] == 128
    config["probe_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    existing = []
    if a.resume:
        if not progress.exists():
            raise FileNotFoundError(f"resume需要已有进度文件: {progress}")
        raw_lines = progress.read_text(encoding="utf-8").splitlines()
        if raw_lines:
            saved_config = json.loads(raw_lines[0])
            if saved_config.get("type") != "config" or saved_config["config"] != config:
                raise ValueError("resume与现有进度配置不一致，拒绝混合实验")
        existing = [json.loads(x) for x in raw_lines[1:] if x.strip()]
        print(f"RESUME rows={len(existing)}", flush=True)
    else:
        progress.write_text(json.dumps({"type": "config", "config": config}, ensure_ascii=False) + "\n", encoding="utf-8")
    done_ids = {x["cache_index"] for x in existing}
    rows = list(existing)

    torch.set_num_threads(1)
    torch.manual_seed(0)
    random.seed(0)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    enc = Encoder(vocab, d_model=128, n_layers=4)
    prop = P.Proposer(128)
    rank = R.Ranker(128)
    enc.load_state_dict(ck["enc"])
    prop.load_state_dict(ck["prop"])
    rank.load_state_dict(ck["rank"])
    enc.eval(); prop.eval(); rank.eval()
    # Lite-0对照直接走原Ranker，避免近似接口引入额外的数值/搜索差异。
    scorer = _OriginalRankerScorer(rank)

    recs, sample = _select_records(Path(a.cache), a.cache_size, a.limit, a.stride, 0)
    t0 = time.perf_counter()
    with patch.object(K, "inject_gold_oracle", side_effect=AssertionError("gold注入被禁止")):
        for sample_i, (cache_index, rec) in enumerate(recs):
            if cache_index in done_ids:
                continue
            g_t = dict_to_graph(rec["g_t"])
            cur_keys = rec["inputs"]["cores"][0]["keys"]
            sample_obj = types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])
            batch = B.collate([sample_obj])
            with torch.no_grad():
                enc_out = enc(batch)
                prop_out = prop(enc_out, batch)
                edits = P._collect_edits(prop_out, batch, g_t, cur_keys, 96)
                source_stats = CB._new_cost()
                begin = time.perf_counter()
                states, payloads = CB.coverage_beam(
                    edits, g_t, cur_keys, "cpu", 128, 8,
                    prefix_mode="raw_mean", sample=0, stats=source_stats)
                completed = CB._prepare_completed(
                    states, payloads, edits, g_t, True, source_stats)
                assert source_stats["completed_unique"] == len(completed)
                shared_ms = (time.perf_counter() - begin) * 1000.0
                raw_ms = 0.0
                if sample_i < a.native_checks:
                    baseline_native = generate_candidates_gpu(prop_out, batch, g_t, cur_keys, device="cpu")
                else:
                    baseline_native = None
                raw_stats = CB._new_cost()
                begin = time.perf_counter()
                raw = CB._finalize_from_completed(
                    completed, g_t, cur_keys, 128, "raw_mean", False,
                    None, None, 0, a.score_batch_size, raw_stats)
                raw_ms = (time.perf_counter() - begin) * 1000.0
                model_stats = CB._new_cost()
                begin = time.perf_counter()
                model = CB._finalize_from_completed(
                    completed, g_t, cur_keys, 128, "model", False,
                    scorer, enc_out, 0, a.score_batch_size, model_stats)
                model_ms = (time.perf_counter() - begin) * 1000.0

                if sample_i < a.native_checks:
                    assert len(raw) == len(baseline_native)
                    assert _sigs(raw) == _sigs(baseline_native), f"native签名不一致: {cache_index}"
                    assert [K.canonical_delta_key(c.delta) for c in raw] == [K.canonical_delta_key(c.delta) for c in baseline_native]
                apply_n = None
                if sample_i < a.apply_first_checks:
                    pre_stats = CB._new_cost()
                    with torch.no_grad():
                        pre = CB._finalize_from_completed(
                            completed, g_t, cur_keys, 128, "model", True,
                            scorer, enc_out, 0, a.score_batch_size, pre_stats)
                    assert _sigs(pre) == _sigs(model), f"apply_first签名不一致: {cache_index}"
                    assert len(pre) == len(model)
                    assert model_stats["apply_checked"] <= pre_stats["apply_checked"]
                    valid_ref = [K.execute_candidate(g_t, cand.delta) for cand in pre[:min(16, len(pre))]]
                    items = [{"sample": 0, "delta": c.delta, "g_t": g_t,
                              "cur_keys": cur_keys, "eos": True} for c in valid_ref]
                    original_scores = rank(enc_out, [valid_ref], [cur_keys])[0]
                    adapter_scores = scorer.score_many(enc_out, items)
                    torch.testing.assert_close(original_scores, adapter_scores, rtol=0.0, atol=0.0)
                    score_diff = float((original_scores - adapter_scores).abs().max().item()) if valid_ref else 0.0
                    apply_n = pre_stats["apply_checked"]
                else:
                    score_diff = None

                # 同一completed源上重放，不改变搜索或帮助gold命中
                replay_stats = CB._new_cost()
                with torch.no_grad():
                    replay = CB._finalize_from_completed(
                        completed, g_t, cur_keys, 128, "model", False,
                        scorer, enc_out, 0, a.score_batch_size, replay_stats)
                assert _sigs(replay) == _sigs(model), f"重放不一致: {cache_index}"
                gold_sig = rec["gold_next_sig"]
                gd = rec["gold_delta"]
                atom_n = len(gd.get("atom") or [])
                bond_n = len(gd.get("bond") or [])
                row = {"cache_index": cache_index, "sample_i": sample_i,
                       "chain_id": rec["chain_id"], "step": int(rec["step"]),
                       "gold_delta_size": atom_n + bond_n,
                       "gold_new_bond": any(not g_t.bonds.get((i, j), g_t.bonds.get((j, i), 0)) for i, j, _o in gd.get("bond", [])),
                       "raw_hit": int(gold_sig in _sigs(raw)),
                       "model_hit": int(gold_sig in _sigs(model)),
                       "raw_n": len(raw), "model_n": len(model),
                       "raw_completed": source_stats["raw_completed"],
                       "completed_unique": source_stats["completed_unique"],
                       "prefix_states": len(states),
                       "shared_ms": shared_ms, "raw_ms": raw_ms, "model_ms": model_ms,
                       "raw_stats": raw_stats, "model_stats": model_stats,
                       "apply_first_checked": apply_n,
                       "apply_first_signatures_equal": True if apply_n is not None else None,
                       "max_original_vs_adapter_score_diff": score_diff,
                       "native_signatures_equal": True if baseline_native is not None else None,
                       "replay_equal": True}
                rows.append(row)
                with open(progress, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if len(rows) % 16 == 0:
                    nh = sum(x["raw_hit"] for x in rows)
                    mh = sum(x["model_hit"] for x in rows)
                    av_ap = sum(x["model_stats"]["apply_checked"] for x in rows) / len(rows)
                    print(json.dumps({"progress": len(rows), "native_hit": nh,
                                      "ranker_hit": mh, "score_first_apply_mean": round(av_ap, 2),
                                      "seconds": round(time.perf_counter() - t0, 1)}, ensure_ascii=False), flush=True)
    assert len(rows) == a.limit, (len(rows), a.limit)
    native_hits = [bool(x["raw_hit"]) for x in rows]
    model_hits = [bool(x["model_hit"]) for x in rows]
    paired = _paired_delta(native_hits, model_hits, [True] * len(rows), 20261204, 5000)
    n = len(rows)
    checks = {"native_equivalence_n": sum(x["native_signatures_equal"] is True for x in rows),
              "apply_first_equivalence_n": sum(x["apply_first_signatures_equal"] is True for x in rows),
              "replay_equal_n": sum(x["replay_equal"] for x in rows),
              "max_original_vs_coverage_score_diff": max(x["max_original_vs_adapter_score_diff"] or 0.0 for x in rows)}
    assert checks["native_equivalence_n"] == min(a.native_checks, n)
    assert checks["apply_first_equivalence_n"] == min(a.apply_first_checks, n)
    assert checks["replay_equal_n"] == n
    assert checks["max_original_vs_coverage_score_diff"] <= 1e-5

    def summary():
        return {key: {"n": sum(x[key] for x in rows),
                      "recall": round(sum(x[key] for x in rows) / n, 4)}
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
    result = {"config": config, "selection": sample, "n": n,
              "overall": summary(), "paired": paired,
              "cost": {"raw_apply_mean": sum(x["raw_stats"]["apply_checked"] for x in rows) / n,
                       "score_first_apply_mean": sum(x["model_stats"]["apply_checked"] for x in rows) / n,
                       "scored_completed_mean": sum(x["model_stats"]["scored_completed"] for x in rows) / n,
                       "completed_unique_mean": sum(x["completed_unique"] for x in rows) / n,
                       "raw_completed_mean": sum(x["raw_completed"] for x in rows) / n,
                       "apply_first_mean_on_first16": sum(x["apply_first_checked"] for x in rows if x["apply_first_checked"] is not None) / max(checks["apply_first_equivalence_n"], 1),
                       "shared_ms_mean": sum(x["shared_ms"] for x in rows) / n,
                       "raw_ms_mean": sum(x["raw_ms"] for x in rows) / n,
                       "model_ms_mean": sum(x["model_ms"] for x in rows) / n},
              "groups": groups, "audit": checks,
              "seconds": round(time.perf_counter() - t0, 1),
              "progress": str(progress), "records_file": str(progress),
              "limits": ["这是固定stride网格的在线候选覆盖配对验证，不是固定缓存全量val/test", "Ranker只是已训练基线模型，没有加载CoverageRanker小训练权重", "未进入完整机理路径/P4", "total seconds含native/apply-first/replay审计额外开销；逐步成本看raw_ms/model_ms"]}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

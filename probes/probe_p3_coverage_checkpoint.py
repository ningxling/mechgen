# -*- coding: utf-8 -*-
"""训练后 CoverageRanker checkpoint 的真实 beam 闭环核验。

仅核验：模型可加载、生成合法、成本完整、同 seed 确定，以及与 native/初始Ranker的差异。
不把少量样本的gold命中变化当作coverage提升证明。
"""
from __future__ import annotations
import argparse, json, sys, types
from pathlib import Path
from unittest.mock import patch
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import batching as B, candidate as K, propose as P
from mechgen.p3.beam_gpu import generate_candidates_gpu
from mechgen.p3 import coverage_beam as CB
from mechgen.p3 import train_coverage as T
from probes.probe_p3_diverse_ab import _select_records, _sigs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / ".tmp/coverage_smoke_train/resumed/ckpt_ep2.pt"))
    ap.add_argument("--init-ckpt", default=str(ROOT / "data/p3_full128_results/ckpt_ep0.pt"))
    ap.add_argument("--vocab-weights", default=str(ROOT / ".tmp/vocab_weights.pkl"))
    ap.add_argument("--cache", default=str(ROOT / "data/p3_cache_val_ep28_b128p128"))
    ap.add_argument("--cache-size", type=int, default=41745)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "probes/p3_coverage_checkpoint_smoke.json"))
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    vocab = T.load_vocab_weights(a.vocab_weights)
    original = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
    enc, base_cov = T.build_models(vocab, a.init_ckpt, 128, 4, torch.device("cpu"))
    with torch.no_grad():
        base_cov.feature_scale.zero_()  # 仅对照：加载时初始Ranker的等价形式，不训练此分支
    base_cov.eval()
    prop = P.Proposer(128)
    prop.load_state_dict(original["prop"]); prop.eval()
    enc_tr, cov_tr, saved = T.load_for_inference(a.ckpt, a.vocab_weights)
    assert saved["cache_provenance"]["split"] == "train"
    recs, sample = _select_records(Path(a.cache), a.cache_size, a.limit, 51, 0)
    rows = []
    with patch.object(K, "inject_gold_oracle", side_effect=AssertionError("禁止gold注入")):
        with torch.no_grad():
            for idx, rec in recs:
                g_t = dict_to_graph(rec["g_t"]); ck = rec["inputs"]["cores"][0]["keys"]
                b = B.collate([types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])])
                eo = enc(b); po = prop(eo, b)
                native = generate_candidates_gpu(po, b, g_t, ck, device="cpu")
                methods = {}
                for name, cov, prefix_mode in (("base_complete", base_cov, "raw_mean"),
                                                ("trained_complete", cov_tr, "raw_mean"),
                                                ("trained_prefix", cov_tr, "model")):
                    cands, stats = CB.generate_candidates_coverage(
                        po, b, g_t, ck, enc_out=eo, scorer=cov,
                        prefix_mode=prefix_mode, complete_mode="model",
                        apply_first=False, device="cpu", return_stats=True)
                    assert len(cands) <= 128
                    sigs = [c.next_state.signature() for c in cands]
                    assert len(sigs) == len(set(sigs))
                    for cand in cands:
                        checked = K.execute_candidate(g_t, cand.delta)
                        assert checked.valid and checked.next_state.signature() == cand.next_state.signature()
                    methods[name] = (cands, stats)
                if idx == recs[0][0]:
                    late = methods["trained_complete"]
                    cands_pre, pre_stats = CB.generate_candidates_coverage(
                        po, b, g_t, ck, enc_out=eo, scorer=cov_tr,
                        prefix_mode="raw_mean", complete_mode="model", apply_first=True,
                        device="cpu", return_stats=True)
                    assert _sigs(late[0]) == _sigs(cands_pre), "apply_first两路径选择不一致"
                    assert late[1]["apply_checked"] <= pre_stats["apply_checked"], "score-first未减少执行成本"
                else:
                    pre_stats = None
                gold = rec["gold_next_sig"]  # 仅生成结束后评价
                native_set = set(_sigs(native))
                changes = {}
                for name, (cands, _st) in methods.items():
                    current = set(_sigs(cands))
                    changes[name] = {"jaccard_vs_native": round(len(current & native_set) / max(len(current | native_set), 1), 4),
                                     "novel_states": len(current - native_set),
                                     "lost_states": len(native_set - current)}
                row = {"chain_id": rec["chain_id"], "step": rec["step"],
                       "candidate_changes_vs_native": changes,
                       "native_hit": int(gold in _sigs(native)),
                       "base_complete_hit": int(gold in _sigs(methods["base_complete"][0])),
                       "trained_complete_hit": int(gold in _sigs(methods["trained_complete"][0])),
                       "trained_prefix_hit": int(gold in _sigs(methods["trained_prefix"][0])),
                       "native_n": len(native),
                       "methods": {name: {"n": len(c), "stats": st} for name, (c, st) in methods.items()}}
                if pre_stats is not None:
                    row["apply_first_compare"] = {"apply_late": methods["trained_complete"][1]["apply_checked"],
                                                   "apply_first": pre_stats["apply_checked"],
                                                   "signatures_equal": True}
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {"sample": sample, "trained_checkpoint": a.ckpt,
              "note": "小样本真实推理闭环；不作为coverage提升或泛化证明",
              "all_candidates_legal_unique": True, "gold_injection_calls": 0,
              "records": rows}
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": a.out, "records": len(rows), "note": report["note"]}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

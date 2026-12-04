# -*- coding: utf-8 -*-
"""尾池选择器的端点与真实P3集成对照。"""
from __future__ import annotations
import json, pickle, sys, types
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from mechgen.p3 import candidate as K
from mechgen.p3.encoder import Encoder
from mechgen.p3.ranker import Ranker
from mechgen.p3.propose import Proposer
from mechgen.p3.precompute import read_cache
from mechgen.p3 import batching as B, coverage_beam as CB
from mechgen.p2.schema import dict_to_graph
from mechgen.p3.tail_pool import merge_tail_pool
from probes.probe_p3_lite0_score_first import _OriginalRankerScorer
from probes import bond3_selector_analysis as probe
from probes import lite0_stream_select as stream


def sigs(cands):
    return [c.next_state.signature() for c in cands]


def mock_step(name, sig):
    return K.CandidateStep(delta=None,
                           next_state=types.SimpleNamespace(signature=lambda: sig),
                           valid=True, delta_key=(name,))


def unit():
    A = [mock_step(str(i), f"state-{i}") for i in range(128)]
    R = [mock_step(f"new-{i}", f"new-state-{i}") for i in range(256)]
    R[:4] = [A[0], A[32], A[64], A[127]]
    known = {c.delta_key for c in R}
    # 同一completed源：所有baseline delta也必须在legal_ranked中存在
    for candidate in A:
        if candidate.delta_key not in known:
            R.append(candidate)
    p0 = merge_tail_pool(A, R, 0)
    assert sigs(p0) == sigs(R[:128])
    assert merge_tail_pool(A, R, 128) == A
    p101 = merge_tail_pool(A, R, 101)
    assert len(p101) == 128 and len(set(sigs(p101))) == len(p101)
    assert {x.delta_key for x in A[-101:]} <= {x.delta_key for x in p101}
    try:
        merge_tail_pool([K.CandidateStep(delta=None, next_state=None, valid=False)], R[:1], 1)
        raise AssertionError("非法候选未被拒绝")
    except ValueError:
        pass
    print("UNIT_ENDPOINTS_PASS")


def real_case():
    torch.set_num_threads(1)
    with (ROOT / ".tmp/vocab_weights.pkl").open("rb") as f:
        vocab = pickle.load(f)["vocab"]
    ck = torch.load(ROOT / "data/p3_full128_results/best_checkpoint.pt",
                    map_location="cpu", weights_only=False)
    e, p, r = Encoder(vocab, d_model=128, n_layers=4), Proposer(128), Ranker(128)
    e.load_state_dict(ck["enc"]); p.load_state_dict(ck["prop"]); r.load_state_dict(ck["rank"])
    e.eval(); p.eval(); r.eval()
    context = (e, p, _OriginalRankerScorer(r))
    rec = next(x for i, x in enumerate(read_cache(ROOT / "data/p3_cache_val_ep28_b128p128")) if i == 784)
    captured = {}
    original = probe.k_pool
    def wrapped(k, baseline, ranked, score_by_key, tail=False):
        selected = original(k, baseline, ranked, score_by_key, tail=tail)
        if tail:
            captured[k] = (list(baseline), [x[2] for x in ranked], selected)
        return selected
    with patch.object(K, "inject_gold_oracle", side_effect=AssertionError("禁止gold注入")), \
            patch.object(probe, "k_pool", wrapped):
        d = probe.evaluate(rec, context, [0, 16, 96, 101, 128])
    for k, (mean, ranked, reference) in captured.items():
        actual = merge_tail_pool(mean, ranked, k)
        assert sigs(actual) == sigs(reference), f"tail{k}与probe不一致"
        assert len(actual) <= 128 and len(set(sigs(actual))) == len(actual)
    assert d["methods"]["128"]["hit"] == 1
    assert d["methods"]["0"]["hit"] == 0
    assert d["methods"]["tail101"]["hit"] == 1
    g_t = dict_to_graph(rec["g_t"])
    batch = B.collate([types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])])
    with torch.no_grad():
        eo = e(batch)
        po = p(eo, batch)
    with patch.object(K, "inject_gold_oracle", side_effect=AssertionError("禁止gold注入")):
        actual, costs = CB.generate_candidates_coverage(
            po, batch, g_t, rec["inputs"]["cores"][0]["keys"],
            prefix_mode="raw_mean", complete_mode="mean_tail_guard",
            scorer=context[2], enc_out=eo, max_pool=128, tail_quota=101,
            return_stats=True)
    assert sigs(actual) == sigs(captured[101][2]), "正式CB尾池模式与已审计探针不一致"
    assert costs["scored_completed"] == costs["completed_unique"]
    assert costs["tail_quota"] == 101
    assert costs["tail_cache_unique"] == costs["apply_checked"]
    endpoint_checks = {}
    with patch.object(K, "inject_gold_oracle", side_effect=AssertionError("禁止gold注入")):
        for mode, quota in [("raw_mean", 128), ("model", 0)]:
            reference, old_cost = CB.generate_candidates_coverage(
                po, batch, g_t, rec["inputs"]["cores"][0]["keys"],
                prefix_mode="raw_mean", complete_mode=mode,
                scorer=context[2], enc_out=eo, return_stats=True)
            guarded, guarded_cost = CB.generate_candidates_coverage(
                po, batch, g_t, rec["inputs"]["cores"][0]["keys"],
                prefix_mode="raw_mean", complete_mode="mean_tail_guard",
                scorer=context[2], enc_out=eo, tail_quota=quota, return_stats=True)
            assert sigs(reference) == sigs(guarded), f"正式CB {mode} 端点漂移"
            for field in ["raw_completed", "completed_unique", "scored_completed", "apply_checked"]:
                assert old_cost[field] == guarded_cost[field], field
            endpoint_checks[mode] = {"signatures_equal": True, "costs_equal": True}
    memory = stream.process_memory(8.0)
    report = {
        "real_cache_index": 784,
        "cb_endpoint_checks": endpoint_checks,
        "memory_profile": memory,
        "endpoints_and_tail_variants": "pass",
        "gold_rank": d["methods"]["tail101"]["rank"],
        "gold_delta": d["gold_delta"],
        "pool_max": 128,
        "mean_tail_guard_cb_interface": {
            "matched_audited_signatures": True,
            "apply_checked": costs["apply_checked"],
            "tail_cache_hits": costs["tail_cache_hits"],
            "tail_cache_unique": costs["tail_cache_unique"],
            "scored_completed": costs["scored_completed"],
            "pool_n": len(actual),
        },
    }
    (ROOT / "data/p3_tail_pool_integration_test.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def main():
    unit()
    real_case()


if __name__ == "__main__":
    main()

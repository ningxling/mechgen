# -*- coding: utf-8 -*-
"""严格审计 coverage_beam 适配，不替换/伪造 CoverageRanker。

默认真实运行缓存前 8 步（--limit 可到 16）：raw_mean 的 edit-id 状态和候选池
必须与生产 gpu_beam 完全一致。确定性接口桩验证调用顺序；coverage.py 可用时，
还用正式 Ranker 权重初始化的真实 CoverageRanker 跑 complete/prefix 路径。
初始化对接和接口桩都不构成训练后模型效果证据。
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import ast
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import itertools
import json
import pickle
import random
import time
import traceback
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import batching as B, candidate as K, propose as P, ranker as R
from mechgen.p3 import coverage_beam as CB
from mechgen.p3.beam_gpu import generate_candidates_gpu, gpu_beam
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
try:
    from mechgen.p3.coverage import CoverageRanker
except ImportError:
    CoverageRanker = None

CACHE = ROOT / "data" / "p3_cache_val_ep28_b128p128"
CKPT = ROOT / "data" / "p3_full128_results" / "ckpt_ep0.pt"
VOCAB_WEIGHTS = ROOT / ".tmp" / "vocab_weights.pkl"
OUT = ROOT / ".tmp" / "coverage_beam_audit.json"
COST_KEYS = ("raw_completed", "scored_completed", "apply_checked",
             "prefix_score_calls", "ms")
ITEM_KEYS = {"sample", "delta", "g_t", "cur_keys", "eos"}


class Recorder:
    """逐断言留痕；失败不会被改写为通过，也不会降低样本/阈值。"""
    def __init__(self):
        self.checks = []
        self.failures = []

    def check(self, name, condition, detail=None):
        passed = bool(condition)
        row = {"name": name, "passed": passed}
        if detail is not None:
            row["detail"] = str(detail)[:4000]
        self.checks.append(row)
        if not passed:
            self.failures.append(row)
        return passed

    def summary(self):
        by_name = {}
        for row in self.checks:
            agg = by_name.setdefault(row["name"], {"passed": 0, "failed": 0})
            agg["passed" if row["passed"] else "failed"] += 1
        return {
            "passed": sum(r["passed"] for r in self.checks),
            "failed": len(self.failures),
            "by_assertion": by_name,
            "checks": self.checks,
        }


def _sigs(cands):
    return [c.next_state.signature() for c in cands if c.valid and c.next_state is not None]


def _delta_keys(cands):
    return [K.canonical_delta_key(c.delta) for c in cands]


def _rng_state():
    np_state = np.random.get_state()
    return (random.getstate(), torch.random.get_rng_state().clone(),
            np_state[0], np_state[1].copy(), np_state[2], np_state[3], np_state[4])


def _rng_equal(a, b):
    return (a[0] == b[0] and bool(torch.equal(a[1], b[1])) and
            a[2] == b[2] and bool(np.array_equal(a[3], b[3])) and
            a[4:] == b[4:])


def _first_difference(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return {"index": i, "adapter": repr(a[i])[:1000], "native": repr(b[i])[:1000]}
    if len(a) != len(b):
        return {"index": n, "adapter_len": len(a), "native_len": len(b)}
    return None


def _validate_pool(rec, name, cands, g_t):
    """独立再次执行每个 Delta，不信任生成器留下的 valid/signature。"""
    problems = []
    sigs = []
    if len(cands) > 128:
        problems.append(f"pool={len(cands)} > 128")
    for i, cand in enumerate(cands):
        if not cand.valid or cand.next_state is None:
            problems.append(f"候选{i}: invalid/None next_state")
            continue
        checked = K.execute_candidate(g_t, cand.delta)
        if not checked.valid or checked.next_state is None:
            problems.append(f"候选{i}: 独立 execute_candidate 失败 {checked.problems}")
            continue
        old_sig = cand.next_state.signature()
        new_sig = checked.next_state.signature()
        if old_sig != new_sig:
            problems.append(f"候选{i}: 重放 signature 改变")
        if checked.delta_key != cand.delta_key:
            problems.append(f"候选{i}: canonical_delta_key 改变")
        sigs.append(new_sig)
    if len(sigs) != len(set(sigs)):
        problems.append("next_state.signature 重复")
    if len(sigs) != len(cands):
        problems.append(f"有效签名 {len(sigs)} != pool {len(cands)}")
    rec.check(name, not problems, "; ".join(problems[:8]) if problems else f"n={len(cands)}")
    return sigs


def _check_cost(rec, name, stats, wall_ms):
    missing = [k for k in COST_KEYS if k not in stats]
    rec.check(name + "/required_fields", not missing, f"missing={missing}")
    numeric = all(isinstance(stats.get(k), (int, float)) for k in COST_KEYS)
    rec.check(name + "/numeric", numeric)
    rec.check(name + "/counts_nonnegative",
              all(stats.get(k, -1) >= 0 for k in COST_KEYS[:4]))
    rec.check(name + "/measured_ms",
              0 < stats.get("ms", 0) <= wall_ms * 1.25 + 1.0,
              f"stats_ms={stats.get('ms')} wall_ms={wall_ms:.3f}")
    for extra in ("completed_unique", "prefix_score_items", "complete_score_calls",
                  "prefix_score_ms", "complete_score_ms", "apply_checked_ms"):
        rec.check(name + "/" + extra, extra in stats and stats[extra] >= 0)


class DeterministicInterfaceStub:
    """只测 score_many 接口的确定性桩，明确不是 CoverageRanker。"""
    def __init__(self, enc_out, g_t, cur_keys, events):
        self.enc_out = enc_out
        self.g_t = g_t
        self.cur_keys = cur_keys
        self.events = events
        self.counts = Counter()
        self.prefix_charge_imbalanced = 0
        self.prefix_sizes = []

    def score_many(self, enc_out, items):
        assert enc_out is self.enc_out, "enc_out 被替换"
        assert isinstance(items, list) and items, "score_many 应收到非空 list"
        eos_flags = {item["eos"] for item in items}
        assert len(eos_flags) == 1, "每次适配调用应为同一 eos 分组"
        eos = next(iter(eos_flags))
        self.events.append("score_prefix" if not eos else "score_complete")
        values = []
        for item in items:
            # 这些强断言直接暴露样本串线、合法 mask 或额外标签旁路。
            assert set(item) == ITEM_KEYS, f"item keys={set(item)}"
            assert type(item["sample"]) is int and item["sample"] == 0
            assert item["g_t"] is self.g_t
            assert item["cur_keys"] is self.cur_keys
            assert type(item["eos"]) is bool
            d = item["delta"]
            na, nb = d.size()
            self.counts["prefix" if not eos else "complete"] += 1
            if not eos:
                self.prefix_sizes.append(na + nb)
                csum = sum(c - self.g_t.atoms[k].charge
                           for k, c, _r, _nh in d.atom_changes)
                self.prefix_charge_imbalanced += int(csum != 0)
            # 无 hash()/随机数的稳定玩具分；只由当前 Delta 集合计算。
            atom_code = sum((j + 1) * ord(ch)
                            for k, c, r, _nh in sorted(d.atom_changes)
                            for j, ch in enumerate(k)) + sum(
                                17 * c + 31 * r for _k, c, r, _nh in d.atom_changes)
            bond_code = sum((j + 1) * ord(ch)
                            for i, k, o in sorted((min(i, k), max(i, k), o)
                                                  for i, k, o in d.bond_changes)
                            for text in (i, k) for j, ch in enumerate(text)) + sum(
                                43 * o for _i, _k, o in d.bond_changes)
            value = ((atom_code + bond_code) % 1009) / 1009.0 + 0.003 * nb - 0.002 * na
            values.append(value)
        return torch.tensor(values, dtype=torch.float32)


@contextmanager
def _guards(events=None):
    """禁止 oracle/SMILES 身份旁路；可选记录 execute 与 score 的真实顺序。"""
    old_inject = K.inject_gold_oracle
    old_identity = K._chem_identity
    old_execute = K.execute_candidate
    counter = Counter()

    def forbidden_inject(*_a, **_kw):
        counter["gold_injection"] += 1
        raise AssertionError("生成期间禁止 inject_gold_oracle")

    def forbidden_identity(*_a, **_kw):
        counter["smiles_identity"] += 1
        raise AssertionError("生成/去重期间禁止 SMILES 化学身份旁路")

    def counted_execute(*a, **kw):
        counter["execute"] += 1
        if events is not None:
            events.append("apply")
        return old_execute(*a, **kw)

    K.inject_gold_oracle = forbidden_inject
    K._chem_identity = forbidden_identity
    K.execute_candidate = counted_execute
    try:
        yield counter
    finally:
        K.inject_gold_oracle = old_inject
        K._chem_identity = old_identity
        K.execute_candidate = old_execute


def _static_contract(rec, gold_guard):
    sig = inspect.signature(CB.generate_candidates_coverage)
    bad_params = [p for p in sig.parameters if "gold" in p.lower()]
    rec.check("generation/no_gold_parameters", not bad_params, bad_params)
    source = Path(CB.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (
                fn.id if isinstance(fn, ast.Name) else "")
            if name in {"inject_gold_oracle", "diff", "_chem_identity"}:
                forbidden.append((name, getattr(node, "lineno", None)))
    rec.check("generation/no_gold_or_smiles_call", not forbidden, forbidden)
    rec.check("generation/gold_injection_calls_zero",
              gold_guard["gold_injection"] == 0, dict(gold_guard))
    rec.check("generation/smiles_identity_calls_zero",
              gold_guard["smiles_identity"] == 0, dict(gold_guard))


def _run_raw_native(rec, records, enc, prop, threads):
    rows = []
    post_eval = []
    with torch.no_grad():
        for cache_i, record in enumerate(records):
            g_t = dict_to_graph(record["g_t"])
            cur_keys = record["inputs"]["cores"][0]["keys"]
            sample = types.SimpleNamespace(inputs=record["inputs"], kind=record["kind"])
            batch = B.collate([sample])
            enc_out = enc(batch)
            prop_out = prop(enc_out, batch)
            edits = P._collect_edits(prop_out, batch, g_t, cur_keys, top_edits=96)

            native_states, native_payloads = gpu_beam(
                edits, g_t, cur_keys, torch.device("cpu"), 128, 8)
            beam_stats = CB._new_cost()
            fit_states, fit_payloads = CB.coverage_beam(
                edits, g_t, cur_keys, "cpu", beam_width=128, max_actions=8,
                prefix_mode="raw_mean", stats=beam_stats)
            diff = _first_difference(fit_states, native_states)
            rec.check(f"raw_native/edit_states[{cache_i}]", diff is None and
                      len(fit_states) == len(native_states),
                      diff or f"n={len(fit_states)}")
            rec.check(f"raw_native/payloads[{cache_i}]",
                      fit_payloads == native_payloads,
                      _first_difference(fit_payloads, native_payloads))
            rec.check(f"raw_native/no_prefix_scoring[{cache_i}]",
                      beam_stats["prefix_score_calls"] == 0 and
                      beam_stats["prefix_score_items"] == 0)

            native = generate_candidates_gpu(
                prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=8,
                top_edits=96, max_pool=128, device="cpu")
            before_rng = _rng_state()
            wall0 = time.perf_counter()
            fitted, stats = CB.generate_candidates_coverage(
                prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=8,
                top_edits=96, max_pool=128, device="cpu",
                prefix_mode="raw_mean", complete_mode="raw_mean",
                apply_first=False, return_stats=True)
            wall_ms = (time.perf_counter() - wall0) * 1000.0
            after_rng = _rng_state()
            replay = CB.generate_candidates_coverage(
                prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=8,
                top_edits=96, max_pool=128, device="cpu",
                prefix_mode="raw_mean", complete_mode="raw_mean",
                apply_first=False)

            rec.check(f"raw_native/candidate_delta_order[{cache_i}]",
                      _delta_keys(fitted) == _delta_keys(native),
                      _first_difference(_delta_keys(fitted), _delta_keys(native)))
            fitted_sigs = _validate_pool(rec, f"pool/raw[{cache_i}]", fitted, g_t)
            native_sigs = _sigs(native)
            rec.check(f"raw_native/signature_order[{cache_i}]",
                      fitted_sigs == native_sigs, _first_difference(fitted_sigs, native_sigs))
            rec.check(f"raw_native/count[{cache_i}]", len(fitted) == len(native),
                      f"adapter={len(fitted)} native={len(native)}")
            rec.check(f"raw_native/replay_delta[{cache_i}]",
                      _delta_keys(replay) == _delta_keys(fitted))
            rec.check(f"raw_native/replay_signature[{cache_i}]",
                      _sigs(replay) == fitted_sigs)
            rec.check(f"raw_native/global_rng_untouched[{cache_i}]",
                      _rng_equal(before_rng, after_rng))
            _check_cost(rec, f"cost/raw[{cache_i}]", stats, wall_ms)
            rec.check(f"cost/raw_scorer_zero[{cache_i}]",
                      stats["scored_completed"] == 0 and
                      stats["prefix_score_calls"] == 0 and
                      stats["complete_score_calls"] == 0)
            rec.check(f"cost/raw_completed_consistent[{cache_i}]",
                      stats["raw_completed"] >= stats["completed_unique"] >= len(fitted),
                      stats)
            rows.append({
                "cache_index": cache_i,
                "chain_id": record["chain_id"], "step": record["step"],
                "kind": record["kind"], "native_states": len(native_states),
                "native_count": len(native), "raw_mean_count": len(fitted),
                "edit_states_exact": diff is None,
                "candidate_delta_exact": _delta_keys(fitted) == _delta_keys(native),
                "candidate_signatures_exact": fitted_sigs == native_sigs,
                "stats": stats,
            })
            # 此处只保存 clean 结果；gold 字段在全部生成结束后的独立循环读取。
            post_eval.append((record, native_sigs, fitted_sigs))
            print(f"raw/native {cache_i + 1}/{len(records)} states={len(native_states)} "
                  f"pool={len(fitted)}", flush=True)

    hits = {"native": 0, "raw_mean": 0, "mismatches": 0}
    for record, native_sigs, fitted_sigs in post_eval:
        gold_sig = record["gold_next_sig"]  # 最终评测阶段首次读取 gold。
        nh, fh = gold_sig in native_sigs, gold_sig in fitted_sigs
        hits["native"] += int(nh)
        hits["raw_mean"] += int(fh)
        hits["mismatches"] += int(nh != fh)
    rec.check("post_generation/raw_native_gold_hit_identical", hits["mismatches"] == 0, hits)
    return rows, hits


def _run_interface(rec, record, enc, prop):
    """真实执行模型分支，但 scorer 是明确的接口桩，不宣称为 CoverageRanker。"""
    g_t = dict_to_graph(record["g_t"])
    cur_keys = record["inputs"]["cores"][0]["keys"]
    sample = types.SimpleNamespace(inputs=record["inputs"], kind=record["kind"])
    batch = B.collate([sample])
    variants = {}
    with torch.no_grad():
        enc_out = enc(batch)
        prop_out = prop(enc_out, batch)
        for label, apply_first, prefix_mode in (
                ("complete_post", False, "raw_mean"),
                ("complete_pre", True, "raw_mean"),
                ("prefix_post", False, "model")):
            events = []
            stub = DeterministicInterfaceStub(enc_out, g_t, cur_keys, events)
            before_rng = _rng_state()
            wall0 = time.perf_counter()
            with _guards(events) as local_guard:
                cands, stats = CB.generate_candidates_coverage(
                    prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=8,
                    top_edits=96, max_pool=128, device="cpu",
                    prefix_mode=prefix_mode, complete_mode="model",
                    scorer=stub, enc_out=enc_out, sample=0,
                    apply_first=apply_first, return_stats=True)
                generated_execute_count = local_guard["execute"]
                after_generation_events = list(events)
                sigs = _validate_pool(rec, f"pool/{label}", cands, g_t)
            wall_ms = (time.perf_counter() - wall0) * 1000.0
            after_rng = _rng_state()
            _check_cost(rec, f"cost/{label}", stats, wall_ms)
            rec.check(f"{label}/gold_guard", local_guard["gold_injection"] == 0 and
                      local_guard["smiles_identity"] == 0, dict(local_guard))
            rec.check(f"{label}/execute_count_exact",
                      generated_execute_count == stats["apply_checked"],
                      f"wrapper={generated_execute_count} stats={stats['apply_checked']}")
            rec.check(f"{label}/scored_completed_exact",
                      stub.counts["complete"] == stats["scored_completed"],
                      f"stub={stub.counts['complete']} stats={stats['scored_completed']}")
            rec.check(f"{label}/global_rng_untouched",
                      _rng_equal(before_rng, after_rng))
            rec.check(f"{label}/prefix_item_count",
                      stub.counts["prefix"] == stats["prefix_score_items"])

            first_apply = after_generation_events.index("apply") if "apply" in after_generation_events else len(after_generation_events)
            first_complete = after_generation_events.index("score_complete") if "score_complete" in after_generation_events else len(after_generation_events)
            if apply_first:
                applies_before_score = after_generation_events[:first_complete].count("apply")
                rec.check(f"{label}/all_apply_before_complete_score",
                          applies_before_score == stats["apply_checked"] and
                          (first_complete == len(after_generation_events) or
                           "apply" not in after_generation_events[first_complete:]),
                          f"before={applies_before_score} total={stats['apply_checked']}")
                rec.check(f"{label}/apply_all_completed",
                          stats["apply_checked"] == stats["completed_unique"])
            else:
                rec.check(f"{label}/complete_score_before_apply",
                          stats["scored_completed"] == 0 or first_complete < first_apply,
                          after_generation_events[:20])
            if prefix_mode == "model":
                rec.check(f"{label}/prefix_scored", stats["prefix_score_calls"] > 0)
                rec.check(f"{label}/prefix_before_complete_and_apply",
                          "score_prefix" in after_generation_events and
                          after_generation_events.index("score_prefix") < first_complete and
                          after_generation_events.index("score_prefix") < first_apply)
                rec.check(f"{label}/incomplete_charge_prefix_present",
                          stub.prefix_charge_imbalanced > 0,
                          f"imbalanced={stub.prefix_charge_imbalanced}")
                rec.check(f"{label}/prefix_depth_max_actions",
                          bool(stub.prefix_sizes) and max(stub.prefix_sizes) <= 8,
                          f"max={max(stub.prefix_sizes) if stub.prefix_sizes else None}")
            else:
                rec.check(f"{label}/no_prefix_scorer",
                          stats["prefix_score_calls"] == 0 and stub.counts["prefix"] == 0)

            # 用第二次完整重放检查接口分支不涉及隐藏 RNG。
            stub2 = DeterministicInterfaceStub(enc_out, g_t, cur_keys, [])
            replay = CB.generate_candidates_coverage(
                prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=8,
                top_edits=96, max_pool=128, device="cpu",
                prefix_mode=prefix_mode, complete_mode="model",
                scorer=stub2, enc_out=enc_out, sample=0,
                apply_first=apply_first)
            rec.check(f"{label}/deterministic_replay",
                      _delta_keys(replay) == _delta_keys(cands) and _sigs(replay) == sigs)
            variants[label] = {
                "pool": len(cands), "stats": stats,
                "stub_complete_items": stub.counts["complete"],
                "stub_prefix_items": stub.counts["prefix"],
                "stub_prefix_charge_imbalanced": stub.prefix_charge_imbalanced,
                "events_first_20": after_generation_events[:20],
                "scorer": "DeterministicInterfaceStub; NOT CoverageRanker",
            }
            print(f"interface {label} pool={len(cands)} stats={stats}", flush=True)
    return variants


def _expect_raises(rec, name, expected, fn):
    try:
        fn()
    except expected as exc:
        rec.check(name, True, f"{type(exc).__name__}: {exc}")
        return
    except Exception as exc:
        rec.check(name, False, f"wrong exception: {type(exc).__name__}: {exc}")
        return
    rec.check(name, False, "未抛出预期异常")


def _run_bad_contracts(rec, record, enc, prop):
    """拒绝会静默破坏排序/预算契约的输入；这里不放宽任何断言。"""
    g_t = dict_to_graph(record["g_t"])
    cur_keys = record["inputs"]["cores"][0]["keys"]
    sample = types.SimpleNamespace(inputs=record["inputs"], kind=record["kind"])
    batch = B.collate([sample])
    with torch.no_grad():
        enc_out = enc(batch)
        prop_out = prop(enc_out, batch)

        def generate(scorer=None, max_pool=8, with_enc=True):
            return CB.generate_candidates_coverage(
                prop_out, batch, g_t, cur_keys, beam_width=4, max_actions=1,
                top_edits=16, max_pool=max_pool, device="cpu",
                complete_mode="model", scorer=scorer,
                enc_out=enc_out if with_enc else None, return_stats=True)

        class BadShape:
            def score_many(self, _enc, items):
                return torch.zeros(len(items) + 1)

        class BadValue:
            def __init__(self, value):
                self.value = value

            def score_many(self, _enc, items):
                return torch.full((len(items),), self.value)

        _expect_raises(rec, "contract/score_wrong_shape_rejected", ValueError,
                       lambda: generate(BadShape()))
        _expect_raises(rec, "contract/score_nan_rejected", ValueError,
                       lambda: generate(BadValue(float("nan"))))
        _expect_raises(rec, "contract/score_inf_rejected", ValueError,
                       lambda: generate(BadValue(float("inf"))))
        _expect_raises(rec, "contract/pool_above_128_rejected", ValueError,
                       lambda: generate(max_pool=129))
        _expect_raises(rec, "contract/model_without_enc_rejected", ValueError,
                       lambda: generate(BadShape(), with_enc=False))


def _run_real_model(rec, record, enc, prop, checkpoint):
    """真实 CoverageRanker 初始化对接；没有训练后 checkpoint 时不宣称效果。"""
    if CoverageRanker is None:
        return {"status": "not_run_module_unavailable",
                "assertions_skipped": 1,
                "reason": "mechgen.p3.coverage.CoverageRanker 不存在"}
    # fork_rng 隔离 nn.Linear 初始化；加载权重后的生成不会污染调用方全局 RNG。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261204)
        ranker = R.Ranker(128)
        ranker.load_state_dict(checkpoint["rank"])
        model = CoverageRanker(ranker)
    ranker.eval(); model.eval()
    rec.check("real_model/class_loaded", type(model).__name__ == "CoverageRanker")
    rec.check("real_model/eval_mode", not model.training and not ranker.training)
    width = 4 * model.d_model
    rec.check("real_model/init_feature_scale_one_and_new_cols_zero",
              float(model.feature_scale.detach()) == 1.0 and
              torch.count_nonzero(model.prefix_score[0].weight[:, width:]).item() == 0)

    g_t = dict_to_graph(record["g_t"])
    cur_keys = record["inputs"]["cores"][0]["keys"]
    sample = types.SimpleNamespace(inputs=record["inputs"], kind=record["kind"])
    batch = B.collate([sample])
    variants = {}
    with torch.no_grad():
        enc_out = enc(batch)
        prop_out = prop(enc_out, batch)
        for label, apply_first, prefix_mode in (
                ("complete_post", False, "raw_mean"),
                ("complete_pre", True, "raw_mean"),
                ("prefix_post", False, "model")):
            before_rng = _rng_state()
            wall0 = time.perf_counter()
            cands, stats = CB.generate_candidates_coverage(
                prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=8,
                top_edits=96, max_pool=128, device="cpu",
                prefix_mode=prefix_mode, complete_mode="model",
                scorer=model, enc_out=enc_out, sample=0,
                apply_first=apply_first, return_stats=True)
            wall_ms = (time.perf_counter() - wall0) * 1000.0
            after_rng = _rng_state()
            sigs = _validate_pool(rec, f"real_model/pool_{label}", cands, g_t)
            _check_cost(rec, f"real_model/cost_{label}", stats, wall_ms)
            rec.check(f"real_model/{label}_scored_complete", stats["scored_completed"] > 0)
            rec.check(f"real_model/{label}_global_rng_untouched",
                      _rng_equal(before_rng, after_rng))
            if apply_first:
                rec.check(f"real_model/{label}_apply_all",
                          stats["apply_checked"] == stats["completed_unique"])
            if prefix_mode == "model":
                rec.check(f"real_model/{label}_prefix_calls",
                          stats["prefix_score_calls"] > 0 and
                          stats["prefix_score_items"] > 0 and
                          stats["prefix_score_ms"] > 0)
            variants[label] = {"pool": len(cands), "stats": stats,
                               "signatures_sha256": hashlib.sha256(
                                   "\n".join(sigs).encode("utf-8")).hexdigest()}
            print(f"REAL CoverageRanker {label} pool={len(cands)} stats={stats}", flush=True)

        # 同一合法池上，eos=True 必须仍与正式旧 Ranker 数值一致（容差按方案 1e-5）。
        reference_pool = cands if cands else []
        if reference_pool:
            expected = ranker(enc_out, [reference_pool], [cur_keys])[0]
            items = [{"sample": 0, "delta": c.delta, "g_t": g_t,
                      "cur_keys": cur_keys, "eos": True} for c in reference_pool]
            actual = model.score_many(enc_out, items)
            max_abs = float((actual - expected).abs().max()) if expected.numel() else 0.0
            rec.check("real_model/eos_matches_original_ranker",
                      actual.shape == expected.shape and max_abs <= 1e-5,
                      f"max_abs={max_abs:.9g}")
        else:
            rec.check("real_model/eos_matches_original_ranker", False, "合法池为空，无法对照")

        # 完整模型路径再做一次真实重放，不只依赖接口桩的确定性。
        first_cfg = variants["complete_post"]
        replay = CB.generate_candidates_coverage(
            prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=8,
            top_edits=96, max_pool=128, device="cpu",
            prefix_mode="raw_mean", complete_mode="model",
            scorer=model, enc_out=enc_out, sample=0, apply_first=False)
        rec.check("real_model/complete_post_replay",
                  len(replay) == first_cfg["pool"] and
                  hashlib.sha256("\n".join(_sigs(replay)).encode("utf-8")).hexdigest()
                  == first_cfg["signatures_sha256"])
    return {
        "status": "ran_real_CoverageRanker_initialized_from_formal_ep0_ranker",
        "trained_coverage_checkpoint_used": False,
        "effect_claim": "none; initialization integration only",
        "feature_scale": float(model.feature_scale.detach()),
        "variants": variants,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=8,
                    help="缓存开头连续样本数，必须 8..16；不按命中挑样")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args(argv)
    rec = Recorder()
    started = time.perf_counter()
    coverage_spec = importlib.util.find_spec("mechgen.p3.coverage")
    report = {
        "audit": "CoverageRanker candidate-generation adapter",
        "config": {"beam_width": 128, "max_actions": 8, "top_edits": 96,
                   "max_pool": 128, "device": "cpu", "limit": args.limit,
                   "threads": args.threads},
        "inputs": {"cache": str(CACHE), "ckpt": str(CKPT),
                   "vocab_weights": str(VOCAB_WEIGHTS)},
        "coverage_ranker": {
            "module_available": coverage_spec is not None,
            "real_model_audit": "pending_real_class_integration",
            "injected_scorer_is_not_a_model": True,
        },
        "residuals": [
            "未提供训练后的 CoverageRanker checkpoint；真实模型部分只验证由正式 ep0 Ranker 初始化的对接，不评价训练后 coverage 提升。",
            "接口桩仅验证执行顺序、错误处理、成本与确定性，不是模型本身。",
        ],
    }
    if not 8 <= args.limit <= 16:
        rec.check("cli/limit_8_to_16", False, f"got {args.limit}")
    else:
        rec.check("cli/limit_8_to_16", True, args.limit)
    try:
        torch.set_num_threads(args.threads)
        torch.manual_seed(20261204)
        random.seed(20261204)
        np.random.seed(20261204)
        records = list(itertools.islice(read_cache(CACHE), args.limit))
        rec.check("data/first_consecutive_steps", len(records) == args.limit,
                  f"loaded={len(records)} requested={args.limit}")
        with VOCAB_WEIGHTS.open("rb") as f:
            vocab = pickle.load(f)["vocab"]
        enc = Encoder(vocab, d_model=128, n_layers=4)
        prop = P.Proposer(128)
        checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
        enc.load_state_dict(checkpoint["enc"])
        prop.load_state_dict(checkpoint["prop"])
        enc.eval(); prop.eval()
        rec.check("model/reference_eval_mode", not enc.training and not prop.training)

        with _guards() as gold_guard:
            rows, hits = _run_raw_native(rec, records, enc, prop, args.threads)
            variants = _run_interface(rec, records[0], enc, prop)
            _run_bad_contracts(rec, records[0], enc, prop)
            real = _run_real_model(rec, records[0], enc, prop, checkpoint)
            _static_contract(rec, gold_guard)
        report["raw_native"] = {"samples": len(rows), "post_generation_hits": hits,
                                "records": rows}
        report["interface_variants"] = variants
        report["real_coverage_integration"] = real
        report["coverage_ranker"]["real_model_audit"] = real["status"]
        if "assertions_skipped" in real:
            report["coverage_ranker"]["assertions_skipped"] = real["assertions_skipped"]
        rec.check("native/at_least_8_samples", len(rows) >= 8, len(rows))
        rec.check("native/all_edit_states_exact",
                  all(r["edit_states_exact"] for r in rows))
        rec.check("native/all_candidate_delta_exact",
                  all(r["candidate_delta_exact"] for r in rows))
        rec.check("native/all_candidate_signatures_exact",
                  all(r["candidate_signatures_exact"] for r in rows))
    except Exception as exc:
        rec.check("unexpected_exception", False,
                  f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    finally:
        report["coverage_ranker"]["module_available_at_finish"] = (
            importlib.util.find_spec("mechgen.p3.coverage") is not None)
        report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        report["adapter_sha256"] = hashlib.sha256(
            Path(CB.__file__).read_bytes()).hexdigest()
        report["assertions"] = rec.summary()
        report["overall_pass"] = len(rec.failures) == 0
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report["assertions"].items() if k != "checks"}
    print(json.dumps({"overall_pass": report["overall_pass"],
                      "elapsed_seconds": report["elapsed_seconds"],
                      "assertions": summary,
                      "coverage_ranker": report["coverage_ranker"],
                      "out": str(OUT)}, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

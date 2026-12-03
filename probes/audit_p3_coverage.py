# -*- coding: utf-8 -*-
"""CoverageRanker 严格数值/标签/梯度/resume 审计；只读 train cache，不写其它源码。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
import random
import sys
import traceback
import types
from typing import Any, Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p3 import candidate as K, coverage as V, ranker as R
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from mechgen.p3 import train_coverage as T

CACHE = ROOT / "data" / "p3_cache_full_ep28_b128p128"
INIT = ROOT / "data" / "p3_full128_results" / "ckpt_ep0.pt"
VOCAB = ROOT / ".tmp" / "vocab_weights.pkl"
OUT = ROOT / ".tmp" / "coverage_smoke_audit"


def assert_raises(exc_type, fn, message="未按预期抛错"):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(message)


def assert_state_equal(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], label="state"):
    assert set(a) == set(b), f"{label} keys 不同"
    for key in a:
        assert torch.equal(a[key], b[key]), f"{label}.{key} 数值漂移"


def assert_nested_equal(a, b, label="value"):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor), label
        assert torch.equal(a, b), f"{label} tensor 漂移"
    elif isinstance(a, dict) or isinstance(b, dict):
        assert isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b), label
        for key in a:
            assert_nested_equal(a[key], b[key], f"{label}.{key}")
    elif isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), label
        for i, (x, y) in enumerate(zip(a, b)):
            assert_nested_equal(x, y, f"{label}[{i}]")
    else:
        assert a == b, f"{label}: {a!r} != {b!r}"


def no_gold_keys(obj, path="view"):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, str):
                assert not key.startswith("gold"), f"gold 泄漏键 {path}.{key}"
            no_gold_keys(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            no_gold_keys(value, f"{path}[{i}]")


def main() -> int:
    torch.set_num_threads(1)
    torch.manual_seed(20261204)
    random.seed(20261204)
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    metrics: Dict[str, Any] = {}

    def check(name, fn):
        try:
            result = fn()
            if result is not None:
                metrics[name] = result
            checks.append({"name": name, "passed": True})
            print(f"  [OK] {name}", flush=True)
        except Exception as exc:
            checks.append({"name": name, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  [FAIL] {name}: {exc}", flush=True)
            traceback.print_exc()

    records = []
    for rec in read_cache(CACHE):
        records.append(rec)
        if len(records) >= 16:
            break
    assert len(records) == 16
    vocab = T.load_vocab_weights(str(VOCAB))
    base = torch.load(INIT, map_location="cpu", weights_only=False)
    enc = Encoder(vocab, d_model=128, n_layers=4)
    rank = R.Ranker(128)
    enc.load_state_dict(base["enc"])
    rank.load_state_dict(base["rank"])
    enc.eval(); rank.eval()
    cov = V.CoverageRanker(rank).eval()
    views = [V.model_view_from_cache(r) for r in records[:4]]
    prepared0 = [V.prepare_training_sample(v, V.labels_from_cache(r), i, seed=100,
                                            max_prefix_pairs=8)
                 for i, (v, r) in enumerate(zip(views, records[:4]))]
    eo = T.encode_cache_batch(enc, views)

    def init_equivalence():
        p = prepared0[0]
        cands = p.full_negatives[:24]
        assert len(cands) == 24
        with torch.no_grad():
            old = rank(eo, [cands], [p.cur_keys])[0]
            items = [{"sample": 0, "delta": c.delta, "g_t": p.g_t,
                      "cur_keys": p.cur_keys, "eos": True} for c in cands]
            new = cov.score_many(eo, items)
            prefix_items = [dict(x, eos=False) for x in items[:7]]
            prefix_at_init = cov.score_many(eo, prefix_items)
        assert new.shape == old.shape and torch.allclose(new, old, atol=1e-5, rtol=0), (new-old).abs().max()
        assert torch.allclose(prefix_at_init, old[:7], atol=1e-5, rtol=0)
        width = 4 * cov.d_model
        assert torch.equal(cov.prefix_score[0].weight[:, :width], rank.score[0].weight)
        assert torch.count_nonzero(cov.prefix_score[0].weight[:, width:]).item() == 0
        assert cov.feature_scale.item() == 1.0
        # 初始化等价不得靠 full 绕过新头：人工改变新头后 full eos 必须实际变化。
        bias = cov.prefix_score[-1].bias
        saved_bias = bias.detach().clone()
        try:
            with torch.no_grad():
                bias.add_(0.125)
                shifted = cov.score_many(eo, items)
                bias.copy_(saved_bias)
                restored = cov.score_many(eo, items)
            assert not torch.equal(shifted, new), "人工step新头后full eos仍不变，疑似绕过prefix_score"
            assert (shifted - new).abs().max().item() > 0.1
            assert_state_equal({"s": new}, {"s": restored}, "bias恢复后eos")
        finally:
            with torch.no_grad():
                bias.copy_(saved_bias)
        return {"max_full_abs_diff": float((new-old).abs().max()),
                "max_prefix_init_diff": float((prefix_at_init-old[:7]).abs().max()),
                "initial_feature_scale": float(cov.feature_scale.detach()),
                "full_bias_step_abs_diff": float((shifted-new).abs().max())}
    check("加载完整Δ==旧Ranker；scale=1/新列零且新头step可改变full eos", init_equivalence)

    def features_14():
        g = C.Graph(
            atoms={"a": C.Atom("C", charge=0, radicals=0, n_h=3),
                   "b": C.Atom("N", charge=1, radicals=0, n_h=0),
                   "c": C.Atom("O", charge=0, radicals=0, n_h=1)},
            bonds={("a", "b"): 1})
        d = C.Delta(atom_changes=[("a", 1, 1, 3), ("b", 0, 0, 0)],
                    bond_changes=[("a", "b", 0), ("c", "a", 1)])
        got = V.prefix_feature_values(g, d, eos=False)
        expected = [0.0, 2.0, 1.0, 1.0, 1.0, 0.5, 0.0, 1.0,
                    1.0, 0.5, 2.0, 1.0, 1.0, 1.0]
        assert got == expected, got
        eos = V.prefix_features(g, d, eos=True)
        assert eos.shape == (14,) and eos[6].item() == 1.0
        assert "gold" not in inspect.signature(V.prefix_feature_values).parameters
        assert "gold" not in inspect.signature(V.prefix_features).parameters
        ratio = replace(d, atom_changes=d.atom_changes[:1], bond_changes=[])
        assert V.prefix_feature_values(g, ratio, False)[8:10] == [0.0, 0.0]
        return {"values": got}
    check("14维feature顺序/计数/深度/零分母/无gold接口", features_14)

    def batch_per_sample():
        batched = []
        singles = []
        with torch.no_grad():
            for s, p in enumerate(prepared0[:2]):
                items = [{"sample": s, "delta": c.delta, "g_t": p.g_t,
                          "cur_keys": p.cur_keys, "eos": True} for c in p.full_negatives[:3]]
                for pair in p.prefix_pairs[:3]:
                    items.append({"sample": s, "delta": pair.positive, "g_t": p.g_t,
                                  "cur_keys": p.cur_keys, "eos": False})
                    items.append({"sample": s, "delta": pair.negative, "g_t": p.g_t,
                                  "cur_keys": p.cur_keys, "eos": False})
                assert len(items) >= 9
                part = cov.score_many(eo, items)
                batched.append(part)
                es = T.encode_cache_batch(enc, [views[s]])
                local = [dict(x, sample=0) for x in items]
                single = cov.score_many(es, local)
                singles.append(single)
                assert part.shape == single.shape and part.ndim == 1
                assert torch.allclose(part, single, atol=1e-5, rtol=0), (part-single).abs().max()
        return {"sizes": [x.numel() for x in batched],
                "max_diff": max(float((a-b).abs().max()) for a, b in zip(batched, singles))}
    check("batch/逐样本与多组prefix形状和数值一致", batch_per_sample)

    def cross_sample_isolation():
        p0, p1 = prepared0[:2]
        items = [
            {"sample": 0, "delta": p0.full_negatives[0].delta, "g_t": p0.g_t,
             "cur_keys": p0.cur_keys, "eos": True},
            {"sample": 1, "delta": p1.full_negatives[0].delta, "g_t": p1.g_t,
             "cur_keys": p1.cur_keys, "eos": True},
        ]
        altered = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in eo.items()}
        altered["pool"][1] = altered["pool"][1] + 0.375
        altered["node_h"][altered["node_sample"] == 1] += 0.25
        with torch.no_grad():
            before = cov.score_many(eo, items)
            after = cov.score_many(altered, items)
        assert torch.equal(before[0], after[0]), "修改sample 1污染了sample 0"
        assert not torch.equal(before[1], after[1]), "sample 1输入改动未进入其分数"
        assert_raises(ValueError, lambda: cov.score_many(eo, [dict(items[0], sample=7)]))
        assert_raises(ValueError, lambda: cov.score_many(eo, [dict(items[0], cur_keys=p1.cur_keys)]))
        return {"sample0_delta": 0.0, "sample1_delta": float((after[1]-before[1]).abs())}
    check("sample选择node/pool/key且跨样本不串线", cross_sample_isolation)

    def permutation_and_finite():
        p = prepared0[0]
        d = p.gold_delta
        reordered = replace(d, atom_changes=list(reversed(d.atom_changes)),
                            bond_changes=[(j, i, o) for i, j, o in reversed(d.bond_changes)])
        assert K.canonical_delta_key(d) == K.canonical_delta_key(reordered)
        item = {"sample": 0, "g_t": p.g_t, "cur_keys": p.cur_keys}
        with torch.no_grad():
            a = cov.score_many(eo, [dict(item, delta=d, eos=True), dict(item, delta=d, eos=False)])
            b = cov.score_many(eo, [dict(item, delta=reordered, eos=True),
                                    dict(item, delta=reordered, eos=False)])
            again = cov.score_many(eo, [dict(item, delta=d, eos=True), dict(item, delta=d, eos=False)])
        assert torch.allclose(a, b, atol=1e-5, rtol=0), (a-b).abs().max()
        assert torch.equal(a, again), "dropout=0重复前向不一致"
        bad = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in eo.items()}
        bad["pool"][0, 0, 0] = float("nan")
        assert_raises(ValueError, lambda: cov.score_many(bad, [dict(item, delta=d, eos=True)]))
        bad2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in eo.items()}
        bad2["node_h"][0, 0] = float("inf")
        assert_raises(ValueError, lambda: cov.score_many(bad2, [dict(item, delta=d, eos=True)]))
        return {"max_permutation_diff": float((a-b).abs().max())}
    check("atom/bond排列不变、重复确定、NaN/Inf显式失败", permutation_and_finite)

    def gold_isolation():
        view = V.model_view_from_cache(records[0])
        no_gold_keys(view)
        changed = deepcopy(records[0])
        changed["gold_delta"] = {"atom": [["not-an-atom", 99, 0, 0]]}
        changed["gold_next_sig"] = "secret-label-sentinel"
        changed["gold_next"] = "forbidden-extra-label"
        changed_view = V.model_view_from_cache(changed)
        no_gold_keys(changed_view)
        e1 = T.encode_cache_batch(enc, [view])
        e2 = T.encode_cache_batch(enc, [changed_view])
        assert torch.equal(e1["node_h"], e2["node_h"]) and torch.equal(e1["pool"], e2["pool"])
        labels = V.labels_from_cache(changed)
        assert labels["gold_next_sig"] == "secret-label-sentinel"
        return {"encoded_node_count": int(e1["node_h"].shape[0])}
    check("生成视图无gold键，篡改gold不改变Encoder输入/输出", gold_isolation)

    def subsets_and_skips():
        p = prepared0[0]
        d = p.gold_delta
        before = deepcopy(d)
        subsets = list(V.nonempty_subsets(d))
        assert len(subsets) == 2 ** sum(d.size()) - 1
        assert all(not x.is_empty() and sum(x.size()) > 0 for x in subsets)
        assert K.canonical_delta_key(d) == K.canonical_delta_key(before)
        assert d.atom_changes == before.atom_changes and d.bond_changes == before.bond_changes
        keys = {K.canonical_delta_key(x) for x in subsets}
        assert len(keys) == len(subsets)
        tagged = C.Delta(atom_changes=list(d.atom_changes), bond_changes=list(d.bond_changes),
                         added_atoms={"tag": C.Atom("C")})
        one = V.subset_delta(tagged, atom_indices=[0])
        assert one.added_atoms is tagged.added_atoms and one.atom_changes is not tagged.atom_changes
        assert_raises(ValueError, lambda: V.subset_delta(tagged))
        gv, gl = views[0], V.labels_from_cache(records[0])
        cases = [
            C.Delta(added_atoms={"new": C.Atom("C")}),
            C.Delta(atom_changes=[("__missing__", 0, 0, 0)]),
            C.Delta(bond_changes=[(d.bond_changes[0][0], "__missing__", 0)]),
        ]
        for bad in cases:
            reasons = V.validate_delta(gv["g_t"], bad)
            assert reasons, bad
            skipped = V.prepare_training_sample(gv, dict(gl, gold_delta=bad), 0)
            assert not skipped.usable and skipped.skipped
        atoms = {f"x{i}": C.Atom("C") for i in range(9)}
        too_many = C.Delta(atom_changes=[(k, 1, 0, 0) for k in atoms])
        reasons = V.validate_delta(C.Graph(atoms=atoms), too_many)
        assert any(x.startswith("too_many_edits") for x in reasons)
        one_atom = next(iter(d.atom_changes))[0]
        missing_bond = C.Delta(bond_changes=[(one_atom, "__absent__", 0)])
        assert any("missing" in x for x in V.validate_delta(gv["g_t"], missing_bond))
        empty_pairs, ps = V.build_prefix_pairs(d, [], "audit", 0, 0)
        assert not empty_pairs and ps["prefix_no_same_k_negative"] == len(subsets)
        no_pairs = replace(p, full_negatives=[], prefix_pairs=[], skipped={"forced_no_pair": 1})
        result = V.coverage_batch_loss(cov, eo, [no_pairs])
        assert result["loss"] is None and result["full_loss"] is None and result["prefix_loss"] is None
        assert result["full_used"] == 0 and result["prefix_pairs"] == 0
        assert result["skipped"]["forced_no_pair"] == 1
        return {"subsets": len(subsets), "invalid_cases": len(cases)+1,
                "no_pair_loss": result["loss"]}
    check("子集非空/不突变与unsupported、>8、坏引用、无pair跳过", subsets_and_skips)

    def prefix_pair_invariants():
        p = prepared0[0]
        labels = V.labels_from_cache(records[0])
        gold = labels["gold_delta"]
        gold_subsets = list(V.nonempty_subsets(gold))
        gold_keys = {K.canonical_delta_key(x) for x in gold_subsets}
        assert len(p.prefix_pairs) >= 4
        for pair in p.prefix_pairs:
            pk, nk = K.canonical_delta_key(pair.positive), K.canonical_delta_key(pair.negative)
            assert sum(pair.positive.size()) == pair.k and sum(pair.negative.size()) == pair.k
            assert pair.k > 0 and pk in gold_keys and nk not in gold_keys and pk != nk
            assert 0 <= pair.negative_source < len(p.full_negatives)
            source = p.full_negatives[pair.negative_source]
            assert source.valid and source.next_state is not None
            assert source.next_state.signature() != labels["gold_next_sig"]
            assert K.canonical_delta_key(source.delta) != K.canonical_delta_key(gold)
        state = random.getstate()
        replay, skipped = V.build_prefix_pairs(gold, p.full_negatives, views[0]["chain_id"],
                                               views[0]["step"], 100, 8)
        assert random.getstate() == state, "使用了Python全局random"
        assert len(replay) == len(p.prefix_pairs)
        for a, b in zip(replay, p.prefix_pairs):
            assert K.canonical_delta_key(a.positive) == K.canonical_delta_key(b.positive)
            assert K.canonical_delta_key(a.negative) == K.canonical_delta_key(b.negative)
            assert a.negative_source == b.negative_source
        return {"pairs": len(p.prefix_pairs), "ks": sorted({x.k for x in p.prefix_pairs}),
                "skipped": skipped}
    check("prefix同k、非gold规范键/state、局部seed重放", prefix_pair_invariants)

    def backward_optimizer():
        enc2, cov2 = T.build_models(vocab, str(INIT), 128, 4, torch.device("cpu"))
        allowed = T.configure_trainable(enc2, cov2)
        expected_names = [n for n, p in cov2.named_parameters()
                          if n.startswith("edit_proj.") or n.startswith("prefix_score.") or n == "feature_scale"]
        assert [n for n, _p in allowed] == expected_names
        assert all(not p.requires_grad and p.grad is None for p in enc2.parameters())
        enc_before = deepcopy(enc2.state_dict())
        score_before = deepcopy(cov2.score.state_dict())
        eo2 = T.encode_cache_batch(enc2, views)
        # 单独 full InfoNCE，不能把 gradient 来源混到 prefix pair 上。
        full_only = [replace(p, prefix_pairs=[], skipped={}) for p in prepared0]
        full_result = V.coverage_batch_loss(cov2, eo2, full_only)
        assert full_result["loss"] is not None and full_result["full_used"] == len(prepared0)
        full_result["loss"].backward()
        first_grad = cov2.prefix_score[0].weight.grad
        last_grad = cov2.prefix_score[-1].weight.grad
        assert first_grad is not None and torch.count_nonzero(first_grad).item() > 0, "full未训练新头首层"
        assert last_grad is not None and torch.count_nonzero(last_grad).item() > 0, "full未训练新头末层"
        full_new14_grad = first_grad[:, 4 * cov2.d_model:]
        assert torch.count_nonzero(full_new14_grad).item() > 0, "full InfoNCE未给新增14列非零梯度"
        full_grad_metrics = {
            "first_weight_norm": float(first_grad.norm()),
            "last_weight_norm": float(last_grad.norm()),
            "new14_grad_norm": float(full_new14_grad.norm()),
            "new14_grad_nonzero": int(torch.count_nonzero(full_new14_grad)),
            "loss": float(full_result["loss"].detach()),
        }
        for _n, p in allowed:
            p.grad = None
        # prefix softplus 也必须独立训练新增14列，不能只靠full提供梯度。
        prefix_only = [replace(p, full_negatives=[], skipped={}) for p in prepared0]
        prefix_result = V.coverage_batch_loss(cov2, eo2, prefix_only)
        assert prefix_result["loss"] is not None and prefix_result["prefix_pairs"] > 0
        prefix_result["loss"].backward()
        prefix_new14_grad = cov2.prefix_score[0].weight.grad[:, 4 * cov2.d_model:]
        assert torch.count_nonzero(prefix_new14_grad).item() > 0, "prefix loss未给新增14列非零梯度"
        prefix_grad_metrics = {
            "new14_grad_norm": float(prefix_new14_grad.norm()),
            "new14_grad_nonzero": int(torch.count_nonzero(prefix_new14_grad)),
            "loss": float(prefix_result["loss"].detach()),
        }
        for _n, p in allowed:
            p.grad = None
        result = V.coverage_batch_loss(cov2, eo2, prepared0)
        assert result["loss"] is not None and result["full_loss"] is not None and result["prefix_loss"] is not None
        assert torch.isfinite(result["loss"]) and torch.isfinite(result["prefix_loss"])
        result["loss"].backward()
        assert all(p.grad is None for p in enc2.parameters())
        assert all(not p.requires_grad and p.grad is None for p in cov2.score.parameters())
        assert any(p.grad is not None and torch.count_nonzero(p.grad).item() > 0
                   for n, p in allowed if n.startswith("prefix_score."))
        for n, p in allowed:
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), n
        opt = torch.optim.Adam([p for _n, p in allowed], lr=1e-3)
        before = [p.detach().clone() for _n, p in allowed]
        opt.step()
        changed = sum(not torch.equal(b, p) for b, (_n, p) in zip(before, allowed))
        assert changed > 0
        new14_after = cov2.prefix_score[0].weight.detach()[:, 4 * cov2.d_model:]
        new14_nonzero = int(torch.count_nonzero(new14_after).item())
        assert new14_nonzero > 0, "真实optimizer step后新增14列仍全零"
        assert_state_equal(enc_before, enc2.state_dict(), "Encoder冻结")
        assert_state_equal(score_before, cov2.score.state_dict(), "旧score冻结")
        metrics["manual_step"] = {"loss": float(result["loss"].detach()),
                                  "prefix_loss": float(result["prefix_loss"].detach()),
                                  "changed_tensors": changed,
                                  "new14_nonzero_after_step": new14_nonzero,
                                  "new14_abs_max_after_step": float(new14_after.abs().max()),
                                  "feature_scale_after_step": float(cov2.feature_scale.detach()),
                                  "full_info_nce_head_grads": full_grad_metrics,
                                  "prefix_softplus_head_grads": prefix_grad_metrics}
        return metrics["manual_step"]
    check("full/prefix均训练新增14列、梯度白名单、冻结与真实step破零", backward_optimizer)

    def save_resume_and_warm_start():
        common = dict(cache=str(CACHE), init_ckpt=str(INIT), vocab_weights=str(VOCAB),
                      epochs=2, batch_size=4, lr=8e-4, d_model=128, n_layers=4,
                      seed=77, device="cpu", max_records=8, max_steps_per_epoch=1,
                      max_prefix_pairs=4, full_weight=1.0, prefix_weight=1.0,
                      grad_clip=5.0, lr_schedule="cosine", shuffle_buffer=0, num_threads=1)
        continuous_cfg = T.TrainConfig(out=str(OUT / "continuous"), **common)
        continuous = T.train(continuous_cfg)
        resumed_cfg = replace(continuous_cfg, out=str(OUT / "resumed"),
                              resume=str(OUT / "continuous" / "ckpt_ep0.pt"))
        resumed = T.train(resumed_cfg)
        a = torch.load(continuous["last_checkpoint"], map_location="cpu", weights_only=False)
        b = torch.load(resumed["last_checkpoint"], map_location="cpu", weights_only=False)
        assert a["epoch"] == b["epoch"] == 1
        assert a["history"] == b["history"], "continuous/resume history 漂移"
        assert_state_equal(a["enc"], b["enc"], "resume.enc")
        assert_state_equal(a["coverage"], b["coverage"], "resume.coverage")
        assert_nested_equal(a["opt"], b["opt"], "resume.opt")
        assert_nested_equal(a["sched"], b["sched"], "resume.sched")
        assert_nested_equal(a["rng"], b["rng"], "resume.rng")
        assert_nested_equal(a["python_rng"], b["python_rng"], "resume.python_rng")
        assert_nested_equal(a["cuda_rng"], b["cuda_rng"], "resume.cuda_rng")
        for key in ("opt", "sched", "rng", "cuda_rng", "init_ckpt", "config", "vocab_hash"):
            assert key in b, key
        # 单独保存/加载不经过optimizer，不应发生任何权重漂移。
        _enc_loaded, cov_loaded, loaded = T.load_for_inference(
            str(OUT / "continuous" / "ckpt_ep0.pt"), str(VOCAB))
        original = torch.load(OUT / "continuous" / "ckpt_ep0.pt", map_location="cpu", weights_only=False)
        assert_state_equal(original["coverage"], cov_loaded.state_dict(), "save-load.coverage")
        assert_state_equal(original["enc"], _enc_loaded.state_dict(), "save-load.enc")
        assert loaded["history"][0]["optimizer_steps"] == 1
        # warm-start 使用两步后的权重，但 optimizer state/history/epoch/lr 必须全新。
        warm_cfg = replace(continuous_cfg, out=str(OUT / "warm"), epochs=1, lr=2e-3,
                           init_weights=continuous["last_checkpoint"], resume="")
        warm = T.train(warm_cfg)
        w = torch.load(warm["last_checkpoint"], map_location="cpu", weights_only=False)
        assert w["epoch"] == 0 and len(w["history"]) == 1 and w["history"][0]["epoch"] == 0
        assert w["config"]["init_weights"] == continuous["last_checkpoint"] and not w["config"]["resume"]
        assert w["config"]["lr"] == 2e-3 and w["sched"]["T_max"] == 1
        adam_steps = [int(state["step"]) for state in w["opt"]["state"].values()]
        assert adam_steps and set(adam_steps) == {1}, f"warm-start意外继承optimizer: {adam_steps}"
        continuous_new14 = a["coverage"]["prefix_score.0.weight"][:, 4 * 128:]
        assert torch.count_nonzero(continuous_new14).item() > 0
        return {"continuous_epochs": len(a["history"]), "resume_equal": True,
                "final_loss": a["history"][-1]["loss"],
                "continuous_feature_scale": float(a["coverage"]["feature_scale"]),
                "continuous_new14_nonzero": int(torch.count_nonzero(continuous_new14)),
                "warm_epoch": w["epoch"], "warm_adam_steps": adam_steps}
    check("保存/加载不漂；单线程resume==continuous含history；init_weights全新", save_resume_and_warm_start)

    passed = sum(x["passed"] for x in checks)
    failed = len(checks) - passed
    report = {"passed": passed, "failed": failed, "checks": checks,
              "metrics": metrics, "cache": str(CACHE), "init_ckpt": str(INIT),
              "vocab_hash": vocab.content_hash(), "train_records_loaded": len(records)}
    _local = OUT / "audit_results.json"
    _local.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 64, flush=True)
    print(f"{passed} 通过 / {failed} 失败；报告 {_local}", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""P3 coverage-first 隔离 A/B：native、top-edit、多 seed 与混合多样化 beam。

只在探针内扩展候选；gold_next_sig 在全部候选生成/复核后才用于评价。
生产 clean 路径不注入 gold，CandidateStep 类与 mechgen 源码均不修改。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import sys
import time
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechgen.core as C
from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import batching as B, candidate as K, propose as P
from mechgen.p3.beam_gpu import generate_candidates_gpu, gpu_beam
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache

BASE = "baseline_native_b128_e96"
TOP192 = "top192_native_b128_e192"
MULTI3 = "gumbel3_b43_43_42_e96_t0.5"
HYBRID = "hybrid_native96_novel32_gumbel2_b64_e96_t0.5"
METHODS = (BASE, TOP192, MULTI3, HYBRID)
MAX_ACTIONS = 8
TEMPERATURE = 0.5
SAFE_VIEW_KEYS = ("g_t", "inputs", "kind")


def _rooted(path: Path) -> Path:
    """所有输入输出均锚定 ROOT，避免依赖启动目录或泄露绝对路径。"""
    p = path if path.is_absolute() else ROOT / path
    p = p.resolve()
    p.relative_to(ROOT)
    return p


def _rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _sigs(cands) -> list:
    return [c.next_state.signature() for c in cands if c.valid and c.next_state is not None]


def _select_records(cache: Path, cache_size: int, limit: int,
                    stride: int, start: int):
    """在完整 stride 网格上系统等距抽样；128 步也覆盖全部缓存而非只看前段。"""
    grid_n = (cache_size - start + stride - 1) // stride
    if limit > grid_n:
        raise ValueError(f"limit={limit} 超过 stride 网格 {grid_n}")
    if limit == 1:
        positions = [0]
    else:
        # 固定等距网格（含首尾），非按结果挑样；底层 cache index 仍全为 start+k*stride。
        positions = [round(i * (grid_n - 1) / (limit - 1)) for i in range(limit)]
    assert len(positions) == len(set(positions)) == limit
    wanted = {start + p * stride: j for j, p in enumerate(positions)}
    selected = [None] * limit
    total = 0
    for i, rec in enumerate(read_cache(cache)):
        total += 1
        j = wanted.get(i)
        if j is not None:
            selected[j] = (i, rec)
    if total != cache_size:
        raise AssertionError(f"缓存实际 {total} 步，预期 {cache_size}；拒绝悄悄改样本")
    if any(x is None for x in selected):
        raise AssertionError("stride 网格选择存在缺步")
    return selected, {
        "cache_steps_verified": total,
        "stride": stride,
        "start": start,
        "stride_grid_n": grid_n,
        "n": limit,
        "selection": "inclusive round-linspace over full stride grid",
        "grid_positions": positions,
        "cache_indices_sha256": hashlib.sha256(
            ",".join(str(x[0]) for x in selected).encode("ascii")).hexdigest(),
    }


def _generate_from_edits(edits, g_t, cur_keys, device,
                         beam_width=128, max_pool=128, max_actions=MAX_ACTIONS):
    """探针私有 beam 外壳；合法性与末次去重仍调用原生产函数。

     edits 的分数可被扰动，但 edit payload 完全来自生产 _collect_edits。
    审计时会用未扰动 edits 验证本函数与 native signature/count 完全一致。
    """
    if not cur_keys or not edits:
        return []
    all_states, payloads = gpu_beam(edits, g_t, cur_keys, device, beam_width, max_actions)
    charge_by_delta = {}
    for idx, (kind, payload) in enumerate(payloads):
        if kind == "atom":
            k, c, _r, _nh = payload
            dl = c - g_t.atoms[k].charge
            charge_by_delta.setdefault(dl, []).append((edits[idx][0], idx))
    completed = []
    for eids, sc, cs in all_states:
        if cs == 0:
            completed.append((eids, sc))
        else:
            for score_add, idx in charge_by_delta.get(-cs, [])[:3]:
                if idx not in eids:
                    completed.append((tuple(sorted(eids + (idx,))), sc + score_add))
    completed.sort(key=lambda x: -(x[1] / max(len(x[0]), 1)))
    cands, seen = [], set()
    for eids, _sc in completed:
        csum = 0
        atom_edits, bond_edits = [], []
        for idx in eids:
            kind, payload = payloads[idx]
            if kind == "atom":
                k, c, r, nh = payload
                csum += c - g_t.atoms[k].charge
                atom_edits.append((k, c, r, nh))
            else:
                bond_edits.append(payload)
        if csum != 0:
            continue
        key = (tuple(sorted(atom_edits)),
               tuple(sorted((min(i, j), max(i, j), o) for i, j, o in bond_edits)))
        if key in seen:
            continue
        seen.add(key)
        d = K.assemble_delta(atom_edits, bond_edits)
        c = K.execute_candidate(g_t, d)  # 原生产入口内部调用 C.apply_checked。
        if c.valid:
            cands.append(c)
            if len(cands) >= max_pool:
                break
    return K.dedup_candidates(cands)


def _perturb_gumbel(edits, seed: int, temperature: float = TEMPERATURE):
    """固定局部 generator 的 Gumbel 扰动；不依赖/污染全局 RNG。"""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) % (2**63 - 1))
    u = torch.rand(len(edits), generator=gen, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp(min=1e-12, max=1.0 - 1e-12)))
    original = torch.tensor([float(e[0]) for e in edits], dtype=torch.float64)
    noisy = original + float(temperature) * g
    # 重排也使 charge completion 的 [:3] 遵循本次扰动后的分数。
    order = sorted(range(len(edits)), key=lambda i: (-float(noisy[i]), i))
    return [(float(noisy[i]), edits[i][1], edits[i][2]) for i in order]


def _raw_lookup(edits):
    """raw score 仅存探针字典，不写 CandidateStep；键只含化学 edit payload。"""
    lookup = {}
    for score, kind, payload in edits:
        if kind == "atom":
            key = ("atom",) + tuple(payload)
        else:
            i, j, o = payload
            key = ("bond", min(i, j), max(i, j), o)
        lookup[key] = float(score)
    return lookup


def _original_mean_score(cand, raw):
    score = 0.0
    n = 0
    for k, c, r, nh in cand.delta.atom_changes:
        score += raw[("atom", k, c, r, nh)]
        n += 1
    for i, j, o in cand.delta.bond_changes:
        score += raw[("bond", min(i, j), max(i, j), o)]
        n += 1
    if not n:
        raise AssertionError("空 delta 不应进入正式候选池")
    return score / n


def _merge_original_score(groups, raw, max_pool=128):
    """合并后以未扰动 raw edit 均分排序；gold 不参与选池或排序。"""
    best = {}
    for group in groups:
        for cand in group:
            if not cand.valid or cand.next_state is None:
                continue
            sig = cand.next_state.signature()
            score = _original_mean_score(cand, raw)
            old = best.get(sig)
            if old is None or score > old[0]:
                best[sig] = (score, cand)
    # 未扰动分数降序，signature repr 只用于稳定 tie-break。
    ordered = sorted(best.items(), key=lambda kv: (-kv[1][0], repr(kv[0])))
    return [cand for _sig, (_score, cand) in ordered[:max_pool]]


def _merge_anchor_novel(native, extra_groups, raw, max_pool=128,
                        native_slots=96, novel_slots=32):
    """保留 native 前 96，并用原分数最好的 novel 填 32 槽，再回填余量。

    为真正测试多样化而显式留槽；这会丢弃部分 native 尾部，代价由 paired losses 报告。
    """
    anchor = list(native[:native_slots])
    chosen = {c.next_state.signature() for c in anchor}
    best = {}
    for group in extra_groups:
        for cand in group:
            if not cand.valid or cand.next_state is None:
                continue
            sig = cand.next_state.signature()
            score = _original_mean_score(cand, raw)
            old = best.get(sig)
            if old is None or score > old[0]:
                best[sig] = (score, cand)
    novel_order = sorted(best.items(), key=lambda kv: (-kv[1][0], repr(kv[0])))
    novel = []
    for sig, (_score, cand) in novel_order:
        if sig not in chosen and len(novel) < novel_slots:
            novel.append(cand)
            chosen.add(sig)
    # fill 可看 native 尾部与未选扰动态，仍不读 gold。
    fill_best = {}
    for group in [list(native[native_slots:])] + list(extra_groups):
        for cand in group:
            sig = cand.next_state.signature()
            if sig in chosen:
                continue
            score = _original_mean_score(cand, raw)
            old = fill_best.get(sig)
            if old is None or score > old[0]:
                fill_best[sig] = (score, cand)
    fill_order = sorted(fill_best.items(), key=lambda kv: (-kv[1][0], repr(kv[0])))
    out = anchor + novel
    for sig, (_score, cand) in fill_order:
        if len(out) >= max_pool:
            break
        if sig not in chosen:
            out.append(cand)
            chosen.add(sig)
    return out[:max_pool]


def _method_seed(base_seed: int, cache_index: int, method: str, replicate: int) -> int:
    # seed 随 cache index 而非样本序号变化，因此改 limit 不会改变同一步的随机实现。
    method_offset = {MULTI3: 0, HYBRID: 50_000_019}[method]
    return (base_seed + method_offset + cache_index * 1_000_003
            + replicate * 10_000_019) % (2**63 - 1)


def _run_method(method, prop_out, batch, g_t, cur_keys,
                cache_index: int, base_seed: int, device: str):
    """所有方法共享同一 prop_out/input；gold 既不在参数中也不可达。"""
    if method == BASE:
        return generate_candidates_gpu(
            prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=MAX_ACTIONS,
            top_edits=96, max_pool=128, device=device)
    if method == TOP192:
        return generate_candidates_gpu(
            prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=MAX_ACTIONS,
            top_edits=192, max_pool=128, device=device)
    raw_edits = P._collect_edits(prop_out, batch, g_t, cur_keys, top_edits=96)
    raw = _raw_lookup(raw_edits)
    if method == MULTI3:
        groups = []
        for rep, width in enumerate((43, 43, 42)):
            perturbed = _perturb_gumbel(
                raw_edits, _method_seed(base_seed, cache_index, method, rep))
            groups.append(_generate_from_edits(
                perturbed, g_t, cur_keys, device, beam_width=width, max_pool=128))
        return _merge_original_score(groups, raw, max_pool=128)
    if method == HYBRID:
        native = generate_candidates_gpu(
            prop_out, batch, g_t, cur_keys, beam_width=128, max_actions=MAX_ACTIONS,
            top_edits=96, max_pool=128, device=device)
        groups = [native]
        for rep in range(2):
            perturbed = _perturb_gumbel(
                raw_edits, _method_seed(base_seed, cache_index, method, rep))
            groups.append(_generate_from_edits(
                perturbed, g_t, cur_keys, device, beam_width=64, max_pool=128))
        return _merge_anchor_novel(native, groups[1:], raw, max_pool=128,
                                   native_slots=96, novel_slots=32)
    raise ValueError(method)


def _validate(cands, g_t, max_pool: int):
    """逐候选重新调用生产 execute_candidate，且最终池满足全部硬约束。"""
    assert len(cands) <= max_pool, f"pool {len(cands)} > {max_pool}"
    sigs = []
    for cand in cands:
        checked = K.execute_candidate(g_t, cand.delta)  # 再次经 C.apply_checked 独立确认。
        assert checked.valid and checked.next_state is not None, checked.problems
        assert cand.valid and cand.next_state is not None
        sig = checked.next_state.signature()
        assert sig == cand.next_state.signature()
        sigs.append(sig)
    assert len(sigs) == len(cands), "非法或 None next_state 混入正式池"
    assert len(sigs) == len(set(sigs)), "next_state.signature 重复"
    return sigs


def _wilson(hits: int, n: int):
    if not n:
        return None
    z = 1.959963984540054
    p = hits / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(center - half, 6), round(center + half, 6)]


def _paired_delta(base, other, mask, seed: int, replicates: int):
    idx = [i for i, yes in enumerate(mask) if yes]
    n = len(idx)
    if not n:
        return {"n": 0}
    gains = sum(other[i] and not base[i] for i in idx)
    losses = sum(base[i] and not other[i] for i in idx)
    delta = (sum(other[i] for i in idx) - sum(base[i] for i in idx)) / n
    discordant = gains + losses
    if discordant:
        lower = min(gains, losses)
        tail = math.ldexp(float(sum(math.comb(discordant, k) for k in range(lower + 1))),
                          -discordant)
        p_exact = min(1.0, 2.0 * tail)
    else:
        p_exact = 1.0
    rng = random.Random(seed)
    boots = []
    for _ in range(replicates):
        diff = 0
        for _j in range(n):
            i = idx[rng.randrange(n)]
            diff += int(other[i]) - int(base[i])
        boots.append(diff / n)
    boots.sort()
    lo = boots[round(0.025 * (len(boots) - 1))]
    hi = boots[round(0.975 * (len(boots) - 1))]
    return {
        "n": n,
        "new_hit_vs_baseline": gains,
        "lost_hit_vs_baseline": losses,
        "delta_pp": round(100 * delta, 4),
        "paired_bootstrap_delta_pp_ci95": [round(100 * lo, 4), round(100 * hi, 4)],
        "mcnemar_exact_two_sided_p": round(p_exact, 8),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT / "data/p3_cache_val_ep28_b128p128")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "data/p3_full128_results/ckpt_ep0.pt")
    ap.add_argument("--vocab-weights", type=Path, default=ROOT / ".tmp/vocab_weights.pkl")
    ap.add_argument("--out", type=Path, default=ROOT / "probes/p3_diverse_ab_results.json")
    ap.add_argument("--cache-size", type=int, default=41745)
    ap.add_argument("--limit", type=int, default=128, choices=range(1, 257))
    ap.add_argument("--stride", type=int, default=51)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=("cpu",))
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--repeat-audit", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args(argv)
    paths = {k: _rooted(getattr(a, k)) for k in ("cache", "ckpt", "vocab_weights", "out")}
    if a.repeat_audit < 0 or a.repeat_audit > a.limit:
        raise ValueError("repeat-audit 必须在 [0, limit]")

    recs, sample_info = _select_records(paths["cache"], a.cache_size, a.limit, a.stride, a.start)
    with paths["vocab_weights"].open("rb") as f:
        vocab = pickle.load(f)["vocab"]
    device = torch.device(a.device)
    enc = Encoder(vocab, d_model=a.d_model, n_layers=a.n_layers).to(device)
    prop = P.Proposer(a.d_model).to(device)
    checkpoint = torch.load(paths["ckpt"], map_location=device, weights_only=False)
    enc.load_state_dict(checkpoint["enc"])
    prop.load_state_dict(checkpoint["prop"])
    enc.eval(); prop.eval()

    wall_t0 = time.perf_counter()
    common_seconds = 0.0
    generation_seconds = {m: 0.0 for m in METHODS}
    validation_seconds = 0.0
    repeat_seconds = 0.0
    rows = []
    validation = {
        "candidate_records_checked": 0,
        "candidates_rechecked_with_production_execute_candidate": 0,
        "pool_cap_violations": 0,
        "invalid_candidates": 0,
        "duplicate_next_sig_pools": 0,
        "repeat_audit_records": a.repeat_audit,
        "same_seed_identical_checks": 0,
        "same_seed_failures": 0,
        "baseline_native_repeat_count_matches": 0,
        "baseline_native_repeat_count_mismatches": 0,
        "private_unperturbed_core_native_matches": 0,
        "private_unperturbed_core_native_mismatches": 0,
        "gold_is_only_post_evaluation": True,
        "generation_view_keys": SAFE_VIEW_KEYS,
        "gold_injection_calls": 0,
    }

    def guarded_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except AssertionError:
            raise

    try:
        with torch.no_grad():
            for sample_i, (cache_index, rec) in enumerate(recs):
                # 安全视图显式排除 gold_delta/gold_next_sig；所有方法只拿到这个视图。
                view = {k: rec[k] for k in SAFE_VIEW_KEYS}
                assert set(view) == set(SAFE_VIEW_KEYS)
                assert not any(k.startswith("gold") for k in view)
                t0 = time.perf_counter()
                g_t = dict_to_graph(view["g_t"])
                cur_keys = view["inputs"]["cores"][0]["keys"]
                batch = B.collate([types.SimpleNamespace(inputs=view["inputs"], kind=view["kind"])])
                batch = {k: (x.to(device) if torch.is_tensor(x) else x) for k, x in batch.items()}
                prop_out = prop(enc(batch), batch)
                common_seconds += time.perf_counter() - t0

                generated = {}
                sig_map = {}
                timings = {}
                for method in METHODS:
                    t1 = time.perf_counter()
                    cands = _run_method(method, prop_out, batch, g_t, cur_keys,
                                        cache_index, a.seed, a.device)
                    timings[method] = time.perf_counter() - t1
                    generation_seconds[method] += timings[method]
                    generated[method] = cands

                # 计时结束后才做合法性复核与同 seed 重放，避免把审计成本算进方法成本。
                t2 = time.perf_counter()
                for method, cands in generated.items():
                    try:
                        sig_map[method] = guarded_call(_validate, cands, g_t, 128)
                        validation["candidate_records_checked"] += 1
                        validation["candidates_rechecked_with_production_execute_candidate"] += len(cands)
                    except AssertionError:
                        if len(cands) > 128:
                            validation["pool_cap_violations"] += 1
                        ss = [c.next_state.signature() for c in cands
                              if c.valid and c.next_state is not None]
                        if len(ss) != len(cands):
                            validation["invalid_candidates"] += 1
                        if len(ss) != len(set(ss)):
                            validation["duplicate_next_sig_pools"] += 1
                        raise
                validation_seconds += time.perf_counter() - t2

                if sample_i < a.repeat_audit:
                    t3 = time.perf_counter()
                    for method in METHODS:
                        repeated = _run_method(method, prop_out, batch, g_t, cur_keys,
                                               cache_index, a.seed, a.device)
                        same = _sigs(repeated) == sig_map[method] and len(repeated) == len(generated[method])
                        validation["same_seed_identical_checks"] += int(same)
                        validation["same_seed_failures"] += int(not same)
                        assert same, f"same-seed 重放不同: {method} cache_index={cache_index}"
                        if method == BASE:
                            match = len(repeated) == len(generated[BASE])
                            validation["baseline_native_repeat_count_matches"] += int(match)
                            validation["baseline_native_repeat_count_mismatches"] += int(not match)
                    # 强校验探针私有 beam 外壳：不加噪时须逐个匹配生产 native。
                    native_edits = P._collect_edits(prop_out, batch, g_t, cur_keys, top_edits=96)
                    private_native = _generate_from_edits(native_edits, g_t, cur_keys, a.device,
                                                           beam_width=128, max_pool=128)
                    core_same = (_sigs(private_native) == sig_map[BASE]
                                 and len(private_native) == len(generated[BASE]))
                    validation["private_unperturbed_core_native_matches"] += int(core_same)
                    validation["private_unperturbed_core_native_mismatches"] += int(not core_same)
                    assert core_same, f"private unperturbed core != native at cache_index={cache_index}"
                    repeat_seconds += time.perf_counter() - t3

                # gold 首次读取发生在全部生成、合法性复核及重放之后；只计算 hit。
                gold_sig = rec["gold_next_sig"]
                hits = {m: int(gold_sig in sig_map[m]) for m in METHODS}
                base_set = set(sig_map[BASE])
                added, missing, jaccard = {}, {}, {}
                for method in METHODS:
                    cur = set(sig_map[method])
                    added[method] = len(cur - base_set)
                    missing[method] = len(base_set - cur)
                    jaccard[method] = len(cur & base_set) / max(len(cur | base_set), 1)
                rows.append({
                    "sample_i": sample_i, "cache_index": cache_index,
                    "chain_id": rec["chain_id"], "step": int(rec["step"]),
                    "is_step0": int(rec["step"]) == 0,
                    "hits": hits,
                    "candidate_counts": {m: len(generated[m]) for m in METHODS},
                    "added_states_vs_baseline": added,
                    "missing_states_vs_baseline": missing,
                    "candidate_jaccard_vs_baseline": jaccard,
                    "generation_ms": {m: round(1000 * timings[m], 4) for m in METHODS},
                })
                if (sample_i + 1) % 16 == 0 or sample_i + 1 == len(recs):
                    done_hits = {m: sum(r["hits"][m] for r in rows) for m in METHODS}
                    print(f"PROGRESS {sample_i+1}/{len(recs)} hits={done_hits} "
                          f"wall={time.perf_counter()-wall_t0:.1f}s", flush=True)
    except AssertionError:
        # 失败时仍保留可审计 JSON，不用调整样本掩盖失败。
        failure = {"status": "failed_validation", "validation": validation,
                   "completed_records": len(rows), "sample": sample_info,
                   "paths": {k: _rel(v) for k, v in paths.items()}}
        paths["out"].write_text(json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
        raise

    n0 = sum(r["is_step0"] for r in rows)
    results = []
    paired = {}
    common_ms = 1000 * common_seconds / len(rows)
    for method_i, method in enumerate(METHODS):
        hits = sum(r["hits"][method] for r in rows)
        hit0 = sum(r["hits"][method] for r in rows if r["is_step0"])
        counts = [r["candidate_counts"][method] for r in rows]
        generation_ms = 1000 * generation_seconds[method] / len(rows)
        row = {
            "method": method, "n": len(rows),
            "coverage": round(hits / len(rows), 6), "hits": hits,
            "coverage_wilson_ci95": _wilson(hits, len(rows)),
            "step0_n": n0, "step0_hits": hit0,
            "step0_coverage": round(hit0 / n0, 6) if n0 else None,
            "step0_coverage_wilson_ci95": _wilson(hit0, n0),
            "avg_candidates": round(sum(counts) / len(rows), 4),
            "min_candidates": min(counts), "max_candidates": max(counts),
            "generation_ms_per_step_excluding_shared_forward": round(generation_ms, 4),
            "shared_forward_ms_per_step": round(common_ms, 4),
            "allocated_total_ms_per_step": round(common_ms + generation_ms, 4),
            "generation_ms_ratio_vs_baseline": None,
            "avg_added_states_vs_baseline": round(
                sum(r["added_states_vs_baseline"][method] for r in rows) / len(rows), 4),
            "avg_missing_states_vs_baseline": round(
                sum(r["missing_states_vs_baseline"][method] for r in rows) / len(rows), 4),
            "avg_candidate_jaccard_vs_baseline": round(
                sum(r["candidate_jaccard_vs_baseline"][method] for r in rows) / len(rows), 4),
        }
        if method != BASE:
            base_ms = 1000 * generation_seconds[BASE] / len(rows)
            row["generation_ms_ratio_vs_baseline"] = round(generation_ms / base_ms, 4)
            base_hits = [r["hits"][BASE] for r in rows]
            other_hits = [r["hits"][method] for r in rows]
            paired[method] = {
                "overall": _paired_delta(base_hits, other_hits, [True] * len(rows),
                                          a.seed + 101 * method_i, a.bootstrap),
                "step0": _paired_delta(base_hits, other_hits, [r["is_step0"] for r in rows],
                                        a.seed + 1009 + 101 * method_i, a.bootstrap),
            }
        results.append(row)

    result = {
        "status": "ok",
        "experiment": "P3 coverage-first isolated diverse A/B",
        "paths": {k: _rel(v) for k, v in paths.items()},
        "model": {"d_model": a.d_model, "n_layers": a.n_layers, "device": a.device},
        "sample": sample_info,
        "config": {
            "pool_cap": 128, "max_actions": MAX_ACTIONS,
            "baseline": {"beam": 128, "top_edits": 96},
            "top192": {"beam": 128, "top_edits": 192},
            "multi3": {"widths": [43, 43, 42], "top_edits": 96,
                       "temperature": TEMPERATURE, "seed": a.seed,
                       "final_rank": "unperturbed raw mean edit score"},
            "hybrid": {"native_beam": 128, "extra_widths": [64, 64],
                       "top_edits": 96, "temperature": TEMPERATURE, "seed": a.seed,
                       "final_rank": "native first96 + best32 novel + remainder; raw mean within novel/fill"},
            "cost_note": "common forward timed once and allocated equally; audits/revalidation excluded",
        },
        "validation": validation,
        "timing_accounting_seconds": {
            "wall": round(time.perf_counter() - wall_t0, 4),
            "common_forward_including_collate": round(common_seconds, 4),
            "generation_by_method": {m: round(generation_seconds[m], 4) for m in METHODS},
            "candidate_revalidation": round(validation_seconds, 4),
            "repeat_and_native_equivalence_audit": round(repeat_seconds, 4),
        },
        "results": results,
        "paired_vs_baseline": paired,
        "records": rows,
    }
    paths["out"].write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT_JSON", _rel(paths["out"]), flush=True)
    for row in results:
        print("SUMMARY", json.dumps(row, ensure_ascii=False), flush=True)
    print("PAIRED", json.dumps(paired, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

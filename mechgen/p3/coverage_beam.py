# -*- coding: utf-8 -*-
"""CoverageRanker 的 P3 beam 适配；不改变生产 beam/propose/candidate。

搜索契约：
* raw_mean 与 model prefix 共用同一扩展、冲突检测、top-k、edit-id 去重和电荷补全；
* prefix 只组装 Delta 供 score_many(eos=False) 打分，绝不提前宣称/检查其合法性；
* 完整 Delta 最终必须逐个经过 K.execute_candidate，再按 next_state.signature 去重；
* 本模块没有 gold 参数，也不进行噪声采样。
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import mechgen.core as C
from mechgen.p3 import candidate as K
from mechgen.p3.beam_gpu import _dedup_ids, _edit_tensors
from mechgen.p3.propose import _collect_edits

_NEG = -1e18
_RAW = "raw_mean"
_MODEL = "model"


@dataclass(frozen=True)
class _Completed:
    """一个完成后的唯一 Delta；raw_score 仅用于 raw-mean 与确定性同分决胜。"""
    eids: Tuple[int, ...]
    raw_sum: float
    raw_mean: float
    delta: C.Delta


def _new_cost() -> Dict[str, Any]:
    """所有路径（包括空图/空编辑）都暴露同一组成本字段。"""
    return {
        "raw_completed": 0,
        "completed_unique": 0,
        "scored_completed": 0,
        "apply_checked": 0,
        "prefix_score_calls": 0,
        "prefix_score_items": 0,
        "complete_score_calls": 0,
        "prefix_score_ms": 0.0,
        "complete_score_ms": 0.0,
        "apply_checked_ms": 0.0,
        "ms": 0.0,
    }


def _score_method(scorer):
    method = getattr(scorer, "score_many", None)
    if method is None and callable(scorer):
        method = scorer
    if not callable(method):
        raise TypeError("scorer 必须实现 score_many(enc_out, items)，或为同签名 callable")
    return method


def _score_items(enc_out: Dict[str, Any], items: Sequence[Dict[str, Any]], scorer,
                 score_batch_size: int, stats: Dict[str, Any], kind: str) -> torch.Tensor:
    """严格检查 [M] 有限分数；kind 仅用于成本分类，不进入模型 item。"""
    if not items:
        return torch.zeros(0, dtype=torch.float32)
    if enc_out is None:
        raise ValueError("模型打分必须显式提供 enc_out")
    if score_batch_size <= 0:
        raise ValueError("score_batch_size 必须 > 0")
    method = _score_method(scorer)
    chunks: List[torch.Tensor] = []
    calls_key = "prefix_score_calls" if kind == "prefix" else "complete_score_calls"
    ms_key = "prefix_score_ms" if kind == "prefix" else "complete_score_ms"
    for begin in range(0, len(items), score_batch_size):
        part = list(items[begin:begin + score_batch_size])
        t0 = time.perf_counter()
        # 推理不使用梯度，也不改模型 train/eval 状态或任何 RNG。
        with torch.no_grad():
            values = method(enc_out, part)
        stats[ms_key] += (time.perf_counter() - t0) * 1000.0
        stats[calls_key] += 1
        if not isinstance(values, torch.Tensor):
            values = torch.as_tensor(values)
        if values.ndim != 1 or values.numel() != len(part):
            raise ValueError(
                f"score_many 必须返回 [{len(part)}]，实际 shape={tuple(values.shape)}")
        values = values.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("score_many 返回 NaN/Inf；拒绝静默排序")
        chunks.append(values)
    out = torch.cat(chunks) if chunks else torch.zeros(0, dtype=torch.float32)
    if kind == "prefix":
        stats["prefix_score_items"] += len(items)
    else:
        stats["scored_completed"] += len(items)
    return out


def _delta_from_eids(eids: Sequence[int], payloads) -> C.Delta:
    """只组装，不执行；prefix 可以暂时电荷失衡或价态不完整。"""
    atom_edits = []
    bond_edits = []
    for idx in eids:
        kind, payload = payloads[idx]
        if kind == "atom":
            atom_edits.append(payload)
        else:
            bond_edits.append(payload)
    return K.assemble_delta(atom_edits, bond_edits)


def _prefix_items(eids: Tuple[int, ...], payloads, g_t: C.Graph,
                  cur_keys: List[str], sample: int) -> Tuple[C.Delta, Dict[str, Any]]:
    delta = _delta_from_eids(eids, payloads)
    # 精确保持 CoverageRanker API 五字段；不夹带 valid/mask/gold 等旁路信息。
    return delta, {
        "sample": int(sample),
        "delta": delta,
        "g_t": g_t,
        "cur_keys": cur_keys,
        "eos": False,
    }


def coverage_beam(edits, g_t: C.Graph, cur_keys: List[str], device,
                  beam_width: int = 128, max_actions: int = 8,
                  prefix_mode: str = _RAW, scorer=None, enc_out=None,
                  sample: int = 0, score_batch_size: int = 4096,
                  stats: Optional[Dict[str, Any]] = None):
    """与 gpu_beam 同返回结构，可把每层 raw mean 替换为 prefix score。

    返回 all_states=[(sorted_edit_id_tuple, raw_sum, charge_sum)], payloads。
    raw_sum/charge_sum 始终来自原编辑，模型只改变每层选择顺序/子集。
    """
    if prefix_mode not in (_RAW, _MODEL):
        raise ValueError(f"未知 prefix_mode={prefix_mode!r}")
    if beam_width <= 0:
        raise ValueError("beam_width 必须 > 0")
    if not 1 <= max_actions <= 8:
        raise ValueError("max_actions 必须在 1..8")
    if sample < 0:
        raise ValueError("sample 必须 >= 0")
    if stats is None:
        stats = _new_cost()
    if prefix_mode == _MODEL:
        _score_method(scorer)  # 在扩张前失败，避免长跑后才暴露接口错误。
        if enc_out is None:
            raise ValueError("prefix_mode='model' 必须提供 enc_out")

    dev = torch.device(device)
    # 与生产 gpu_beam 使用完全相同的张量构造和 dtype。
    escore, econf, edelta, payloads, _ = _edit_tensors(edits, g_t, cur_keys, dev)
    E = escore.numel()
    if E == 0:
        return [], payloads
    A = max_actions
    ids = torch.full((1, A), -1, dtype=torch.long, device=dev)
    score = torch.zeros(1, device=dev)
    cs = torch.zeros(1, dtype=torch.long, device=dev)
    all_states = []
    # Delta 是集合：同一已评分 prefix 的不同排列只调用一次模型。
    prefix_cache: Dict[Tuple[int, ...], float] = {}

    for d in range(A):
        B = ids.shape[0]
        slot_conf = torch.where(
            ids >= 0, econf[ids.clamp(min=0)], torch.full_like(ids, -1))
        conf_mask = (slot_conf[:, :d, None] == econf[None, None, :]).any(dim=1)
        valid = ~conf_mask
        new_score = score[:, None] + escore[None, :]
        new_cs = cs[:, None] + edelta[None, :]

        if prefix_mode == _RAW:
            # 此表达式与生产 gpu_beam 一字不差；审计要求 edit-id state 全等。
            mean = torch.where(valid, new_score / (d + 1), torch.full_like(new_score, _NEG))
        else:
            mean = torch.full_like(new_score, _NEG)
            active = torch.where(valid.flatten())[0].tolist()
            pending: Dict[Tuple[int, ...], List[int]] = {}
            pending_items: List[Dict[str, Any]] = []
            direct: List[Tuple[int, float]] = []
            for flat_i in active:
                bi, ei = divmod(int(flat_i), E)
                old = [int(x) for x in ids[bi, :d].tolist() if int(x) >= 0]
                eids = tuple(sorted(old + [int(ei)]))
                if eids in prefix_cache:
                    direct.append((int(flat_i), prefix_cache[eids]))
                elif eids in pending:
                    pending[eids].append(int(flat_i))
                else:
                    _delta, item = _prefix_items(eids, payloads, g_t, cur_keys, sample)
                    pending[eids] = [int(flat_i)]
                    pending_items.append(item)
            if direct:
                di = torch.tensor([x[0] for x in direct], dtype=torch.long, device=dev)
                dv = torch.tensor([x[1] for x in direct], dtype=mean.dtype, device=dev)
                mean.flatten()[di] = dv
            if pending_items:
                values = _score_items(enc_out, pending_items, scorer,
                                      score_batch_size, stats, "prefix")
                positions: List[int] = []
                expanded_values: List[float] = []
                for (eids, where), value in zip(pending.items(), values.tolist()):
                    prefix_cache[eids] = float(value)
                    positions.extend(where)
                    expanded_values.extend([float(value)] * len(where))
                pi = torch.tensor(positions, dtype=torch.long, device=dev)
                pv = torch.tensor(expanded_values, dtype=mean.dtype, device=dev)
                mean.flatten()[pi] = pv
            # mean.flatten() 的 indexed assignment 原地更新 mean；不改 B×E 布局。

        flat = mean.flatten()
        k = min(beam_width * 3, flat.numel())
        if k == 0:
            break
        _, topi = torch.topk(flat, k)
        bi = topi // E
        ei = topi % E
        nid = ids[bi].clone()
        nid[:, d] = ei
        nsc = new_score[bi, ei]
        ncs = new_cs[bi, ei]
        uniq = _dedup_ids(nid, nsc, ncs, beam_width)
        if len(uniq) < beam_width and k < flat.numel():
            _, topi = torch.topk(flat, min(beam_width * 8, flat.numel()))
            bi = topi // E
            ei = topi % E
            nid = ids[bi].clone()
            nid[:, d] = ei
            nsc = new_score[bi, ei]
            ncs = new_cs[bi, ei]
            uniq = _dedup_ids(nid, nsc, ncs, beam_width)
        if not uniq:
            break
        ids = torch.stack([u[0] for u in uniq]).to(dev)
        score = torch.tensor([u[1] for u in uniq], device=dev)
        cs = torch.tensor([u[2] for u in uniq], dtype=torch.long, device=dev)
        for u in uniq:
            all_states.append((
                tuple(sorted(int(x) for x in u[0].tolist() if x >= 0)),
                u[1], int(u[2])))
    return all_states, payloads


def _prepare_completed(all_states, payloads, edits, g_t: C.Graph,
                       charge_balance: bool, stats: Dict[str, Any]) -> List[_Completed]:
    """精确复刻生产 L2 电荷补全、raw-mean 排序、L1 硬筛和 Delta 去重。"""
    charge_by_delta: Dict[int, List] = {}
    for idx, (kind, payload) in enumerate(payloads):
        if kind == "atom":
            k, c, _r, _nh = payload
            dl = c - g_t.atoms[k].charge
            charge_by_delta.setdefault(dl, []).append((edits[idx][0], idx))
    completed = []
    for eids, sc, cs in all_states:
        if cs == 0 or not charge_balance:
            completed.append((eids, sc))
        else:
            for s, idx in charge_by_delta.get(-cs, [])[:3]:
                if idx not in eids:
                    completed.append((tuple(sorted(eids + (idx,))), sc + s))
    stats["raw_completed"] = len(completed)
    completed.sort(key=lambda x: -(x[1] / max(len(x[0]), 1)))

    out: List[_Completed] = []
    seen = set()
    for eids, sc in completed:
        csum = 0
        atom_edits = []
        bond_edits = []
        for idx in eids:
            kind, payload = payloads[idx]
            if kind == "atom":
                k, c, r, nh = payload
                csum += c - g_t.atoms[k].charge
                atom_edits.append((k, c, r, nh))
            else:
                bond_edits.append(payload)
        # 这是注定非法的 L1 硬预筛，不是 CoverageRanker 的模型 mask。
        if csum != 0:
            continue
        key = (
            tuple(sorted(atom_edits)),
            tuple(sorted((min(i, j), max(i, j), o) for i, j, o in bond_edits)),
        )
        if key in seen:
            continue
        seen.add(key)
        delta = K.assemble_delta(atom_edits, bond_edits)
        out.append(_Completed(tuple(eids), float(sc),
                              float(sc / max(len(eids), 1)), delta))
    stats["completed_unique"] = len(out)
    return out


def _apply(g_t: C.Graph, entry: _Completed, stats: Dict[str, Any]) -> K.CandidateStep:
    t0 = time.perf_counter()
    cand = K.execute_candidate(g_t, entry.delta)
    stats["apply_checked_ms"] += (time.perf_counter() - t0) * 1000.0
    stats["apply_checked"] += 1
    return cand


def _complete_items(completed: Sequence[_Completed], g_t: C.Graph,
                    cur_keys: List[str], sample: int) -> List[Dict[str, Any]]:
    return [{
        "sample": int(sample),
        "delta": entry.delta,
        "g_t": g_t,
        "cur_keys": cur_keys,
        "eos": True,
    } for entry in completed]


def _rank_by_score(completed: Sequence[_Completed], scores: torch.Tensor) -> List[int]:
    """模型分为第一关键字；raw mean 和原序号只负责可复现的同分决胜。"""
    if scores.numel() != len(completed):
        raise AssertionError("完整 Delta 分数数与条目数不一致")
    return sorted(
        range(len(completed)),
        key=lambda i: (-float(scores[i]), -completed[i].raw_mean, i),
    )


def _finalize_from_completed(completed: List[_Completed], g_t: C.Graph,
                             cur_keys: List[str], max_pool: int,
                             complete_mode: str, apply_first: bool,
                             scorer, enc_out, sample: int, score_batch_size: int,
                             stats: Dict[str, Any]) -> List[K.CandidateStep]:
    """两种成本路径共享最终合法化与 signature 去重硬约束。"""
    if complete_mode == _RAW:
        if apply_first:
            # raw-mean 下该开关也有明确语义：全部完成后合法化，再按原顺序截池。
            cands = []
            for entry in completed:
                cand = _apply(g_t, entry, stats)
                if cand.valid and cand.next_state is not None:
                    cands.append(cand)
            return K.dedup_candidates(cands)[:max_pool]
        # 生产顺序：逐个 apply，合法数达到 pool 才停止，最后做 next-state 去重。
        cands = []
        for entry in completed:
            cand = _apply(g_t, entry, stats)
            if cand.valid:
                cands.append(cand)
                if len(cands) >= max_pool:
                    break
        return K.dedup_candidates(cands)

    if apply_first:
        # 全部唯一、完成且通过 L1 的 Delta 先执行；模型只看执行有效者。
        valid_pairs = []
        for entry in completed:
            cand = _apply(g_t, entry, stats)
            if cand.valid and cand.next_state is not None:
                valid_pairs.append((entry, cand))
        valid_entries = [entry for entry, _cand in valid_pairs]
        items = _complete_items(valid_entries, g_t, cur_keys, sample)
        scores = _score_items(enc_out, items, scorer, score_batch_size, stats, "complete")
        order = _rank_by_score(valid_entries, scores)
        ranked = [valid_pairs[i][1] for i in order]
        return K.dedup_candidates(ranked)[:max_pool]

    # 分数不是合法性声明：所有条目仅先组装/打分，实际入选/补足时再逐个 apply。
    items = _complete_items(completed, g_t, cur_keys, sample)
    scores = _score_items(enc_out, items, scorer, score_batch_size, stats, "complete")
    order = _rank_by_score(completed, scores)
    cands = []
    for i in order:
        cand = _apply(g_t, completed[i], stats)
        if cand.valid:
            cands.append(cand)
            if len(cands) >= max_pool:
                break
    return K.dedup_candidates(cands)


def _check_final(cands: List[K.CandidateStep], max_pool: int) -> None:
    """适配器自身也拒绝非法/重复终态；探针还会独立重新 execute_checked。"""
    assert len(cands) <= max_pool <= 128
    signatures = []
    for cand in cands:
        assert cand.valid and cand.next_state is not None
        signatures.append(cand.next_state.signature())
    assert len(signatures) == len(set(signatures))


def generate_candidates_coverage(prop_out: Dict[str, Any], batch: Dict[str, Any],
                                 g_t: C.Graph, cur_keys: List[str],
                                 beam_width: int = 128, max_actions: int = 8,
                                 top_edits: int = 96, max_pool: int = 128,
                                 charge_balance: bool = True, device: str = "cpu",
                                 prefix_mode: str = _RAW, complete_mode: str = _RAW,
                                 scorer=None, enc_out=None, sample: int = 0,
                                 apply_first: bool = False,
                                 score_batch_size: int = 4096,
                                 return_stats: bool = False):
    """CoverageRanker 候选池入口；默认参数精确复刻 generate_candidates_gpu。

    prefix_mode/complete_mode 分别取 ``raw_mean`` 或 ``model``。模型模式使用
    ``scorer.score_many(enc_out, items)``；sample 是 enc_out 中的批样本号。
    ``return_stats=True`` 返回 ``(candidates, stats)``，否则与生产入口一样只返回列表。

    注意：函数没有 gold/gold_next/gold_delta 参数；模型分数永不替代合法性检查。
    """
    t0 = time.perf_counter()
    stats = _new_cost()
    if prefix_mode not in (_RAW, _MODEL) or complete_mode not in (_RAW, _MODEL):
        raise ValueError("prefix_mode/complete_mode 只能为 'raw_mean' 或 'model'")
    if not isinstance(apply_first, bool):
        raise TypeError("apply_first 必须是 bool")
    if not 1 <= max_pool <= 128:
        raise ValueError("max_pool 必须在 1..128；CoverageRanker 不允许扩大 cap")
    if top_edits <= 0:
        raise ValueError("top_edits 必须 > 0")
    if complete_mode == _MODEL:
        _score_method(scorer)
        if enc_out is None:
            raise ValueError("complete_mode='model' 必须提供 enc_out")

    def finish(cands):
        _check_final(cands, max_pool)
        stats["ms"] = (time.perf_counter() - t0) * 1000.0
        return (cands, stats) if return_stats else cands

    if not cur_keys:
        return finish([])
    edits = _collect_edits(prop_out, batch, g_t, cur_keys, top_edits)
    if not edits:
        return finish([])
    all_states, payloads = coverage_beam(
        edits, g_t, cur_keys, device, beam_width, max_actions,
        prefix_mode=prefix_mode, scorer=scorer, enc_out=enc_out,
        sample=sample, score_batch_size=score_batch_size, stats=stats)
    completed = _prepare_completed(
        all_states, payloads, edits, g_t, charge_balance, stats)
    cands = _finalize_from_completed(
        completed, g_t, cur_keys, max_pool, complete_mode, apply_first,
        scorer, enc_out, sample, score_batch_size, stats)
    return finish(cands)


# 简短别名，便于调用方按 CoverageRanker 的 Lite-0/prefix 名称发现入口。
generate_candidates = generate_candidates_coverage

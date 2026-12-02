# -*- coding: utf-8 -*-
"""P3 B-lite：GPU 张量 beam 组合 + CPU apply_checked（合法性精确无风险）。

把 Python beam 的重组合（~280ms/步）搬到 GPU：状态=定长编辑ID张量+mask，
批扩展(B×E)、冲突检测、topk 都在 GPU；dedup 用排序编辑ID（与 _state_key 双射）。
apply_checked 留 CPU（才 ~13ms，化学硬约束精确复刻零风险）。
须与 propose.generate_candidates 候选集等价（audit_p3_beam_gpu 验证）。
"""
from __future__ import annotations
from typing import Any, Dict, List

import torch
import mechgen.core as C
from mechgen.p3 import candidate as K
from mechgen.p3.propose import _collect_edits, CHARGE_CLASSES, RADICAL_CLASSES, ORDER_CLASSES


def _edit_tensors(edits, g_t, cur_keys, device):
    """编辑→张量：score/conflict_id/charge_delta；conflict_id 原子=索引,键=n_atoms+键索引。"""
    atom_idx = {k: i for i, k in enumerate(cur_keys)}
    bond_idx: Dict[Any, int] = {}
    scores = []; conflicts = []; deltas = []; payloads = []
    na = len(cur_keys)
    for (s, kind, payload) in edits:
        if kind == "atom":
            k, c, r, nh = payload
            ci = atom_idx[k]
            dl = c - g_t.atoms[k].charge
        else:
            i, j, o = payload
            key = (min(i, j), max(i, j))
            if key not in bond_idx:
                bond_idx[key] = len(bond_idx)
            ci = na + bond_idx[key]
            dl = 0
        scores.append(s); conflicts.append(ci); deltas.append(dl); payloads.append((kind, payload))
    return (torch.tensor(scores, dtype=torch.float, device=device),
            torch.tensor(conflicts, dtype=torch.long, device=device),
            torch.tensor(deltas, dtype=torch.long, device=device),
            payloads, bond_idx)


def gpu_beam(edits, g_t, cur_keys, device, beam_width=128, max_actions=8):
    """GPU beam：返回 all_states=[(sorted_edit_id_tuple, score, cs)]（与 Python beam 等价）。"""
    dev = torch.device(device)
    escore, econf, edelta, payloads, _ = _edit_tensors(edits, g_t, cur_keys, dev)
    E = escore.numel()
    A = max_actions
    NEG = -1e18
    # 初始单状态：全 -1 填充
    ids = torch.full((1, A), -1, dtype=torch.long, device=dev)
    score = torch.zeros(1, device=dev)
    cs = torch.zeros(1, dtype=torch.long, device=dev)
    all_states = []
    for d in range(A):
        B = ids.shape[0]
        # 状态各槽 conflict_id（填充槽=-1，永不与编辑冲突）
        slot_conf = torch.where(ids >= 0, econf[ids.clamp(min=0)], torch.full_like(ids, -1))
        conf_mask = (slot_conf[:, :d, None] == econf[None, None, :]).any(dim=1)  # [B,E]
        valid = ~conf_mask
        new_score = score[:, None] + escore[None, :]
        new_cs = cs[:, None] + edelta[None, :]
        mean = torch.where(valid, new_score / (d + 1), torch.full_like(new_score, NEG))
        flat = mean.flatten()
        k = min(beam_width * 3, flat.numel())
        if k == 0:
            break
        _, topi = torch.topk(flat, k)
        bi = topi // E; ei = topi % E
        nid = ids[bi].clone(); nid[:, d] = ei
        nsc = new_score[bi, ei]; ncs = new_cs[bi, ei]
        # dedup（排序编辑ID≡_state_key），取前 beam_width 唯一态；不足则扩大 topk 回退
        uniq = _dedup_ids(nid, nsc, ncs, beam_width)
        if len(uniq) < beam_width and k < flat.numel():
            _, topi = torch.topk(flat, min(beam_width * 8, flat.numel()))
            bi = topi // E; ei = topi % E
            nid = ids[bi].clone(); nid[:, d] = ei
            nsc = new_score[bi, ei]; ncs = new_cs[bi, ei]
            uniq = _dedup_ids(nid, nsc, ncs, beam_width)
        if not uniq:
            break
        ids = torch.stack([u[0] for u in uniq]).to(dev)
        score = torch.tensor([u[1] for u in uniq], device=dev)
        cs = torch.tensor([u[2] for u in uniq], dtype=torch.long, device=dev)
        for u in uniq:
            all_states.append((tuple(sorted(int(x) for x in u[0].tolist() if x >= 0)), u[1], int(u[2])))
    return all_states, payloads


def _dedup_ids(nid, nsc, ncs, width):
    seen = set(); out = []
    for r in range(nid.shape[0]):
        key = tuple(sorted(int(x) for x in nid[r].tolist() if x >= 0))
        if key in seen:
            continue
        seen.add(key)
        out.append((nid[r], float(nsc[r]), int(ncs[r])))
        if len(out) >= width:
            break
    return out


def generate_candidates_gpu(prop_out: Dict[str, Any], batch: Dict[str, Any],
                            g_t: C.Graph, cur_keys: List[str],
                            beam_width: int = 128, max_actions: int = 8,
                            top_edits: int = 96, max_pool: int = 128,
                            charge_balance: bool = True, device: str = "cpu") -> List[K.CandidateStep]:
    """B-lite 入口：GPU beam + CPU apply（与 generate_candidates 同接口/同候选集）。"""
    if not cur_keys:
        return []
    edits = _collect_edits(prop_out, batch, g_t, cur_keys, top_edits)
    if not edits:
        return []
    all_states, payloads = gpu_beam(edits, g_t, cur_keys, device, beam_width, max_actions)
    # 电荷补全（L2）：按编辑电荷增量分组
    charge_by_delta: Dict[int, List] = {}
    for idx, (kind, payload) in enumerate(payloads):
        if kind == "atom":
            k, c, r, nh = payload
            dl = c - g_t.atoms[k].charge
            charge_by_delta.setdefault(dl, []).append((edits[idx][0], idx))
    # all_states: (edit_id_tuple, score, cs)
    completed = []
    for (eids, sc, cs) in all_states:
        if cs == 0 or not charge_balance:
            completed.append((eids, sc))
        else:
            for (s, idx) in charge_by_delta.get(-cs, [])[:3]:
                if idx not in eids:
                    completed.append((tuple(sorted(eids + (idx,))), sc + s))
    completed.sort(key=lambda x: -(x[1] / max(len(x[0]), 1)))
    cands = []; seen = set()
    for (eids, sc) in completed:
        # L1 电荷硬预筛
        csum = 0
        atom_edits = []; bond_edits = []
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
        key = (tuple(sorted(atom_edits)), tuple(sorted((min(i, j), max(i, j), o) for i, j, o in bond_edits)))
        if key in seen:
            continue
        seen.add(key)
        d = K.assemble_delta(atom_edits, bond_edits)
        c = K.execute_candidate(g_t, d)
        if c.valid:
            cands.append(c)
            if len(cands) >= max_pool:
                break
    return K.dedup_candidates(cands)

# -*- coding: utf-8 -*-
"""P3 提议器：反应中心 + 动作头（首版键级+电荷+自由基，用户决策2）+ beam 多编辑组合。

规范§5.1/§5.2：原子参与分数、已有键断/升降、有向原子对成键、charge/radical 变化。
beam 组合：廉价扩展偏序 Δ（不执行），按分数保留 top-B；只对最终 top 池 apply_checked。
输入含当前+目标编码，不含 gold Δ。候选去重见 candidate.py。
"""
from __future__ import annotations
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import mechgen.core as C
from mechgen.p3 import candidate as K

CHARGE_CLASSES = [-2, -1, 0, 1, 2]
RADICAL_CLASSES = [0, 1, 2]
ORDER_CLASSES = [0, 1, 2, 3]


def _mlp(d_in, d_out, d_h=128):
    return nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(), nn.Linear(d_h, d_out))


class Proposer(nn.Module):
    def __init__(self, d_model: int = 128, top_pairs: int = 120, n_center: int = 16):
        super().__init__()
        self.center = _mlp(d_model, 1)
        self.charge = _mlp(d_model, len(CHARGE_CLASSES))
        self.radical = _mlp(d_model, len(RADICAL_CLASSES))
        self.bond = _mlp(2 * d_model, len(ORDER_CLASSES))
        self.pair = _mlp(2 * d_model, len(ORDER_CLASSES))
        self.top_pairs = top_pairs
        self.n_center = n_center

    def forward(self, enc_out: Dict[str, Any], batch: Dict[str, Any]) -> Dict[str, Any]:
        h = enc_out["node_h"]; nv = enc_out["node_view"]
        dev = h.device
        ei = torch.as_tensor(batch["edge_index"], dtype=torch.long, device=dev)
        cur = torch.where(nv == 0)[0]
        center_logit = self.center(h[cur]).squeeze(-1)
        out = {
            "cur_idx": cur,
            "center_logit": center_logit,
            "charge_logit": self.charge(h[cur]),
            "radical_logit": self.radical(h[cur]),
        }
        ev = torch.as_tensor(batch.get("edge_view", torch.zeros(ei.shape[1])), dtype=torch.long, device=dev)
        cur_e = torch.where(ev == 0)[0]
        out["bond_edge"] = cur_e
        if cur_e.numel() and ei.shape[1]:
            u, v = ei[0, cur_e], ei[1, cur_e]
            out["bond_logit"] = self.bond(torch.cat([h[u], h[v]], dim=-1))
        else:
            out["bond_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        # top 中心对的成键分数（新键候选）
        np_ = min(self.top_pairs, cur.numel())
        if np_ >= 2:
            tc = torch.topk(center_logit, min(self.n_center, np_)).indices
            pairs = [(int(a), int(b)) for ii, a in enumerate(tc) for b in tc[ii + 1:]]
            pairs = pairs[:self.top_pairs]
            if pairs:
                pu = torch.tensor([cur[a] for a, b in pairs], device=dev)
                pv = torch.tensor([cur[b] for a, b in pairs], device=dev)
                out["pair_local"] = pairs
                out["pair_logit"] = self.pair(torch.cat([h[pu], h[pv]], dim=-1))
            else:
                out["pair_local"] = []; out["pair_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        else:
            out["pair_local"] = []; out["pair_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        return out


def _collect_edits(prop_out, batch, g_t, cur_keys, top_edits=48):
    """收集带分数的编辑：atom charge/radical、已有键 order、top 中心新键。"""
    edits: List[Tuple[float, str, tuple]] = []
    cl = prop_out["charge_logit"].detach(); rl = prop_out["radical_logit"].detach()
    for ci, k in enumerate(cur_keys):
        a = g_t.atoms[k]
        for c_idx, c in enumerate(CHARGE_CLASSES):
            if c != a.charge:
                edits.append((float(cl[ci, c_idx]), "atom", (k, c, a.radicals, a.n_h)))
        for r_idx, r in enumerate(RADICAL_CLASSES):
            if r != a.radicals:
                edits.append((float(rl[ci, r_idx]), "atom", (k, a.charge, r, a.n_h)))
    bl = prop_out.get("bond_logit"); be = prop_out.get("bond_edge")
    if bl is not None:
        bl = bl.detach()
    ei = batch["edge_index"]
    if bl is not None and bl.shape[0]:
        for j in range(bl.shape[0]):
            eidx = int(be[j]); u, v = int(ei[0, eidx]), int(ei[1, eidx])
            ku, kv = cur_keys[u], cur_keys[v]
            old = g_t.bonds.get((ku, kv), g_t.bonds.get((kv, ku), 0))
            for o_idx, o in enumerate(ORDER_CLASSES):
                if o != old:
                    edits.append((float(bl[j, o_idx]), "bond", (ku, kv, o)))
    pl = prop_out.get("pair_logit"); pp = prop_out.get("pair_local", [])
    if pl is not None:
        pl = pl.detach()
    if pl is not None and pl.shape[0]:
        for j, (a, b) in enumerate(pp):
            ku, kv = cur_keys[a], cur_keys[b]
            if (ku, kv) in g_t.bonds or (kv, ku) in g_t.bonds:
                continue
            for o_idx, o in enumerate(ORDER_CLASSES):
                if o > 0:
                    edits.append((float(pl[j, o_idx]), "bond", (ku, kv, o)))
    edits.sort(key=lambda x: -x[0])
    return edits[:top_edits]


def _state_key(ae, be):
    atom = tuple(sorted((k, c, r, nh) for k, (c, r, nh) in ae.items()))
    bond = tuple(sorted((min(i, j), max(i, j), o) for (i, j, o) in be.values()))
    return (atom, bond)


def generate_candidates(prop_out: Dict[str, Any], batch: Dict[str, Any],
                        g_t: C.Graph, cur_keys: List[str],
                        beam_width: int = 128, max_actions: int = 8,
                        top_edits: int = 96, max_pool: int = 128,
                        charge_balance: bool = True) -> List[K.CandidateStep]:
    """§5.2 beam 多编辑组合 + 电荷守恒治理（诊断：非法候选 100% 电荷不守恒）。

    L1（charge_balance 无关，始终启用）：电荷守恒硬预筛 + 预算按合法候选计 + 宽 beam。
    L2（charge_balance=True）：电荷平衡引导 beam + 电荷补全，让组合天然趋向 Σ电荷=0。
    电荷守恒是 apply_checked 强制的硬律，预筛只提前拒注定非法者，不丢合法候选（非§7.8启发式剪枝）。
    """
    if not cur_keys:
        return []
    edits = _collect_edits(prop_out, batch, g_t, cur_keys, top_edits)
    if not edits:
        return []

    # 预计算每个编辑的电荷增量；按增量分组供电荷补全用（L2）
    edit_delta: List[int] = []
    charge_by_delta: Dict[int, List] = {}
    for (s, kind, payload) in edits:
        if kind == "atom":
            k, c, r, nh = payload
            dl = c - g_t.atoms[k].charge
            charge_by_delta.setdefault(dl, []).append((s, k, (c, r, nh)))
        else:
            dl = 0
        edit_delta.append(dl)

    # beam 状态：(atom_edits, bond_edits, 累计分数, 运行电荷和)
    beams = [({}, {}, 0.0, 0)]
    all_states = []
    for _depth in range(max_actions):
        nxt = []
        for (ae, be, sc, cs) in beams:
            for idx, (s, kind, payload) in enumerate(edits):
                if kind == "atom":
                    k, c, r, nh = payload
                    if k in ae:
                        continue
                    nae = dict(ae); nae[k] = (c, r, nh); nbe = be
                else:
                    i, j, o = payload
                    key = (min(i, j), max(i, j))
                    if key in be:
                        continue
                    nae = ae; nbe = dict(be); nbe[key] = (i, j, o)
                nxt.append((nae, nbe, sc + s, cs + edit_delta[idx]))
        if not nxt:
            break
        # ===== L2：电荷平衡引导——软惩罚电荷失衡，引导 beam 趋向 Σ=0 =====
        if charge_balance:
            nxt.sort(key=lambda x: -(x[2] - 0.3 * abs(x[3])))
        else:
            nxt.sort(key=lambda x: -x[2])
        seen = set(); uniq = []
        for st in nxt:
            k = _state_key(st[0], st[1])
            if k in seen:
                continue
            seen.add(k); uniq.append(st)
            if len(uniq) >= beam_width:   # L1：宽 beam 提供足够合法状态
                break
        beams = uniq
        all_states.extend(beams)

    # ===== L2：电荷补全——对失衡状态补一个反向电荷编辑凑成 Σ=0 =====
    if charge_balance:
        completed = []
        for (ae, be, sc, cs) in all_states:
            if cs == 0:
                completed.append((ae, be, sc))
            else:
                for (s, k, crn) in charge_by_delta.get(-cs, [])[:3]:
                    if k not in ae:
                        nae = dict(ae); nae[k] = crn
                        completed.append((nae, be, sc + s))
        all_states = completed
    else:
        all_states = [(ae, be, sc) for (ae, be, sc, _cs) in all_states]

    all_states.sort(key=lambda x: -x[2])
    cands = []
    seen_delta = set()
    for (ae, be, sc) in all_states:
        # ===== L1：电荷守恒硬预筛（Σ电荷变化≠0 注定非法，apply 前跳过）=====
        csum = sum(c - g_t.atoms[k].charge for k, (c, r, nh) in ae.items())
        if csum != 0:
            continue
        k = _state_key(ae, be)
        if k in seen_delta:
            continue
        seen_delta.add(k)
        atom_edits = [(kk, c, r, nh) for kk, (c, r, nh) in ae.items()]
        bond_edits = list(be.values())
        d = K.assemble_delta(atom_edits, bond_edits)
        c = K.execute_candidate(g_t, d)
        # ===== L1：预算按合法候选计（凑满 max_pool 个合法，而非执行 max_pool 个原始）=====
        if c.valid:
            cands.append(c)
            if len(cands) >= max_pool:
                break
    return K.dedup_candidates(cands)

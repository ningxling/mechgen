# -*- coding: utf-8 -*-
"""P3 提议器：反应中心 + 动作头（首版键级+电荷+自由基，用户决策2）。

规范§5.1：原子参与分数、已有键断/升降、有向原子对成键、charge/radical 变化分数。
输入含当前+目标编码，不含 gold Δ。候选组合→apply_checked→去重（candidate.py）。
"""
from __future__ import annotations
from typing import Any, Dict, List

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
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.center = _mlp(d_model, 1)
        self.charge = _mlp(d_model, len(CHARGE_CLASSES))
        self.radical = _mlp(d_model, len(RADICAL_CLASSES))
        self.bond = _mlp(2 * d_model, len(ORDER_CLASSES))   # 已有键
        self.pair = _mlp(2 * d_model, len(ORDER_CLASSES))   # 新键（有向对）

    def forward(self, enc_out: Dict[str, Any], batch: Dict[str, Any]) -> Dict[str, Any]:
        h = enc_out["node_h"]; nv = enc_out["node_view"]; ns = enc_out["node_sample"]
        dev = h.device
        ei = torch.as_tensor(batch["edge_index"], dtype=torch.long, device=dev)
        cur = torch.where(nv == 0)[0]
        out = {
            "cur_idx": cur,
            "center_logit": self.center(h[cur]).squeeze(-1),
            "charge_logit": self.charge(h[cur]),
            "radical_logit": self.radical(h[cur]),
        }
        # 已有键（当前视图边）：用 edge_view 筛选
        ev = torch.as_tensor(batch.get("edge_view", torch.zeros(ei.shape[1])), dtype=torch.long, device=dev)
        cur_e = torch.where(ev == 0)[0]
        if cur_e.numel() and ei.shape[1]:
            u, v = ei[0, cur_e], ei[1, cur_e]
            out["bond_edge"] = cur_e
            out["bond_logit"] = self.bond(torch.cat([h[u], h[v]], dim=-1))
        else:
            out["bond_edge"] = cur_e
            out["bond_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        return out


def generate_candidates(prop_out: Dict[str, Any], batch: Dict[str, Any],
                        g_t: C.Graph, cur_keys: List[str],
                        top_centers: int = 8, top_pairs: int = 32,
                        max_pool: int = 128) -> List[K.CandidateStep]:
    """从动作分数贪心组合候选 Δ（首版简化：单原子属性变化 + 单键变化）。

    完整 beam 组合属 P4；这里产生可执行候选池供排序器训练/诊断。
    """
    cur = prop_out["cur_idx"]
    if cur_keys is None:
        return []
    cands: List[K.CandidateStep] = []
    charge_logit = prop_out["charge_logit"]
    radical_logit = prop_out["radical_logit"]
    center = prop_out["center_logit"]
    # top 反应中心
    nc = min(top_centers, cur.numel())
    if nc == 0:
        return []
    top_c = torch.topk(center, nc).indices.tolist()
    for ci in top_c:
        k = cur_keys[ci]
        a = g_t.atoms[k]
        # charge 候选（取最高非当前值）
        cl = charge_logit[ci]
        for cls_idx in torch.argsort(cl, descending=True)[:2].tolist():
            new_c = CHARGE_CLASSES[cls_idx]
            if new_c != a.charge:
                d = C.Delta(atom_changes=[(k, new_c, a.radicals, a.n_h)])
                cands.append(K.execute_candidate(g_t, d))
        # radical 候选
        rl = radical_logit[ci]
        r_idx = int(torch.argmax(rl))
        new_r = RADICAL_CLASSES[r_idx]
        if new_r != a.radicals:
            d = C.Delta(atom_changes=[(k, a.charge, new_r, a.n_h)])
            cands.append(K.execute_candidate(g_t, d))
    # 已有键变化候选
    bond_logit = prop_out.get("bond_logit")
    bond_edge = prop_out.get("bond_edge")
    ei = batch["edge_index"]
    if bond_logit is not None and bond_logit.shape[0]:
        ev = batch.get("edge_view")
        for j in range(bond_logit.shape[0]):
            eidx = int(bond_edge[j])
            u, v = int(ei[0, eidx]), int(ei[1, eidx])
            ku, kv = cur_keys[u], cur_keys[v]
            old = g_t.bonds.get((ku, kv), g_t.bonds.get((kv, ku), 0))
            o_idx = int(torch.argmax(bond_logit[j]))
            new_o = ORDER_CLASSES[o_idx]
            if new_o != old:
                d = C.Delta(bond_changes=[(ku, kv, new_o)])
                cands.append(K.execute_candidate(g_t, d))
    return K.dedup_candidates(cands)[:max_pool]

# -*- coding: utf-8 -*-
"""P3 损失（规范§6.3/§6.4）。

L_rank：clean 候选集合上的 listwise softmax，**仅当集合含金标**才计算；
        无金标跳过该步 listwise（不硬把自然候选全当负例），保留提议辅助损失。
L_proposal：集合式多标签 BCE，gold action 按 (节点,字段,新值) 匹配，不依赖编辑顺序。
gold 注入只用于 Oracle 诊断，不进入主训练。
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as Fn
import mechgen.core as C
from mechgen.p3.propose import CHARGE_CLASSES, RADICAL_CLASSES, ORDER_CLASSES


def rank_loss(scores: torch.Tensor, gold_idx: Optional[int]) -> Dict[str, Any]:
    """单步 listwise 排序损失。gold_idx=None（clean 集无金标）→ 跳过。"""
    if gold_idx is None or scores.numel() == 0:
        return {"loss": torch.zeros((), device=scores.device), "used": False}
    if not (0 <= gold_idx < scores.numel()):
        return {"loss": torch.zeros((), device=scores.device), "used": False}
    loss = Fn.cross_entropy(scores.unsqueeze(0),
                            torch.tensor([gold_idx], device=scores.device))
    return {"loss": loss, "used": True}


def proposal_loss(prop_out: Dict[str, Any], gold_delta: C.Delta,
                  cur_keys: List[str], batch: Dict[str, Any],
                  g_t: C.Graph, weights: Optional[Dict[str, float]] = None) -> torch.Tensor:
    """提议辅助：集合式多标签 BCE，训练**所有**原子/键。

    金标原子/键→金标新值；非金标→当前值（无变化），压制随机噪声编辑（§6.4 负例）。
    类别权重 weights 由 train 统计拟合（T11/§6.4），不得硬编码；缺省回退仅用于单元测试。
    gold action 按 (节点,字段,新值) 匹配，不依赖编辑顺序。
    """
    dev = prop_out["center_logit"].device
    weights = weights or {}
    W_atom = float(weights.get("atom", 10.0))
    W_bond = float(weights.get("bond", 10.0))
    W_pair = float(weights.get("pair", 10.0))
    gold_atom = {k: (c, r, nh) for (k, c, r, nh) in gold_delta.atom_changes}
    gold_bond = {(min(i, j), max(i, j)): o for (i, j, o) in gold_delta.bond_changes}
    losses = []; weights_list = []
    charge_logit = prop_out["charge_logit"]
    radical_logit = prop_out["radical_logit"]
    for ci, k in enumerate(cur_keys):
        a = g_t.atoms[k]
        gc, gr, _gnh = gold_atom.get(k, (a.charge, a.radicals, a.n_h))
        w = W_atom if k in gold_atom else 1.0
        if gc in CHARGE_CLASSES:
            tgt = torch.zeros(len(CHARGE_CLASSES), device=dev)
            tgt[CHARGE_CLASSES.index(gc)] = 1.0
            losses.append(Fn.binary_cross_entropy_with_logits(charge_logit[ci], tgt)); weights_list.append(w)
        if gr in RADICAL_CLASSES:
            tgt = torch.zeros(len(RADICAL_CLASSES), device=dev)
            tgt[RADICAL_CLASSES.index(gr)] = 1.0
            losses.append(Fn.binary_cross_entropy_with_logits(radical_logit[ci], tgt)); weights_list.append(w)
    bond_logit = prop_out.get("bond_logit")
    bond_edge = prop_out.get("bond_edge")
    ei = batch["edge_index"]
    if bond_logit is not None and bond_logit.shape[0]:
        for j in range(bond_logit.shape[0]):
            eidx = int(bond_edge[j])
            u, v = int(ei[0, eidx]), int(ei[1, eidx])
            ku, kv = cur_keys[u], cur_keys[v]
            key = (min(ku, kv), max(ku, kv))
            old = g_t.bonds.get((ku, kv), g_t.bonds.get((kv, ku), 0))
            go = gold_bond.get(key, old)
            if go in ORDER_CLASSES:
                tgt = torch.zeros(len(ORDER_CLASSES), device=dev)
                tgt[ORDER_CLASSES.index(go)] = 1.0
                losses.append(Fn.binary_cross_entropy_with_logits(bond_logit[j], tgt))
                weights_list.append(W_bond if key in gold_bond else 1.0)
    # center 头：参与反应的原子→1，其余→0（pos_weight 平衡正负）
    gold_atoms = set(gold_atom.keys())
    for (i, j, _o) in gold_delta.bond_changes:
        gold_atoms.add(i); gold_atoms.add(j)
    center_logit = prop_out["center_logit"]
    ctgt = torch.tensor([1.0 if k in gold_atoms else 0.0 for k in cur_keys], device=dev)
    n_pos = float(ctgt.sum()); n_neg = float(len(cur_keys) - n_pos)
    pos_w = torch.tensor(float(weights.get("center_pos", max(n_neg / max(n_pos, 1.0), 1.0))), device=dev)
    losses.append(Fn.binary_cross_entropy_with_logits(center_logit, ctgt, pos_weight=pos_w)); weights_list.append(1.0)
    # pair 头：top 中心对里金标新键→order，其余→0（无键）
    pair_logit = prop_out.get("pair_logit")
    pair_local = prop_out.get("pair_local", [])
    if pair_logit is not None and pair_logit.shape[0]:
        for j, (a, b) in enumerate(pair_local):
            ku, kv = cur_keys[a], cur_keys[b]
            go = gold_bond.get((min(ku, kv), max(ku, kv)), 0)
            if go in ORDER_CLASSES:
                tgt = torch.zeros(len(ORDER_CLASSES), device=dev)
                tgt[ORDER_CLASSES.index(go)] = 1.0
                losses.append(Fn.binary_cross_entropy_with_logits(pair_logit[j], tgt))
                weights_list.append(W_pair if go > 0 else 1.0)
    if not losses:
        return torch.zeros((), device=dev)
    ls = torch.stack(losses); ws = torch.tensor(weights_list, device=dev)
    return (ls * ws).sum() / ws.sum()


def find_gold_idx(candidates: List[Any], gold_next: Optional[C.Graph]) -> Optional[int]:
    """clean 候选池中按完整下一状态 signature 定位金标（无注入）。"""
    if gold_next is None:
        return None
    gs = gold_next.signature()
    for i, c in enumerate(candidates):
        if c.valid and c.next_state is not None and c.next_state.signature() == gs:
            return i
    return None

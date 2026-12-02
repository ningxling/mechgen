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
                  cur_keys: List[str], batch: Dict[str, Any]) -> torch.Tensor:
    """提议辅助：对金标涉及的原子/键头做集合式多标签 BCE。"""
    dev = prop_out["center_logit"].device
    key_to_idx = {k: i for i, k in enumerate(cur_keys)}
    losses = []
    charge_logit = prop_out["charge_logit"]
    radical_logit = prop_out["radical_logit"]
    for (k, c, r, nh) in gold_delta.atom_changes:
        if k not in key_to_idx:
            continue
        idx = key_to_idx[k]
        if c in CHARGE_CLASSES:
            tgt = torch.zeros(len(CHARGE_CLASSES), device=dev)
            tgt[CHARGE_CLASSES.index(c)] = 1.0
            losses.append(Fn.binary_cross_entropy_with_logits(charge_logit[idx], tgt))
        if r in RADICAL_CLASSES:
            tgt = torch.zeros(len(RADICAL_CLASSES), device=dev)
            tgt[RADICAL_CLASSES.index(r)] = 1.0
            losses.append(Fn.binary_cross_entropy_with_logits(radical_logit[idx], tgt))
    # 金标键变化 → 已有键头
    bond_logit = prop_out.get("bond_logit")
    bond_edge = prop_out.get("bond_edge")
    ei = batch["edge_index"]
    if bond_logit is not None and bond_logit.shape[0]:
        edge_pair = {}
        for j in range(bond_logit.shape[0]):
            eidx = int(bond_edge[j])
            u, v = int(ei[0, eidx]), int(ei[1, eidx])
            edge_pair[(cur_keys[u], cur_keys[v])] = j
            edge_pair[(cur_keys[v], cur_keys[u])] = j
        for (i, j, o) in gold_delta.bond_changes:
            jj = edge_pair.get((i, j))
            if jj is None or o not in ORDER_CLASSES:
                continue
            tgt = torch.zeros(len(ORDER_CLASSES), device=dev)
            tgt[ORDER_CLASSES.index(o)] = 1.0
            losses.append(Fn.binary_cross_entropy_with_logits(bond_logit[jj], tgt))
    if not losses:
        return torch.zeros((), device=dev)
    return torch.stack(losses).mean()


def find_gold_idx(candidates: List[Any], gold_next: Optional[C.Graph]) -> Optional[int]:
    """clean 候选池中按完整下一状态 signature 定位金标（无注入）。"""
    if gold_next is None:
        return None
    gs = gold_next.signature()
    for i, c in enumerate(candidates):
        if c.valid and c.next_state is not None and c.next_state.signature() == gs:
            return i
    return None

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


def proposal_loss_batched(prop_out: Dict[str, Any], batch: Dict[str, Any],
                          records: List[Dict[str, Any]], weights: Optional[Dict[str, float]] = None) -> torch.Tensor:
    """批量化提议辅助损失（GPU 友好）：目标张量构建 + 一次 BCE，替代逐原子 Python 循环。

    与 proposal_loss 逐样本求和等价（audit 验证）。prop_out 为批安全格式（含 *_sample 指针）。
    records 每元素含 g_t(Graph)/gold_delta(Delta)/cur_keys。
    """
    dev = prop_out["center_logit"].device
    weights = weights or {}
    W_atom = float(weights.get("atom", 10.0)); W_bond = float(weights.get("bond", 10.0))
    W_pair = float(weights.get("pair", 10.0))
    S = len(records)
    cur_sample = prop_out["cur_sample"]
    N = cur_sample.numel()
    charge_tgt = torch.zeros(N, len(CHARGE_CLASSES), device=dev)
    radical_tgt = torch.zeros(N, len(RADICAL_CLASSES), device=dev)
    charge_w = torch.zeros(N, device=dev); radical_w = torch.zeros(N, device=dev)
    center_tgt = torch.zeros(N, device=dev)
    row = 0
    for s, rec in enumerate(records):
        g_t = rec["g_t"]; gd = rec["gold_delta"]; ck = rec["cur_keys"]
        gold_atom = {k: (c, r, nh) for (k, c, r, nh) in gd.atom_changes}
        gold_atoms = set(gold_atom.keys())
        for (i, j, _o) in gd.bond_changes:
            gold_atoms.add(i); gold_atoms.add(j)
        for ci, k in enumerate(ck):
            a = g_t.atoms[k]
            gc, gr, _gnh = gold_atom.get(k, (a.charge, a.radicals, a.n_h))
            w = W_atom if k in gold_atom else 1.0
            if gc in CHARGE_CLASSES:
                charge_tgt[row, CHARGE_CLASSES.index(gc)] = 1.0; charge_w[row] = w
            if gr in RADICAL_CLASSES:
                radical_tgt[row, RADICAL_CLASSES.index(gr)] = 1.0; radical_w[row] = w
            center_tgt[row] = 1.0 if k in gold_atoms else 0.0
            row += 1
    num = torch.zeros(S, device=dev); den = torch.zeros(S, device=dev)
    if N:
        cb = Fn.binary_cross_entropy_with_logits(prop_out["charge_logit"], charge_tgt, reduction="none").mean(-1)
        rb = Fn.binary_cross_entropy_with_logits(prop_out["radical_logit"], radical_tgt, reduction="none").mean(-1)
        num.index_add_(0, cur_sample, cb * charge_w + rb * radical_w)
        den.index_add_(0, cur_sample, charge_w + radical_w)
        pos_w = torch.tensor(float(weights.get("center_pos", 1.0)), device=dev)
        center_row = Fn.binary_cross_entropy_with_logits(prop_out["center_logit"], center_tgt, pos_weight=pos_w, reduction="none")
        cnt = torch.zeros(S, device=dev).index_add_(0, cur_sample, torch.ones(N, device=dev))
        center_mean = torch.zeros(S, device=dev).index_add_(0, cur_sample, center_row) / cnt.clamp(min=1)
        num = num + center_mean; den = den + (cnt > 0).float()  # center 每样本权重 1
    bl = prop_out.get("bond_logit"); be = prop_out.get("bond_edge"); bsamp = prop_out.get("bond_sample")
    ei = batch["edge_index"]; nptr = batch["node_ptr"]
    if bl is not None and bl.shape[0]:
        E = bl.shape[0]
        bond_tgt = torch.zeros(E, len(ORDER_CLASSES), device=dev); bond_w = torch.zeros(E, device=dev)
        for j in range(E):
            s = int(bsamp[j]); eidx = int(be[j])
            u = int(ei[0, eidx]) - int(nptr[s]); v = int(ei[1, eidx]) - int(nptr[s])
            ck = records[s]["cur_keys"]; ku, kv = ck[u], ck[v]
            g_t = records[s]["g_t"]; gd = records[s]["gold_delta"]
            gold_bond = {(min(i, j2), max(i, j2)): o for (i, j2, o) in gd.bond_changes}
            key = (min(ku, kv), max(ku, kv))
            old = g_t.bonds.get((ku, kv), g_t.bonds.get((kv, ku), 0))
            go = gold_bond.get(key, old)
            if go in ORDER_CLASSES:
                bond_tgt[j, ORDER_CLASSES.index(go)] = 1.0
                bond_w[j] = W_bond if key in gold_bond else 1.0
        bb = Fn.binary_cross_entropy_with_logits(bl, bond_tgt, reduction="none").mean(-1)
        num.index_add_(0, bsamp, bb * bond_w); den.index_add_(0, bsamp, bond_w)
    pl = prop_out.get("pair_logit"); plocal = prop_out.get("pair_local", []); psamp = prop_out.get("pair_sample")
    if pl is not None and pl.shape[0]:
        P = pl.shape[0]
        pair_tgt = torch.zeros(P, len(ORDER_CLASSES), device=dev); pair_w = torch.zeros(P, device=dev)
        for j in range(P):
            s = int(psamp[j]); a, b = plocal[j]
            ck = records[s]["cur_keys"]; ku, kv = ck[a], ck[b]
            gd = records[s]["gold_delta"]
            gold_bond = {(min(i, j2), max(i, j2)): o for (i, j2, o) in gd.bond_changes}
            go = gold_bond.get((min(ku, kv), max(ku, kv)), 0)
            if go in ORDER_CLASSES:
                pair_tgt[j, ORDER_CLASSES.index(go)] = 1.0
                pair_w[j] = W_pair if go > 0 else 1.0
        pb = Fn.binary_cross_entropy_with_logits(pl, pair_tgt, reduction="none").mean(-1)
        num.index_add_(0, psamp, pb * pair_w); den.index_add_(0, psamp, pair_w)
    per_sample = num / den.clamp(min=1.0)
    return per_sample.mean()


def find_gold_idx(candidates: List[Any], gold_next: Optional[C.Graph]) -> Optional[int]:
    """clean 候选池中按完整下一状态 signature 定位金标（无注入）。"""
    if gold_next is None:
        return None
    gs = gold_next.signature()
    for i, c in enumerate(candidates):
        if c.valid and c.next_state is not None and c.next_state.signature() == gs:
            return i
    return None

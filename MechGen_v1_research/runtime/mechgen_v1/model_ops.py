# -*- coding: utf-8 -*-
"""
状态跟踪 + teacher-forced loss + 候选采样。

## 状态

一个批的图状态用 (elem, charge, radicals, n_h, isotope, chiral, order,
stereo, valid, V) 表示，**可以增量更新**——op 只改 2 个原子的 charge/Bsum 和
1 根键的键级。E 和 Bsum 都从 (V, order, charge) 重算，不累积漂移。

## 自回归循环

每选一个 op，图就变，所以**每个 op 后重新编码整张图**（方案 a，用户 2026-12-14）。
代价是 T 倍编码器前向，但无近似。

## 只读项目代码，不写项目产物。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.utils.checkpoint
import torch.nn.functional as F


from . import core as C                                          # noqa: E402
from .state_comparator import MAIN_GROUP_VALENCE                   # noqa: E402
from .model_graph_tensor import (N_ELEM, N_NUM_FEAT, PAD_ELEM,      # noqa: E402
                               ELEM2IDX, FORM, CLEAVE,
                               legality_mask_from_state,
                               CHARGE_RANGE, E_RANGE,
                               BSUM_RANGE, DEG_RANGE, ISO_RANGE)
from .model_net import MechGenModel, masked_log_softmax, MAX_OPS   # noqa: E402

#: 是否启用最小性掩码。
#: **默认关**（v0.6 受控实测，2026-12-14）：同一 checkpoint，25 步 × K=60，
#: 开掩码 gold_rate 0.64 / set_match 0.718 / keep 0.517；
#: 关掩码 gold_rate 0.76 / set_match 0.724 / keep 0.512。
#: 掩码**没达到目的**（set_match 几乎不变）**还伤了 gold 率**。
#: 推断原因：掩码允许每根键一对瞬态（FORM+CLEAVE），模型可以在不需要的键上
#: 放一对 → 改变电荷 → 终态不同 → 与规范分解的 op 集合不同；而这类序列产生
#: 的是**不同终态**，去掉它们反而少了命中 gold 的机会。
#: 掩码本身在全部 1,325,838 条 gold 序列上 0 违反（不漏解），只是不划算。
USE_MINIMALITY = False

STOP = "stop"
CAP = "cap"
NO_LEGAL_OP = "no_legal_op"


def _apply_minimality(st, mask):
    """把最小性掩码 AND 进合法性掩码（可用 USE_MINIMALITY 关掉做对照）。"""
    if not USE_MINIMALITY:
        return mask
    return mask & st.minimality_mask().unsqueeze(-1)


class BatchState:
    """一批图的可增量更新状态。

    额外维护每根键的 op 计数 `n_F` / `n_C`（最小性约束用，见
    `minimality_mask`）。
    """

    def __init__(self, elem, charge, radicals, n_h, isotope, chiral,
                 order, stereo, valid, V, n_F=None, n_C=None):
        self.elem = elem
        self.charge = charge
        self.radicals = radicals
        self.n_h = n_h
        self.isotope = isotope
        self.chiral = chiral
        self.order = order
        self.stereo = stereo
        self.valid = valid
        self.V = V                      # 价电子数；金属为 0
        b, n = order.shape[0], order.shape[1]
        dev = order.device
        self.n_F = (torch.zeros(b, n, n, device=dev) if n_F is None else n_F)
        self.n_C = (torch.zeros(b, n, n, device=dev) if n_C is None else n_C)

    @property
    def Bsum(self):
        return self.order.sum(-1) + self.n_h

    @property
    def deg(self):
        return (self.order > 0).sum(-1) + self.n_h

    @property
    def E(self):
        return self.V + self.Bsum - self.charge

    def num_feat(self):
        return torch.stack([
            self.charge.clamp(CHARGE_RANGE[0], CHARGE_RANGE[1]),
            self.radicals,
            self.n_h,
            self.isotope.clamp(ISO_RANGE[0], ISO_RANGE[1]),
            self.chiral,
            self.E.clamp(E_RANGE[0], E_RANGE[1]),
            self.deg.clamp(DEG_RANGE[0], DEG_RANGE[1]),
            self.Bsum.clamp(BSUM_RANGE[0], BSUM_RANGE[1]),
        ], dim=-1)

    def clone(self):
        return BatchState(self.elem, self.charge.clone(), self.radicals,
                          self.n_h, self.isotope, self.chiral,
                          self.order.clone(), self.stereo, self.valid,
                          self.V, self.n_F.clone(), self.n_C.clone())

    def minimality_mask(self):
        """[B, N, N, 2] 最小性掩码（kind 维）。

        允许 op ⟺ 应用后该键的 (n_F, n_C) 满足
            n_F == 0  或  n_C == 0  或  (n_F == 1 且 n_C == 1)

        **实测 0 违反**（全部 1,325,838 条 gold 序列，train+val+test）。
        非对称版本（只允许 FORM→CLEAVE）有 5 个违反——瞬态对也可以是
        CLEAVE 先、FORM 后。
        """
        nf = self.n_F
        nc = self.n_C
        nf1 = nf + 1.0
        nc1 = nc + 1.0
        ok_form = (nf1 == 0) | (nc == 0) | ((nf1 == 1) & (nc == 1))
        ok_cleave = (nf == 0) | (nc1 == 0) | ((nf == 1) & (nc1 == 1))
        return torch.stack([ok_form, ok_cleave], dim=-1)

    def apply(self, i_idx, j_idx, kind, which, bidx=None):
        """原地应用一个 op。kind / which 可以是标量或 [B] 张量。

        which 按排序后的 (较小, 较大) 定义：0 = 较小下标端点是 donor/holder。
        `bidx` 缺省为全体；传子集时只改那部分样本（teacher forcing 里
        不同样本的 op 序列长度不同，必须只动 active 的）。
        """
        dev = self.charge.device
        if bidx is None:
            bidx = torch.arange(self.charge.shape[0], device=dev)
        k = torch.as_tensor(kind, device=dev)
        w = torch.as_tensor(which, device=dev)
        if k.dim() == 0:
            k = k.expand(bidx.shape[0])
        if w.dim() == 0:
            w = w.expand(bidx.shape[0])
        db = torch.where(k == FORM, 1.0, -1.0).to(self.charge.dtype)
        de = torch.where(k == FORM, 2.0, -2.0).to(self.charge.dtype)
        self.order[bidx, i_idx, j_idx] += db
        self.order[bidx, j_idx, i_idx] += db
        is_form = (k == FORM).to(self.n_F.dtype)
        self.n_F[bidx, i_idx, j_idx] += is_form
        self.n_F[bidx, j_idx, i_idx] += is_form
        self.n_C[bidx, i_idx, j_idx] += (1.0 - is_form)
        self.n_C[bidx, j_idx, i_idx] += (1.0 - is_form)
        i_first = i_idx < j_idx
        w0 = (w == 0)
        # which=0 → 较小下标是 donor；which=1 → 较大下标是 donor
        donor = torch.where(i_first == w0, i_idx, j_idx)
        target = torch.where(i_first == w0, j_idx, i_idx)
        self.charge[bidx, donor] += db
        self.charge[bidx, target] += db - de


def state_from_graphs(graphs: List[C.Graph], device="cpu") -> Tuple[BatchState, List[List[str]]]:
    """一批 Graph → BatchState（按批内最大原子数 padding）。"""
    from .model_graph_tensor import graph_to_tensors
    items = [graph_to_tensors(g, device) for g in graphs]
    n_max = max(len(it[0]) for it in items)
    b = len(items)
    elem = torch.full((b, n_max), PAD_ELEM, dtype=torch.long, device=device)
    charge = torch.zeros(b, n_max, device=device)
    radicals = torch.zeros(b, n_max, device=device)
    n_h = torch.zeros(b, n_max, device=device)
    isotope = torch.zeros(b, n_max, device=device)
    chiral = torch.zeros(b, n_max, device=device)
    order = torch.zeros(b, n_max, n_max, device=device)
    stereo = torch.zeros(b, n_max, n_max, device=device)
    valid = torch.zeros(b, n_max, dtype=torch.bool, device=device)
    V = torch.zeros(b, n_max, device=device)
    keys_list = []
    for bi, (keys, e, _nu, o, s) in enumerate(items):
        n = len(keys)
        elem[bi, :n] = e
        order[bi, :n, :n] = o
        stereo[bi, :n, :n] = s
        valid[bi, :n] = True
        for i, k in enumerate(keys):
            a = graphs[bi].atoms[k]
            charge[bi, i] = a.charge
            radicals[bi, i] = a.radicals
            n_h[bi, i] = a.n_h
            isotope[bi, i] = a.isotope
            chiral[bi, i] = a.chiral
            V[bi, i] = MAIN_GROUP_VALENCE.get(a.elem, 0)
        keys_list.append(keys)
    st = BatchState(elem, charge, radicals, n_h, isotope, chiral,
                    order, stereo, valid, V)
    return st, keys_list


def op_to_index(keys: List[str], op) -> Tuple[int, int, int, int]:
    """Op → (i_idx, j_idx, kind, which_idx)。which_idx 按排序后的 bond。"""
    a, b = op.bond
    i_idx = keys.index(a)
    j_idx = keys.index(b)
    kind = FORM if op.kind == "FORM" else CLEAVE
    which = 0 if op.which == a else 1
    return i_idx, j_idx, kind, which


#: 梯度检查点（反向时重算编码器激活，换取大 batch）。
#: 自回归循环要保存 T 步激活，T 大时显存爆炸（实测 batch 128 OOM）。
#: 打开后只保存输入，反向时重算，显存降到约 1/T，可上大 batch。
USE_GRAD_CHECKPOINT = False


def _encode(model, st, device):
    """编码器前向，可选梯度检查点。

    **inplace 坑**：`BatchState.apply` 原地修改 `order`，会把 checkpoint
    保存的张量改掉，反向时报 "modified by an inplace operation"。
    所以 checkpoint 模式下传入 `order.clone()`（其它字段不被原地改，
    `num_feat()` 每次生成新张量，不受影响）。
    """
    if USE_GRAD_CHECKPOINT and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(
            model.encode, st.elem, st.num_feat(), st.order.clone(),
            st.stereo, st.valid, use_reentrant=False)
    return model.encode(st.elem, st.num_feat(), st.order, st.stereo, st.valid)


def teacher_forced_loss(model: MechGenModel, graphs, gold_ops_list,
                        device="cpu", prebuilt=False):
    """对一批样本算 teacher-forced loss（gold op 序列）。

    `prebuilt=False`：`graphs` 是 C.Graph 列表（内部建 BatchState），
                      `gold_ops_list` 是 Op 对象列表。
    `prebuilt=True` ：`graphs` 已经是 BatchState（GPU 训练从缓存直建，
                      不构造 Graph，省掉大量 Python 开销），
                      `gold_ops_list` 是 `(i, j, kind, which)` 下标元组列表。

    每条长度 L 的样本有 L 个继续标签，另在执行完最后一个操作后停止一次。
    返回 (按样本平均的总损失, 各分项平均负对数概率, 诊断)。
    """
    if prebuilt:
        st = graphs.clone()
        keys_list = None
        idx_rows = [list(row) for row in gold_ops_list]
    else:
        st, keys_list = state_from_graphs(graphs, device)
        idx_rows = []
        for keys, ops in zip(keys_list, gold_ops_list):
            idx_rows.append([op_to_index(keys, op) for op in ops])
    b = st.charge.shape[0]
    dev = st.charge.device
    if not b or len(idx_rows) != b:
        raise ValueError("图和操作序列必须一一对应，批次不能为空")
    lengths = [len(row) for row in idx_rows]
    max_t = max(lengths)

    tot_bond = torch.zeros((), device=dev)
    tot_kind = torch.zeros((), device=dev)
    tot_which = torch.zeros((), device=dev)
    tot_cont = torch.zeros((), device=dev)
    n_bond = n_kind = n_which = n_cont = 0

    for t in range(max_t + 1):
        h = _encode(model, st, device)
        # t == L 恰好监督一次停止，已结束的行不再参与。
        live = [bi for bi, length in enumerate(lengths) if t <= length]
        li = torch.tensor(live, device=dev)
        n_ops = torch.full((len(live),), float(t), device=dev)
        cl = model.continue_logits(h[li], st.valid[li], n_ops)
        tgt_cont = torch.tensor([int(t < lengths[i]) for i in live], device=dev)
        tot_cont = tot_cont + F.cross_entropy(cl, tgt_cont, reduction="sum")
        n_cont += len(live)

        active = [bi for bi, row in enumerate(idx_rows) if t < len(row)]
        if not active:
            break
        ai = torch.tensor(active, device=dev)
        mask = legality_mask_from_state(st.elem, st.E, st.Bsum, st.order,
                                        st.valid)
        mask = _apply_minimality(st, mask)
        bond_ok = mask.any(dim=(-1, -2))
        logits = model.bond_logits(h)

        # bond：masked log-softmax over **全部合法键**（展平的 N² 空间）
        # （v0.6 踩过的坑：dim=-1 是按行归一化，不是对全部键归一化）
        bl = logits[ai]
        bm = bond_ok[ai]
        nn = bl.shape[1] * bl.shape[2]
        lsm_flat = masked_log_softmax(bl.reshape(bl.shape[0], nn),
                                      bm.reshape(bm.shape[0], nn), dim=-1)
        tgt_flat = torch.tensor(
            [idx_rows[bi][t][0] * bl.shape[1] + idx_rows[bi][t][1]
             for bi in active], device=dev)
        lp_bond = lsm_flat[torch.arange(len(active), device=dev), tgt_flat]
        tot_bond = tot_bond + (-lp_bond).sum()
        n_bond += len(active)

        # kind / which
        ii = torch.tensor([idx_rows[bi][t][0] for bi in active], device=dev)
        jj = torch.tensor([idx_rows[bi][t][1] for bi in active], device=dev)
        oij = st.order[ai, ii, jj]
        kl = model.kind_logits(h[ai], ii, jj, oij)
        km = mask[ai, ii, jj].any(dim=-1)                # [n, 2] 两种 kind
        tgt_kind = torch.tensor([idx_rows[bi][t][2] for bi in active],
                                device=dev)
        klsm = masked_log_softmax(kl, km, dim=-1)
        tot_kind = tot_kind + (-klsm[torch.arange(len(active), device=dev),
                                    tgt_kind]).sum()
        n_kind += len(active)

        wl = model.which_logits(h[ai], ii, jj, oij, tgt_kind)
        wm = mask[ai, ii, jj, tgt_kind]                  # [n, 2]
        tgt_which = torch.tensor([idx_rows[bi][t][3] for bi in active],
                                 device=dev)
        wlsm = masked_log_softmax(wl, wm, dim=-1)
        tot_which = tot_which + (-wlsm[torch.arange(len(active), device=dev),
                                      tgt_which]).sum()
        n_which += len(active)

        # 应用 gold op 并前进（只动 active 样本）
        st.apply(ii, jj, tgt_kind, tgt_which, bidx=ai)

    loss = (tot_bond + tot_kind + tot_which + tot_cont) / max(b, 1)
    parts = {
        "bond": float(tot_bond.detach()) / max(n_bond, 1),
        "kind": float(tot_kind.detach()) / max(n_kind, 1),
        "which": float(tot_which.detach()) / max(n_which, 1),
        "cont": float(tot_cont.detach()) / max(n_cont, 1),
    }
    return loss, parts, {"n_bond": n_bond, "n_kind": n_kind,
                         "n_which": n_which, "n_cont": n_cont,
                         "n_continue": n_bond, "n_stop": n_cont - n_bond}


@torch.no_grad()
def sample_one(model: MechGenModel, g: C.Graph, max_ops: int = MAX_OPS,
               temperature: float = 1.0, device="cpu", generator=None):
    """对单个图采样一条 op 序列。

    stop_reason 为 stop、cap 或 no_legal_op。达到上限即返回，不再抽取停止决策。
    """
    if max_ops < 0:
        raise ValueError("max_ops 必须非负")
    st, keys_list = state_from_graphs([g], device)
    keys = keys_list[0]
    n = len(keys)
    ops = []
    total_lp = 0.0
    n_legal0 = None
    reason = CAP
    for t in range(max_ops):
        h = model.encode(st.elem, st.num_feat(), st.order, st.stereo, st.valid)
        n_ops = torch.tensor([float(t)], device=device)
        cl = model.continue_logits(h, st.valid, n_ops)[0]
        p_cont = torch.softmax(cl / max(temperature, 1e-6), dim=-1)
        cont = bool(torch.multinomial(p_cont, 1, generator=generator).item() == 1)
        if not cont:
            reason = STOP
            break
        mask = legality_mask_from_state(st.elem, st.E, st.Bsum, st.order,
                                        st.valid)[0]              # [N,N,2,2]
        mask = _apply_minimality(st, mask.unsqueeze(0))[0]
        bond_ok = mask.any(dim=(-1, -2))
        if n_legal0 is None:
            n_legal0 = int(bond_ok.sum())
        if not bool(bond_ok.any()):
            reason = NO_LEGAL_OP
            break
        bl = model.bond_logits(h)[0]
        lsm = masked_log_softmax(bl.reshape(-1), bond_ok.reshape(-1), dim=-1)
        probs = torch.softmax(lsm / max(temperature, 1e-6), dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        pick = int(torch.multinomial(probs, 1, generator=generator).item())
        i_idx, j_idx = divmod(pick, n)
        total_lp += float(lsm[pick])
        oij = st.order[0, i_idx, j_idx]
        kl = model.kind_logits(h, torch.tensor([i_idx], device=device),
                               torch.tensor([j_idx], device=device),
                               oij.unsqueeze(0))[0]
        km = mask[i_idx, j_idx].any(dim=-1)
        klsm = masked_log_softmax(kl, km, dim=-1)
        kp = torch.softmax(klsm / max(temperature, 1e-6), dim=-1)
        kp = torch.nan_to_num(kp, nan=0.0)
        kind = int(torch.multinomial(kp, 1, generator=generator).item())
        total_lp += float(klsm[kind])
        wl = model.which_logits(h, torch.tensor([i_idx], device=device),
                                torch.tensor([j_idx], device=device),
                                oij.unsqueeze(0),
                                torch.tensor([kind], device=device))[0]
        wm = mask[i_idx, j_idx, kind]
        wlsm = masked_log_softmax(wl, wm, dim=-1)
        wp = torch.softmax(wlsm / max(temperature, 1e-6), dim=-1)
        wp = torch.nan_to_num(wp, nan=0.0)
        which = int(torch.multinomial(wp, 1, generator=generator).item())
        total_lp += float(wlsm[which])
        # which=0 → **较小下标**端点是 donor/holder（不是行下标！）
        # divmod(pick, n) 得到的 i_idx 可能大于 j_idx，必须先排序再换算。
        lo, hi = (i_idx, j_idx) if i_idx < j_idx else (j_idx, i_idx)
        a, b = keys[lo], keys[hi]
        donor = a if which == 0 else b
        ops.append(((a, b), "FORM" if kind == FORM else "CLEAVE", donor))
        st.apply(torch.tensor([i_idx], device=device),
                 torch.tensor([j_idx], device=device),
                 torch.tensor([kind], device=device),
                 torch.tensor([which], device=device))
    return {"ops": ops, "log_prob": total_lp, "n_legal0": n_legal0,
            "n_ops": len(ops), "stop_reason": reason}

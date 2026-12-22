# -*- coding: utf-8 -*-
"""
Graph → 张量表示 + 张量化的 op 合法性掩码。

## 原子排序约定（重要）

张量下标顺序 = **原子 key 的字符串序**。这样张量里的 (i, j) 与契约的
`tuple(sorted((i,j)))`（字符串排序）一致，`which` 的 0/1 语义不会错位。

## 合法性掩码

对每个 (i, j) 对和 4 种 (kind, which) 组合，判定该 op 是否合法：

    FORM   要求键级 < 3
    CLEAVE 要求键级 > 0
    两端应用后都必须满足原子合法性：
      E 偶 / 第二周期 E ≤ 8 / E ≥ 2·Bsum

形状 [N, N, 2, 2]（最后一维 kind × which）。N=768 时 236 万个 bool，
所以必须张量化，Python 循环跑不动。

## 只读项目代码，不写项目产物。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch


from . import core as C                                          # noqa: E402
from .state_comparator import (MAIN_GROUP_VALENCE, SECOND_PERIOD,  # noqa: E402
                              graph_index, p_capable)

FORM = 0
CLEAVE = 1
KIND_NAMES = ("FORM", "CLEAVE")

#: 元素词表：主族 + 常见过渡金属 + OTHER + PAD
_METALS = ("Pd", "Pt", "Ni", "Cu", "Fe", "Zn", "Rh", "Ir", "Ru",
           "Ag", "Au", "Ti", "Co", "Mn", "Cr", "V", "Mo", "W",
           "Sn", "Pb", "Bi", "Sb", "As", "Se", "Te", "Ge", "Ga",
           "In", "Tl", "Cd", "Hg", "Li", "Na", "K", "Rb", "Cs",
           "Mg", "Ca", "Sr", "Ba", "Al", "Sc", "Y", "Zr", "Hf",
           "Nb", "Ta", "Re", "Os", "Tc", "Gd", "Eu", "Tb", "Yb")
ELEMS: Tuple[str, ...] = tuple(sorted(set(MAIN_GROUP_VALENCE)
                                     | set(_METALS))) + ("OTHER", "PAD")
ELEM2IDX: Dict[str, int] = {e: i for i, e in enumerate(ELEMS)}
PAD_ELEM = ELEM2IDX["PAD"]
N_ELEM = len(ELEMS)

#: 数值特征的裁剪范围（避免极端值）
CHARGE_RANGE = (-4, 4)
E_RANGE = (0, 16)
BSUM_RANGE = (0, 8)
DEG_RANGE = (0, 8)
ISO_RANGE = (0, 4)
N_NUM_FEAT = 8      # charge, radicals, n_h, isotope, chiral, E, deg, Bsum


def _elem_idx(elem: str) -> int:
    return ELEM2IDX.get(elem, ELEM2IDX["OTHER"])


def graph_to_tensors(g: C.Graph, device="cpu"):
    """Graph → (keys, elem_idx[N], num_feat[N,8], order[N,N], stereo[N,N])。

    `keys` 是按字符串序排好的原子 key；张量下标 = 该序。
    """
    adj, bsum_map = graph_index(g)
    keys: List[str] = sorted(g.atoms)
    n = len(keys)
    idx = {k: i for i, k in enumerate(keys)}

    elem = torch.empty(n, dtype=torch.long)
    num = torch.zeros(n, N_NUM_FEAT)
    for k in keys:
        i = idx[k]
        a = g.atoms[k]
        elem[i] = _elem_idx(a.elem)
        v = MAIN_GROUP_VALENCE.get(a.elem)
        bsum = bsum_map[k] + a.n_h
        e = (v + bsum - a.charge) if v is not None else 0
        num[i, 0] = max(CHARGE_RANGE[0], min(CHARGE_RANGE[1], a.charge))
        num[i, 1] = a.radicals
        num[i, 2] = a.n_h
        num[i, 3] = max(ISO_RANGE[0], min(ISO_RANGE[1], a.isotope))
        num[i, 4] = a.chiral
        num[i, 5] = max(E_RANGE[0], min(E_RANGE[1], e))
        num[i, 6] = max(DEG_RANGE[0], min(DEG_RANGE[1], len(adj[k])))
        num[i, 7] = max(BSUM_RANGE[0], min(BSUM_RANGE[1], bsum))

    order = torch.zeros(n, n)
    for (i, j), o in g.bonds.items():
        a, b = idx[i], idx[j]
        order[a, b] = o
        order[b, a] = o
    stereo = torch.zeros(n, n)
    for (i, j), s in g.stereo_bonds.items():
        if (i, j) in g.bonds:
            a, b = idx[i], idx[j]
            stereo[a, b] = s
            stereo[b, a] = s

    return keys, elem.to(device), num.to(device), order.to(device), \
        stereo.to(device)


def pad_batch(graphs: List[C.Graph], device="cpu"):
    """一批图 → padding 到该批最大原子数。

    **不要 pad 到 N_max=768**——实测原子数中位数在 50–99，而注意力是 O(N²)，
    一律 pad 到 768 会浪费 8–10 倍算力。按批内最大原子数 padding 即可。
    """
    items = [graph_to_tensors(g, device) for g in graphs]
    n_max = max(len(it[0]) for it in items)
    b = len(items)
    elem = torch.full((b, n_max), PAD_ELEM, dtype=torch.long, device=device)
    num = torch.zeros(b, n_max, N_NUM_FEAT, device=device)
    order = torch.zeros(b, n_max, n_max, device=device)
    stereo = torch.zeros(b, n_max, n_max, device=device)
    valid = torch.zeros(b, n_max, dtype=torch.bool, device=device)
    keys_list = []
    for bi, (keys, e, nu, o, s) in enumerate(items):
        n = len(keys)
        elem[bi, :n] = e
        num[bi, :n] = nu
        order[bi, :n, :n] = o
        stereo[bi, :n, :n] = s
        valid[bi, :n] = True
        keys_list.append(keys)
    return keys_list, elem, num, order, stereo, valid


def atom_ok(E: torch.Tensor, Bsum: torch.Tensor,
            constrained: torch.Tensor, second_period: torch.Tensor
            ) -> torch.Tensor:
    """原子合法性（张量化）。

    constrained / second_period 是 bool 张量，广播到 E 的形状。
    """
    ok = torch.ones_like(E, dtype=torch.bool)
    ok &= (~constrained) | (E % 2 == 0)
    ok &= (~second_period) | (E <= 8)
    ok &= (~constrained) | (E >= 2 * Bsum)
    return ok


def legality_mask(elem: torch.Tensor, order: torch.Tensor,
                  valid: torch.Tensor) -> torch.Tensor:
    """已废弃：必须用 `legality_mask_from_state`（需要未裁剪的 E / Bsum）。"""
    raise NotImplementedError("用 legality_mask_from_state")


def _donor_delta(n: int, which: int, de: int, device):
    """返回 (dE_i, dE_j)，其中 which 按**排序后**的 (较小, 较大) 定义。

    which=0 → 较小下标端点是 donor/holder（ΔE=0），另一端 ΔE=de
    which=1 → 较大下标端点是 donor/holder

    **坑**（v0.6 实现时踩过）：如果按「行/列」定义 which，只在 i<j 时与契约一致，
    下三角会整体反掉。必须显式按 i<j 分支。
    """
    ar = torch.arange(n, device=device)
    lt = ar[:, None] < ar[None, :]                  # [N, N]  i<j
    i_is_donor = (which == 0) == lt                 # [N, N]
    dE_i = torch.where(i_is_donor, torch.zeros((), device=device),
                       torch.full((), float(de), device=device))
    dE_j = torch.where(i_is_donor, torch.full((), float(de), device=device),
                       torch.zeros((), device=device))
    return dE_i, dE_j


def legality_mask_from_state(elem: torch.Tensor, E: torch.Tensor,
                             Bsum: torch.Tensor, order: torch.Tensor,
                             valid: torch.Tensor) -> torch.Tensor:
    """[B, N, N, 2, 2] 合法 op 掩码。

    elem  [B, N]      元素下标
    E     [B, N]      电子数（未裁剪）
    Bsum  [B, N]      键级和（未裁剪）
    order [B, N, N]   键级矩阵（0 = 无键）
    valid [B, N]      有效原子掩码（padding 位置为 False）

    **which 按排序后的 (较小下标, 较大下标) 定义**，与契约 `Op.bond` 的
    `tuple(sorted((i,j)))` 一致。
    """
    b, n = elem.shape
    dev = elem.device
    is_mg = torch.zeros(N_ELEM, dtype=torch.bool, device=dev)
    is_sp = torch.zeros(N_ELEM, dtype=torch.bool, device=dev)
    for e, i in ELEM2IDX.items():
        if e in MAIN_GROUP_VALENCE:
            is_mg[i] = True
        if e in SECOND_PERIOD:
            is_sp[i] = True
    constrained = is_mg[elem]                    # [B, N]
    second_period = is_sp[elem]                  # [B, N]

    out = torch.zeros(b, n, n, 2, 2, dtype=torch.bool, device=dev)
    Ei = E.unsqueeze(2)                          # [B, N, 1]
    Ej = E.unsqueeze(1)                          # [B, 1, N]
    Bi = Bsum.unsqueeze(2)
    Bj = Bsum.unsqueeze(1)
    ci = constrained.unsqueeze(2)
    cj = constrained.unsqueeze(1)
    si = second_period.unsqueeze(2)
    sj = second_period.unsqueeze(1)
    eye = torch.eye(n, dtype=torch.bool, device=dev).unsqueeze(0)
    vi = valid.unsqueeze(2)
    vj = valid.unsqueeze(1)

    for kind, db, de in ((FORM, 1, 2), (CLEAVE, -1, -2)):
        ok_order = (order < 3) if kind == FORM else (order > 0)
        for which in (0, 1):
            dE_i, dE_j = _donor_delta(n, which, de, dev)     # [N, N]
            ok_i = atom_ok(Ei + dE_i, Bi + db, ci, si)
            ok_j = atom_ok(Ej + dE_j, Bj + db, cj, sj)
            m = ok_order & ok_i & ok_j & (~eye) & vi & vj
            out[:, :, :, kind, which] = m
    return out


def apply_op_state(E, Bsum, order, i_idx, j_idx, kind, which):
    """把一个 op 应用到 (E, Bsum, order) 状态上（返回新张量）。

    which ∈ {0, 1} 按**排序后的 (较小下标, 较大下标)** 定义：
    0 = 较小下标端点是 donor/holder。
    """
    b = E.shape[0]
    dev = E.device
    bidx = torch.arange(b, device=dev)
    db = 1 if kind == FORM else -1
    de = 2 if kind == FORM else -2
    E2 = E.clone()
    B2 = Bsum.clone()
    O2 = order.clone()
    O2[bidx, i_idx, j_idx] += db
    O2[bidx, j_idx, i_idx] += db
    B2[bidx, i_idx] += db
    B2[bidx, j_idx] += db
    # which 端 ΔE = 0，另一端 ΔE = de
    i_is_first = i_idx < j_idx
    if which == 0:
        tgt = torch.where(i_is_first, j_idx, i_idx)
    else:
        tgt = torch.where(i_is_first, i_idx, j_idx)
    E2[bidx, tgt] += de
    return E2, B2, O2


def state_from_graph(g: C.Graph):
    """从 Graph 直接拿未裁剪的 (elem, E, Bsum, order, valid)，供掩码与采样用。"""
    keys, elem, _num, order, _stereo = graph_to_tensors(g)
    adj, bsum_map = graph_index(g)
    n = len(keys)
    e = torch.zeros(n)
    bs = torch.zeros(n)
    for i, k in enumerate(keys):
        a = g.atoms[k]
        bsum = bsum_map[k] + a.n_h
        v = MAIN_GROUP_VALENCE.get(a.elem)
        bs[i] = bsum
        e[i] = (v + bsum - a.charge) if v is not None else 0
    return keys, elem, e, bs, order, torch.ones(n, dtype=torch.bool)

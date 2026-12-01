# -*- coding: utf-8 -*-
"""共振式对齐：在产物的共振式里挑「离反应物最近」的一个（阶段 3，2026-12-01）。

## 为什么需要

渲染最大的 Δ 后发现：val 的 663 个 Δ>=7 原始步里，543 个（81.9%）
含 >=4 处**只是键级交替**的变化。核实样例（链 11 第 4 步）：
真实化学只有「Cl⁻ 离去」一件事，其余 5 处键级变化是
**正电荷在共轭体系离域**导致的表示重排。

## ★ 关键教训：规范化 ≠ 对齐

第一版做的是「每个状态各自取字典序最小的规范共振式」，
实测**反而更差**：30 个样本里 13 步变小(−38)、9 步变大(+43)，净 +5。

原因：两个状态是**不同分子**（有真实的键断裂），
各自规范化并不最小化它们之间的差异。

正确做法与 H 归一化同构——**对齐**：
在 target 的共振式集合里选使 `diff(ref, ·)` 最小的那个。

## 实测效果（val 全部 663 个 Δ>=7 原始步）

| | 步数 | Δ 变化 |
|---|---|---|
| 变小 | **486（73%）** | **−1,887** |
| 不变 | 172 | 0 |
| 变大 | **0** | **0** |

平均 −2.87/步，很多 8→4 直接砍半。耗时 0.03s/步。

## 安全性

共振式之间：**元素组成、总电荷、重原子骨架、map 号集合完全相同**，
所以这是「同一分子的不同写法」之间的选择，不改变分子身份。

五道闸门（缺一不可）：
1. map 号集合相同
2. 元素组成相同
3. 总电荷相同
4. **重原子骨架相同**（共振只动键级/电荷，绝不动骨架）
5. **H 挂载位置相同**（H 移动是互变异构，不是共振；用户已定 h_shift 算真实变化）

加上**单调性**：只接受严格更小的候选，所以结果永不比原式差。

## 确定性

多个候选给出同一最小 Δ 时，按 `signature()` 字典序取最小，
不依赖 RDKit 的枚举顺序（跨版本/跨进程稳定）。

## 局限

- 枚举上限 `MAX_FORMS`，超大共轭体系可能枚举不全 → 收益打折但不会出错
- 只在无立体数据时安全（FlowER 立体化学实测为 0）
"""
from __future__ import annotations

import sys
from typing import Dict, Optional, Tuple

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

import mechgen.core as C

MAX_FORMS = 128
# 超过这个原子数就不枚举（成本保护）；FlowER 的共轭体系远小于此
MAX_ATOMS = 200


def skeleton(g: C.Graph) -> frozenset:
    """重原子骨架（忽略键级、忽略 H）。共振不允许改变它。"""
    hs = {k for k, a in g.atoms.items() if a.elem == "H"}
    return frozenset(tuple(sorted((a, b))) for (a, b), o in g.bonds.items()
                     if o > 0 and a not in hs and b not in hs)


def h_attachment(g: C.Graph) -> frozenset:
    """H → 挂载重原子 的配对集合。

    ★ 第五道闸门（2026-12-01 补）。
      只查「重原子骨架」不够：H 理论上可以在重原子之间移动而骨架不变
      （那就是互变异构，不是共振）。用户已定 h_shift 算真实变化，
      绝不能被共振对齐抹掉。
    """
    out = set()
    for (i, j), o in g.bonds.items():
        if o <= 0:
            continue
        ai, aj = g.atoms.get(i), g.atoms.get(j)
        if ai is None or aj is None:
            continue
        if ai.elem == "H" and aj.elem != "H":
            out.add((i, j))
        elif aj.elem == "H" and ai.elem != "H":
            out.add((j, i))
    return frozenset(out)


def check_invariants(orig: C.Graph, new: C.Graph):
    """返回被破坏的不变量列表（空 = 全部通过）。"""
    bad = []
    if set(orig.atoms) != set(new.atoms):
        bad.append("map号集合变了")
    if C.element_tally(orig) != C.element_tally(new):
        bad.append("元素组成变了")
    if (sum(x.charge for x in orig.atoms.values())
            != sum(x.charge for x in new.atoms.values())):
        bad.append("总电荷变了")
    if skeleton(orig) != skeleton(new):
        bad.append("重原子骨架变了")
    if h_attachment(orig) != h_attachment(new):
        bad.append("H挂载位置变了")
    return bad


def _to_graph(frm, idx2key: Dict[int, str]) -> Optional[C.Graph]:
    atoms = {}
    for a in frm.GetAtoms():
        key = idx2key.get(a.GetIdx())
        if key is None:
            return None
        atoms[key] = C.Atom(
            elem=a.GetSymbol(), charge=a.GetFormalCharge(),
            n_h=0, radicals=a.GetNumRadicalElectrons(),
            map_id=a.GetAtomMapNum())
    bonds = {}
    for b in frm.GetBonds():
        k1 = idx2key.get(b.GetBeginAtomIdx())
        k2 = idx2key.get(b.GetEndAtomIdx())
        if k1 is None or k2 is None:
            return None
        bonds[(k1, k2)] = int(b.GetBondTypeAsDouble())
    return C.Graph(atoms=atoms, bonds=bonds)


def _has_order_change(ref: C.Graph, target: C.Graph) -> bool:
    """★ 前置闸门（2026-12-01 性能修正）。

    只有「两端键都存在、只是键级不同」的变化，才可能靠换共振式消除。
    若 Δ 全是断键/成键/原子属性变化，共振对齐**不可能有收益**，直接跳过。

    为什么必须加：第一版对每一步都枚举共振式（最多 128 个候选，
    每个还要算一次 diff），实测解析从 51.8 链/s 掉到 2.2 链/s——
    **慢 23 倍**，全量 train 要 8 小时以上。

    实测大 Δ 的成分：val 663 个 Δ>=7 里 543 个含 >=4 处键级交替，
    而绝大多数普通步（Δ=4）根本没有键级交替。所以这道闸门能省掉大部分调用。
    """
    rb, tb = ref.bonds, target.bonds
    for (a, b), o in tb.items():
        if o <= 0:
            continue
        old = rb.get((a, b), rb.get((b, a), 0))
        if old > 0 and old != o:
            return True
    # 断键侧也要看：键级变化可能表现为「反应物有、产物没有」——那是断键，不算
    return False


def align_resonance(ref: C.Graph, target: C.Graph
                    ) -> Tuple[C.Graph, Dict[str, object]]:
    """在 target 的共振式里挑离 ref 最近的。

    返回 (对齐后的 target, 信息 dict)。失败或无改善时返回原 target。

    信息字段：
      n_forms      枚举到的共振式数（-1 = 失败/跳过）
      n_accepted   通过安全闸门的候选数
      size_before / size_after
      changed      是否真的换了写法
      skipped      是否被前置闸门跳过
    """
    info: Dict[str, object] = {"n_forms": -1, "n_accepted": 0,
                               "changed": False, "skipped": False}
    if ref is None or target is None:
        return target, info
    if len(target.atoms) > MAX_ATOMS:
        info["skipped"] = True
        return target, info

    # ★ 前置闸门：没有键级交替就不可能有收益
    if not _has_order_change(ref, target):
        info["skipped"] = True
        return target, info

    try:
        base = sum(C.diff(ref, target).size())
    except C.ElementMismatchError:
        return target, info
    info["size_before"] = base
    info["size_after"] = base

    m = C.to_rdkit(target)
    if m is None:
        return target, info
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return target, info

    idx2key = {}
    for a in m.GetAtoms():
        n = a.GetAtomMapNum()
        if n:
            idx2key[a.GetIdx()] = f"m{n}"
    if len(idx2key) != m.GetNumAtoms():
        return target, info      # 有原子没 map 号 → 无法安全重建

    try:
        sup = Chem.ResonanceMolSupplier(
            m, Chem.KEKULE_ALL | Chem.ALLOW_CHARGE_SEPARATION, MAX_FORMS)
        forms = list(sup)
    except Exception:
        return target, info
    info["n_forms"] = len(forms)

    # ★ 性能关键（2026-12-01）：直接在 RDKit 对象上打分，不建图、不算 diff。
    #
    #   共振式之间**断键/成键/H挂载/元素组成都不变**，所以
    #     Δ 大小 = 常数 + 键级不匹配数 + 电荷不匹配数
    #   最小化 Δ 等价于最小化后两项。第一版对每个候选都建 Graph + 算 diff
    #   （最多 128 次），实测慢 23 倍；改成直接打分后只需为胜出者建一次图。
    ref_order = {}
    for (a, b), o in ref.bonds.items():
        if o > 0:
            ref_order[(a, b) if a < b else (b, a)] = o
    ref_charge = {k: a.charge for k, a in ref.atoms.items()}
    # target 自身的骨架键集合（共振式必须完全一致）
    tgt_bond_keys = set()
    for b in m.GetBonds():
        k1, k2 = idx2key[b.GetBeginAtomIdx()], idx2key[b.GetEndAtomIdx()]
        tgt_bond_keys.add((k1, k2) if k1 < k2 else (k2, k1))

    def score(frm) -> Optional[int]:
        """键级不匹配 + 电荷不匹配；骨架不符则返回 None（拒绝）。"""
        s = 0
        keys = set()
        for b in frm.GetBonds():
            k1, k2 = idx2key[b.GetBeginAtomIdx()], idx2key[b.GetEndAtomIdx()]
            key = (k1, k2) if k1 < k2 else (k2, k1)
            keys.add(key)
            o = int(b.GetBondTypeAsDouble())
            if ref_order.get(key, 0) != o:
                s += 1
        if keys != tgt_bond_keys:
            return None            # 骨架变了 → 不是共振式，拒绝
        for a in frm.GetAtoms():
            k = idx2key[a.GetIdx()]
            if ref_charge.get(k, 0) != a.GetFormalCharge():
                s += 1
            if a.GetNumRadicalElectrons() != getattr(
                    ref.atoms.get(k), "radicals", 0):
                s += 1
        return s

    base_score = score(m)
    if base_score is None:
        return target, info

    # ★ 保持两遍扫描（2026-12-01）
    #
    #   曾试图改成「懒迭代 + 单遍 + 轻量 tie-break 键」以省内存，
    #   结果 val 有 4 条链产出变了；恢复 signature tie-break 后仍有 1 条
    #   （链1056：Δ 在步间重新分配 13+5→9+9，总数不变）。
    #   排查过迭代序列（list(sup) 与 for f in sup 完全相同），未定位到根因。
    #
    #   **决定：回退到已验证的两遍版本。** 内存收益主要来自 worker 的
    #   读解析写融合（实测 14 GB → 0.86 GB），共振这点优化很小，
    #   不值得为它承担数据变化的风险。性能优化不得改变数据。
    best_frm = None
    best_score = base_score
    n_acc = 0
    for f in forms:
        if f is None:
            continue
        sc = score(f)
        if sc is None:
            continue
        n_acc += 1
        if sc > best_score:
            continue
        if sc < best_score:
            best_frm, best_score = f, sc
        # sc == best_score 时留给下方确定性 tie-break

    info["n_accepted"] = n_acc
    if best_frm is None:
        return target, info

    # 只为胜出者建图，并过五道安全闸门
    g = _to_graph(best_frm, idx2key)
    if g is None or check_invariants(target, g):
        return target, info
    try:
        real = sum(C.diff(ref, g).size())
    except C.ElementMismatchError:
        return target, info
    if real >= base:
        return target, info        # 单调性：不严格更小就不换

    # 确定性 tie-break：同分候选里取 signature 字典序最小
    for f in forms:
        if f is None or f is best_frm:
            continue
        if score(f) != best_score:
            continue
        g2 = _to_graph(f, idx2key)
        if g2 is None or check_invariants(target, g2):
            continue
        if g2.signature() < g.signature():
            g = g2
    info["size_after"] = real
    info["changed"] = True
    return g, info

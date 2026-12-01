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


def align_resonance(ref: C.Graph, target: C.Graph
                    ) -> Tuple[C.Graph, Dict[str, object]]:
    """在 target 的共振式里挑离 ref 最近的。

    返回 (对齐后的 target, 信息 dict)。失败或无改善时返回原 target。

    信息字段：
      n_forms      枚举到的共振式数（-1 = 失败）
      n_accepted   通过安全闸门的候选数
      size_before / size_after
      changed      是否真的换了写法
    """
    info: Dict[str, object] = {"n_forms": -1, "n_accepted": 0,
                               "changed": False}
    if ref is None or target is None:
        return target, info
    if len(target.atoms) > MAX_ATOMS:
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

    tgt_atoms = set(target.atoms)
    tgt_tally = C.element_tally(target)
    tgt_charge = sum(x.charge for x in target.atoms.values())
    tgt_skel = skeleton(target)
    tgt_h = h_attachment(target)

    best_g = target
    best_s = base
    best_sig = target.signature()      # 确定性 tie-break
    n_acc = 0
    for f in forms:
        if f is None:                # supplier 可能产出 None 项
            continue
        g = _to_graph(f, idx2key)
        if g is None:
            continue
        # 五道安全闸门
        if (set(g.atoms) != tgt_atoms
                or C.element_tally(g) != tgt_tally
                or sum(x.charge for x in g.atoms.values()) != tgt_charge
                or skeleton(g) != tgt_skel
                or h_attachment(g) != tgt_h):
            continue
        n_acc += 1
        try:
            s = sum(C.diff(ref, g).size())
        except C.ElementMismatchError:
            continue
        if s > best_s:
            continue
        sig = g.signature()
        # 严格更小 → 换；相等 → 按 signature 取字典序最小（确定性）
        if s < best_s or (s == best_s and sig < best_sig):
            best_g, best_s, best_sig = g, s, sig

    info["n_accepted"] = n_acc
    info["size_after"] = best_s
    info["changed"] = (best_g is not target)
    return best_g, info

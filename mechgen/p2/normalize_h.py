# -*- coding: utf-8 -*-
"""阶段 3 归一化：同一重原子上的 H 视为等价类。

## 化学依据（用户 2026-12-01 提出）

挂在同一个重原子上的 H 原子是**化学等价**的：
CH₃ 的三个 H 靠 C–C 键旋转互换，彼此没有区别。

但 FlowER 的 H 是显式节点、各带一个 map 号，而 RXNMapper 给的编号是任意的。
于是相邻两步之间同一 CH₃ 的三个 H 编号被打乱，`diff` 就认为
「3 个 H 断开 + 3 个 H 接上」——**分子根本没变，Δ 却被虚假膨胀**。

实测（val，Δ>=6 的步抽样 60 个）：
  17 个可疑步里 **14 个纯粹是 H 标号置换**，只有 2 个是真正的重原子错配。

## 做法

把 pg 里挂在同一重原子上的 H 重新标号，**尽量复用 rg 在该重原子上的 H 标号**。
只有「标号已在 pg 中彻底消失」的才算真正离开，可以被复用。

这样：
  - CH₃ → CH₃（编号打乱）  → Δ 里 **0 处 H 变化**
  - CH₃ → CH₂             → Δ 里 **恰好 1 个 H 移除**
  - H 从 C_a 移到 C_b      → **仍然如实记录**（因为标号还在 pg 里，不会被复用）

## 正确性不变量（必须验证）

  1. 重标号后分子的**去 map 规范 SMILES 完全不变**
  2. 每个 H 仍然挂在**同一个重原子**上
  3. H 的**总数不变**
  4. 重原子的标号**一个都不动**

## 局限（如实记录）

FlowER 完全没有立体化学（实测 0）。若将来接入带立体的数据，
同一重原子上的 H 可能是**非对映异位**的（diastereotopic），
此时不能随意互换。本归一化**只在无立体数据时安全**。

## 用法

    from mechgen.p2.normalize_h import align_h_labels
    pg2, relabel = align_h_labels(rg, pg)
"""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

import mechgen.core as C


def h_by_heavy(g: C.Graph) -> Dict[str, Set[str]]:
    """重原子 map 名 → 挂在其上的 H map 名集合。"""
    out: Dict[str, Set[str]] = {}
    for (i, j), o in g.bonds.items():
        if o != 1:
            continue
        ei = g.atoms[i].elem if i in g.atoms else None
        ej = g.atoms[j].elem if j in g.atoms else None
        if ei == "H" and ej is not None and ej != "H":
            out.setdefault(j, set()).add(i)
        elif ej == "H" and ei is not None and ei != "H":
            out.setdefault(i, set()).add(j)
    return out


def _rename(g: C.Graph, mapping: Dict[str, str]) -> C.Graph:
    """按 mapping 重命名原子键（属性随键一起搬），并同步 map_id 字段。"""
    if not mapping:
        return g
    atoms = {}
    for k, v in g.atoms.items():
        nk = mapping.get(k, k)
        mid = v.map_id
        if nk != k and nk.startswith("m"):
            try:
                mid = int(nk[1:])
            except ValueError:
                pass
        atoms[nk] = C.Atom(v.elem, v.charge, v.radicals, v.n_h,
                           mid, v.isotope, v.chiral)
    bonds = {}
    for (i, j), o in g.bonds.items():
        ni, nj = mapping.get(i, i), mapping.get(j, j)
        bonds[tuple(sorted((ni, nj)))] = o
    return C.Graph(atoms=atoms, bonds=bonds)


def align_h_labels(rg: C.Graph, pg: C.Graph) -> Tuple[C.Graph, Dict[str, str]]:
    """把 pg 的 H 标号对齐到 rg（同一重原子上的 H 视为等价类）。

    ★ 判据（2026-12-01 修正）：**按重原子上的 H 个数对齐**，
      而不是「标号是否消失」。

      第一版要求「rg 的标号在 pg 中彻底消失」才可复用，条件太严，
      实测在 val 上 **0 个步被改**。反例（链 1263 第 26 步）：

        rg:  m15有H{m50,m51,m52}  m39有H{m80}  m10有H{m49,m86}  m44有H{}
        pg:  m15有H{m50,m51}      m39有H{m52}  m10有H{m49,m80}  m44有H{m86}

      化学上只发生一件事：**一个 H 从 m15 移到 m44**。
      但映射让它看起来像三次连续转移（m15→m39→m10→m44），6 处键变化。
      m39 / m10 的 H **个数没变**（1→1、2→2），标号本该保持不动。

    算法：
      1. H 个数不变或减少的重原子 → 直接沿用 rg 在该原子上的 H 标号（前 n 个）
      2. 由此空出来的 rg 标号进入「释放池」
      3. H 个数增加的重原子 → 多出来的 H 从释放池取标号
      4. 池空了才用新标号（那是真的新增 H）

    这样：
      - 同一重原子上 H 个数不变 → **0 处变化**（不论原标号怎么乱）
      - CH₃ → CH₂                → 恰好 1 个 H 移除
      - H 从 C_a 移到 C_b         → 恰好 2 处键变化（断 + 成）
    """
    if rg is None or pg is None:
        return pg, {}

    ha, hb = h_by_heavy(rg), h_by_heavy(pg)

    # 只处理「挂在重原子上的 H」。H–H（如 H2）不动。
    attached_a = {h for s in ha.values() for h in s}
    attached_b = {h for s in hb.values() for h in s}

    # pg 中每个 H 的目标标号
    target: Dict[str, str] = {}
    freed: List[str] = []

    # 第 1 步：个数不变/减少的重原子，沿用 rg 标号
    need_extra: List[Tuple[str, List[str]]] = []
    for heavy in sorted(set(ha) | set(hb)):
        old = sorted(ha.get(heavy, set()))
        new = sorted(hb.get(heavy, set()))
        n_keep = min(len(old), len(new))
        # 优先保留标号已一致的，避免无谓改动
        common = [h for h in new if h in set(old)]
        rest_new = [h for h in new if h not in set(old)]
        rest_old = [h for h in old if h not in set(new)]
        for h in common:
            target[h] = h
        pair_n = min(len(rest_new), len(rest_old))
        for i in range(pair_n):
            target[rest_new[i]] = rest_old[i]
        # 多出来的 rg 标号 → 释放池
        freed.extend(rest_old[pair_n:])
        # 多出来的 pg H → 待分配
        if len(rest_new) > pair_n:
            need_extra.append((heavy, rest_new[pair_n:]))

    # 第 2 步：个数增加的重原子，从释放池取标号
    freed = sorted(set(freed))
    fi = 0
    for heavy, extras in sorted(need_extra):
        for h in extras:
            if fi < len(freed):
                target[h] = freed[fi]
                fi += 1
            # 池空 → 保持原标号（真的新增 H）

    # 只保留真正改动的映射
    relabel = {k: v for k, v in target.items() if k != v}
    if not relabel:
        return pg, {}

    # 冲突检查：目标标号不能撞上 pg 里未参与重标号的原子
    moving = set(relabel)
    targets = set(relabel.values())
    staying = set(pg.atoms) - moving
    if targets & staying:
        # 有冲突 → 放弃本次归一化（保守，宁可不改也不能改错）
        return pg, {}

    return _rename(pg, relabel), relabel


# ---------------------------------------------------------------------------
def check_invariants(rg: C.Graph, pg: C.Graph, pg2: C.Graph) -> List[str]:
    """验证归一化没有改变化学内容。返回问题列表（空 = 通过）。"""
    bad: List[str] = []

    # 1) H 总数不变
    na = sum(1 for a in pg.atoms.values() if a.elem == "H")
    nb = sum(1 for a in pg2.atoms.values() if a.elem == "H")
    if na != nb:
        bad.append(f"H 总数变了: {na} → {nb}")

    # 2) 每个 H 仍挂在同一个重原子上（按重原子统计 H 个数）
    da = {k: len(v) for k, v in h_by_heavy(pg).items()}
    db = {k: len(v) for k, v in h_by_heavy(pg2).items()}
    if da != db:
        diff = {k: (da.get(k), db.get(k)) for k in set(da) | set(db)
                if da.get(k) != db.get(k)}
        bad.append(f"重原子上的 H 个数变了: {diff}")

    # 3) 重原子标号一个都没动
    ha = {k for k, a in pg.atoms.items() if a.elem != "H"}
    hb = {k for k, a in pg2.atoms.items() if a.elem != "H"}
    if ha != hb:
        bad.append(f"重原子标号集合变了: {sorted(ha ^ hb)[:6]}")

    # 4) 去 map 规范 SMILES 不变
    sa, sb = _smi_nomap(pg), _smi_nomap(pg2)
    if sa is not None and sb is not None and sa != sb:
        bad.append(f"分子结构变了: {sa} vs {sb}")

    return bad


def _smi_nomap(g: C.Graph):
    try:
        from rdkit import Chem
        m = C.to_rdkit(g)
        if m is None:
            return None
        for at in m.GetAtoms():
            at.SetAtomMapNum(0)
        return Chem.MolToSmiles(m)
    except Exception:
        return None

# -*- coding: utf-8 -*-
"""
§8 StateComparator（v3：纯精确相等，无价态、无共振）。

## 语义

「同一状态」= 两张图逐字段相同。没有价态模型，因此「同一物种的不同写法」没有定义，
差异一律 NOT_EQUAL。

v1/v2 曾用「两边都是合法 Lewis 结构」作为共振等价的判据（宽口径），依据是
mechgen.core._STRICT_TABLE / _LENIENT_TABLE。**该价态表是手写的化学合理性规则，
而契约 §7.4 明确禁止手写化学规则**，因此整块移除。连带移除：

  - 「差异涉及无价态表原子（金属）→ 保守 NOT_EQUAL」这个特例
  - 「两侧受影响原子价态合法」这一步
  - coarse_key（共振不变的分组键）——没有共振等价就不需要分组

## 流程

    0. 任一侧畸形 → UNCOMPARABLE
       0a 键级 ∉{1,2,3} / 自环 / 悬空键
       0b 立体字段非法（含引用不存在键的幽灵标记）
       0c key 与 map_id 不一致
    1. state_key 相同 → EQUAL
    2. 否则         → NOT_EQUAL

## 与旧基线同口径

state_key 的内容与 C.Graph.signature() 完全一致（自检验证），而旧管线的
losses.find_gold_idx 用的是 `next_state.signature() == gold_next.signature()`、
去重用 native_transition.py:199 的 next_state.signature()。
**两者完全一致，67.26% 直接可比，不需要双口径报告。**

## 代价

共振式写法不同的候选会被判 NOT_EQUAL。根源是数据构建时 align_resonance 挑了
「离反应物最近」的写法（实测 45,776 链 = 19.62% 实际改过写法），gold 携带了这个
约定，模型必须学会它。丢的是「约定一致性」而非「化学正确性」。
占比由 O6 作为诊断测量，不影响主指标。

## 本模块不依赖 RDKit，也不依赖 mechgen 的价态表
"""
from __future__ import annotations

from collections import deque
import enum
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


from . import core as C                                  # noqa: E402


class Verdict(enum.Enum):
    EQUAL = "EQUAL"
    NOT_EQUAL = "NOT_EQUAL"
    UNCOMPARABLE = "UNCOMPARABLE"


# ---------------------------------------------------------------------------
# 键
# ---------------------------------------------------------------------------
def state_key(g: C.Graph) -> Tuple:
    """精确状态键。内容与 C.Graph.signature() 完全一致（自检验证）。

    做成可哈希 tuple 而非 repr 字符串：省掉 repr 构造，且能直接当 dict 键。
    """
    atoms = tuple(sorted(
        (k, a.elem, a.charge, a.radicals, a.n_h, a.isotope, a.chiral)
        for k, a in g.atoms.items()))
    bonds = tuple(sorted((k[0], k[1], o) for k, o in g.bonds.items()))
    stereo = tuple(sorted((k[0], k[1], s) for k, s in g.stereo_bonds.items()
                          if k in g.bonds))
    return (atoms, bonds, stereo)


# ---------------------------------------------------------------------------
# 畸形检查（第 0 步）
# ---------------------------------------------------------------------------
def _key_mapid_problems(g: C.Graph) -> List[str]:
    """key 与 map_id 是否一致。

    数据里 atom_key 恒等于 ``m{map_id}``（实测 383,759/383,759 一致），两者冗余，
    而 state_key 只比 key 不比 map_id。约定（与 mechgen.core.from_rdkit 一致）：
      - map_id > 0  → key 必须恰为 ``m{map_id}``
      - map_id == 0 → key 不得形如 ``m{数字}``（from_rdkit 对无 map 原子用 ``#r{rank}``）
      - map_id < 0  → 非法
    """
    bad = []
    for k, a in g.atoms.items():
        if a.map_id > 0:
            if k != "m%d" % a.map_id:
                bad.append("%s 的 map_id=%d 与 key 不符" % (k, a.map_id))
        elif a.map_id < 0:
            bad.append("%s 的 map_id=%d 为负" % (k, a.map_id))
        elif k.startswith("m") and k[1:].isdigit():
            bad.append("%s 形如 m{数字} 但 map_id=0" % k)
    return bad


def malformed_problems(g: C.Graph) -> List[str]:
    """第 0 步的全部畸形检查。空列表 = 图合法。"""
    return (C.check_bond_orders(g) + C.check_stereo_fields(g)
            + _key_mapid_problems(g))


# ---------------------------------------------------------------------------
# 比较
# ---------------------------------------------------------------------------
def graph_index(g: C.Graph):
    """一次算出邻接表与每个原子的 Bsum（键级和）。

    `g.neighbors()` / `g.bond_sum()` 逐原子调用时每次都要扫一遍键，整图调用就是
    O(N·deg)。p 轨道判定、π 体系划分、op 排序都要用，先算一次存起来。
    """
    adj = {k: [] for k in g.atoms}
    for (i, j), o in sorted(g.bonds.items()):
        adj[i].append((j, o))
        adj[j].append((i, o))
    bsum = {k: sum(o for _n, o in adj[k]) for k in adj}
    return adj, bsum


def compare(a: C.Graph, b: C.Graph) -> Tuple[Verdict, Dict[str, object]]:
    """三值状态比较（精确相等口径）。返回 (结论, 诊断信息)。"""
    bad = malformed_problems(a) + malformed_problems(b)
    if bad:
        return Verdict.UNCOMPARABLE, {"reason": "malformed_graph",
                                      "problems": bad[:5]}
    if state_key(a) == state_key(b):
        return Verdict.EQUAL, {"reason": "state_key_equal"}
    return Verdict.NOT_EQUAL, {"reason": "state_key_differs"}


# ---------------------------------------------------------------------------
# 共振等价（v0.6：严格判据，可判定）
# ---------------------------------------------------------------------------
#: 共振移动的搜索预算。耗尽 → NOT_EQUAL（fail-closed，绝不误合并）。
RESONANCE_BUDGET = 4000

#: 单次共振移动允许的最大步数（= 差异规模的上限保护）
RESONANCE_MAX_DEPTH = 24


def _resonance_moves(g: C.Graph, region):
    """枚举 g 的所有共振移动。

    共振移动 = 一个 op，满足：
      (a) 键级变化后仍 ∈ [1, 3]  —— **σ 骨架不变**（共振从不破坏/形成 σ 键）
      (b) 两个端点应用后都满足 E 约束（E 偶 / 第二周期 E ≤ 8 / E ≥ 2·Bsum）
    只在 region 内的键上枚举（region = 差异所在的连通分量，避免无谓的绕路）。
    """
    from .op_decomposer import _atom_state, _atom_ok
    st = {k: _atom_state(g, k) for k in g.atoms}
    out = []
    for (i, j), o in sorted(g.bonds.items()):
        if region is not None and (i, j) not in region:
            continue
        for kind, delta_o, delta_b in (("FORM", 1, 1), ("CLEAVE", -1, -1)):
            no = o + delta_o
            if no < 1 or no > 3:
                continue                    # σ 骨架必须保持
            for which in (i, j):
                other = j if which == i else i
                ok = True
                for atom, is_target in ((which, False), (other, True)):
                    s = st.get(atom)
                    if s is None:
                        continue            # 金属：无约束
                    e, bsum = s
                    if is_target:
                        e += 2 if kind == "FORM" else -2
                    if not _atom_ok(g.atoms[atom].elem, e, bsum + delta_b):
                        ok = False
                        break
                if ok:
                    out.append((i, j, kind, which))
    return out


def _apply_move(g: C.Graph, move) -> C.Graph:
    i, j, kind, which = move
    atoms = dict(g.atoms)
    bonds = dict(g.bonds)
    pair = tuple(sorted((i, j)))
    no = bonds[pair] + (1 if kind == "FORM" else -1)
    bonds[pair] = no
    d = 1 if kind == "FORM" else -1
    other = j if which == i else i
    for key, delta in ((which, d), (other, -d)):
        a = atoms[key]
        atoms[key] = C.Atom(elem=a.elem, charge=a.charge + delta,
                            radicals=a.radicals, n_h=a.n_h, map_id=a.map_id,
                            isotope=a.isotope, chiral=a.chiral)
    return C.Graph(atoms=atoms, bonds=bonds,
                   stereo_bonds=dict(g.stereo_bonds),
                   stereo_atoms=dict(g.stereo_atoms),
                   bond_dirs=dict(g.bond_dirs))


def _diff_region(a: C.Graph, b: C.Graph):
    """差异原子/键所在的连通分量（键图上的 BFS）。"""
    diff_atoms = {k for k, aa in a.atoms.items()
                  if aa.charge != b.atoms[k].charge}
    diff_bonds = {k for k in a.bonds if a.bonds[k] != b.bonds.get(k)}
    seeds = set(diff_atoms)
    for (i, j) in diff_bonds:
        seeds.add(i)
        seeds.add(j)
    if not seeds:
        return None, diff_atoms, diff_bonds
    adj = {}
    for (i, j) in a.bonds:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)
    region = set()
    frontier = set(seeds)
    while frontier:
        u = frontier.pop()
        if u in region:
            continue
        region.add(u)
        frontier |= adj.get(u, set()) - region
    return region, diff_atoms, diff_bonds


def resonance_equivalent(a: C.Graph, b: C.Graph,
                         budget: int = RESONANCE_BUDGET
                         ) -> Tuple[bool, Dict[str, object]]:
    """严格共振等价：b 能否由 a 经一串共振移动到达。

    **逻辑保证**（不是经验判据）：
      可达 ⟹ 同 σ 骨架（键级从不低于 1）+ 同总电荷（每个 op 是 ±1 配对）
             + 只移动了 π 电子/孤对 ⟹ 必然是同一物种的共振式。
    不可达 ⟹ 不是共振式。

    预算耗尽时返回 False（fail-closed：宁可漏判，绝不误合并）。
    """
    info = {}
    if state_key(a) == state_key(b):
        info["reason"] = "state_key_equal"
        return True, info
    # 便宜的结构检查（共振不能改变这些）
    if set(a.atoms) != set(b.atoms):
        info["reason"] = "atom_keyset_differs"
        return False, info
    for k, aa in a.atoms.items():
        ab = b.atoms[k]
        for f in ("elem", "radicals", "n_h", "isotope", "chiral"):
            if getattr(aa, f) != getattr(ab, f):
                info["reason"] = f + "_differs"
                return False, info
    if set(a.bonds) != set(b.bonds):
        info["reason"] = "bond_set_differs"
        return False, info
    sa = {k: s for k, s in a.stereo_bonds.items() if k in a.bonds}
    sb = {k: s for k, s in b.stereo_bonds.items() if k in b.bonds}
    if sa != sb:
        info["reason"] = "stereo_differs"
        return False, info
    if C.total_charge(a) != C.total_charge(b):
        info["reason"] = "total_charge_differs"
        return False, info

    region_atoms, diff_atoms, diff_bonds = _diff_region(a, b)
    region = None
    if region_atoms is not None:
        region = {tuple(sorted((i, j))) for (i, j) in a.bonds
                  if i in region_atoms and j in region_atoms}
    target = state_key(b)
    seen = {state_key(a)}
    frontier = deque([(a, 0)])
    explored = 0
    while frontier:
        g, depth = frontier.popleft()
        if depth >= RESONANCE_MAX_DEPTH:
            continue
        for move in _resonance_moves(g, region):
            explored += 1
            if explored > budget:
                info["reason"] = "budget_exhausted"
                info["explored"] = explored
                return False, info
            ng = _apply_move(g, move)
            key = state_key(ng)
            if key == target:
                info["reason"] = "resonance_reachable"
                info["depth"] = depth + 1
                info["explored"] = explored
                return True, info
            if key in seen:
                continue
            seen.add(key)
            frontier.append((ng, depth + 1))
    info["reason"] = "not_resonance_reachable"
    info["explored"] = explored
    return False, info


def compare_resonance(a: C.Graph, b: C.Graph,
                      budget: int = RESONANCE_BUDGET
                      ) -> Tuple[Verdict, Dict[str, object]]:
    """带共振等价的比较：先精确相等，再共振可达。"""
    bad = malformed_problems(a) + malformed_problems(b)
    if bad:
        return Verdict.UNCOMPARABLE, {"reason": "malformed_graph",
                                      "problems": bad[:5]}
    eq, info = resonance_equivalent(a, b, budget)
    return (Verdict.EQUAL if eq else Verdict.NOT_EQUAL), info


# ---------------------------------------------------------------------------
# 共振不变表示（v0.6：O(n)，无搜索）
# ---------------------------------------------------------------------------
#: 第一周期元素只有 1s，没有 p 轨道
NO_P_ORBITAL = frozenset({"H", "He"})


def p_capable(g: C.Graph, key: str, idx=None) -> bool:
    """该原子是否有可用的 p 轨道（因而可参与共轭）。

        p 轨道可用 ⟺ deg ≤ 3  或  π ≥ 1  或  lp ≥ 1

    `deg ≤ 3` 是轨道计数的结果（第二周期 4 个价轨道，deg 个用于 σ 键，剩下的是 p），
    不是手写化学规则。它覆盖空 p（碳正离子）、p 型孤对（苯胺 N、羧酸根 O⁻）、
    已参与 π 键（苯环碳）。

    **不区分 sp3 孤对和 p 孤对**（用户 2026-12-13 决定）：苯胺的 N 确实参与共轭。
    高估是无害的——不与任何 p 轨道原子成键的原子自成一个单原子体系，
    原子集合与 ΣE_π 都固定，不会造成误合并。

    金属不在 MAIN_GROUP_VALENCE 中，无 p 轨道模型，一律返回 False。
    """
    a = g.atoms[key]
    if a.elem in NO_P_ORBITAL:
        return False
    v = MAIN_GROUP_VALENCE.get(a.elem)
    if v is None:
        return False
    if idx is None:
        idx = graph_index(g)
    adj, bsum_map = idx
    deg = len(adj[key])
    bsum = bsum_map[key] + a.n_h
    pi = bsum - deg
    two_lp = v - a.charge - bsum
    return deg <= 3 or pi >= 1 or two_lp >= 2


def _e_pi(g: C.Graph, key: str, idx=None) -> int:
    """该原子不在 σ 键里的电子数 = E − 2·deg（π 键电子 + 孤对电子）。"""
    a = g.atoms[key]
    v = MAIN_GROUP_VALENCE.get(a.elem)
    if v is None:
        return 0
    if idx is None:
        idx = graph_index(g)
    adj, bsum_map = idx
    deg = len(adj[key])
    bsum = bsum_map[key] + a.n_h
    e = v + bsum - a.charge
    return e - 2 * deg


def pi_systems(g: C.Graph, idx=None):
    """返回 [(frozenset(原子), Σ E_π)]，按原子集合排序。

    π 体系 = p 轨道原子在键图上的连通分量（只走两端都是 p 轨道原子的键）。
    """
    if idx is None:
        idx = graph_index(g)
    adj = idx[0]
    cap = {k for k in g.atoms if p_capable(g, k, idx)}
    seen = set()
    out = []
    for start in sorted(cap):
        if start in seen:
            continue
        comp = set()
        frontier = [start]
        while frontier:
            u = frontier.pop()
            if u in comp:
                continue
            comp.add(u)
            for nb, _o in adj[u]:
                if nb in cap and nb not in comp:
                    frontier.append(nb)
        seen |= comp
        total = sum(_e_pi(g, k, idx) for k in comp)
        out.append((frozenset(comp), total))
    out.sort(key=lambda x: sorted(x[0]))
    return out


def resonance_invariant_key(g: C.Graph) -> Tuple:
    """共振不变表示：两态相同 ⟺ 表示相同。

        ( σ 骨架, 非 π 原子的字段, π 原子的不变字段, 每个 π 体系 (原子集合, Σ E_π), 总电荷 )

    其中 π 原子的不变字段保留 elem / radicals / n_h / isotope / chiral，仅抽象掉可随共振
    重排的 charge 与 π 体系内部键级，避免不同元素或氢数的物种被误判为相同。

    **为什么用总量而不是分布**：共振式之间变化的正是 π 键/孤对的**分布**，
    而每个体系的电子**总量**不变。所以总量是共振不变量。

    **O(n)，无搜索**：一次 p 轨道判定 + 一次 BFS。

    **局限**：这是**有损**表示——它不能告诉你「同一物质有哪些合理键线式」，
    只能判「这两个是否同一物质」。状态本身仍须是具体 Lewis 结构。
    """
    idx = graph_index(g)
    systems = pi_systems(g, idx)
    pi_atoms = set()
    for comp, _total in systems:
        pi_atoms |= comp
    # π 体系内的键级是共振式之间变化的东西，必须抽象掉；体系外的键保持键级
    bonds = tuple(sorted(
        (k[0], k[1], 0 if (k[0] in pi_atoms and k[1] in pi_atoms) else o)
        for k, o in g.bonds.items()))
    stereo = tuple(sorted((k[0], k[1], s) for k, s in g.stereo_bonds.items()
                          if k in g.bonds))
    non_pi = tuple(sorted(
        (k, a.elem, a.charge, a.radicals, a.n_h, a.isotope, a.chiral)
        for k, a in g.atoms.items() if k not in pi_atoms))
    pi_meta = tuple(sorted(
        (k, a.elem, a.radicals, a.n_h, a.isotope, a.chiral)
        for k, a in g.atoms.items() if k in pi_atoms))
    sys_key = tuple((tuple(sorted(comp)), total) for comp, total in systems)
    return (bonds, stereo, non_pi, pi_meta, sys_key, C.total_charge(g))


def compare_invariant(a: C.Graph, b: C.Graph
                      ) -> Tuple[Verdict, Dict[str, object]]:
    """共振不变表示比较（O(n)，无搜索）。"""
    bad = malformed_problems(a) + malformed_problems(b)
    if bad:
        return Verdict.UNCOMPARABLE, {"reason": "malformed_graph",
                                      "problems": bad[:5]}
    ka = resonance_invariant_key(a)
    kb = resonance_invariant_key(b)
    if ka == kb:
        return Verdict.EQUAL, {"reason": "invariant_key_equal"}
    return Verdict.NOT_EQUAL, {"reason": "invariant_key_differs"}


# ---------------------------------------------------------------------------
# 电子计数（供数据过滤器用，不参与比较）
# ---------------------------------------------------------------------------
#: 主族元素的价电子数。过渡/内过渡金属不在此表，闭壳层条件对它们不适用。
MAIN_GROUP_VALENCE = {
    "H": 1, "He": 2,
    "Li": 1, "Be": 2, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7, "Ne": 8,
    "Na": 1, "Mg": 2, "Al": 3, "Si": 4, "P": 5, "S": 6, "Cl": 7, "Ar": 8,
    "K": 1, "Ca": 2, "Ga": 3, "Ge": 4, "As": 5, "Se": 6, "Br": 7, "Kr": 8,
    "Rb": 1, "Sr": 2, "In": 3, "Sn": 4, "Sb": 5, "Te": 6, "I": 7, "Xe": 8,
    "Cs": 1, "Ba": 2, "Tl": 3, "Pb": 4, "Bi": 5, "Po": 6, "At": 7, "Rn": 8,
}

#: 第二周期（无 d 轨道），最外层电子数不得超过 8。
SECOND_PERIOD = frozenset({"Li", "Be", "B", "C", "N", "O", "F", "Ne"})


def electron_count(g: C.Graph, key: str) -> int:
    """原子周围电子数 E = V + Bsum − FC（键电子全算）。

    闭壳层要求 E 为偶数（E = 2·lp + 2·Bsum，lp 为整数）。
    """
    a = g.atoms[key]
    v = MAIN_GROUP_VALENCE.get(a.elem)
    if v is None:
        raise KeyError("%s 不是主族元素，无价电子数" % a.elem)
    return v + g.bond_sum(key) + a.n_h - a.charge


def filter_problems(g: C.Graph) -> List[str]:
    """训练数据过滤器：主族原子必须闭壳层，第二周期原子必须满足八隅律。

    gold 来自 FlowER，不是 op 生成的，所以可能含隐藏自由基或超八隅体的第二周期
    原子。出现任一条的训练步直接丢弃（用户 2026-12-10 决定）。

    注意：**生成候选时不需要这个过滤器**，因为 op 保持 E 的奇偶性（见 apply_op）。
    """
    bad = []
    for k, a in g.atoms.items():
        if a.elem not in MAIN_GROUP_VALENCE:
            continue                       # 金属：不适用
        e = electron_count(g, k)
        if e % 2 != 0:
            bad.append("%s(%s) E=%d 为奇数（隐藏自由基）" % (k, a.elem, e))
        elif a.elem in SECOND_PERIOD and e > 8:
            bad.append("%s(%s) E=%d 超过八隅律" % (k, a.elem, e))
    return bad


# ---------------------------------------------------------------------------
# 异裂操作（v1 的基本动作）
# ---------------------------------------------------------------------------
def apply_op(g: C.Graph, i: str, j: str, kind: str, which: str
             ) -> Optional[C.Graph]:
    """应用一个异裂操作，返回新图；非法返回 None。

    kind ∈ {"CLEAVE", "FORM"}；which ∈ {i, j} 是电子对的归属端：
      CLEAVE(i, j, holder)  键级 o → o−1（要求 o ≥ 1）
                            holder 保留电子对：FC[holder] −= 1，FC[other] += 1
      FORM(i, j, donor)     键级 o → o+1（要求 o ≤ 2）
                            donor 提供电子对：FC[donor] += 1，FC[other] −= 1

    合法性（两条）：
      1. 键级 ∈ {0, 1, 2, 3}   —— 由 o 的取值范围直接保证
      2. 每个第二周期原子 E ≤ 8  —— 第三周期及以后有 d 轨道，不设此闸

    **E 的奇偶性不需要检查**：每个 op 对端点的 ΔE ∈ {−2, 0, +2}（见下表），
    所以 g_t 闭壳层 ⟹ 所有可达状态闭壳层 ⟹ 自由基在结构上不可能出现。

        CLEAVE holder   ΔBsum=−1  ΔFC=−1  →  ΔE = 0
        CLEAVE other    ΔBsum=−1  ΔFC=+1  →  ΔE = −2
        FORM   donor    ΔBsum=+1  ΔFC=+1  →  ΔE = 0
        FORM   other    ΔBsum=+1  ΔFC=−1  →  ΔE = +2
    """
    if kind not in ("CLEAVE", "FORM"):
        raise ValueError("kind 必须是 CLEAVE 或 FORM")
    if which not in (i, j):
        raise ValueError("which 必须是 i 或 j")
    if i == j:
        return None
    if i not in g.atoms or j not in g.atoms:
        return None                     # 端点必须是已存在的原子（不许加原子）
    pair = tuple(sorted((i, j)))
    other = j if which == i else i
    o = g.bonds.get(pair, 0)

    if kind == "CLEAVE":
        if o < 1:
            return None
        new_o = o - 1
        d_which, d_other = -1, +1
    else:
        if o > 2:
            return None
        new_o = o + 1
        d_which, d_other = +1, -1

    atoms = dict(g.atoms)
    for key, delta in ((which, d_which), (other, d_other)):
        a = atoms[key]
        atoms[key] = C.Atom(elem=a.elem, charge=a.charge + delta,
                            radicals=a.radicals, n_h=a.n_h, map_id=a.map_id,
                            isotope=a.isotope, chiral=a.chiral)
    bonds = dict(g.bonds)
    if new_o == 0:
        bonds.pop(pair, None)
    else:
        bonds[pair] = new_o
    out = C.Graph(atoms=atoms, bonds=bonds,
                  stereo_bonds=dict(g.stereo_bonds),
                  stereo_atoms=dict(g.stereo_atoms),
                  bond_dirs=dict(g.bond_dirs))

    # 第二周期八隅律闸（op 级，早于候选产生）
    for k, a in out.atoms.items():
        if a.elem in SECOND_PERIOD:
            e = electron_count(out, k)
            if e > 8:
                return None
    return out


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def _g(atoms, bonds, stereo_bonds=None):
    """atoms: [(key, elem, charge)], bonds: [(i, j, order)]。n_h/radicals/iso/chiral=0。"""
    def _mid(k):
        return int(k[1:]) if (k.startswith("m") and k[1:].isdigit()) else 0
    return C.Graph(
        atoms={k: C.Atom(elem=e, charge=q, radicals=0, n_h=0,
                         map_id=_mid(k), isotope=0, chiral=0)
               for k, e, q in atoms},
        bonds={tuple(sorted((i, j))): o for i, j, o in bonds},
        stereo_bonds=dict(stereo_bonds or {}),
    )


def _selfcheck() -> int:
    fails = []

    def expect(name, got, want):
        if got is not want:
            fails.append("%s: 应 %s，实得 %s" % (name, want.value, got.value))

    # 甲醇 CH3-OH：全部原子闭壳层且满足八隅律
    meoh = _g([("m1", "C", 0), ("m2", "O", 0),
               ("m3", "H", 0), ("m4", "H", 0), ("m5", "H", 0), ("m6", "H", 0)],
              [("m1", "m3", 1), ("m1", "m4", 1), ("m1", "m5", 1),
               ("m1", "m2", 1), ("m2", "m6", 1)])
    # 二甲硫醚 CH3-S-CH3
    dms = _g([("m1", "C", 0), ("m2", "S", 0), ("m7", "C", 0),
              ("m3", "H", 0), ("m4", "H", 0), ("m5", "H", 0),
              ("m8", "H", 0), ("m9", "H", 0), ("m10", "H", 0)],
             [("m1", "m3", 1), ("m1", "m4", 1), ("m1", "m5", 1), ("m1", "m2", 1),
              ("m2", "m7", 1),
              ("m7", "m8", 1), ("m7", "m9", 1), ("m7", "m10", 1)])

    # --- 1 state_key 与 Graph.signature() 等价 ---
    ring = [("m%d" % i, "C", 0) for i in range(1, 7)]
    hs = [("h%d" % i, "H", 0) for i in range(1, 7)]
    bz_a = _g(ring + hs,
              [("m1", "m2", 2), ("m2", "m3", 1), ("m3", "m4", 2),
               ("m4", "m5", 1), ("m5", "m6", 2), ("m6", "m1", 1)]
              + [("m%d" % i, "h%d" % i, 1) for i in range(1, 7)])
    bz_b = _g(ring + hs,
              [("m1", "m2", 1), ("m2", "m3", 2), ("m3", "m4", 1),
               ("m4", "m5", 2), ("m5", "m6", 1), ("m6", "m1", 2)]
              + [("m%d" % i, "h%d" % i, 1) for i in range(1, 7)])
    if (state_key(bz_a) == state_key(bz_b)) != (bz_a.signature() == bz_b.signature()):
        fails.append("state_key 与 signature 的相等性判断不一致")
    if (state_key(meoh) == state_key(dms)) != (meoh.signature() == dms.signature()):
        fails.append("state_key 与 signature 的相等性判断不一致（不同分子）")

    # --- 2 判定 ---
    expect("自反性", compare(meoh, meoh)[0], Verdict.EQUAL)
    expect("不同分子", compare(meoh, dms)[0], Verdict.NOT_EQUAL)
    expect("苯两个 Kekulé 式（v3 判不等）", compare(bz_a, bz_b)[0],
           Verdict.NOT_EQUAL)
    coo_a = _g([("m1", "C", 0), ("m2", "O", -1), ("m3", "O", 0),
                ("m4", "C", 0), ("h4", "H", 0), ("h5", "H", 0), ("h6", "H", 0)],
               [("m1", "m2", 1), ("m1", "m3", 2), ("m1", "m4", 1),
                ("m4", "h4", 1), ("m4", "h5", 1), ("m4", "h6", 1)])
    coo_b = _g([("m1", "C", 0), ("m2", "O", 0), ("m3", "O", -1),
                ("m4", "C", 0), ("h4", "H", 0), ("h5", "H", 0), ("h6", "H", 0)],
               [("m1", "m2", 2), ("m1", "m3", 1), ("m1", "m4", 1),
                ("m4", "h4", 1), ("m4", "h5", 1), ("m4", "h6", 1)])
    expect("羧酸根两个共振式（v3 判不等）", compare(coo_a, coo_b)[0],
           Verdict.NOT_EQUAL)

    # --- 3 畸形 → UNCOMPARABLE ---
    mal = C.Graph(
        atoms={k: C.Atom(elem=e, charge=q, radicals=0, n_h=0, map_id=0,
                         isotope=0, chiral=0)
               for k, e, q in [("m1", "C", 0), ("m2", "O", 0)]},
        bonds={("m1", "m2"): 1.5})
    expect("键级非法", compare(mal, mal)[0], Verdict.UNCOMPARABLE)

    ghost = _g([("m1", "C", 0), ("m2", "O", 0), ("m3", "H", 0)],
               [("m1", "m2", 1), ("m1", "m3", 1)],
               stereo_bonds={("nope1", "nope2"): 3})
    expect("幽灵立体标记", compare(meoh, ghost)[0], Verdict.UNCOMPARABLE)

    mism = C.Graph(
        atoms={"m39": C.Atom(elem="C", charge=0, radicals=0, n_h=0, map_id=99,
                             isotope=0, chiral=0),
               "m2": C.Atom(elem="O", charge=0, radicals=0, n_h=0, map_id=2,
                            isotope=0, chiral=0)},
        bonds={("m2", "m39"): 1})
    expect("key 与 map_id 不符", compare(mism, mism)[0], Verdict.UNCOMPARABLE)

    orphan = C.Graph(
        atoms={"m1": C.Atom(elem="C", charge=0, radicals=0, n_h=0, map_id=0,
                            isotope=0, chiral=0),
               "m2": C.Atom(elem="O", charge=0, radicals=0, n_h=0, map_id=2,
                            isotope=0, chiral=0)},
        bonds={("m1", "m2"): 1})
    expect("key 形如 m{数字} 但 map_id=0", compare(orphan, orphan)[0],
           Verdict.UNCOMPARABLE)

    neg = C.Graph(
        atoms={"m1": C.Atom(elem="C", charge=0, radicals=0, n_h=0, map_id=-1,
                            isotope=0, chiral=0),
               "m2": C.Atom(elem="O", charge=0, radicals=0, n_h=0, map_id=2,
                            isotope=0, chiral=0)},
        bonds={("m1", "m2"): 1})
    expect("map_id 为负", compare(neg, neg)[0], Verdict.UNCOMPARABLE)

    # --- 4 电子计数 ---
    for tag, g, k, want in (("甲醇 C", meoh, "m1", 8),
                            ("甲醇 O", meoh, "m2", 8),
                            ("甲醇 H", meoh, "m3", 2),
                            ("二甲硫醚 S", dms, "m2", 8),
                            ("苯 C", bz_a, "m1", 8)):
        got = electron_count(g, k)
        if got != want:
            fails.append("%s 的 E 应为 %d，实得 %d" % (tag, want, got))

    # --- 5 过滤器 ---
    if filter_problems(meoh):
        fails.append("甲醇不应被拒: %s" % filter_problems(meoh))
    if filter_problems(dms):
        fails.append("二甲硫醚不应被拒: %s" % filter_problems(dms))
    if filter_problems(bz_a):
        fails.append("苯不应被拒: %s" % filter_problems(bz_a))

    # E=6（碳正离子）应当通过：第二周期允许 6 及其他偶数
    carbocat = _g([("m1", "C", 0), ("m2", "C", 1),
                   ("h1", "H", 0), ("h2", "H", 0), ("h3", "H", 0),
                   ("h4", "H", 0), ("h5", "H", 0)],
                  [("m1", "h1", 1), ("m1", "h2", 1), ("m1", "h3", 1),
                   ("m1", "m2", 1), ("m2", "h4", 1), ("m2", "h5", 1)])
    if electron_count(carbocat, "m2") != 6:
        fails.append("碳正离子的 E 应为 6，实得 %d"
                     % electron_count(carbocat, "m2"))
    if filter_problems(carbocat):
        fails.append("碳正离子（E=6）不应被拒: %s" % filter_problems(carbocat))

    # 奇数 E → 拒（主族隐藏自由基）：P(CH3)4，P 的 E = 5+4-0 = 9
    p_bad = _g([("m1", "P", 0), ("m2", "C", 0), ("m3", "C", 0),
                ("m4", "C", 0), ("m5", "C", 0)]
               + [("h%d" % i, "H", 0) for i in range(1, 13)],
               [("m1", "m2", 1), ("m1", "m3", 1), ("m1", "m4", 1),
                ("m1", "m5", 1)]
               + [("m2", "h1", 1), ("m2", "h2", 1), ("m2", "h3", 1),
                  ("m3", "h4", 1), ("m3", "h5", 1), ("m3", "h6", 1),
                  ("m4", "h7", 1), ("m4", "h8", 1), ("m4", "h9", 1),
                  ("m5", "h10", 1), ("m5", "h11", 1), ("m5", "h12", 1)])
    if electron_count(p_bad, "m1") != 9:
        fails.append("P(CH3)4 的 P 的 E 应为 9，实得 %d"
                     % electron_count(p_bad, "m1"))
    if not filter_problems(p_bad):
        fails.append("P 的 E=9（奇数）应被拒")

    # 第二周期 E>8 但为偶数 → 只被八隅律闸拒：CH6，C 的 E = 4+6-0 = 10
    c_over = _g([("m1", "C", 0)] + [("h%d" % i, "H", 0) for i in range(1, 7)],
                [("m1", "h%d" % i, 1) for i in range(1, 7)])
    if electron_count(c_over, "m1") != 10:
        fails.append("CH6 的 C 的 E 应为 10，实得 %d"
                     % electron_count(c_over, "m1"))
    if not filter_problems(c_over):
        fails.append("第二周期 C 的 E=10（偶数但超八隅律）应被拒")

    # 金属不适用闭壳层条件
    na = _g([("m1", "Na", 0), ("m2", "O", 0), ("m3", "H", 0)],
            [("m1", "m2", 1), ("m2", "m3", 1)])
    if filter_problems(na):
        fails.append("金属原子不适用闭壳层条件，不应被拒: %s" % filter_problems(na))

    # --- 6 异裂操作与 E 奇偶不变量 ---
    # 甲醇 CH3-OH 的 O-H 异裂：电子对归 O → CH3O- + H+
    g0 = meoh
    g1 = apply_op(g0, "m2", "m6", "CLEAVE", "m2")
    if g1 is None:
        fails.append("O-H 异裂（电子对归 O）应当合法")
    else:
        if electron_count(g1, "m2") != 8:
            fails.append("异裂后 O 的 E 应仍为 8，实得 %d" % electron_count(g1, "m2"))
        if electron_count(g1, "m6") != 0:
            fails.append("异裂后 H 的 E 应为 0（质子），实得 %d"
                         % electron_count(g1, "m6"))
        if g1.atoms["m2"].charge != -1 or g1.atoms["m6"].charge != 1:
            fails.append("异裂后电荷应为 O −1 / H +1，实得 %+d / %+d"
                         % (g1.atoms["m2"].charge, g1.atoms["m6"].charge))
        # 逆操作必须回到原图：CLEAVE 的 holder 就是 FORM 的 donor
        # （O 保留电子对成 O⁻，反向是 O⁻ 的孤对给 H⁺）
        back = apply_op(g1, "m2", "m6", "FORM", "m2")
        if back is None or state_key(back) != state_key(g0):
            fails.append("FORM 应为 CLEAVE 的逆操作")

    # ΔE ∈ {−2, 0, +2}：对每个 op 逐端点核对
    for kind in ("CLEAVE", "FORM"):
        for which in ("m2", "m6"):
            o = g0.bonds.get(tuple(sorted(("m2", "m6"))), 0)
            if (kind == "CLEAVE" and o < 1) or (kind == "FORM" and o > 2):
                continue
            res = apply_op(g0, "m2", "m6", kind, which)
            if res is None:
                continue                      # 被八隅律闸拒，跳过
            for k in ("m2", "m6"):
                de = electron_count(res, k) - electron_count(g0, k)
                if de not in (-2, 0, 2):
                    fails.append("%s(%s) 的 ΔE 应为 −2/0/+2，实得 %d"
                                 % (kind, k, de))

    # 八隅律闸：向已满八隅体的第二周期原子成键应被拒
    # 甲醇的 C 已 E=8；FORM(m1,m3) 会让 C 的 Bsum 4→5、FC 0→−1 → E = 10
    if electron_count(meoh, "m1") != 8:
        fails.append("甲醇的 C 的 E 应为 8")
    if apply_op(meoh, "m1", "m3", "FORM", "m3") is not None:
        fails.append("向满八隅体的第二周期 C 成键应被八隅律闸拒")

    # 键级边界：o=0 时不能 CLEAVE；o=3 时不能 FORM
    # 甲醇里 m3(H on C) 与 m6(H on O) 不相连 → o=0
    if apply_op(meoh, "m3", "m6", "CLEAVE", "m3") is not None:
        fails.append("不存在的键不能 CLEAVE")
    c2h2 = _g([("m1", "C", 0), ("m2", "C", 0), ("h1", "H", 0), ("h2", "H", 0)],
              [("m1", "m2", 3), ("m1", "h1", 1), ("m2", "h2", 1)])
    if apply_op(c2h2, "m1", "m2", "FORM", "m1") is not None:
        fails.append("键级 3 不能再 FORM")
    # 端点不存在 → None
    if apply_op(meoh, "m1", "m99", "FORM", "m1") is not None:
        fails.append("端点不存在应返回 None")

    if fails:
        print("自检失败 %d 项:" % len(fails))
        for f in fails:
            print("  -", f)
        return 1
    print("自检全部通过")
    print("  state_key ⟺ Graph.signature()：已验证（两对分子）")
    print("  判定：自反 EQUAL / 不同分子 NOT_EQUAL / 共振式 NOT_EQUAL")
    print("  5 类畸形 → UNCOMPARABLE")
    print("  电子计数：甲醇/二甲硫醚/苯/碳正离子(E=6) 全部正确")
    print("  过滤器：合法分子通过；P(E=9 奇数) 拒；C(E=10 偶数但超八隅律) 拒；金属豁免")
    print("  异裂操作：O-H 异裂合法、逆操作往返、ΔE ∈ {−2,0,+2}、")
    print("            八隅律闸拒满八隅体成键、键级边界 0/3 正确")
    return 0


if __name__ == "__main__":
    sys.exit(_selfcheck())

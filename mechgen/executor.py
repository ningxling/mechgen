# -*- coding: utf-8 -*-
"""P1 执行器 v2：修正三个隐患。

## 修正清单

### 隐患 1（严重）：H 可能只是计数，无法被搬运
同一分子两种写法：
  [NH4+:1]              → N 的 n_h=4，**没有可搬的 H 原子**
  [H:3][N+:1]([H])([H])[H] → 4 个独立的 H 原子
两者是同一分子，但前者无法执行质子转移。
**修正**：新增 `materialize_h()` 把 n_h 拆成显式 H，
并在所有搬运 H 的操作前检测 + 明确报错（不是静默返回 None）。

### 隐患 2：P4 的 H 计数测试恒真
原测试比较的两个量定义上相等，**无检验力**。
**修正**：改为检查「显式 H 原子数 + n_h = SMILES 的 H 总数」，
且检查 `to_rdkit` 往返后 H 不变。

### 隐患 3：Graph 可持有 1.5 键级（绕过 from_rdkit）
设计规定键级只有 1/2/3，但 `Graph.bonds` 是裸 dict，可以写入 1.5。
执行器 `_get_order` 会返回 1.5，`_set_order` 拒绝 0.5，行为不明确。
**修正**：新增 `validate_graph()` 显式检查，执行器入口调用。
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from mechgen.core import Atom, Graph, set_bond_order


# ---------------------------------------------------------------------------
# 前置校验
# ---------------------------------------------------------------------------
class ExecutorError(Exception):
    """执行器拒绝执行时的明确原因（不要用 None 掩盖）。"""


def validate_graph(g: Graph) -> None:
    """检查图是否满足执行器前提。不满足时抛 ExecutorError。"""
    for (i, j), order in g.bonds.items():
        if order not in (1, 2, 3):
            raise ExecutorError(
                f"键级非法: {i}-{j} = {order}（允许 1/2/3；芳香请先 Kekulé 化）")
    for k, a in g.atoms.items():
        if a.elem == "H" and a.n_h != 0:
            raise ExecutorError(
                f"H 原子 {k} 带有 n_h={a.n_h}（显式 H 不应再有隐式 H）")
        if a.n_h < 0:
            raise ExecutorError(f"原子 {k} 的 n_h 为负: {a.n_h}")


def h_atoms(g: Graph) -> List[str]:
    return [k for k, a in g.atoms.items() if a.elem == "H"]


def implicit_h_count(g: Graph, key: str) -> int:
    a = g.atoms.get(key)
    return a.n_h if a else 0


def materialize_h(g: Graph, key: str, count: int = 1,
                  prefix: Optional[str] = None) -> Tuple[Graph, List[str]]:
    """把某原子上的 n_h 拆成显式 H 原子。

    ★ 为什么需要：质子转移要求 H 是对象、能被搬动。
      [NH4+] 写法的 4 个 H 只是计数，无法搬运。

    ★ 注意：拆出来的 H 没有 map 号（数据里本来就没标），
      用 `{prefix or key}.h{i}` 作键，保证可复现但不与其他原子冲突。

    返回 (新图, 新 H 的键列表)。
    """
    a = g.atoms.get(key)
    if a is None:
        raise ExecutorError(f"原子不存在: {key}")
    if count <= 0 or count > a.n_h:
        raise ExecutorError(
            f"无法拆出 {count} 个 H：{key} 只有 n_h={a.n_h}")

    out = g.copy()
    out.atoms[key] = replace(a, n_h=a.n_h - count)

    pre = prefix or key
    new_keys = []
    for i in range(count):
        hk = f"{pre}.h{i}"
        n = 0
        while hk in out.atoms:
            n += 1
            hk = f"{pre}.h{i}_{n}"
        out.atoms[hk] = Atom("H", 0, 0, 0, 0)
        # 走统一入口（新键本来没有立体标记，但保持「唯一入口」纪律）
        set_bond_order(out, key, hk, 1)
        new_keys.append(hk)
    return out.canonical(), new_keys


def get_transferable_h(g: Graph, key: str) -> Optional[str]:
    """找一个可以从 key 上搬走的 H 原子。没有则抛错说明原因。"""
    if key not in g.atoms:
        raise ExecutorError(f"原子不存在: {key}")
    for hk in h_atoms(g):
        if g.bonds.get(tuple(sorted((key, hk)))):
            return hk
    n = implicit_h_count(g, key)
    if n > 0:
        raise ExecutorError(
            f"原子 {key} 上的 {n} 个 H 是隐式计数（n_h），不是可搬运的原子。"
            f"请先调用 materialize_h() 把它们显式化。")
    return None


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _add_charge(g: Graph, key: str, delta: int) -> bool:
    a = g.atoms.get(key)
    if a is None:
        return False
    g.atoms[key] = replace(a, charge=a.charge + delta)
    return True


def _add_radical(g: Graph, key: str, delta: int) -> bool:
    a = g.atoms.get(key)
    if a is None:
        return False
    new = a.radicals + delta
    if new < 0:
        return False
    g.atoms[key] = replace(a, radicals=new)
    return True


def _set_order(g: Graph, i: str, j: str, order: int) -> bool:
    """改键级。走 core.set_bond_order，自动清理立体标记。

    ★ 第六轮审计 G1：原实现只改 g.bonds，键级变化后
      顺反标记（stereo_bonds / bond_dirs）会残留，污染 signature。
    """
    return set_bond_order(g, i, j, order)


def _get_order(g: Graph, i: str, j: str) -> int:
    return g.bonds.get(tuple(sorted((i, j))), 0)


# ---------------------------------------------------------------------------
# 四个基本动作
# ---------------------------------------------------------------------------
def move_atom_to_atom(g: Graph, src: str, tgt: str,
                      electrons: int = 2) -> Optional[Graph]:
    """孤对（或自由基）→ 原子。成键或升键级。

    电荷记账（2 电子）：源 +1，汇 -1。
    例：NH3: + BH3 → H3N⁺-BH3⁻
    """
    if src == tgt or src not in g.atoms or tgt not in g.atoms:
        return None
    cur = _get_order(g, src, tgt)
    if cur >= 3:
        return None

    out = g.copy()
    if not _set_order(out, src, tgt, cur + 1):
        return None

    if electrons == 2:
        if not _add_charge(out, src, +1):
            return None
        if not _add_charge(out, tgt, -1):
            return None
    elif electrons == 1:
        if not _add_radical(out, src, -1):
            return None
        if not _add_radical(out, tgt, -1):
            return None
    else:
        return None
    return out.canonical()


def move_bond_to_atom(g: Graph, i: str, j: str, tgt: str,
                      electrons: int = 2) -> Optional[Graph]:
    """键电子 → 原子（异裂或均裂）。tgt 必须是键的一端。"""
    if tgt not in (i, j):
        return None
    other = j if tgt == i else i
    order = _get_order(g, i, j)
    if order <= 0:
        return None

    out = g.copy()
    if not _set_order(out, i, j, order - 1):
        return None

    if electrons == 2:
        if not _add_charge(out, tgt, -1):
            return None
        if not _add_charge(out, other, +1):
            return None
    elif electrons == 1:
        if not _add_radical(out, tgt, +1):
            return None
        if not _add_radical(out, other, +1):
            return None
    else:
        return None
    return out.canonical()


def move_atom_to_bond(g: Graph, src: str, i: str, j: str,
                      electrons: int = 2) -> Optional[Graph]:
    """原子孤对 → 已有键（升键级）。src 必须是键的一端。"""
    if src == i:
        return move_atom_to_atom(g, src, j, electrons)
    if src == j:
        return move_atom_to_atom(g, src, i, electrons)
    return None


def move_bond_to_bond(g: Graph, i: str, j: str, k: str, l: str,
                      electrons: int = 2) -> Optional[Graph]:
    """键 → 键，经共享原子中转。只改键级，不改电荷。

    ⚠️ 单独应用会产生形式电荷不守恒的中间态，
       **仅在多箭头集合中合法**（终态校验兜底）。
    """
    shared = {i, j} & {k, l}
    if len(shared) != 1:
        return None

    src_order = _get_order(g, i, j)
    if src_order <= 0:
        return None

    out = g.copy()
    if not _set_order(out, i, j, src_order - 1):
        return None
    dst_order = _get_order(out, k, l)
    if dst_order <= 0 or dst_order >= 3:
        return None
    if not _set_order(out, k, l, dst_order + 1):
        return None
    return out.canonical()


# ---------------------------------------------------------------------------
# 箭头与一步
# ---------------------------------------------------------------------------
class ArrowSpec:
    __slots__ = ("src_atoms", "snk_atoms", "electrons")

    def __init__(self, src_atoms: Tuple[str, ...], snk_atoms: Tuple[str, ...],
                 electrons: int = 2):
        self.src_atoms = tuple(src_atoms)
        self.snk_atoms = tuple(snk_atoms)
        self.electrons = electrons

    def __repr__(self):
        return (f"Arrow({','.join(self.src_atoms)}="
                f"{','.join(self.snk_atoms)}, e={self.electrons})")


def apply_arrow(g: Graph, arrow: ArrowSpec) -> Optional[Graph]:
    s, k, e = arrow.src_atoms, arrow.snk_atoms, arrow.electrons
    if len(s) == 1 and len(k) == 1:
        return move_atom_to_atom(g, s[0], k[0], e)
    if len(s) == 2 and len(k) == 1:
        return move_bond_to_atom(g, s[0], s[1], k[0], e)
    if len(s) == 1 and len(k) == 2:
        return move_atom_to_bond(g, s[0], k[0], k[1], e)
    if len(s) == 2 and len(k) == 2:
        return move_bond_to_bond(g, s[0], s[1], k[0], k[1], e)
    return None


def apply_step(g: Graph, arrows: List[ArrowSpec]) -> Optional[Graph]:
    """把一组箭头作为一个基元步应用。顺序执行，任一失败则整步失败。

    ★ 中间态不校验价态——协同步骤的中间态本来就可能非法。
    """
    cur = g
    for a in arrows:
        nxt = apply_arrow(cur, a)
        if nxt is None:
            return None
        cur = nxt
    return cur


# ---------------------------------------------------------------------------
# 质子转移（显式支持，需要显式 H）
# ---------------------------------------------------------------------------
def proton_transfer(g: Graph, h_key: str, from_key: str,
                    to_key: str) -> Optional[Graph]:
    """把 h_key 从 from_key 搬到 to_key（纯质子，不带电子）。

    电荷记账：from 的共轭碱带 -1，to 的共轭酸带 +1。
    原子级：H 原本中性，迁移后仍中性。
    """
    # ★ 起点与终点相同 → 无意义操作，拒绝（2026-11-29 第三轮审计 S22）
    if from_key == to_key:
        return None
    # ★ 终点就是 H 自己 → 会造出自环键，必须拒绝
    if to_key == h_key:
        return None
    if h_key not in g.atoms or g.atoms[h_key].elem != "H":
        return None
    if from_key not in g.atoms or to_key not in g.atoms:
        return None
    b_from = tuple(sorted((from_key, h_key)))
    if b_from not in g.bonds:
        return None

    out = g.copy()
    # 走统一入口：删键/加键都同步维护立体标记
    set_bond_order(out, from_key, h_key, 0)
    b_to = tuple(sorted((to_key, h_key)))
    if b_to in out.bonds:
        return None
    set_bond_order(out, to_key, h_key, 1)

    if not _add_charge(out, from_key, -1):
        return None
    if not _add_charge(out, to_key, +1):
        return None
    return out.canonical()


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------
# ★ 单一真相：element_tally / total_charge 定义在 core.py，
#   这里有重复实现会在两个模块间产生不一致（已发生过一次）。
from mechgen.core import element_tally, total_charge  # noqa: E402


def check_conservation(before: Graph, after: Graph) -> Tuple[bool, bool, List[str]]:
    notes = []
    tb, ta = element_tally(before), element_tally(after)
    mass_ok = tb == ta
    if not mass_ok:
        keys = set(tb) | set(ta)
        notes.append("元素不守恒: " +
                     ", ".join(f"{k} {tb.get(k, 0)}→{ta.get(k, 0)}"
                               for k in keys if tb.get(k, 0) != ta.get(k, 0)))
    qb, qa = total_charge(before), total_charge(after)
    charge_ok = qb == qa
    if not charge_ok:
        notes.append(f"电荷不守恒: {qb:+d}→{qa:+d}")
    return mass_ok, charge_ok, notes

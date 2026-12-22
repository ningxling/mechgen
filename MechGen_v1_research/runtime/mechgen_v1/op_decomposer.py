# -*- coding: utf-8 -*-
"""
gold Δ → 异裂 op 序列的分解器（§5.1 / §5.4），含瞬态键兜底。

## 输入输出

输入：g_t、g_{t+1}（重放得到的状态）
输出：OpSequence
  ops         规范顺序的 op 列表
  n_which     `which` 归属（= 每根键的电荷流 F_b）的解数
  n_orders    合法序列化顺序数（闭式，不枚举）
  has_cycle   变化键图是否含环（周环特征）
  e_ok        规范顺序全程 E 合法
  transient   用了几根瞬态键（0 = 最小分解足够）
  n_cand      兜底时试了几个候选

## 算法

① 最小分解：每根键 cap = |Δo|，F_b ∈ {v : |v| ≤ cap, v ≡ Δo (mod 2)}
② 定 F_b：解「每个原子 ΔFC = Σ 关联键 ±F_b」
   —— 闭壳层起点+终点 ⟹ 奇偶条件自动满足 ⟹ 最小分解几乎总可行
③ 定顺序：E 约束按原子完全解耦，逐原子贪心 + 交织（线性时间，无需回溯）
④ 规范顺序：尾→头（电子流逆拓扑序）；含环时退到 E 约束贪心 + op 索引

## 瞬态键兜底

最小分解失败时（实测 66 步 / 1,251,545 = 0.0053%），原因是**分子间电子转移**：
某个连通分量的净 ΔFC ≠ 0，而 op 只能沿键移动电荷。

修法：在两个不平衡分量之间加一根**瞬态键**——它在一串 op 内形成又断裂
（净键级变化 0），但净电荷流动 = 2m。例：

    FORM(P, Pd, donor=P)     P 的孤对成 P-Pd 键     P +1, Pd −1
    CLEAVE(P, Pd, holder=Pd) P-Pd 异裂，电子归 Pd   Pd −1, P +1
    净：P +2，Pd −2，键级 0

候选瞬态键 = 「变化键的端点」之间的跨分量配对（实测候选数很小）。

## 已知边界

瞬态键的 F 必须为偶数（因为 Δo=0 ⟹ F ≡ 0 mod 2），所以**奇数的不平衡量无法用
瞬态键修复**。实测未出现，但这是理论边界。

## 只读，不写项目产物。
"""
from __future__ import annotations

import collections
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


from . import core as C                                          # noqa: E402
from .state_comparator import (MAIN_GROUP_VALENCE, SECOND_PERIOD,  # noqa: E402
                              electron_count, graph_index)

CLEAVE = "CLEAVE"
FORM = "FORM"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
class Op:
    """一个异裂操作。bond 已排序；which 是电子对的归属端。"""
    __slots__ = ("bond", "kind", "which")

    def __init__(self, bond: Tuple[str, str], kind: str, which: str):
        self.bond = bond
        self.kind = kind
        self.which = which

    @property
    def other(self) -> str:
        return self.bond[1] if self.which == self.bond[0] else self.bond[0]

    @property
    def target(self) -> str:
        """E 发生变化的那个原子（ΔE = ±2 的那一端）。"""
        return self.other

    def delta_e(self) -> int:
        return 2 if self.kind == FORM else -2

    def key(self) -> Tuple:
        return (self.bond[0], self.bond[1], self.kind, self.which)

    def __repr__(self):
        return "Op(%s,%s,%s->%s)" % (self.bond, self.kind, self.which,
                                     self.other)


class OpSequence:
    __slots__ = ("ops", "n_which", "n_orders", "has_cycle", "e_ok",
                 "transient", "n_cand", "transient_pair")

    def __init__(self, ops, n_which, n_orders, has_cycle, e_ok,
                 transient=0, n_cand=0, transient_pair=None):
        self.ops = ops
        self.n_which = n_which
        self.n_orders = n_orders
        self.has_cycle = has_cycle
        self.e_ok = e_ok
        self.transient = transient
        self.n_cand = n_cand
        self.transient_pair = transient_pair


# ---------------------------------------------------------------------------
# ① op 骨架：每根键的 (Δo, cap)
# ---------------------------------------------------------------------------
def bond_specs(g0: C.Graph, g1: C.Graph, extra=()):
    """返回 [(pair, delta_o, cap)]。

    cap = 该键上允许的 |F| 上界：
      普通键 cap = |Δo|（最小分解：n_F = max(Δo,0)，n_C = max(−Δo,0)）
      瞬态键在已有键上**累加** cap（更灵活），在新键上 cap = 传入值
    F_b 的取值域：{v : |v| ≤ cap, v ≡ Δo (mod 2)}
    """
    base = {}
    for pair in set(g0.bonds) | set(g1.bonds):
        d = g1.bonds.get(pair, 0) - g0.bonds.get(pair, 0)
        if d == 0:
            continue
        base[pair] = (d, abs(d))
    for pair, cap in extra:
        d, c = base.get(pair, (0, 0))
        base[pair] = (d, c + cap)
    return sorted((pair, d, c) for pair, (d, c) in base.items())


def charge_changes(g0: C.Graph, g1: C.Graph) -> Dict[str, int]:
    return {k: g1.atoms[k].charge - g0.atoms[k].charge for k in g0.atoms}


def has_cycle(specs) -> bool:
    """变化键图是否含环（并查集）。周环特征。"""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair, _d, _c in specs:
        ra, rb = find(pair[0]), find(pair[1])
        if ra == rb:
            return True
        parent[ra] = rb
    return False


# ---------------------------------------------------------------------------
# ② 定 F_b
# ---------------------------------------------------------------------------
def _incident(specs):
    inc = collections.defaultdict(list)
    for idx, (pair, _d, _c) in enumerate(specs):
        inc[pair[0]].append(idx)
        inc[pair[1]].append(idx)
    return inc


def _f_values(d: int, cap: int):
    """F 的取值域：|F| ≤ cap 且 F ≡ d (mod 2)。"""
    lo = -cap
    if (lo - d) % 2 != 0:
        lo += 1
    return range(lo, cap + 1, 2)


def count_flow_solutions(specs, dchg, cap: int = 200) -> int:
    """精确计数满足每个原子 ΔFC 约束的 F_b 赋值个数（封顶 cap）。"""
    if not specs:
        return 1 if all(v == 0 for v in dchg.values()) else 0
    nb = len(specs)
    inc = _incident(specs)
    target = {a: dchg.get(a, 0) for a in inc}
    remaining = {a: len(v) for a, v in inc.items()}
    acc = collections.defaultdict(int)
    sols = [0]

    def dfs(i):
        if sols[0] >= cap:
            return
        if i == nb:
            if all(acc[a] == target[a] for a in inc):
                sols[0] += 1
            return
        pair, d, c = specs[i]
        a0, a1 = pair
        for f in _f_values(d, c):
            acc[a0] += f
            acc[a1] -= f
            remaining[a0] -= 1
            remaining[a1] -= 1
            ok = True
            for a in (a0, a1):
                if remaining[a] == 0 and acc[a] != target[a]:
                    ok = False
                    break
            if ok:
                dfs(i + 1)
            acc[a0] -= f
            acc[a1] += f
            remaining[a0] += 1
            remaining[a1] += 1

    dfs(0)
    return sols[0]


def first_flow_solution(specs, dchg) -> Optional[List[int]]:
    """返回第一个满足约束的 F_b 赋值。"""
    if not specs:
        return [] if all(v == 0 for v in dchg.values()) else None
    nb = len(specs)
    inc = _incident(specs)
    target = {a: dchg.get(a, 0) for a in inc}
    remaining = {a: len(v) for a, v in inc.items()}
    acc = collections.defaultdict(int)
    out = [None] * nb
    found = [False]

    def dfs(i):
        if found[0]:
            return
        if i == nb:
            if all(acc[a] == target[a] for a in inc):
                found[0] = True
            return
        pair, d, c = specs[i]
        a0, a1 = pair
        for f in _f_values(d, c):
            out[i] = f
            acc[a0] += f
            acc[a1] -= f
            remaining[a0] -= 1
            remaining[a1] -= 1
            ok = True
            for a in (a0, a1):
                if remaining[a] == 0 and acc[a] != target[a]:
                    ok = False
                    break
            if ok:
                dfs(i + 1)
            acc[a0] -= f
            acc[a1] += f
            remaining[a0] += 1
            remaining[a1] += 1
            if found[0]:
                return
        out[i] = None

    dfs(0)
    return out if found[0] else None


# ---------------------------------------------------------------------------
# 由 F_b 构造 op
# ---------------------------------------------------------------------------
def build_ops(specs, f_values) -> List[Op]:
    """由每根键的 (Δo, cap, F) 构造 op 集合。

    n_F = (cap + Δo)/2，n_C = (cap − Δo)/2；F = 2(a + d') − cap，
    其中 a = FORM 中 which=第一端点 的个数，d' = CLEAVE 中 which=第二端点 的个数。
    """
    ops = []
    for (pair, d, cap), f in zip(specs, f_values):
        n_f = (cap + d) // 2
        n_c = (cap - d) // 2
        total = (f + cap) // 2           # a + d'
        a = min(n_f, total)
        d2 = total - a
        if d2 > n_c:
            d2 = n_c
            a = total - d2
        for _ in range(a):
            ops.append(Op(pair, FORM, pair[0]))
        for _ in range(n_f - a):
            ops.append(Op(pair, FORM, pair[1]))
        for _ in range(d2):
            ops.append(Op(pair, CLEAVE, pair[1]))
        for _ in range(n_c - d2):
            ops.append(Op(pair, CLEAVE, pair[0]))
    return ops


# ---------------------------------------------------------------------------
# ③ 定顺序
# ---------------------------------------------------------------------------
def _atom_event_counts(ops):
    """每个原子收到的 ΔE 事件（±2）计数。"""
    ups = collections.defaultdict(int)
    downs = collections.defaultdict(int)
    for op in ops:
        t = op.target
        if op.kind == FORM:
            ups[t] += 1
        else:
            downs[t] += 1
    return ups, downs


def _e_bounds(g: C.Graph, atom: str) -> Tuple[int, Optional[int]]:
    a = g.atoms[atom]
    if a.elem not in MAIN_GROUP_VALENCE:
        return (0, None)
    return (0, 8 if a.elem in SECOND_PERIOD else None)


def count_atom_orders(g: C.Graph, atom: str, n_up: int, n_down: int) -> int:
    """该原子的 ΔE 事件保持 E 在范围内的排列数（DP）。"""
    if n_up == 0 and n_down == 0:
        return 1
    lo, hi = _e_bounds(g, atom)
    if hi is None and lo == 0:
        return math.factorial(n_up + n_down)
    e0 = electron_count(g, atom)
    dp = collections.defaultdict(int)
    dp[(0, 0)] = 1
    for _ in range(n_up + n_down):
        nxt = collections.defaultdict(int)
        for (u, d), ways in dp.items():
            e = e0 + 2 * (u - d)
            if u < n_up and e + 2 <= (hi if hi is not None else 1 << 30):
                nxt[(u + 1, d)] += ways
            if d < n_down and e - 2 >= lo:
                nxt[(u, d + 1)] += ways
        dp = nxt
    return dp.get((n_up, n_down), 0)


def count_orders(g: C.Graph, ops) -> int:
    """合法序列化顺序数（闭式）。

    #顺序 = (∏_a #该原子合法序数) × k! / (∏_a k_a!)
    """
    ups, downs = _atom_event_counts(ops)
    prod = 1
    k_total = 0
    denom = 1
    for atom in set(ups) | set(downs):
        nu, nd = ups.get(atom, 0), downs.get(atom, 0)
        ka = nu + nd
        if ka == 0:
            continue
        prod *= count_atom_orders(g, atom, nu, nd)
        k_total += ka
        denom *= math.factorial(ka)
    if k_total == 0:
        return 1
    return prod * math.factorial(k_total) // denom


def _atom_ok(elem: str, e: int, bsum: int) -> bool:
    """单原子合法性（四条，v0.5 补齐）。

    1. 金属（不在 MAIN_GROUP_VALENCE）：无约束
    2. E 为偶数          —— 闭壳层，无未成对电子
    3. 第二周期 E ≤ 8     —— 无 d 轨道
    4. **E ≥ 2·Bsum**    —— 孤对数 2lp = E − 2·Bsum 不能为负
       （v0.5 补：这条以前漏了，导致「键级和 5、FC +1 的碳」E=8 通过检查，
        但孤对数是 −1，物理上不可能，RDKit 也拒）
    """
    if elem not in MAIN_GROUP_VALENCE:
        return True
    if e % 2 != 0:
        return False
    if elem in SECOND_PERIOD and e > 8:
        return False
    if e < 2 * bsum:
        return False
    return True


def _atom_state(g: C.Graph, key: str, idx=None):
    """返回 (E, Bsum)；金属返回 None（不跟踪）。"""
    a = g.atoms[key]
    if a.elem not in MAIN_GROUP_VALENCE:
        return None
    bsum = (idx[1][key] if idx is not None
            else g.bond_sum(key)) + a.n_h
    v = MAIN_GROUP_VALENCE[a.elem]
    return (v + bsum - a.charge, bsum)


def _apply_to_state(st, g, op):
    """把一个 op 的效果更新到原子状态表。

    键级变化影响**两个**端点的 Bsum；只有 target 的 E 变（which 端 ΔE=0）。
    两者都要检查 `E ≥ 2·Bsum`——which 端虽然 E 不变，但 Bsum 变了，
    所以「没有孤对的原子不能给出孤对」这条约束对 which 端同样成立。
    """
    delta_b = 1 if op.kind == FORM else -1
    for atom in (op.which, op.other):
        s = st.get(atom)
        if s is None:
            continue
        e, bsum = s
        if atom == op.target:
            e += op.delta_e()
        st[atom] = (e, bsum + delta_b)


def _state_ok(st, g, op) -> bool:
    """应用 op 之后两个端点是否都合法（不改 st）。"""
    delta_b = 1 if op.kind == FORM else -1
    for atom in (op.which, op.other):
        s = st.get(atom)
        if s is None:
            continue
        e, bsum = s
        if atom == op.target:
            e += op.delta_e()
        if not _atom_ok(g.atoms[atom].elem, e, bsum + delta_b):
            return False
    return True


def build_canonical_order(g: C.Graph, ops: List[Op]) -> List[Op]:
    """规范顺序（§5.4）：全局贪心，同时满足三类硬约束。

    硬约束：
      (a) 原子合法性（`_atom_ok`）：E 偶 / 第二周期 E ≤ 8 / E ≥ 2·Bsum
          —— **两个端点都要查**：键级变化影响两端 Bsum，但只有 target 的 E 变
      (b) 键级约束：每根键的键级必须留在 {0, 1, 2, 3}
          —— 瞬态键必须 FORM 先于同键的 CLEAVE

    平局打破：尾→头（先 CLEAVE 后 FORM），再按 op 索引。
    """
    if not ops:
        return []
    remaining = list(ops)
    idx = graph_index(g)
    st = {a: _atom_state(g, a, idx) for a in g.atoms}
    order_now = {op.bond: g.bonds.get(op.bond, 0) for op in ops}
    out = []
    while remaining:
        cands = []
        for op in remaining:
            if not _state_ok(st, g, op):
                continue
            no = order_now[op.bond] + (1 if op.kind == FORM else -1)
            if no < 0 or no > 3:
                continue
            cands.append(op)
        if not cands:
            return None                    # 约束冲突，无合法顺序
        cands.sort(key=lambda o: (0 if o.kind == CLEAVE else 1, o.key()))
        pick = cands[0]
        out.append(pick)
        remaining.remove(pick)
        _apply_to_state(st, g, pick)
        order_now[pick.bond] += 1 if pick.kind == FORM else -1
    return out


def path_valid(g: C.Graph, ops) -> bool:
    """按给定顺序逐步应用，全程原子合法且键级 ∈ {0,1,2,3}。"""
    idx = graph_index(g)
    st = {a: _atom_state(g, a, idx) for a in g.atoms}
    order_now = {}
    for op in ops:
        if not _state_ok(st, g, op):
            return False
        _apply_to_state(st, g, op)
        o = order_now.get(op.bond, g.bonds.get(op.bond, 0))
        no = o + (1 if op.kind == FORM else -1)
        if no < 0 or no > 3:
            return False
        order_now[op.bond] = no
    return True


def e_valid(g: C.Graph, ops) -> bool:
    """只查 E（保留给「尾→头拓扑序」这类不保证键级合法的对照用）。"""
    e_now = {a: electron_count(g, a) for a in g.atoms
             if a in MAIN_GROUP_VALENCE}
    for op in ops:
        t = op.target
        if t not in e_now:
            continue
        e_now[t] += op.delta_e()
        lo, hi = _e_bounds(g, t)
        if e_now[t] < lo or (hi is not None and e_now[t] > hi):
            return False
    return True


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def _decompose(g0: C.Graph, g1: C.Graph, extra=(), transient=0, n_cand=0
               ) -> Optional[OpSequence]:
    specs = bond_specs(g0, g1, extra)
    dchg = charge_changes(g0, g1)
    n_which = count_flow_solutions(specs, dchg)
    if n_which == 0:
        return None
    f_values = first_flow_solution(specs, dchg)
    if f_values is None:
        return None
    ops = build_ops(specs, f_values)
    n_orders = count_orders(g0, ops)
    ordered = build_canonical_order(g0, ops)
    if ordered is None:
        return None                       # 约束冲突，无合法顺序
    return OpSequence(ordered, n_which, n_orders, has_cycle(specs),
                      path_valid(g0, ordered), transient, n_cand)


def union_components(g0: C.Graph, g1: C.Graph):
    """并集图（g_t 的键 ∪ g_{t+1} 的键）的连通分量。返回 {atom: comp_id}。"""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in (g0, g1):
        for (i, j) in g.bonds:
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[ra] = rb
    for k in g0.atoms:
        find(k)
    return {k: find(k) for k in g0.atoms}


def _bfs_path(adj, src, dst):
    """已存在键网络上的最短路径（节点列表）；不连通返回 None。"""
    if src == dst:
        return [src]
    prev = {src: None}
    queue = collections.deque([src])
    while queue:
        u = queue.popleft()
        for v in sorted(adj.get(u, ())):
            if v in prev:
                continue
            prev[v] = u
            if v == dst:
                path = [v]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            queue.append(v)
    return None


def _metal_transient_candidates(g0: C.Graph, g1: C.Graph):
    """第一层：含金属的**新 σ 键**（金属-配体配位）。

    金属配位是可逆的，瞬态配位键是真实中间体（例：膦配位到 Pd）。
    """
    specs0 = bond_specs(g0, g1)
    endpoints = sorted({a for pair, _d, _c in specs0 for a in pair})

    def is_metal(k):
        return g0.atoms[k].elem not in MAIN_GROUP_VALENCE

    out = []
    for i in range(len(endpoints)):
        for j in range(i + 1, len(endpoints)):
            a, b = endpoints[i], endpoints[j]
            if is_metal(a) or is_metal(b):
                out.append(tuple(sorted((a, b))))
    return sorted(out)


def _path_transient_candidates(g0: C.Graph, g1: C.Graph):
    """第二层：沿**已存在键**的路径（π 体系共轭传递电子）。

    不造新 σ 键——电荷沿分子已有的键网络（π 体系）传递。
    返回 [(端点对, 路径上的键元组)]，按路径长度升序。
    """
    existing = set(g0.bonds) | set(g1.bonds)
    adj = collections.defaultdict(set)
    for (i, j) in existing:
        adj[i].add(j)
        adj[j].add(i)
    specs0 = bond_specs(g0, g1)
    endpoints = sorted({a for pair, _d, _c in specs0 for a in pair})

    out = []
    for i in range(len(endpoints)):
        for j in range(i + 1, len(endpoints)):
            a, b = endpoints[i], endpoints[j]
            path = _bfs_path(adj, a, b)
            if path is None or len(path) < 2:
                continue
            bonds = tuple(tuple(sorted((x, y))) for x, y in zip(path, path[1:]))
            out.append((len(bonds), a, b, bonds))
    out.sort()
    return [(a, b, bonds) for _n, a, b, bonds in out]


def decompose_all(g0: C.Graph, g1: C.Graph, max_candidates: int = 200,
                  transient_cap: int = 2, max_solutions: int = 8,
                  allow_transient: bool = True) -> List[OpSequence]:
    """返回所有合法的 op 序列（最小分解成功时只有 1 个）。

    最小分解失败时走两层瞬态兜底（v0.6，用户 2026-12-13 纠正）：

    **第一层：含金属的新 σ 键**（金属-配体配位）
      金属配位可逆，瞬态配位键是真实中间体。例：膦配位到 Pd 再解离。
      实测救回 61 步。

    **第二层：沿已存在键的路径**（π 体系共轭传递电子）
      **不造新 σ 键**——电荷沿分子已有的键网络传递。
      实测救回 5 步（主族，op 数 14–18）。

    曾经试过「主族也造新 σ 键」：能解，但物理上不合理（把 π 共轭完成的
    事情用一根凭空出现的 σ 键代替），已废弃。
    """
    seq = _decompose(g0, g1)
    if seq is not None:
        return [seq]
    if not allow_transient:
        return []

    out = []
    n_cand = 0

    # 第一层：金属配位新 σ 键
    for pair in _metal_transient_candidates(g0, g1):
        n_cand += 1
        if n_cand > max_candidates:
            return out
        s = _decompose(g0, g1, extra=((pair, transient_cap),),
                       transient=1, n_cand=n_cand)
        if s is not None and s.e_ok:
            s.transient_pair = pair
            out.append(s)
            if len(out) >= max_solutions:
                return out

    # 第二层：沿已存在键的路径
    for a, b, bonds in _path_transient_candidates(g0, g1):
        n_cand += 1
        if n_cand > max_candidates:
            return out
        extra = tuple((bd, transient_cap) for bd in bonds)
        s = _decompose(g0, g1, extra=extra, transient=len(bonds), n_cand=n_cand)
        if s is not None and s.e_ok:
            s.transient_pair = (a, b)
            out.append(s)
            if len(out) >= max_solutions:
                return out
    return out


def decompose(g0: C.Graph, g1: C.Graph, max_candidates: int = 200,
              transient_cap: int = 2,
              allow_transient: bool = True) -> Optional[OpSequence]:
    """分解 g0 → g1 的 Δ。返回规范目标（`decompose_all` 的第一个）。"""
    sols = decompose_all(g0, g1, max_candidates, transient_cap, 1,
                         allow_transient)
    return sols[0] if sols else None


def apply_ops(g: C.Graph, ops: List[Op]) -> C.Graph:
    """按给定顺序应用 op，返回最终图（不做合法性检查）。"""
    atoms = dict(g.atoms)
    bonds = dict(g.bonds)
    for op in ops:
        pair = op.bond
        o = bonds.get(pair, 0)
        new_o = o + 1 if op.kind == FORM else o - 1
        if new_o == 0:
            bonds.pop(pair, None)
        else:
            bonds[pair] = new_o
        d = 1 if op.kind == FORM else -1
        for key, delta in ((op.which, d), (op.other, -d)):
            a = atoms[key]
            atoms[key] = C.Atom(elem=a.elem, charge=a.charge + delta,
                                radicals=a.radicals, n_h=a.n_h,
                                map_id=a.map_id, isotope=a.isotope,
                                chiral=a.chiral)
    return C.Graph(atoms=atoms, bonds=bonds,
                  stereo_bonds=dict(g.stereo_bonds),
                  stereo_atoms=dict(g.stereo_atoms),
                  bond_dirs=dict(g.bond_dirs))

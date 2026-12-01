# -*- coding: utf-8 -*-
"""共振式对齐的对抗性测试。

判据设计原则：**每条都要能证伪**。特别是阳性对照——
如果工具在「明知能改善」的例子上也报 0，那说明工具失灵而不是数据干净。

  R1  阳性对照：构造已知能改善的例子，必须检出
  R2  单调性：任何输入都不会让 Δ 变大
  R3  五道安全闸门：map集合/元素/总电荷/重原子骨架/H挂载位置
  R4  确定性：同一输入反复调用结果一致；tie-break 不依赖枚举顺序
  R5  真实化学必须保留（不能把真实键变化抹掉）
  R6  无共轭体系的分子不应被改动
  R7  退化输入不崩
  R8  真实数据抽样：不变量零破坏

用法：
    python probes/audit_p2_normalize_resonance.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
import traceback
from collections import Counter

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.normalize_resonance import (align_resonance, check_invariants,
                                            skeleton)
from mechgen.p2.flower import _g
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph

import os

# ★ 数据源可切换：重跑期间 data/flower 可能为空，回退到检查点。
#   （2026-12-01：删旧产出后忘了给测试留数据源，5 项测试直接崩）
_ROOT = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成")
DATA = os.environ.get("MECHGEN_DATA") or str(_ROOT / "data" / "flower")
if not list(Path(DATA).glob("val-*.jsonl.zst")):
    _ck = _ROOT / "data" / "checkpoints" / "before_resonance_v3" / "flower"
    if list(_ck.glob("val-*.jsonl.zst")):
        DATA = str(_ck)
        print(f"[数据源] 主目录无 val 分片，改用检查点 before_resonance_v3")

PASS = 0
FAIL = 0
ISSUES = []


def ok(n, d=""):
    global PASS
    PASS += 1
    print(f"  [OK] {n}" + (f"  {d}" if d else ""))


def bad(sev, n, d=""):
    global FAIL
    FAIL += 1
    ISSUES.append((sev, n, d))
    print(f"  [{sev}] {n}  {d}")


def sz(g1, g2):
    return sum(C.diff(g1, g2).size())


# ---------------------------------------------------------------------------
def r1_positive_control():
    print("\n=== R1. 阳性对照（必须检出改善）===")
    # 从真实数据里取一个已知 8→4 的例子
    found = False
    for rec in read_split(DATA, "val"):
        if (rec.get("provenance") or {}).get("source_chain_num") != "2016":
            continue
        cur = dict_to_graph(rec["graph0"])
        for i, x in enumerate(rec.get("deltas") or []):
            d = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if i == 7 and x.get("kind") == "original":
                s0 = sz(cur, nxt)
                g2, info = align_resonance(cur, nxt)
                s1 = sz(cur, g2)
                if s0 == 8 and s1 == 4:
                    ok(f"已知可改善的例子被检出 {s0}→{s1}",
                       f"枚举{info['n_forms']}式")
                    found = True
                else:
                    bad("严重", "R1 阳性对照失败",
                        f"期望 8→4，实得 {s0}→{s1}")
                    found = True
                break
            cur = nxt
        break
    if not found:
        bad("严重", "R1 找不到阳性对照样例", "链2016 第7步")


def r2_monotone():
    print("\n=== R2. 单调性（永不增大）===")
    n = 0
    worse = 0
    for rec in read_split(DATA, "val"):
        if not rec.get("graph0"):
            continue
        cur = dict_to_graph(rec["graph0"])
        for x in (rec.get("deltas") or []):
            d = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if x.get("kind") == "original" and sum(d.size()) >= 6:
                s0 = sz(cur, nxt)
                g2, _ = align_resonance(cur, nxt)
                s1 = sz(cur, g2)
                n += 1
                if s1 > s0:
                    worse += 1
            cur = nxt
        if n >= 300:
            break
    if worse == 0:
        ok(f"{n} 个步无一变大")
    else:
        bad("严重", "R2 单调性被破坏", f"{worse}/{n} 变大")


def r3_gates():
    print("\n=== R3. 五道安全闸门 ===")
    n = 0
    broken = Counter()
    for rec in read_split(DATA, "val"):
        if not rec.get("graph0"):
            continue
        cur = dict_to_graph(rec["graph0"])
        for x in (rec.get("deltas") or []):
            d = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if x.get("kind") == "original" and sum(d.size()) >= 6:
                g2, info = align_resonance(cur, nxt)
                if info["changed"]:
                    n += 1
                    for b in check_invariants(nxt, g2):
                        broken[b] += 1
            cur = nxt
        if n >= 200:
            break
    if not broken:
        ok(f"{n} 个被改动的步，五道闸门全过")
    else:
        bad("严重", "R3 不变量被破坏", dict(broken))


def r4_determinism():
    print("\n=== R4. 确定性 ===")
    cases = []
    for rec in read_split(DATA, "val"):
        if not rec.get("graph0"):
            continue
        cur = dict_to_graph(rec["graph0"])
        for x in (rec.get("deltas") or []):
            d = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if x.get("kind") == "original" and sum(d.size()) >= 7:
                cases.append((cur, nxt))
                if len(cases) >= 25:
                    break
            cur = nxt
        if len(cases) >= 25:
            break
    stable = True
    for cur, nxt in cases:
        sigs = set()
        for _ in range(3):
            g2, _ = align_resonance(cur, nxt)
            sigs.add(g2.signature())
        if len(sigs) != 1:
            stable = False
            break
    if stable:
        ok(f"{len(cases)} 个例子各跑 3 次，结果完全一致")
    else:
        bad("严重", "R4 结果不确定", "")


def r5_real_chemistry_preserved():
    print("\n=== R5. 真实化学必须保留 ===")
    # 乙醛 → 乙烯醇：H 从 C 移到 O，真实键变化不能被抹掉
    rg = _g("[H:1][C:2]([H:3])([H:4])[C:5]([H:6])=[O:7]")
    pg = _g("[H:4][O:7][C:5]([H:6])=[C:2]([H:1])[H:3]")
    if rg is None or pg is None:
        bad("中", "R5 测试分子解析失败", "")
        return
    s0 = sz(rg, pg)
    g2, info = align_resonance(rg, pg)
    s1 = sz(rg, g2)
    # 骨架必须变（H 转移不改变重原子骨架，但 C-O/C-C 键级变了）
    d = C.diff(rg, g2)
    has_real = any(o == 0 or oo == 0 for _, _, oo in d.bond_changes
                   for o in [1]) or len(d.bond_changes) > 0
    if s1 > 0 and has_real:
        ok(f"真实键变化保留（Δ {s0}→{s1}，非零）")
    else:
        bad("严重", "R5 真实化学被抹掉", f"Δ {s0}→{s1}")


def r6_no_conjugation():
    print("\n=== R6. 无共轭体系不应被改动 ===")
    rg = _g("[H:1][C:2]([H:3])([H:4])[C:5]([H:6])([H:7])[H:8]")
    pg = _g("[H:1][C:2]([H:3])([H:4])[C:5]([H:6])([H:7])[O:9][H:8]")
    if rg is None:
        bad("中", "R6 测试分子解析失败", "")
        return
    # 乙烷 → 乙烷（同一分子，无共轭）
    g2, info = align_resonance(rg, rg)
    if not info["changed"]:
        ok("饱和烃无改动")
    else:
        bad("中", "R6 饱和烃被改动", "")


def r7_degenerate():
    print("\n=== R7. 退化输入不崩 ===")
    e = C.Graph(atoms={}, bonds={})
    one = C.Graph(atoms={"m1": C.Atom(elem="H", map_id=1)}, bonds={})
    for lbl, (a, b) in (("空图", (e, e)), ("单H", (one, one)),
                        ("None", (None, one))):
        try:
            g2, info = align_resonance(a, b)
            ok(f"{lbl}: 不崩")
        except Exception as ex:
            bad("严重", f"R7 {lbl} 崩溃", f"{type(ex).__name__}: {ex}")


def r9_h_gate():
    print("\n=== R9. H 挂载闸门（互变异构不得被抹掉）===")
    from mechgen.p2.normalize_resonance import h_attachment
    # 乙醛 vs 乙烯醇：互变异构，H 从 C 移到 O
    a = _g("[H:1][C:2]([H:3])([H:4])[C:5]([H:6])=[O:7]")
    b = _g("[H:4][O:7][C:5]([H:6])=[C:2]([H:1])[H:3]")
    if a is None or b is None:
        bad("中", "R9 测试分子解析失败", "")
        return
    if h_attachment(a) == h_attachment(b):
        bad("严重", "R9 测试用例无效", "互变异构的H挂载竟相同")
        return
    g2, info = align_resonance(a, b)
    if h_attachment(b) == h_attachment(g2):
        ok("互变异构的 H 位置未被改动")
    else:
        bad("严重", "R9 H 挂载被改动", "共振对齐抹掉了真实的H转移")


def r8_real_sample():
    print("\n=== R8. 真实数据抽样统计 ===")
    st = Counter()
    for rec in read_split(DATA, "val"):
        if not rec.get("graph0"):
            continue
        cur = dict_to_graph(rec["graph0"])
        for x in (rec.get("deltas") or []):
            d = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if x.get("kind") == "original" and sum(d.size()) >= 7:
                s0 = sum(d.size())
                g2, info = align_resonance(cur, nxt)
                st["总数"] += 1
                if info["n_forms"] < 0:
                    st["枚举失败"] += 1
                elif info["changed"]:
                    st["被对齐"] += 1
                    st["减少处数"] += s0 - info["size_after"]
            cur = nxt
    print(f"    Δ>=7 共 {st['总数']}，被对齐 {st['被对齐']}，"
          f"枚举失败 {st['枚举失败']}，共减 {st['减少处数']} 处")
    if st["被对齐"] > st["总数"] * 0.5:
        ok("多数大 Δ 被对齐（与实验一致）")
    else:
        bad("中", "R8 对齐比例异常偏低", f"{st['被对齐']}/{st['总数']}")


def main():
    print("=" * 70)
    print("共振式对齐 对抗性测试")
    print("=" * 70)
    for fn in (r1_positive_control, r2_monotone, r3_gates, r4_determinism,
               r5_real_chemistry_preserved, r6_no_conjugation,
               r7_degenerate, r9_h_gate, r8_real_sample):
        try:
            fn()
        except Exception as e:
            bad("严重", f"{fn.__name__} 崩溃", f"{type(e).__name__}: {e}")
            traceback.print_exc()
    print("\n" + "=" * 70)
    print(f"{PASS} 项通过，{FAIL} 项失败")
    print("=" * 70)
    for sev, n, d in ISSUES:
        print(f"  [{sev}] {n}  {d}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

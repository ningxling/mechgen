# -*- coding: utf-8 -*-
"""H 等价类归一化的对抗性测试。

核心问题（用户 2026-12-01）：
  「同一重原子上的 H 看成一类，这样就不会遇到 H 置换带来的 Δ 膨胀了吧」

必须验证的不只是「膨胀消失」，还有**不能把真实变化抹掉**：

  N1  CH3 → CH3（H 编号打乱）      → Δ 应为 0
  N2  CH3 → CH2                    → 恰好 1 个 H 移除，不多不少
  N3  H 在重原子之间真实转移        → **必须保留**，不能被抹掉
  N4  四条正确性不变量              → 分子/挂载/总数/重原子标号 都不变
  N5  幂等                          → 归一化两次结果相同
  N6  多个重原子同时打乱            → 全部消除
  N7  H 数量增加（真实加成）        → 如实记录
  N8  退化输入（无 H / 空图）       → 不崩

用法：
    python probes/audit_p2_normalize_h.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechgen.core as C
from mechgen.p2.flower import _g
from mechgen.p2.normalize_h import (align_h_labels, check_invariants,
                                    h_by_heavy)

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


def sz(d):
    n = d.size()
    return n[0] + n[1]


def relabel_h(g, mapping):
    """测试辅助：手动把 H 标号打乱。"""
    from mechgen.p2.normalize_h import _rename
    return _rename(g, mapping)


# ---------------------------------------------------------------------------
def n1_permutation_eliminated():
    print("\n=== N1. H 标号被替换成新编号 → 膨胀应消除 ===")
    # 乙烷，两端甲基各 3 个 H，全部显式编号
    rg = _g("[H:4][C:1]([H:5])([H:6])[C:2]([H:7])([H:8])[H:9]")
    if rg is None:
        bad("中", "N1 解析失败", "")
        return
    # ★ 关键区分（2026-12-01 实测）：
    #   纯置换（同一重原子内标号互换）→ diff 按键集合比较，Δ 本来就是 0
    #   标号替换（引入 rg 里没有的新编号）→ 才是真正的膨胀来源
    #   这里测后者。
    pg = relabel_h(rg, {"m4": "m20"})
    d_before = C.diff(rg, pg)
    pg2, rl = align_h_labels(rg, pg)
    d_after = C.diff(rg, pg2)

    if sz(d_before) > 0:
        ok(f"归一化前确实有虚假变化 ({sz(d_before)} 处)")
    else:
        bad("中", "N1 前置条件不成立（打乱未产生变化）", "")

    if sz(d_after) == 0:
        ok("归一化后 Δ = 0（膨胀完全消除）")
    else:
        bad("严重", "N1 归一化后仍有变化", f"{sz(d_after)} 处: {d_after}")


def n2_real_removal_preserved():
    print("\n=== N2. CH3→CH2 真实的 1 个 H 移除要保留 ===")
    rg = _g("[H:4][C:1]([H:5])([H:6])[C:2]([H:7])([H:8])[H:9]")
    pg = _g("[H:4][C:1]([H:5])([H:6])[C:2]([H:7])([H:8])")   # 少一个 H
    if rg is None or pg is None:
        bad("中", "N2 解析失败", "")
        return
    pg2, rl = align_h_labels(rg, pg)
    d = C.diff(rg, pg2)
    nrem = len(d.removed_atoms)
    if nrem == 1:
        ok(f"恰好 1 个 H 移除（总变化 {sz(d)} 处）")
    else:
        bad("严重", "N2 移除数不对", f"{nrem} 个, Δ={sz(d)}")


def n3_real_transfer_preserved():
    print("\n=== N3. H 在重原子间真实转移必须保留 ===")
    # 乙醛 → 乙烯醇：H 从 C1 移到 O3，两侧价态都合法
    rg = _g("[H:4][C:1]([H:5])([H:6])[C:2]([H:7])=[O:3]")
    pg = _g("[C:1]([H:5])([H:6])=[C:2]([H:7])[O:3][H:4]")
    if rg is None or pg is None:
        bad("中", "N3 解析失败", "")
        return
    # m4 从 C1 移到 C2 —— 标号仍在 pg 中，不该被复用抹掉
    pg2, rl = align_h_labels(rg, pg)
    if "m4" in rl:
        bad("严重", "N3 真实转移的 H 被错误重标号", str(rl))
    else:
        ok("真实转移的 H 标号未被动（m4 保留）")

    d = C.diff(rg, pg2)
    # 应该看到 m4 的键从 C1 换到 C2
    moved = [(i, j, o) for (i, j, o) in d.bond_changes
             if "m4" in (i, j)]
    if moved:
        ok(f"转移如实记录（{len(moved)} 处涉及 m4 的键变化）")
    else:
        bad("严重", "N3 真实转移被抹掉了", str(d.bond_changes))


def n4_invariants():
    print("\n=== N4. 四条正确性不变量 ===")
    cases = [
        ("乙烷标号替换", "[H:4][C:1]([H:5])([H:6])[C:2]([H:7])([H:8])[H:9]",
         {"m4": "m20", "m7": "m21"}),
        ("乙醇标号替换", "[H:5][C:1]([H:6])([H:7])[C:2]([H:8])([H:9])[O:3][H:4]",
         {"m5": "m20"}),
    ]
    for name, smi, mp in cases:
        rg = _g(smi)
        if rg is None:
            bad("中", f"N4 {name} 解析失败", "")
            continue
        pg = relabel_h(rg, mp)
        pg2, rl = align_h_labels(rg, pg)
        probs = check_invariants(rg, pg, pg2)
        if not probs:
            ok(f"{name}: 分子/挂载/总数/重原子标号 全部不变")
        else:
            bad("严重", f"N4 {name} 不变量被破坏", "; ".join(probs))


def n5_idempotent():
    print("\n=== N5. 幂等 ===")
    rg = _g("[H:4][C:1]([H:5])([H:6])[C:2]([H:7])([H:8])[H:9]")
    if rg is None:
        bad("中", "N5 解析失败", "")
        return
    pg = relabel_h(rg, {"m4": "m20"})
    p1, _ = align_h_labels(rg, pg)
    p2, rl2 = align_h_labels(rg, p1)
    if p1.signature() == p2.signature() and not rl2:
        ok("第二次归一化无改动（幂等）")
    else:
        bad("中", "N5 不幂等", f"第二次仍改了 {len(rl2)} 个")


def n6_multi_heavy():
    print("\n=== N6. 多个重原子同时被替换标号 ===")
    rg = _g("[H:4][C:1]([H:5])([H:6])[C:2]([H:7])([H:8])[H:9]")
    if rg is None:
        bad("中", "N6 解析失败", "")
        return
    pg = relabel_h(rg, {"m4": "m20", "m7": "m21"})
    before = sz(C.diff(rg, pg))
    pg2, _ = align_h_labels(rg, pg)
    after = sz(C.diff(rg, pg2))
    if before > 0 and after == 0:
        ok(f"两端同时替换全部消除 ({before} → {after})")
    else:
        bad("严重", "N6 多原子替换未完全消除", f"{before} → {after}")


def n7_real_addition():
    print("\n=== N7. H 真实增加要如实记录 ===")
    # 乙烯 → 乙基（C1 从 2 个 H 变 3 个 H，另一碳保持）
    rg = _g("[H:4][C:1]([H:5])=[C:2]([H:7])[H:8]")
    pg = _g("[H:4][C:1]([H:5])([H:10])[C:2]([H:7])([H:8])[H:11]")
    if rg is None or pg is None:
        bad("中", "N7 解析失败", "")
        return
    pg2, rl = align_h_labels(rg, pg)
    d = C.diff(rg, pg2)
    if len(d.added_atoms) == 2:
        ok(f"如实记录 2 个 H 新增（加氢反应），总变化 {sz(d)}")
    else:
        bad("严重", "N7 新增数不对", f"{len(d.added_atoms)}")


def n8_degenerate():
    print("\n=== N8. 退化输入不崩 ===")
    cases = [
        ("空图", C.Graph(atoms={}, bonds={})),
        ("无 H", C.Graph(atoms={"m1": C.Atom("C", 0, 0, 0, 1)}, bonds={})),
        ("单 H", C.Graph(atoms={"m1": C.Atom("H", 0, 0, 0, 1)}, bonds={})),
    ]
    for name, g in cases:
        try:
            g2, rl = align_h_labels(g, g)
            probs = check_invariants(g, g, g2)
            if not probs:
                ok(f"{name}: 无改动、无崩溃")
            else:
                bad("中", f"N8 {name} 不变量问题", "; ".join(probs))
        except Exception as e:
            bad("严重", f"N8 {name} 崩溃", f"{type(e).__name__}: {e}")


def main():
    print("=" * 70)
    print("H 等价类归一化 对抗性测试")
    print("=" * 70)
    for fn in (n1_permutation_eliminated, n2_real_removal_preserved,
               n3_real_transfer_preserved, n4_invariants, n5_idempotent,
               n6_multi_heavy, n7_real_addition, n8_degenerate):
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

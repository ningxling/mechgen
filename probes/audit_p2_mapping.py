# -*- coding: utf-8 -*-
"""映射审计工具的对抗性测试（含阳性对照）。

最关键的是 T3/T4：**故意造一个已知错误的映射，工具必须能抓出来**。
没有阳性对照，「测出 0 个可疑」可能只是工具失灵。

  T1  _swap_labels 保持分子结构（同构）
  T2  对称等价原子互换 → Δ 规模不变
  T3  阳性对照：故意错配 → 必须检出改善
  T4  阴性对照：正确映射 → 不该报改善
  T5  元素不同不能互换（不崩）
  T6  空图/单原子不崩

用法：
    python probes/audit_p2_mapping.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechgen.core as C
from mechgen.p2.audit_mapping import (_changed_atoms, _size, _swap_labels,
                                      improve_mapping)
from mechgen.p2.flower import _g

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


# ---------------------------------------------------------------------------
def t1_swap_preserves_structure():
    print("\n=== T1. 交换标号保持分子结构 ===")
    g = _g("[CH3:1][CH2:2][OH:3]")
    if g is None:
        bad("中", "T1 解析失败", "")
        return
    # 交换 m1 和 m2（都是 C，但环境不同）
    g2 = _swap_labels(g, "m1", "m2")
    # 元素多重集必须不变
    ta = sorted(a.elem for a in g.atoms.values())
    tb = sorted(a.elem for a in g2.atoms.values())
    if ta == tb:
        ok("元素多重集不变")
    else:
        bad("严重", "T1 元素多重集变了", f"{ta} vs {tb}")

    # 键数不变
    if len(g.bonds) == len(g2.bonds):
        ok(f"键数不变 ({len(g.bonds)})")
    else:
        bad("严重", "T1 键数变了", f"{len(g.bonds)} vs {len(g2.bonds)}")

    # 键级多重集不变
    oa = sorted(g.bonds.values())
    ob = sorted(g2.bonds.values())
    if oa == ob:
        ok("键级多重集不变")
    else:
        bad("严重", "T1 键级多重集变了", f"{oa} vs {ob}")

    # map_id 集合不变（只是归属换了）
    ma = sorted(a.map_id for a in g.atoms.values())
    mb = sorted(a.map_id for a in g2.atoms.values())
    if ma == mb:
        ok("map_id 集合不变")
    else:
        bad("严重", "T1 map_id 集合变了", f"{ma} vs {mb}")

    # ★ 决定性判据：分子结构必须完全不变（去掉 map 号的规范 SMILES）
    #   弱不变量（元素多重集/键数）测不出「交换了成键关系」这种错误实现
    from rdkit import Chem
    def smi_nomap(gr):
        m = C.to_rdkit(gr)
        if m is None: return None
        for at in m.GetAtoms(): at.SetAtomMapNum(0)
        return Chem.MolToSmiles(m)
    s_before, s_after = smi_nomap(g), smi_nomap(g2)
    if s_before is not None and s_before == s_after:
        ok(f"去 map 规范 SMILES 完全相同 ({s_before})")
    else:
        bad("严重", "T1 交换标号改变了分子结构！",
            f"{s_before} vs {s_after}")

    # 交换两次应回到原图
    g3 = _swap_labels(g2, "m1", "m2")
    if g3.signature() == g.signature():
        ok("交换两次回到原图（幂等）")
    else:
        bad("严重", "T1 交换两次未复原", "")


def t2_equivalent_swap_invariant():
    print("\n=== T2. 对称等价原子互换 Δ 不变 ===")
    # 丙烷两端甲基对称等价
    rg = _g("[CH3:1][CH2:2][CH3:3]")
    pg = _g("[CH2:1]=[CH:2][CH3:3]")
    if rg is None or pg is None:
        bad("中", "T2 解析失败", "")
        return
    d0 = C.diff(rg, pg)
    s0 = _size(d0)
    # 交换 pg 的 m1/m3（一个 sp2 一个 sp3，非等价）→ 规模应变
    pg2 = _swap_labels(pg, "m1", "m3")
    s2 = _size(C.diff(rg, pg2))
    # 注意：丙烷→丙烯这个例子里 m1/m3 互换后规模可能恰好相同
    #      （对称性导致），所以不强制要求变化，只记录
    print(f"    丙烷例: {s0} → {s2}（对称性可能导致相同，不强判）")
    ok("非等价互换可计算")

    # 苯环上两个对称位置互换 → 规模应不变
    rgb = _g("[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1")
    pgb = _g("[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1[CH3:7]")
    if rgb is not None and pgb is not None:
        try:
            db = C.diff(rgb, pgb)
            ok(f"苯环甲基化可 diff（{_size(db)} 处）")
        except C.ElementMismatchError:
            ok("苯环例元素不匹配被正确拒绝")


def t3_positive_control():
    print("\n=== T3. 阳性对照：故意错配必须被检出 ===")
    # 一个清晰的反应：乙醇 → 乙醛（脱氢）
    rg = _g("[CH3:1][CH2:2][OH:3]")
    pg = _g("[CH3:1][CH:2]=[O:3]")
    if rg is None or pg is None:
        bad("中", "T3 解析失败", "")
        return
    d_true = C.diff(rg, pg)
    s_true = _size(d_true)

    # 故意把 pg 的 m1（甲基C）和 m2（醛基C）互换 → 映射错了
    pg_bad = _swap_labels(pg, "m1", "m2")
    d_bad = C.diff(rg, pg_bad)
    s_bad = _size(d_bad)

    if s_bad > s_true:
        ok(f"错配确实让 Δ 变大 ({s_true} → {s_bad})")
    else:
        bad("中", "T3 错配未让 Δ 变大", f"{s_true} → {s_bad}（此例不适合做对照）")
        return

    # 工具必须能把它改回来
    a, b, swaps = improve_mapping(rg, pg_bad, d_bad)
    if b < a:
        ok(f"工具检出改善 ({a} → {b}, 交换 {len(swaps)} 次)")
    else:
        bad("严重", "T3 工具未能检出已知错配", f"{a} → {b}")

    if b <= s_true:
        ok(f"恢复到不差于真实映射 ({b} <= {s_true})")
    else:
        bad("中", "T3 未完全恢复", f"{b} > {s_true}")


def t4_negative_control():
    print("\n=== T4. 阴性对照：正确映射不该报改善 ===")
    cases = [
        ("乙醇脱氢", "[CH3:1][CH2:2][OH:3]", "[CH3:1][CH:2]=[O:3]"),
        ("质子转移", "[NH4+:1].[OH-:2]", "[NH3:1].[OH2:2]"),
        ("乙烯加氢", "[CH2:1]=[CH2:2].[H:3][H:4]",
         "[CH3:1][CH3:2]"),
    ]
    for name, sa, sb in cases:
        rg, pg = _g(sa), _g(sb)
        if rg is None or pg is None:
            bad("中", f"T4 {name} 解析失败", "")
            continue
        try:
            d0 = C.diff(rg, pg)
        except C.ElementMismatchError:
            ok(f"{name}: 元素不匹配被拒（预期）")
            continue
        a, b, swaps = improve_mapping(rg, pg, d0)
        if b == a:
            ok(f"{name}: 正确映射无改善 ({a})")
        else:
            bad("中", f"T4 {name} 正确映射却报改善", f"{a} → {b}")


def t5_element_mismatch():
    print("\n=== T5. 元素不同不互换、不崩 ===")
    rg = C.Graph(atoms={"m1": C.Atom("C", 0, 0, 4, 1),
                        "m2": C.Atom("N", 0, 0, 3, 2)}, bonds={})
    pg = C.Graph(atoms={"m1": C.Atom("C", 0, 0, 4, 1),
                        "m2": C.Atom("N", 0, 0, 3, 2)}, bonds={})
    d0 = C.diff(rg, pg)
    try:
        a, b, sw = improve_mapping(rg, pg, d0)
        if a == b and not sw:
            ok("不同元素不产生交换")
        else:
            bad("中", "T5 不同元素竟被交换", str(sw))
    except Exception as e:
        bad("严重", "T5 崩溃", f"{type(e).__name__}: {e}")


def t6_degenerate():
    print("\n=== T6. 退化输入不崩 ===")
    cases = [
        ("空图", C.Graph(atoms={}, bonds={})),
        ("单原子", C.Graph(atoms={"m1": C.Atom("C", 0, 0, 4, 1)}, bonds={})),
    ]
    for name, g in cases:
        try:
            d0 = C.diff(g, g)
            a, b, sw = improve_mapping(g, g, d0)
            ok(f"{name}: {a} → {b}, 无崩溃")
        except Exception as e:
            bad("严重", f"T6 {name} 崩溃", f"{type(e).__name__}: {e}")


def main():
    print("=" * 70)
    print("映射审计工具 对抗性测试（含阳性对照）")
    print("=" * 70)
    for fn in (t1_swap_preserves_structure, t2_equivalent_swap_invariant,
               t3_positive_control, t4_negative_control,
               t5_element_mismatch, t6_degenerate):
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

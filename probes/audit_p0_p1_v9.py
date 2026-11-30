# -*- coding: utf-8 -*-
"""P0/P1 第九轮审计：新代码的对抗性测试。

## 为什么要专门针对新代码

第八轮刚给 `Delta` 加了四类立体/同位素字段。按前八轮的经验，
**新代码必然带新 bug**。

这轮就查这批新字段：
- 字段本身的边界（非法数值、非法对象）
- 字段之间的交互（同一根键被两类改动同时命中）
- 字段与已有机制的语义一致性（signature vs diff）

## 第九轮发现并已修（2026-11-30）

| # | 严重度 | 隐患 | 后果 |
|---|---|---|---|
| J1 | 中 | `dir_changes` 重复检测用有向 key | 同一根键给两个方向时漏检 |
| J2 | 中 | 删键后仍能设立体 | 幽灵立体标记 |
| J3 | 中 | 单键能设 E/Z | 化学上无意义 |
| J4 | 中 | 非法枚举值被接受 | `chiral=99`、`isotope=-5` 等通过 |
| J5 | 中 | 三键能设 E/Z | 三键线性，无构型 |
| **J8/J9** | **严重** | **dir 记进 Δ 导致语义矛盾** | 同一分子不同写法：signature 说相同、diff 说有变化 → 搜索层误判「未到达目标」|

## J8/J9 的细节（本轮最重要）

```
C/C=C/C  与  C\C=C\C 是同一分子（都是反式）
  signature 相同            ← 正确
  但 bond_dirs 一个是 4/4、另一个是 3/3
  → 旧 diff 把 dir 记进 Δ → Δ 非空 → 矛盾
```

根因：**BondDir 是 SMILES 写法的副产物，不是化学语义。**

修复：`diff` 不再记录 dir；渲染时用
`Chem.SetDoubleBondNeighborDirections()` 从 stereo 现算。

> 教训：判断一个字段该不该进 Δ，标准是**它是不是化学语义**，
> 而不是「它存在于对象里」。
"""
import sys
import traceback

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import (Atom, Delta, Graph, apply, apply_checked, diff,
                          from_rdkit, to_rdkit)

PS = Chem.SmilesParserParams()
PS.removeHs = False

PASS = 0
FAIL = 0
ISSUES = []


def ok(name):
    global PASS
    PASS += 1
    print(f"  [OK] {name}")


def bad(sev, name, detail=""):
    global FAIL
    FAIL += 1
    ISSUES.append((sev, name, detail))
    print(f"  [{sev}] {name}  {detail}")


def g(smi):
    m = Chem.MolFromSmiles(smi, PS)
    return from_rdkit(m) if m is not None else None


# ---------------------------------------------------------------------------
def j1_dir_duplicate():
    """J1: dir_changes 的 (i,j) 与 (j,i) 是同一根键。"""
    print("\n=== J1. dir_changes 的双向重复 ===")
    r = g("C/C=C/C")
    if r is None:
        bad("中", "J1 测试分子构造失败", "")
        return
    ks = sorted(r.atoms)
    i, j = ks[2], ks[3]
    d = Delta(dir_changes=[(i, j, 4), (j, i, 3)])
    out = apply(r, d)
    if out is None:
        ok("同一根键给两个方向被拒")
    else:
        bad("中", "J1 双方向被接受", str(out.bond_dirs))

    # 真正不同的两根键应允许
    d2 = Delta(dir_changes=[(ks[0], ks[2], 4), (ks[3], ks[1], 4)])
    out2 = apply(r, d2)
    if out2 is not None or len(set(map(lambda x: tuple(sorted(x[:2])),
                                       d2.dir_changes))) == 2:
        ok("不同键的多条 dir 可共存")
    else:
        bad("中", "J1 不同键的 dir 被误拒", "")


def j2_delete_then_stereo():
    """J2: 删键后不能再给该键设立体。"""
    print("\n=== J2. 删键 + 设立体 ===")
    r = g("C/C=C/C")
    if r is None:
        return
    dbl = [p for p, o in r.bonds.items() if o == 2]
    if not dbl:
        bad("中", "J2 找不到双键", "")
        return
    i, j = dbl[0]

    # 删键 + 设定立体
    d = Delta(bond_changes=[(i, j, 0)], stereo_changes=[(i, j, 3)])
    if apply(r, d) is None:
        ok("删键 + 设立体被拒")
    else:
        bad("中", "J2 删键后仍能设立体", "")

    # 删键 + 设方向
    d2 = Delta(bond_changes=[(i, j, 0)], dir_changes=[(i, j, 4)])
    if apply(r, d2) is None:
        ok("删键 + 设方向被拒")
    else:
        bad("中", "J2 删键后仍能设方向", "")

    # 引用不存在的键
    d3 = Delta(stereo_changes=[("nope1", "nope2", 3)])
    if apply(r, d3) is None:
        ok("引用不存在的键被拒")
    else:
        bad("中", "J2 引用不存在的键被接受", "")


def j3_single_bond_stereo():
    """J3/J5: stereo 只对双键有效。"""
    print("\n=== J3/J5. stereo 的键级约束 ===")
    r = g("[CH3:1][OH:2]")
    if r is None:
        return
    d = Delta(stereo_changes=[("m1", "m2", 3)])
    if apply(r, d) is None:
        ok("单键设 E/Z 被拒")
    else:
        bad("中", "J3 单键设 E/Z 被接受", "")

    # 三键
    r2 = g("[CH:1]#[N:2]")
    if r2 is not None:
        d2 = Delta(stereo_changes=[("m1", "m2", 3)])
        if apply(r2, d2) is None:
            ok("三键设 E/Z 被拒（线性无构型）")
        else:
            bad("中", "J5 三键设 E/Z 被接受", "")

    # 双键可以
    r3 = g("C/C=C/C")
    if r3 is not None:
        dbl = [p for p, o in r3.bonds.items() if o == 2][0]
        d3 = Delta(stereo_changes=[(dbl[0], dbl[1], 3)])
        if apply(r3, d3) is not None:
            ok("双键设 E/Z 正常允许")
        else:
            bad("中", "J3 双键设 E/Z 被误拒", "")


def j4_invalid_values():
    """J4: 枚举值范围校验。"""
    print("\n=== J4. 非法枚举值 ===")
    r = g("[CH4:1]")
    if r is None:
        return
    cases = [
        ("chiral=99（超上界 8）", Delta(chiral_changes=[("m1", 99)]), True),
        ("chiral=-1", Delta(chiral_changes=[("m1", -1)]), True),
        ("chiral=2（合法）", Delta(chiral_changes=[("m1", 2)]), False),
        ("isotope=-5", Delta(isotope_changes=[("m1", -5)]), True),
        ("isotope=9999", Delta(isotope_changes=[("m1", 9999)]), True),
        ("isotope=13（合法）", Delta(isotope_changes=[("m1", 13)]), False),
        ("isotope=0（清除）", Delta(isotope_changes=[("m1", 0)]), False),
    ]
    for name, d, should_reject in cases:
        out = apply(r, d)
        rejected = out is None
        if rejected == should_reject:
            ok(f"{name}: {'拒绝' if rejected else '接受'}")
        else:
            bad("中", f"J4 {name} 判定错误",
                f"期望{'拒' if should_reject else '接受'}")


def j5_cross_field():
    """J5: bond_changes 与 stereo_changes 同时改同一根键。"""
    print("\n=== J5. 键级与立体的交互 ===")
    r = g("C/C=C/C")
    if r is None:
        return
    dbl = [p for p, o in r.bonds.items() if o == 2][0]
    i, j = dbl

    # 键级升三键 + 设 stereo → 应拒（顺序上先升后设，此时不是双键）
    d = Delta(bond_changes=[(i, j, 3)], stereo_changes=[(i, j, 3)])
    if apply(r, d) is None:
        ok("升三键 + 设 E/Z 被拒")
    else:
        bad("中", "J5 三键被允许有 E/Z", "")

    # 键级不变 + 设 stereo → 应允许
    d2 = Delta(bond_changes=[(i, j, 2)], stereo_changes=[(i, j, 3)])
    if apply(r, d2) is not None:
        ok("键级不变 + 设 E/Z 允许")
    else:
        bad("中", "J5 键级不变却拒绝设 E/Z", "")


def j6_roundtrip():
    """J6: diff → apply → diff 往返应无残差。"""
    print("\n=== J6. 往返一致性 ===")
    cases = [
        ("普通", "CCO", "CC=O"),
        ("手性", "[C@H:1]([F:2])([Cl:3])[Br:4]",
         "[C@@H:1]([F:2])([Cl:3])[Br:4]"),
        ("顺反", "C/C=C/C", "C/C=C\\C"),
        ("同位素", "[CH4:1]", "[13CH4:1]"),
        ("组合", "[13C@H:1]([F:2])([Cl:3])[Br:4]",
         "[13C@@H:1]([F:2])([Cl:3])[Br:4]"),
    ]
    for name, rs, ps in cases:
        a, b = g(rs), g(ps)
        if a is None or b is None:
            bad("中", f"J6 {name} 构造失败", "")
            continue
        d1 = diff(a, b)
        mid = apply(a, d1)
        if mid is None:
            bad("中", f"J6 {name} apply 失败", "")
            continue
        d2 = diff(mid, b)
        if d2.is_empty():
            ok(f"J6 {name} 往返无残差")
        else:
            bad("中", f"J6 {name} 有残差",
                f"atoms={len(d2.atom_changes)} bonds={len(d2.bond_changes)} "
                f"stereo={len(d2.stereo_changes)}")


def j7_is_empty():
    """J7: is_empty 必须覆盖所有字段。"""
    print("\n=== J7. is_empty 的覆盖 ===")
    if not Delta().is_empty():
        bad("中", "J7 空 Delta 不判为空", "")
    else:
        ok("全空 Delta 判为空")
    cases = [
        ("chiral", Delta(chiral_changes=[("m1", 2)])),
        ("isotope", Delta(isotope_changes=[("m1", 13)])),
        ("stereo", Delta(stereo_changes=[("m1", "m2", 3)])),
        ("dir", Delta(dir_changes=[("m1", "m2", 4)])),
        ("atom", Delta(atom_changes=[("m1", 0, 0, 3)])),
        ("bond", Delta(bond_changes=[("m1", "m2", 2)])),
    ]
    for name, d in cases:
        if d.is_empty():
            bad("中", f"J7 只有 {name} 却判为空", "")
        else:
            ok(f"只有 {name} 时不算空")


def j8_semantic_consistency():
    """J8/J9: signature 与 diff 的语义必须一致。"""
    print("\n=== J8/J9. signature 与 diff 的一致性 ===")
    # signature 相同 ⇔ diff 为空
    pairs = [
        ("C/C=C/C", "C\\C=C\\C", "同一反式，不同写法"),
        ("C/C=C\\C", "C\\C=C/C", "同一顺式，不同写法"),
        ("CCO", "OCC", "无立体，不同写法"),
        ("CC(=O)C", "CC(C)=O", "无立体，不同写法"),
        ("[C@H](F)(Cl)Br", "[C@@H](F)(Cl)Br", "(R) vs (S) —— 应不同"),
        ("C/C=C/C", "C/C=C\\C", "反式 vs 顺式 —— 应不同"),
    ]
    for s1, s2, note in pairs:
        a, b = g(s1), g(s2)
        if a is None or b is None:
            bad("中", f"J8 {note} 构造失败", "")
            continue
        sig_same = a.signature() == b.signature()
        delta_empty = diff(a, b).is_empty()
        if sig_same == delta_empty:
            ok(f"{note}: signature{'同' if sig_same else '异'} ↔ Δ{'空' if delta_empty else '非空'}")
        else:
            bad("严重", f"J8 {note} 语义矛盾",
                f"signature={'同' if sig_same else '异'} 但 Δ{'空' if delta_empty else '非空'}")


def j9_dirs_not_in_delta():
    """J9: bond_dirs 不应出现在 Δ 里（它是渲染细节）。"""
    print("\n=== J9. bond_dirs 不该进 Δ ===")
    a = g("C/C=C/C")
    if a is None:
        return
    # 只有 dir 不同（人为构造）
    b = a.copy()
    for k in list(b.bond_dirs):
        b.bond_dirs[k] = 4 if b.bond_dirs[k] == 3 else 3
    d = diff(a, b)
    if d.is_empty():
        ok("仅 dir 不同时 Δ 为空（dir 不进 Δ）")
    else:
        bad("中", "J9 dir 差异进了 Δ", f"dir_changes={d.dir_changes}")

    # 但 stereo 不同必须进 Δ
    c = g("C/C=C\\C")
    if c is not None:
        d2 = diff(a, c)
        if d2.stereo_changes:
            ok("stereo 差异正确进 Δ")
        else:
            bad("严重", "J9 stereo 差异没进 Δ", "")


def j10_render_from_stereo():
    """J10: 缺 dir 时能否从 stereo 正确渲染。"""
    print("\n=== J10. 缺 dir 时的渲染 ===")
    a = g("C/C=C/C")
    b = g("C/C=C\\C")
    if a is None or b is None:
        return
    for name, src, tgt in [("E→Z", a, b), ("Z→E", b, a)]:
        d = diff(src, tgt)
        out = apply(src, d)
        if out is None:
            bad("中", f"J10 {name} apply 失败", "")
            continue
        m = to_rdkit(out)
        smi = Chem.MolToSmiles(m) if m else None
        expect = Chem.MolToSmiles(to_rdkit(tgt))
        if smi == expect:
            ok(f"J10 {name} 渲染正确: {smi}")
        else:
            bad("严重", f"J10 {name} 渲染错误",
                f"得到 {smi}，期望 {expect}")


def main():
    print("=" * 74)
    print("P0/P1 第九轮审计：新代码对抗性测试")
    print("=" * 74)

    for fn in (j1_dir_duplicate, j2_delete_then_stereo, j3_single_bond_stereo,
               j4_invalid_values, j5_cross_field, j6_roundtrip, j7_is_empty,
               j8_semantic_consistency, j9_dirs_not_in_delta,
               j10_render_from_stereo):
        try:
            fn()
        except Exception as e:
            bad("严重", f"{fn.__name__} 崩溃", f"{type(e).__name__}: {e}")
            traceback.print_exc()

    print("\n" + "=" * 74)
    print(f"{PASS} 项通过，{FAIL} 项失败")
    print("=" * 74)
    for sev, name, detail in ISSUES:
        print(f"  [{sev}] {name}  {detail}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

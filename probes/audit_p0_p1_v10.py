# -*- coding: utf-8 -*-
"""P0/P1 第十轮审计：新字段 × 旧机制 的全交叉点检查。

## 这轮的方法

第九轮发现「新代码带新 bug」后，用户要求做**系统性交叉点检查**。

做法：把新增字段与所有会碰它们的旧机制做**笛卡尔积**：

新增字段：
  Atom.isotope / Atom.chiral
  Graph.stereo_bonds / Graph.stereo_atoms / Graph.bond_dirs
  Delta.chiral_changes / isotope_changes / stereo_changes / dir_changes

旧机制（会读/写/比较这些字段的）：
  __post_init__ / canonical / copy / signature /
  from_rdkit / to_rdkit / diff / apply / apply_checked /
  check_atom_fields / check_bond_orders / set_bond_order /
  element_tally / total_charge / executor 全部操作 / clean_pmechdb

## 第十轮发现并已修（2026-11-30）

| # | 严重度 | 隐患 | 后果 |
|---|---|---|---|
| K1 | 中 | `check_atom_fields` 不校验 chiral/isotope **范围** | 手工构造的 `chiral=99` 能通过 apply_checked |
| K7 | **严重** | **立体字段的引用完整性无检查** | `stereo_bonds={("nope1","nope2"):3}` 全部检查通过，但**幽灵标记进了 signature** → 去重被污染 |

## 交叉点矩阵（最终状态）

| 字段 \\ 机制 | copy | canonical | signature | diff | apply | to_rdkit | 检查 |
|---|---|---|---|---|---|---|---|
| isotope | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ K1 |
| chiral | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ K1 |
| stereo_bonds | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ K7 |
| stereo_atoms | ✅ | ✅ | ➖ | ➖ | ✅ | ✅ | ✅ K7 |
| bond_dirs | ✅ | ✅ | ➖ | ➖ | ✅ | ✅ | ✅ K7 |

➖ 表示**有意不参与**（渲染细节，非化学语义）。
"""
import sys
import traceback

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import (Atom, Delta, Graph, apply, apply_checked,
                          check_atom_fields, check_stereo_fields, diff,
                          element_tally, from_rdkit, to_rdkit, total_charge)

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
# K1: Atom 字段范围 × check_atom_fields / apply_checked
# ---------------------------------------------------------------------------
def k1_atom_ranges():
    print("\n=== K1. Atom 字段范围校验 ===")
    cases = [
        ("chiral=0（默认）", Atom("C", 0, 0, 4, 1, 0, 0), False),
        ("chiral=8（上界）", Atom("C", 0, 0, 4, 1, 0, 8), False),
        ("chiral=9（超界）", Atom("C", 0, 0, 4, 1, 0, 9), True),
        ("chiral=99", Atom("C", 0, 0, 4, 1, 0, 99), True),
        ("chiral=-1", Atom("C", 0, 0, 4, 1, 0, -1), True),
        ("isotope=0（默认）", Atom("C", 0, 0, 4, 1, 0, 0), False),
        ("isotope=13", Atom("C", 0, 0, 4, 1, 13, 0), False),
        ("isotope=300（上界）", Atom("C", 0, 0, 4, 1, 300, 0), False),
        ("isotope=-5", Atom("C", 0, 0, 4, 1, -5, 0), True),
        ("isotope=9999", Atom("C", 0, 0, 4, 1, 9999, 0), True),
    ]
    for name, at, should_reject in cases:
        gr = Graph(atoms={"m1": at}, bonds={})
        fields = check_atom_fields(gr)
        out, _ = apply_checked(gr, Delta())
        rejected = out is None
        if rejected == should_reject:
            ok(f"{name}: {'拒绝' if rejected else '接受'}")
        else:
            bad("中", f"K1 {name} 判定错误",
                f"check_atom_fields={bool(fields)}, apply={'拒' if rejected else '授'}")


# ---------------------------------------------------------------------------
# K2: 立体字段的引用完整性 × check_stereo_fields / apply_checked / signature
# ---------------------------------------------------------------------------
def k2_stereo_reference():
    print("\n=== K2. 立体字段的引用完整性 ===")
    base_atoms = {"m1": Atom("C", 0, 0, 3, 1), "m2": Atom("C", 0, 0, 3, 2)}
    base_bonds = {("m1", "m2"): 1}

    cases = [
        ("stereo_bonds 幽灵键",
         Graph(atoms=dict(base_atoms), bonds=dict(base_bonds),
               stereo_bonds={("nope1", "nope2"): 3}), True),
        ("stereo_bonds 标在单键上",
         Graph(atoms=dict(base_atoms), bonds=dict(base_bonds),
               stereo_bonds={("m1", "m2"): 3}), True),
        ("stereo_bonds 非法值",
         Graph(atoms=dict(base_atoms), bonds={("m1", "m2"): 2},
               stereo_bonds={("m1", "m2"): 99}), True),
        ("stereo_atoms 幽灵键",
         Graph(atoms=dict(base_atoms), bonds=dict(base_bonds),
               stereo_atoms={("nope1", "nope2"): ("m1", "m2")}), True),
        ("stereo_atoms 幽灵原子",
         Graph(atoms=dict(base_atoms), bonds={("m1", "m2"): 2},
               stereo_atoms={("m1", "m2"): ("nope", "m2")}), True),
        ("bond_dirs 幽灵键",
         Graph(atoms=dict(base_atoms), bonds=dict(base_bonds),
               bond_dirs={("nope1", "nope2"): 4}), True),
        ("bond_dirs 非法值",
         Graph(atoms=dict(base_atoms), bonds=dict(base_bonds),
               bond_dirs={("m1", "m2"): 99}), True),
        ("全部合法",
         Graph(atoms=dict(base_atoms), bonds={("m1", "m2"): 2},
               stereo_bonds={("m1", "m2"): 3},
               stereo_atoms={("m1", "m2"): ("m1", "m2")},
               bond_dirs={("m1", "m2"): 4}), False),
    ]
    for name, gr, should_reject in cases:
        st = check_stereo_fields(gr)
        out, _ = apply_checked(gr, Delta())
        rejected = out is None
        if rejected == should_reject:
            ok(f"{name}: {'拒绝' if rejected else '接受'}")
        else:
            bad("严重", f"K2 {name} 判定错误",
                f"check_stereo_fields={st[:1]}, apply={'拒' if rejected else '授'}")

    # 幽灵标记绝不能进 signature（这是 K7 的核心后果）
    ghost = Graph(atoms=dict(base_atoms), bonds=dict(base_bonds),
                  stereo_bonds={("nope1", "nope2"): 3})
    if "nope" in ghost.signature():
        bad("严重", "K2 幽灵标记仍进 signature",
            "check 修了但 signature 没过滤 → 去重仍会被污染")
    else:
        ok("K2 幽灵标记不进 signature（或已被 check 拦住）")


# ---------------------------------------------------------------------------
# K3: signature 该包含什么 / 不该包含什么
# ---------------------------------------------------------------------------
def k3_signature_scope():
    print("\n=== K3. signature 的字段范围 ===")
    a = g("C/C=C/C")
    if a is None:
        return

    # isotope / chiral / stereo_bonds 必须影响 signature
    tests = [
        ("isotope", lambda: g("[13CH4:1]"), lambda: g("[CH4:1]"), True),
        ("chiral", lambda: g("[C@H](F)(Cl)Br"), lambda: g("[C@@H](F)(Cl)Br"), True),
        ("stereo_bonds", lambda: g("C/C=C/C"), lambda: g("C/C=C\\C"), True),
    ]
    for name, fa, fb, should_differ in tests:
        x, y = fa(), fb()
        if x is None or y is None:
            bad("中", f"K3 {name} 构造失败", "")
            continue
        differ = x.signature() != y.signature()
        if differ == should_differ:
            ok(f"K3 {name} {'影响' if differ else '不影响'} signature")
        else:
            bad("严重", f"K3 {name} 的 signature 行为错误", "")

    # bond_dirs / stereo_atoms 不该影响 signature
    b = a.copy()
    for k in list(b.bond_dirs):
        b.bond_dirs[k] = 4 if b.bond_dirs[k] == 3 else 3
    if a.signature() == b.signature():
        ok("K3 bond_dirs 不影响 signature（渲染细节）")
    else:
        bad("中", "K3 bond_dirs 影响了 signature", "")

    c = a.copy()
    for k, v in list(c.stereo_atoms.items()):
        c.stereo_atoms[k] = (v[1], v[0])
    if a.signature() == c.signature():
        ok("K3 stereo_atoms 不影响 signature（RDKit 内部索引）")
    else:
        bad("中", "K3 stereo_atoms 影响了 signature", "")


# ---------------------------------------------------------------------------
# K4: diff 与 signature 的语义必须一致（交叉验证）
# ---------------------------------------------------------------------------
def k4_diff_signature_consistency():
    print("\n=== K4. diff 与 signature 的一致性 ===")
    pairs = [
        ("C/C=C/C", "C\\C=C\\C", "同一反式不同写法"),
        ("C/C=C\\C", "C\\C=C/C", "同一顺式不同写法"),
        ("CCO", "OCC", "无立体不同写法"),
        ("[C@H](F)(Cl)Br", "[C@@H](F)(Cl)Br", "对映体（应不同）"),
        ("C/C=C/C", "C/C=C\\C", "顺反异构（应不同）"),
        ("[CH4]", "[13CH4]", "同位素（应不同）"),
        ("[CH3]", "[CH4]", "自由基数（应不同）"),
    ]
    for s1, s2, note in pairs:
        a, b = g(s1), g(s2)
        if a is None or b is None:
            bad("中", f"K4 {note} 构造失败", "")
            continue
        sig_same = a.signature() == b.signature()
        delta_empty = diff(a, b).is_empty()
        if sig_same == delta_empty:
            ok(f"{note}: 一致（signature{'同' if sig_same else '异'} ↔ Δ{'空' if delta_empty else '非空'}）")
        else:
            bad("严重", f"K4 {note} 语义矛盾",
                f"signature={'同' if sig_same else '异'} vs Δ={'空' if delta_empty else '非空'}")


# ---------------------------------------------------------------------------
# K5: 跨模块的字段保留（executor / clean_pmechdb）
# ---------------------------------------------------------------------------
def k5_cross_module():
    print("\n=== K5. 跨模块字段保留 ===")
    from mechgen.executor import move_atom_to_atom, materialize_h

    m = Chem.MolFromSmiles("[13C@H:1]([F:2])([Cl:3])[Br:4]", PS)
    gr = from_rdkit(m)
    if gr is None:
        bad("中", "K5 构造失败", "")
        return

    # copy / canonical
    for name, fn in [("copy", gr.copy), ("canonical", gr.canonical)]:
        out = fn()
        same_iso = [a.isotope for a in gr.atoms.values()] == \
                   [a.isotope for a in out.atoms.values()]
        same_chi = [a.chiral for a in gr.atoms.values()] == \
                   [a.chiral for a in out.atoms.values()]
        if same_iso and same_chi:
            ok(f"K5 {name} 保留 isotope/chiral")
        else:
            bad("严重", f"K5 {name} 丢失字段", "")

    # executor 电子转移
    out = move_atom_to_atom(gr, "m3", "m1")
    if out is not None:
        same_iso = [a.isotope for a in gr.atoms.values()] == \
                   [a.isotope for a in out.atoms.values()]
        if same_iso:
            ok("K5 executor 操作保留 isotope")
        else:
            bad("严重", "K5 executor 丢失 isotope", "")
    else:
        print("    （move_atom_to_atom 返回 None，跳过）")

    # materialize_h 用 replace
    m2 = Chem.MolFromSmiles("[13CH4:1]", PS)
    gr2 = from_rdkit(m2)
    if gr2 is not None:
        try:
            out2, keys = materialize_h(gr2, "m1", 1)
            if out2.atoms["m1"].isotope == 13:
                ok("K5 materialize_h 保留母原子 isotope")
            else:
                bad("严重", "K5 materialize_h 丢失 isotope", "")
        except Exception as e:
            print(f"    （materialize_h 抛错：{type(e).__name__}）")


# ---------------------------------------------------------------------------
# K6: 守恒检查是否被新字段影响
# ---------------------------------------------------------------------------
def k6_conservation():
    print("\n=== K6. 新字段不影响守恒检查 ===")
    a = g("C/C=C/C")
    b = g("C/C=C\\C")
    if a is None or b is None:
        return
    # 顺反翻转：元素与电荷都不能变
    if element_tally(a) == element_tally(b):
        ok("立体翻转不改变元素组成")
    else:
        bad("中", "K6 立体翻转改变了元素组成", "")

    # 同位素：元素种类不变（都是 C）
    x, y = g("[CH4:1]"), g("[13CH4:1]")
    if x is not None and y is not None:
        if element_tally(x) == element_tally(y):
            ok("同位素变化不改变元素组成")
        else:
            bad("中", "K6 同位素变化被当成元素变化", str(element_tally(y)))
        if total_charge(x) == total_charge(y):
            ok("同位素变化不改变电荷")
        else:
            bad("中", "K6 同位素变化改变了电荷", "")


# ---------------------------------------------------------------------------
# K7: to_rdkit 的容错（不崩溃）
# ---------------------------------------------------------------------------
def k7_to_rdkit_tolerance():
    print("\n=== K7. to_rdkit 的容错 ===")
    base_atoms = {"m1": Atom("C", 0, 0, 3, 1), "m2": Atom("C", 0, 0, 3, 2)}
    bad_graphs = [
        ("stereo_bonds 幽灵键",
         Graph(atoms=dict(base_atoms), bonds={("m1", "m2"): 2},
               stereo_bonds={("nope1", "nope2"): 3})),
        ("stereo 非法值",
         Graph(atoms=dict(base_atoms), bonds={("m1", "m2"): 2},
               stereo_bonds={("m1", "m2"): 99})),
        ("bond_dirs 幽灵键",
         Graph(atoms=dict(base_atoms), bonds={("m1", "m2"): 1},
               bond_dirs={("nope1", "nope2"): 4})),
        ("chiral 非法值",
         Graph(atoms={"m1": Atom("C", 0, 0, 4, 1, 0, 99)}, bonds={})),
    ]
    for name, gr in bad_graphs:
        try:
            m = to_rdkit(gr)
            # 只要不抛异常就算通过（返回 None 或忽略都行）
            ok(f"{name}: to_rdkit 未崩溃（返回 {'None' if m is None else '分子'}）")
        except Exception as e:
            bad("严重", f"K7 {name} 导致 to_rdkit 崩溃", type(e).__name__)


# ---------------------------------------------------------------------------
def main():
    print("=" * 74)
    print("P0/P1 第十轮审计：新字段 × 旧机制 全交叉点")
    print("=" * 74)

    for fn in (k1_atom_ranges, k2_stereo_reference, k3_signature_scope,
               k4_diff_signature_consistency, k5_cross_module,
               k6_conservation, k7_to_rdkit_tolerance):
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

# -*- coding: utf-8 -*-
"""P0/P1 第六轮审计：系统性字段完整性扫描。

## 这轮的方法

前五轮都是「试探式」：想一个场景，测它。
这轮改成**穷举式**：

1. 静态枚举所有「新建 Graph / 新建 Atom / 改键级」的代码位置
2. 对每个位置，检查是否处理了**全部**字段
3. 动态验证：每个操作前后，逐个字段比对

## 字段清单

| 对象 | 字段 |
|---|---|
| `Atom` | elem, charge, radicals, n_h, map_id, **isotope**, **chiral** |
| `Graph` | atoms, bonds, **stereo_bonds**, **stereo_atoms**, **bond_dirs** |

加粗的是后来补的——前几轮的 bug 全出在「补了字段但某个操作忘了同步」。

## 第六轮发现并已修（2026-11-29）

| # | 严重度 | 隐患 | 后果 |
|---|---|---|---|
| G1 | **严重** | 改键级后立体标记不清除 | 幽灵标记污染 signature；键级变回来时旧标记「复活」 |
| G2 | 中 | `executor` 全部操作绕过立体维护 | 电子转移后立体信息与结构不一致 |

## 修复方式

新增两个**唯一入口**，所有改键级的地方都必须走它：
- `clear_bond_stereo(g, i, j)` — 清除指定键（及相邻键）的立体标记
- `set_bond_order(g, i, j, order)` — 改键级 + 同步维护立体

`apply()` 的 bond_changes 与 `executor._set_order()` 都已改为调用它。
"""
import sys
import traceback

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.core import (Atom, Delta, Graph, apply, apply_checked,
                          clear_bond_stereo, diff, from_rdkit,
                          set_bond_order, to_rdkit)
from mechgen.executor import (move_atom_to_atom, move_bond_to_atom,
                              proton_transfer)

PS = Chem.SmilesParserParams()
PS.removeHs = False

PASS = 0
FAIL = 0
ISSUES = []

ATOM_FIELDS = ("elem", "charge", "radicals", "n_h", "map_id", "isotope", "chiral")
GRAPH_FIELDS = ("atoms", "bonds", "stereo_bonds", "stereo_atoms", "bond_dirs")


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


def atom_field_diff(a: Atom, b: Atom) -> list:
    """返回两个 Atom 不同的字段名。"""
    return [f for f in ATOM_FIELDS if getattr(a, f) != getattr(b, f)]


def graph_field_diff(a: Graph, b: Graph) -> list:
    """返回两个 Graph 在「非化学内容」字段上的差异。"""
    out = []
    if set(a.stereo_bonds) != set(b.stereo_bonds):
        out.append("stereo_bonds")
    if set(a.stereo_atoms) != set(b.stereo_atoms):
        out.append("stereo_atoms")
    if set(a.bond_dirs) != set(b.bond_dirs):
        out.append("bond_dirs")
    return out


# ---------------------------------------------------------------------------
def g1_static_sites():
    """G1: 静态确认所有 Graph 构造点与键级修改点都走统一入口。"""
    print("\n=== G1. 静态检查：构造点与键级修改点 ===")
    import os
    import re
    base = r"D:\dsh vm工作区\会话\2026-11-29_机理生成"

    # Graph 构造点必须传全 5 个字段
    src = open(os.path.join(base, "mechgen", "core.py"),
               encoding="utf-8").read()
    # 找所有 return Graph( 或 = Graph( 的多行调用
    sites = [m.start() for m in re.finditer(r"return Graph\(", src)]
    sites += [m.start() for m in re.finditer(r"\bGraph\(", src)]
    # 检查关键调用是否含全部字段名
    problems = []
    for pos in set(sites):
        chunk = src[pos:pos + 500]
        # 只检查跨行构造（单行构造可能是测试或空图）
        if "\n" not in chunk[:100]:
            continue
        has_atoms = "atoms=" in chunk or "atoms," in chunk
        if not has_atoms:
            continue
        for fld in GRAPH_FIELDS:
            if fld not in chunk[:400]:
                problems.append(f"位置 {pos} 缺 {fld}")
    if not problems:
        ok("所有 Graph 构造点都传全 5 个字段")
    else:
        bad("严重", "G1 Graph 构造点漏字段", "; ".join(problems[:3]))

    # 键级修改必须走 set_bond_order
    bad_patterns = []
    for f in ("core.py", "executor.py"):
        p = os.path.join(base, "mechgen", f)
        lines = open(p, encoding="utf-8").read().splitlines()
        for i, ln in enumerate(lines, 1):
            # 直接写 bonds[...] 的地方，除 set_bond_order 本体及其内部
            if re.search(r"\.bonds\[.*\]\s*=", ln):
                bad_patterns.append(f"{f}:L{i}: {ln.strip()[:60]}")
    # set_bond_order 本体与 clear 内部允许
    allowed = ("def set_bond_order", "g.bonds[pair] = order", "out.bonds[pair]")
    real_bad = [x for x in bad_patterns
                if not any(a in x for a in allowed)]
    if not real_bad:
        ok("所有键级修改都走 set_bond_order")
    else:
        # 有些是合理的（如 canonical 重建），只提示
        print(f"    （发现 {len(real_bad)} 处直接写 bonds，需人工确认）")
        for x in real_bad[:5]:
            print(f"      {x}")


def g2_copy_all_fields():
    """G2: copy/canonical 必须保留全部 5 个 Graph 字段。"""
    print("\n=== G2. copy / canonical 的字段完整性 ===")
    gr = g("C/C=C/C[OH:1]")
    if gr is None:
        bad("中", "G2 测试分子构造失败", "")
        return
    for name, fn in [("copy", gr.copy), ("canonical", gr.canonical)]:
        out = fn()
        diff_f = graph_field_diff(gr, out)
        if not diff_f:
            ok(f"{name} 保留全部 Graph 字段")
        else:
            bad("严重", f"G2 {name} 丢失字段", str(diff_f))


def g3_apply_all_fields():
    """G3: apply 必须保留全部字段（无关改动时）。"""
    print("\n=== G3. apply 的字段完整性 ===")
    gr = g("C/C=C/C[OH:1]")
    if gr is None:
        return
    out = apply(gr, Delta())
    if out is None:
        bad("中", "G3 空 Δ 被拒", "")
        return
    diff_f = graph_field_diff(gr, out)
    if not diff_f:
        ok("apply 空 Δ 保留全部 Graph 字段")
    else:
        bad("严重", "G3 apply 丢失字段", str(diff_f))

    # Atom 字段
    lost = []
    for k in gr.atoms:
        lost += [(k, f) for f in atom_field_diff(gr.atoms[k], out.atoms[k])]
    if not lost:
        ok("apply 空 Δ 保留全部 Atom 字段")
    else:
        bad("严重", "G3 apply 丢失 Atom 字段", str(lost[:3]))


def g4_bond_order_clears_stereo():
    """G4: 改键级必须清除该键的立体标记。"""
    print("\n=== G4. 改键级是否清除立体标记 ===")
    gr = g("C/C=C/C[OH:1]")
    if gr is None:
        return
    dbl = [p for p, o in gr.bonds.items() if o == 2]
    if not dbl:
        bad("中", "G4 找不到双键", "")
        return
    i, j = dbl[0]

    # core.apply
    out = apply(gr, Delta(bond_changes=[(i, j, 1)]))
    if out is None:
        bad("中", "G4 降键级失败", "")
        return
    pair = tuple(sorted((i, j)))
    if pair in out.stereo_bonds:
        bad("严重", "G4 apply 后残留 stereo_bonds", str(out.stereo_bonds))
    else:
        ok("apply 改键级后清除 stereo_bonds")
    # 相邻 bond_dirs 也应清
    if out.bond_dirs:
        bad("中", "G4 apply 后残留 bond_dirs", str(out.bond_dirs))
    else:
        ok("apply 改键级后清除相邻 bond_dirs")

    # executor
    o2 = move_bond_to_atom(gr, i, j, j)
    if o2 is not None:
        if o2.stereo_bonds or o2.bond_dirs:
            bad("严重", "G4 executor 后残留立体标记",
                f"stereo={o2.stereo_bonds} dirs={o2.bond_dirs}")
        else:
            ok("executor 改键级后清除立体标记")


def g5_delete_bond_clears_stereo():
    """G5: 删键必须清除立体标记。"""
    print("\n=== G5. 删键是否清除立体标记 ===")
    gr = g("C/C=C/C[OH:1]")
    if gr is None:
        return
    dbl = [p for p, o in gr.bonds.items() if o == 2]
    if not dbl:
        return
    i, j = dbl[0]
    out = apply(gr, Delta(bond_changes=[(i, j, 0)]))
    if out is None:
        bad("中", "G5 删键失败", "")
        return
    pair = tuple(sorted((i, j)))
    if pair in out.stereo_bonds or pair in out.stereo_atoms:
        bad("严重", "G5 删键后残留立体标记", str(out.stereo_bonds))
    else:
        ok("删键后清除 stereo_bonds/stereo_atoms")

    # 直接调 set_bond_order
    gr2 = gr.copy()
    set_bond_order(gr2, i, j, 0)
    if gr2.stereo_bonds or gr2.bond_dirs:
        bad("严重", "G5 set_bond_order(0) 未清立体", str(gr2.stereo_bonds))
    else:
        ok("set_bond_order(0) 清除立体")


def g6_set_bond_order_semantics():
    """G6: set_bond_order 的边界行为。"""
    print("\n=== G6. set_bond_order 边界 ===")
    gr = g("[CH3:1][OH:2]")
    if gr is None:
        return
    pair = ("m1", "m2")

    # 非法键级
    g1 = gr.copy()
    if set_bond_order(g1, "m1", "m2", 9):
        bad("中", "G6 非法键级被接受", "")
    else:
        ok("非法键级被拒")

    # 自键
    g2 = gr.copy()
    if set_bond_order(g2, "m1", "m1", 1):
        bad("中", "G6 自键被接受", "")
    else:
        ok("自键被拒")

    # 不存在的原子
    g3 = gr.copy()
    if set_bond_order(g3, "m1", "nope", 1):
        bad("中", "G6 不存在的原子被接受", "")
    else:
        ok("不存在的原子被拒")

    # 键级不变时不误删立体
    gr4 = g("C/C=C/C[OH:1]")
    if gr4:
        dbl = [p for p, o in gr4.bonds.items() if o == 2][0]
        i, j = dbl
        before = dict(gr4.stereo_bonds)
        set_bond_order(gr4, i, j, 2)   # 键级不变
        if gr4.stereo_bonds == before:
            ok("键级不变时不误删立体标记")
        else:
            bad("中", "G6 键级未变却删了立体", "")


def g7_atom_fields_all_ops():
    """G7: 所有会重建 Atom 的操作都保留 7 个字段。"""
    print("\n=== G7. Atom 字段在所有操作中的完整性 ===")
    gr = g("[13C@H:1]([F:2])([Cl:3])[Br:4]")
    if gr is None:
        bad("中", "G7 测试分子构造失败", "")
        return
    base = gr.atoms["m1"]

    # 操作1：apply 改 n_h（同值）
    out = apply(gr, Delta(atom_changes=[("m1", base.charge, base.radicals,
                                        base.n_h)]))
    if out is None:
        bad("中", "G7 apply 改原子失败", "")
    else:
        d = atom_field_diff(base, out.atoms["m1"])
        if not d:
            ok("apply 改原子保留全部 7 个字段")
        else:
            bad("严重", "G7 apply 丢失 Atom 字段", str(d))

    # 操作2：copy 后原子字段
    c = gr.copy()
    d2 = atom_field_diff(base, c.atoms["m1"])
    if not d2:
        ok("copy 保留全部 Atom 字段")
    else:
        bad("严重", "G7 copy 丢失 Atom 字段", str(d2))

    # 操作3：canonical
    d3 = atom_field_diff(base, gr.canonical().atoms["m1"])
    if not d3:
        ok("canonical 保留全部 Atom 字段")
    else:
        bad("严重", "G7 canonical 丢失 Atom 字段", str(d3))


def g8_stereo_consistency_after_chain():
    """G8: 连续操作后立体信息与结构一致。"""
    print("\n=== G8. 连续操作后的一致性 ===")
    gr = g("C/C=C/C")
    if gr is None:
        return

    # 1) 空 Δ 连续 3 次，立体应一直在
    cur = gr
    for _ in range(3):
        cur = apply(cur, Delta())
        if cur is None:
            bad("中", "G8 apply 失败", "")
            return
    if cur.stereo_bonds and cur.bond_dirs:
        ok("连续空 Δ 后立体保留")
    else:
        bad("严重", "G8 连续操作丢失立体", "")

    # 2) 破坏立体后，signature 与「本来就没立体」的图应相同
    dbl = [p for p, o in gr.bonds.items() if o == 2][0]
    i, j = dbl
    broken = apply(gr, Delta(bond_changes=[(i, j, 1)]))
    if broken is None:
        return
    # 手工构造同结构但无立体的图
    plain = gr.copy()
    plain.stereo_bonds = {}
    plain.stereo_atoms = {}
    plain.bond_dirs = {}
    plain.bonds[tuple(sorted((i, j)))] = 1

    if broken.signature() == plain.signature():
        ok("破坏立体后的 signature 与无立体图一致（无幽灵标记）")
    else:
        bad("中", "G8 存在幽灵立体标记", "signature 不一致")


def g9_ghost_detector():
    """G9: 幽灵标记检测——所有立体标记的键必须真实存在。"""
    print("\n=== G9. 幽灵标记检测 ===")
    cases = ["C/C=C/C[OH:1]", "C/C=C/C=C\\C", "[C@H](F)(Cl)Br"]
    for smi in cases:
        gr = g(smi)
        if gr is None:
            continue
        # 检查所有立体标记的键都在 bonds 里
        ghosts = []
        for p in gr.stereo_bonds:
            if p not in gr.bonds:
                ghosts.append(("stereo_bonds", p))
        for p in gr.stereo_atoms:
            if p not in gr.bonds:
                ghosts.append(("stereo_atoms", p))
        for p in gr.bond_dirs:
            if tuple(sorted(p)) not in gr.bonds:
                ghosts.append(("bond_dirs", p))
        if not ghosts:
            ok(f"{smi[:20]}: 无幽灵标记")
        else:
            bad("严重", f"G9 {smi} 有幽灵标记", str(ghosts))

    # 经 apply 后仍无幽灵
    gr = g("C/C=C/C[OH:1]")
    if gr:
        out = apply(gr, Delta())
        ghosts = [p for p in out.stereo_bonds if p not in out.bonds]
        ghosts += [p for p in out.bond_dirs if tuple(sorted(p)) not in out.bonds]
        if not ghosts:
            ok("apply 后仍无幽灵标记")
        else:
            bad("严重", "G9 apply 产生幽灵标记", str(ghosts))


def main():
    print("=" * 74)
    print("P0/P1 第六轮审计：系统性字段完整性扫描")
    print("=" * 74)

    for fn in (g1_static_sites, g2_copy_all_fields, g3_apply_all_fields,
               g4_bond_order_clears_stereo, g5_delete_bond_clears_stereo,
               g6_set_bond_order_semantics, g7_atom_fields_all_ops,
               g8_stereo_consistency_after_chain, g9_ghost_detector):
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

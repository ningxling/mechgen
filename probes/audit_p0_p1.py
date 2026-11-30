# -*- coding: utf-8 -*-
"""P0/P1 对抗性自检：专门找隐患，不是证明它对。

## 设计原则

每条测试都对应一类「静默错误」——不抛异常、但结果错。
静默错误比崩溃危险，因为它会污染下游而不被发现。

## 找什么

S1. map 号重复 → 原子静默丢失？
S2. apply 是否静默忽略它做不到的修改（如改元素）？
S3. Delta 自相矛盾（同一原子既 added 又 change）时行为？
S4. diff 的顺序是否稳定（影响可复现性）？
S5. 1.5 键级进入 check_valence 会怎样？
S6. materialize_h 的 key 冲突？
S7. from_rdkit 往返是否丢失自由基/电荷？
S8. 空图/单原子/超大分子边界？
S9. apply_checked(strict_valence=False) 是否真的跳过价态？
S10. 重复 apply 同一个 Δ 是否可逆？
"""
import itertools
import sys
import traceback

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import (Atom, Delta, Graph, apply, apply_checked,
                          aromatic_rings, check_valence, diff,
                          element_tally, from_rdkit, graph_smiles,
                          to_rdkit, total_charge)
from mechgen.executor import (ExecutorError, materialize_h,
                              proton_transfer, validate_graph)

PS = Chem.SmilesParserParams()
PS.removeHs = False

FOUND = []   # 找到的隐患


def report(sev, name, detail):
    FOUND.append((sev, name, detail))
    print(f"  [{sev}] {name}")
    print(f"        {detail}")


def g(smi):
    m = Chem.MolFromSmiles(smi, PS)
    return from_rdkit(m) if m is not None else None


# ---------------------------------------------------------------------------
def s1_duplicate_map():
    print("\n=== S1. map 号重复 → 原子静默丢失？ ===")
    # 两个原子用同一个 map 号
    smi = "[CH3:1][CH2:1][OH:3]"   # 两个 :1
    m = Chem.MolFromSmiles(smi, PS)
    if m is None:
        print("  SMILES 解析失败，跳过")
        return
    print(f"  RDKit 原子数: {m.GetNumAtoms()}")
    gr = from_rdkit(m)
    if gr is None:
        print("  from_rdkit 返回 None（明确拒绝）")
        return
    print(f"  Graph 原子数: {len(gr.atoms)}")
    if len(gr.atoms) < m.GetNumAtoms():
        report("严重", "S1 map 号重复导致原子静默丢失",
               f"RDKit {m.GetNumAtoms()} 原子 → Graph {len(gr.atoms)} 原子，"
               f"丢失 {m.GetNumAtoms()-len(gr.atoms)} 个，且无报错")


def s2_silent_ignore():
    print("\n=== S2. apply 是否静默忽略它做不到的修改 ===")
    r = g("[CH3:1][OH:2]")
    if r is None:
        return

    # 尝试通过 Delta 改元素（C → N）
    # Delta 的 atom_changes 只带 charge/radicals/n_h，没有 elem 字段
    d = Delta(atom_changes=[("m1", 0, 0, 3)])
    out, prob = apply_checked(r, d)
    print(f"  Delta 结构里没有 elem 字段 → 无法表达改元素（这是设计选择）")

    # 但真正的问题是：如果给了 n_h 但该原子实际是 H 原子呢？
    r2 = g("[H:1][OH:2]")
    if r2:
        d2 = Delta(atom_changes=[("m1", 0, 0, 2)])  # 给 H 原子设 n_h=2
        out2, p2 = apply_checked(r2, d2)
        print(f"  给 H 原子设 n_h：{'拒绝' if out2 is None else '接受'}")
        if out2 is not None:
            # 检查是否真的设进去了
            got = out2.atoms["m1"].n_h
            if got == 2:
                report("严重", "S2 允许 H 原子带 n_h（应拒绝）",
                       f"out.atoms['m1'].n_h = {got}，H 原子不应有隐式 H")

    # 给合法原子设负 n_h
    d3 = Delta(atom_changes=[("m1", 0, 0, -1)])
    out3, p3 = apply_checked(r, d3)
    print(f"  设 n_h=-1：{'拒绝' if out3 is None else '接受'}")
    if out3 is not None and out3.atoms["m1"].n_h < 0:
        report("严重", "S2 允许负 n_h", f"n_h = {out3.atoms['m1'].n_h}")


def s3_contradictory_delta():
    print("\n=== S3. Delta 自相矛盾时的行为 ===")
    r = g("[CH3:1][OH:2]")
    if r is None:
        return

    # 同一个 key 既 added 又 atom_change
    d = Delta(
        added_atoms={"m9": Atom("C", 0, 0, 4, 9)},
        atom_changes=[("m9", 0, 0, 3)],
    )
    out, prob = apply_checked(r, d)
    print(f"  既 added 又 change：{'拒绝' if out is None else '接受'}")
    if out is not None:
        # 检查最终是哪个生效
        print(f"    结果 m9.n_h = {out.atoms.get('m9').n_h if out.atoms.get('m9') else 'N/A'}")
        report("中", "S3 added 与 atom_changes 冲突时不报错",
               "取决于处理顺序，行为不明确")

    # 同一个原子既 removed 又 atom_change
    d2 = Delta(
        removed_atoms=["m1"],
        atom_changes=[("m1", 0, 0, 3)],
    )
    out2, p2 = apply_checked(r, d2)
    print(f"  既 removed 又 change：{'拒绝' if out2 is None else '接受'}")
    if out2 is None:
        print(f"    原因: {p2}")

    # 重复的 atom_changes（同一个 key 两次，不同值）
    d3 = Delta(atom_changes=[("m2", 0, 0, 0), ("m2", 0, 0, 2)])
    out3, p3 = apply_checked(r, d3)
    print(f"  重复 atom_changes：{'拒绝' if out3 is None else '接受'}")
    if out3 is not None:
        print(f"    最终 n_h = {out3.atoms['m2'].n_h}（后一个生效）")
        report("低", "S3 重复 atom_changes 不报错",
               "后者覆盖前者，容易掩盖上游 bug")


def s4_diff_stability():
    print("\n=== S4. diff 的顺序是否稳定 ===")
    r = g("[CH3:1][CH2:2][OH:3]")
    p = g("[CH2:1]=[CH:2][OH2:3]")
    if r is None or p is None:
        return

    orders = set()
    for _ in range(20):
        d = diff(r, p)
        orders.add(tuple((x[0], x[1], x[2]) for x in d.bond_changes))
    print(f"  20 次 diff 产生的 bond_changes 序列数: {len(orders)}")
    if len(orders) > 1:
        report("中", "S4 diff 输出顺序不稳定",
               f"同一输入 20 次产生 {len(orders)} 种顺序（集合迭代顺序）")
    else:
        print("  顺序稳定 ✓")

    # 检查 signature 是否稳定（这个更重要）
    sigs = {r.signature() for _ in range(50)}
    print(f"  50 次 signature 结果数: {len(sigs)}")
    if len(sigs) > 1:
        report("严重", "S4 signature 不稳定", "去重会失效")


def s5_illegal_bond_order():
    print("\n=== S5. 1.5 键级进入各函数会怎样 ===")
    r = g("C1=CC=CC=C1")
    if r is None:
        return
    bad = r.copy()
    pair = list(bad.bonds)[0]
    bad.bonds[pair] = 1.5

    checks = [
        ("check_valence", lambda: check_valence(bad)),
        ("element_tally", lambda: element_tally(bad)),
        ("total_charge", lambda: total_charge(bad)),
        ("signature", lambda: bad.signature()),
        ("to_rdkit", lambda: to_rdkit(bad)),
        ("graph_smiles", lambda: graph_smiles(bad)),
    ]
    for name, fn in checks:
        try:
            r_ = fn()
            status = "未报错"
            if name in ("to_rdkit",):
                status = "返回 None" if r_ is None else "返回分子"
        except Exception as e:
            status = f"抛异常 {type(e).__name__}"
        print(f"  {name:16} → {status}")
        if status == "未报错" and name in ("check_valence", "to_rdkit", "graph_smiles"):
            report("中", f"S5 {name} 对 1.5 键级未报错", status)

    # apply_checked 是否会拦
    d = Delta(bond_changes=[(pair[0], pair[1], 2)])
    out, p = apply_checked(bad, d)
    print(f"  apply_checked 对 1.5 输入的 Δ：{'拒绝' if out is None else '接受'}")
    if out is not None:
        report("严重", "S5 apply_checked 接受了 1.5 键级的图",
               "校验没有拦住非法输入图")


def s6_materialize_conflict():
    print("\n=== S6. materialize_h 的 key 冲突 ===")
    r = g("[NH4+:1]")
    if r is None:
        return
    # 连续 materialize 两次
    a, k1 = materialize_h(r, "m1", 2)
    b, k2 = materialize_h(a, "m1", 2)
    all_keys = set(a.atoms) | set(b.atoms)
    dup = len(k1) + len(k2) - len(set(k1) | set(k2))
    print(f"  第一次生成: {k1}")
    print(f"  第二次生成: {k2}")
    if set(k1) & set(k2):
        report("严重", "S6 materialize_h key 冲突", f"{set(k1) & set(k2)}")
    else:
        print("  无冲突 ✓")

    # 原子 key 本身带点号的情况（会不会撞）
    r2 = Graph(
        atoms={"m1.h0": Atom("C", 0, 0, 3, 1), "m1": Atom("N", 0, 0, 1, 1)},
        bonds={("m1", "m1.h0"): 1},
    )
    try:
        c, k3 = materialize_h(r2, "m1", 1)
        print(f"  与已有 'm1.h0' 冲突时生成: {k3}")
        if k3 and k3[0] == "m1.h0":
            report("严重", "S6 materialize_h 撞上已有 key", f"{k3}")
    except Exception as e:
        print(f"  抛异常: {type(e).__name__}: {e}")


def s7_roundtrip():
    print("\n=== S7. from_rdkit 往返是否保留自由基/电荷 ===")
    cases = [
        ("阴离子", "[CH3-:1]"),
        ("阳离子", "[CH4+:1]"),
        ("自由基", "[CH3:1]"),
        ("双自由基", "[CH2:1]"),
        ("氮烯", "[NH:1]"),
        ("氧负", "[OH-:1]"),
        ("两性离子", "[NH3+:1][CH2-:2]"),
    ]
    for name, smi in cases:
        m = Chem.MolFromSmiles(smi, PS)
        if m is None:
            print(f"  {name:12} 解析失败")
            continue
        gr = from_rdkit(m)
        if gr is None:
            print(f"  {name:12} from_rdkit 失败")
            continue
        back = to_rdkit(gr)
        if back is None:
            print(f"  {name:12} to_rdkit 失败")
            continue
        s1 = Chem.MolToSmiles(m)
        s2 = Chem.MolToSmiles(back)
        ok = s1 == s2
        # 检查自由基数
        rad1 = sum(a.GetNumRadicalElectrons() for a in m.GetAtoms())
        rad2 = sum(a.GetNumRadicalElectrons() for a in back.GetAtoms())
        print(f"  {name:12} {'✓' if ok and rad1 == rad2 else '✗'}  "
              f"{s1} → {s2}  (自由基 {rad1}→{rad2})")
        if not ok:
            report("中", f"S7 {name} 往返不一致", f"{s1} != {s2}")
        if rad1 != rad2:
            report("严重", f"S7 {name} 自由基丢失", f"{rad1}→{rad2}")


def s8_boundaries():
    print("\n=== S8. 边界情况 ===")
    # 空图
    empty = Graph()
    print(f"  空图 signature: {empty.signature()[:40]}...")
    print(f"  空图 element_tally: {element_tally(empty)}")
    print(f"  空图 check_valence: {check_valence(empty)}")
    try:
        d = diff(empty, empty)
        print(f"  空图 diff: 空={d.is_empty()}")
    except Exception as e:
        report("中", "S8 空图 diff 崩溃", str(e))

    # 单原子
    one = Graph({"m1": Atom("C", 0, 0, 4, 1)}, {})
    print(f"  单原子元素: {element_tally(one)}")

    # 超长 key
    long_key = "x" * 1000
    big = Graph({long_key: Atom("C", 0, 0, 4, 0)}, {})
    print(f"  超长 key 可用: {len(big.signature()) > 0}")

    # 自环图（非法）
    loop = Graph({"m1": Atom("C", 0, 0, 4, 1)}, {("m1", "m1"): 1})
    try:
        out, p = apply_checked(loop, Delta())
        print(f"  自环图 apply_checked 空 Δ：{'拒绝' if out is None else '接受'}")
    except Exception as e:
        print(f"  自环图抛异常: {type(e).__name__}")


def s9_strict_valence_flag():
    print("\n=== S9. apply_checked(strict_valence=False) 是否真跳过 ===")
    r = g("[CH3:1][CH2:2][OH:3]")
    if r is None:
        return
    d = Delta(bond_changes=[("m1", "m2", 3)])   # 造三键 → 价态违规
    out_strict, p_strict = apply_checked(r, d, strict_valence=True)
    out_loose, p_loose = apply_checked(r, d, strict_valence=False)
    print(f"  strict=True  : {'拒绝' if out_strict is None else '接受'}")
    print(f"  strict=False : {'拒绝' if out_loose is None else '接受'}")
    if out_strict is not None:
        report("严重", "S9 strict_valence=True 没拦住价态违规", "")
    if out_loose is not None:
        print("  非严格模式确实放行 ✓（符合设计：可产生非法中间态）")
    else:
        detail = " ".join(p_loose)
        if "价态" in detail:
            report("中", "S9 strict=False 仍在查价态", detail)
        else:
            print(f"  非严格模式被别的原因拒: {detail[:60]}")


def s10_reversibility():
    print("\n=== S10. 正向 Δ 与反向 Δ 是否互逆 ===")
    pairs = [
        ("[CH3:1][OH:2]", "[CH3:1][O-:2]"),
        ("[CH2:1]=[O:2]", "[CH2:1][O-:2]"),
        ("[NH3:1]", "[NH2-:1]"),
    ]
    for rs, ps in pairs:
        r, p = g(rs), g(ps)
        if r is None or p is None:
            continue
        # 注意元素守恒：单向改电荷会破坏守恒，用 apply（无校验）
        d_fwd = diff(r, p)
        mid = apply(r, d_fwd)
        if mid is None:
            continue
        d_back = diff(p, r)
        back = apply(mid, d_back)
        ok = back is not None and back.signature() == r.signature()
        print(f"  {rs:20} ↔ {ps:20} {'✓' if ok else '✗'}")
        if not ok:
            report("中", "S10 正反向不互逆", f"{rs} → {ps}")


def main():
    print("=" * 74)
    print("P0/P1 对抗性自检")
    print("=" * 74)

    for fn in (s1_duplicate_map, s2_silent_ignore, s3_contradictory_delta,
               s4_diff_stability, s5_illegal_bond_order, s6_materialize_conflict,
               s7_roundtrip, s8_boundaries, s9_strict_valence_flag,
               s10_reversibility):
        try:
            fn()
        except Exception as e:
            report("严重", f"{fn.__name__} 自身崩溃",
                   f"{type(e).__name__}: {e}")
            traceback.print_exc()

    print("\n" + "=" * 74)
    print(f"发现 {len(FOUND)} 个隐患")
    print("=" * 74)
    if FOUND:
        for sev, name, detail in FOUND:
            print(f"  [{sev}] {name}")
            if detail:
                print(f"        {detail}")
    else:
        print("  未发现问题")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""P1 执行器 v2 自检：含隐患修复的验证。

分组：
  A. 化学正确性（每个动作有已知答案）
  B. 隐患验证（v1 发现的三处隐患必须被修掉）
  C. 属性测试（不变量）
  D. 真实数据（FlowER/PMechDB 抽样）

运行：python mechgen/selftest_p1.py
"""
import itertools
import sys
from pathlib import Path

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mechgen.core import Atom, Graph, check_valence, from_rdkit, graph_smiles
from mechgen.executor import (ArrowSpec, ExecutorError, apply_arrow, apply_step,
                              check_conservation, element_tally,
                              get_transferable_h, materialize_h,
                              move_atom_to_atom, move_atom_to_bond,
                              move_bond_to_atom, move_bond_to_bond,
                              proton_transfer, total_charge,
                              validate_graph)

PS = Chem.SmilesParserParams()
PS.removeHs = False

PASS = 0
FAIL = 0
ISSUES = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK]   {name}")
    else:
        FAIL += 1
        ISSUES.append(f"{name}  {detail}")
        print(f"  [FAIL] {name}  {detail}")


def g(smi):
    m = Chem.MolFromSmiles(smi, PS)
    return from_rdkit(m) if m is not None else None


# ---------------------------------------------------------------------------
def t_chemistry():
    print("\n=== A. 化学正确性 ===")

    # A1 NH3 + BH3
    r = g("[NH3:1].[BH3:2]")
    o = move_atom_to_atom(r, "m1", "m2")
    check("A1 NH3+BH3 成键，N+/B-",
          o is not None and o.atoms["m1"].charge == 1 and o.atoms["m2"].charge == -1)

    # A2 C-Cl 异裂
    r = g("[CH3:2][Cl:1]")
    o = move_bond_to_atom(r, "m2", "m1", "m1")
    check("A2 C-Cl 异裂成 CH3+/Cl-",
          o is not None and o.atoms["m1"].charge == -1
          and o.atoms["m2"].charge == 1 and ("m1", "m2") not in o.bonds)

    # A3 C=O π 打到 O
    r = g("[CH2:1]=[O:2]")
    o = move_bond_to_atom(r, "m1", "m2", "m2")
    check("A3 C=O π→O，C+/O-，键降单键",
          o is not None and o.atoms["m2"].charge == -1
          and o.atoms["m1"].charge == 1 and o.bonds[("m1", "m2")] == 1)

    # A4 π 键移位
    r = g("[CH2:1]=[CH:2][CH3:3]")
    o = move_bond_to_bond(r, "m1", "m2", "m2", "m3")
    check("A4 π 移位，电荷不变",
          o is not None and o.bonds[("m1", "m2")] == 1
          and o.bonds[("m2", "m3")] == 2 and total_charge(o) == total_charge(r))

    # A5 羟醛协同（两条箭头同时）
    r = g("[OH-:1].[CH3:9][CH:2]=[O:3]")
    o = apply_step(r, [ArrowSpec(("m1",), ("m2",), 2),
                       ArrowSpec(("m2", "m3"), ("m3",), 2)])
    check("A5 羟醛加成协同，终态合法",
          o is not None and not check_valence(o)
          and o.atoms["m3"].charge == -1 and o.atoms["m1"].charge == 0)

    # A6 中间态确实非法（协同的必要性）
    mid = apply_arrow(r, ArrowSpec(("m1",), ("m2",), 2))
    check("A6 只做第一步 → 中间态非法（符合预期）",
          mid is not None and bool(check_valence(mid)))

    # A7 质子转移（显式 H）
    r = g("[H:3][N+:1]([H:4])([H:5])[H:6].[N-:2]([H:7])[H:8]")
    o = proton_transfer(r, "m3", "m1", "m2")
    # 注意：bonds 的键是 tuple(sorted(...))，查询必须按同样顺序
    check("A7 质子转移 NH4+→NH2- 得 NH3+NH3",
          o is not None and o.atoms["m1"].charge == 0
          and o.atoms["m2"].charge == 0
          and tuple(sorted(("m3", "m2"))) in o.bonds
          and tuple(sorted(("m3", "m1"))) not in o.bonds)
    if o:
        ok_m, ok_q, _ = check_conservation(r, o)
        check("A7b 守恒", ok_m and ok_q)
        check("A7c 终态价态合法", not check_valence(o), str(check_valence(o)))


def t_hazards():
    print("\n=== B. 隐患修复验证 ===")

    # 隐患1：隐式 H 无法搬运 → 必须明确报错，不能静默 None
    r = g("[NH4+:1].[N-:2]([H])[H]")
    check("B1 [NH4+] 的 H 是隐式计数", r.atoms["m1"].n_h == 4)
    raised = False
    try:
        get_transferable_h(r, "m1")
    except ExecutorError as e:
        raised = True
        check("B1b 报错信息明确（含 materialize_h 提示）",
              "materialize_h" in str(e), str(e))
    check("B1c 隐式 H 时明确抛错而非静默返回", raised)

    # 隐患1修复：materialize_h 后能搬
    r2, new_hs = materialize_h(r, "m1", 1)
    check("B2 materialize_h 拆出 1 个显式 H", len(new_hs) == 1)
    check("B2b 拆出后 n_h 减少", r2.atoms["m1"].n_h == 3)
    check("B2c H 总数不变",
          element_tally(r2).get("H") == element_tally(r).get("H"))
    hk = get_transferable_h(r2, "m1")
    check("B2d 拆出后能取到可搬的 H", hk is not None)
    if hk:
        o = proton_transfer(r2, hk, "m1", "m2")
        check("B2e 拆出后可执行质子转移", o is not None)
        if o:
            ok_m, ok_q, _ = check_conservation(r2, o)
            check("B2f 守恒", ok_m and ok_q)

    # 隐患2：H 计数测试要有检验力
    gr = g("[NH4+:1]")
    m = Chem.MolFromSmiles("[NH4+:1]", PS)
    explicit = sum(1 for a in gr.atoms.values() if a.elem == "H")
    implicit = sum(a.n_h for a in gr.atoms.values() if a.elem != "H")
    tally = element_tally(gr).get("H", 0)
    check("B3 H 计数自洽（显式+隐式=总数）", explicit + implicit == tally)
    # 真正的检验力：与 RDKit 的分子式对比
    from rdkit.Chem import rdMolDescriptors
    formula = rdMolDescriptors.CalcMolFormula(m)
    check("B3b 与 RDKit 分子式一致（H4）", "H4" in formula, formula)

    # 隐患3：1.5 键级必须被 validate_graph 拦下
    gr = g("C1=CC=CC=C1")
    bad = gr.copy()
    pair = list(bad.bonds.keys())[0]
    bad.bonds[pair] = 1.5
    raised = False
    try:
        validate_graph(bad)
    except ExecutorError as e:
        raised = True
        check("B4b 报错信息提到 Kekulé", "Kekul" in str(e), str(e))
    check("B4 1.5 键级被明确拦下", raised)

    # 合法图不报错
    ok = True
    try:
        validate_graph(gr)
    except ExecutorError:
        ok = False
    check("B5 合法图通过校验", ok)


def t_properties():
    print("\n=== C. 属性测试 ===")
    MOLS = ["[NH3:1]", "[BH3:2]", "[OH-:1]", "[CH2:1]=[O:2]",
            "[CH3:2][Cl:1]", "[H:3][N+:1]([H])([H])[H]",
            "[CH2:1]=[CH:2][CH3:3]", "c1ccccc1", "CC(=O)C",
            "[Na+:1].[Cl-:2]"]

    # 纯函数性
    impure = []
    for smi in MOLS:
        gr = g(smi)
        if gr is None:
            continue
        before = gr.signature()
        for a, b in itertools.permutations(list(gr.atoms), 2):
            move_atom_to_atom(gr, a, b)
            move_bond_to_atom(gr, a, b, b)
        if gr.signature() != before:
            impure.append(smi)
    check("C1 执行不修改输入（纯函数）", not impure, str(impure))

    # 守恒
    bad = []
    for smi in MOLS:
        gr = g(smi)
        if gr is None:
            continue
        for a, b in itertools.permutations(list(gr.atoms), 2):
            out = move_atom_to_atom(gr, a, b)
            if out is None:
                continue
            ok_m, ok_q, notes = check_conservation(gr, out)
            if not (ok_m and ok_q):
                bad.append((smi, a, b, notes))
    check("C2 原子→原子 全部守恒", not bad, str(bad[:2]))

    bad2 = []
    for smi in MOLS:
        gr = g(smi)
        if gr is None:
            continue
        for (i, j) in list(gr.bonds):
            for tgt in (i, j):
                out = move_bond_to_atom(gr, i, j, tgt)
                if out is None:
                    continue
                ok_m, ok_q, notes = check_conservation(gr, out)
                if not (ok_m and ok_q):
                    bad2.append((smi, i, j, tgt, notes))
    check("C3 键→原子 全部守恒", not bad2, str(bad2[:2]))

    # 确定性
    nondet = []
    for smi in MOLS:
        gr = g(smi)
        if gr is None:
            continue
        for a, b in itertools.permutations(list(gr.atoms), 2):
            s1 = getattr(move_atom_to_atom(gr, a, b), "signature", lambda: None)()
            s2 = getattr(move_atom_to_atom(gr, a, b), "signature", lambda: None)()
            if s1 != s2:
                nondet.append((smi, a, b))
    check("C4 确定性", not nondet, str(nondet))

    # 健壮性
    gr = g("CC(=O)C")
    crashed = []
    for fn, args in [
        (move_atom_to_atom, (gr, "nope", "m1")),
        (move_atom_to_atom, (gr, "m1", "nope")),
        (move_bond_to_atom, (gr, "m1", "m2", "nope")),
        (move_bond_to_bond, (gr, "m1", "m2", "m3", "m4")),
    ]:
        try:
            fn(*args)
        except Exception as e:
            crashed.append((fn.__name__, type(e).__name__))
    check("C5 非法输入不崩溃", not crashed, str(crashed))
    check("C6 自键被拒", move_atom_to_atom(gr, "m1", "m1") is None)
    check("C7 空图不崩溃", move_atom_to_atom(Graph(), "a", "b") is None)


def t_step():
    print("\n=== D. 一步语义 ===")
    r = g("[OH-:1].[CH3:9][CH:2]=[O:3]")
    a1 = ArrowSpec(("m1",), ("m2",), 2)
    bad_arrow = ArrowSpec(("m1",), ("m99",), 2)
    check("D1 空箭头 = 原图",
          apply_step(r, []).signature() == r.signature())
    check("D2 任一条失败则整步失败", apply_step(r, [a1, bad_arrow]) is None)
    o = apply_step(r, [a1, ArrowSpec(("m2", "m3"), ("m3",), 2)])
    check("D3 协同成功", o is not None)


# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("P1 执行器 v2 自检")
    print("=" * 70)

    t_chemistry()
    t_hazards()
    t_properties()
    t_step()

    print("\n" + "=" * 70)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    if ISSUES:
        print("\n未通过:")
        for i in ISSUES:
            print(f"  · {i}")
    print("=" * 70)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

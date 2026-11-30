# -*- coding: utf-8 -*-
"""深挖隐患：检查属性测试是否真的有检验力，以及 H 处理是否自洽。

怀疑点：
  H1. P4 的 H 计数测试是恒真的（counted 定义上就等于 formula_h + implicit）
  H2. from_rdkit 用 GetTotalNumHs(includeNeighbors=False)，
      当 PS.removeHs=False 时，显式 H 是邻居，那 n_h 应该是 0 吗？
  H3. Graph 里能否出现 1.5 键级（绕过 from_rdkit）？执行器怎么处理？
  H4. to_rdkit 往返后 H 数是否变化
"""
import sys

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import Atom, Graph, from_rdkit, graph_smiles, to_rdkit
from mechgen.executor import (element_tally, move_atom_to_atom,
                              move_bond_to_atom,
                              _set_order, _get_order)

PS = Chem.SmilesParserParams()
PS.removeHs = False


def g(smi):
    m = Chem.MolFromSmiles(smi, PS)
    return from_rdkit(m) if m is not None else None


print("=== H2: 显式 H 与 n_h 的实际关系 ===")
for smi in ["[NH4+:1]", "C[O:1][H:2]", "C[CH3:1]", "[H:1][H:2]"]:
    m = Chem.MolFromSmiles(smi, PS)
    gr = from_rdkit(m)
    if gr is None:
        print(f"  {smi}: from_rdkit 失败")
        continue
    print(f"\n  {smi}")
    print(f"    RDKit 原子数 {m.GetNumAtoms()}, 显式H {sum(1 for a in m.GetAtoms() if a.GetSymbol()=='H')}")
    for k, a in sorted(gr.atoms.items()):
        print(f"    {k}: {a.elem} charge={a.charge:+d} n_h={a.n_h} rad={a.radicals}")
    print(f"    element_tally H = {element_tally(gr).get('H', 0)}")
    print(f"    往返 SMILES = {graph_smiles(gr)}")

print("\n\n=== H1: P4 测试是否恒真 ===")
print("  原测试逻辑:")
print("    counted = element_tally(gr).get('H', 0)")
print("             = 显式H原子数 + 所有重原子的 n_h")
print("    formula_h + implicit = 显式H原子数 + 所有重原子的 n_h")
print("  → 两者定义上相等，**恒真，无检验力**")
print()
print("  检查 element_tally 是否真的这样算:")
gr = g("[NH4+:1]")
if gr:
    n_explicit_h = sum(1 for a in gr.atoms.values() if a.elem == "H")
    n_implicit = sum(a.n_h for a in gr.atoms.values() if a.elem != "H")
    print(f"    NH4+: 显式H={n_explicit_h}, n_h总和={n_implicit}, tally={element_tally(gr).get('H',0)}")
    print(f"    → tally 是否需要等于 4？实际 = {element_tally(gr).get('H',0)}")

print("\n\n=== H3: 能否构造 1.5 键级，执行器如何处理 ===")
gr = g("C1=CC=CC=C1")
if gr:
    # 强行把一根键改成 1.5
    pair = list(gr.bonds.keys())[0]
    bad = gr.copy()
    bad.bonds[pair] = 1.5  # 直接写，绕过 _set_order
    print(f"  强行设置 {pair} 为 1.5")
    print(f"  _get_order = {_get_order(bad, pair[0], pair[1])}")
    out = move_bond_to_atom(bad, pair[0], pair[1], pair[0])
    print(f"  move_bond_to_atom 结果 = {out is not None}")
    if out:
        print(f"    新键级 = {_get_order(out, pair[0], pair[1])}")
        print(f"    ⚠️ 1.5 - 1 = 0.5，_set_order 会拒绝还是静默改造？")
        print(f"    实际: {out.bonds}")
    # 检查 _set_order 对 0.5 的行为
    test = gr.copy()
    ok = _set_order(test, pair[0], pair[1], 0.5)
    print(f"  _set_order(0.5) 返回 = {ok}  ← 应该 False")

print("\n\n=== H4: to_rdkit 往返 H 数 ===")
for smi in ["[NH3:1]", "[CH2-:1]", "c1cc[nH]c1", "[H:3][N+:1]([H])([H])[H]"]:
    m = Chem.MolFromSmiles(smi, PS)
    gr = from_rdkit(m)
    if gr is None:
        continue
    back = to_rdkit(gr)
    if back is None:
        print(f"  {smi}: to_rdkit 失败")
        continue
    h_before = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "H")
    h_after = sum(1 for a in back.GetAtoms() if a.GetSymbol() == "H")
    s1 = Chem.MolToSmiles(m)
    s2 = Chem.MolToSmiles(back)
    print(f"  {smi:34} H: {h_before}→{h_after}  SMILES: {s1} → {s2}  {'✓' if s1==s2 else '✗不一致'}")

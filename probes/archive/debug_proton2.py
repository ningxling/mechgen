# -*- coding: utf-8 -*-
"""调试 v2：确认「质子转移」这一步在当前 orgop 里能否执行。

关键怀疑：orgop 的 FloatMol 只有 base_sum / charge / h_hint / n_radical，
**没有显式的 H 原子**。质子转移需要「H 作为原子被搬走」，
所以这类步骤在现有执行器里根本不可表达。
"""
import sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

V5 = r"D:\dsh vm工作区\chem-toolbox-repo\技能\有机算子求解v5\project"
sys.path.insert(0, V5)

from orgop.core.float_mol import FloatMol
from orgop.core.float_executor import move_atom_electrons, _finalize

r = "[NH4+:1].[NH2-:2]"
p = "[NH3:1].[NH3:2]"
rmol = Chem.MolFromSmiles(r)
pmol = Chem.MolFromSmiles(p)

fm = FloatMol.from_rdkit(rmol)
print("=== FloatMol 内容（这正是问题所在）===")
print("原子数:", fm.n_atoms_heavy, "（只有重原子！）")
for i, a in enumerate(fm.atoms):
    print(f"  idx{i}: map={a.map_num} charge={a.charge} "
          f"rad={a.n_radical} h_hint={a.h_hint}")
print("\n注意：NH4+ 的 4 个 H 完全不在 atoms 里。")
print("质子转移要搬一个 H，但 H 不是对象 —— 搬不了。\n")

print("=== 试试用「纯电荷转移」近似 ===")
# N1 (+1, 4H) 给 N2 (-1, 2H) 一个质子：净效果是 N1 少一个 H 并且电荷 -1
# 即 charge: +1 -> 0 (N1), -1 -> 0 (N2)；同时 H 数 4->3, 2->3
w = FloatMol.from_rdkit(rmol)
ok = move_atom_electrons(w, 0, 1, electrons=2)
print("move_atom_electrons(N1->N2):", ok)
if ok:
    f = _finalize(w, "test")
    print("  执行后:", f.canon_smiles() if f else None)
    print("  期望  :", Chem.MolToSmiles(pmol))
    print("  → 得到的是成键产物，不是质子转移")

# -*- coding: utf-8 -*-
"""调试：为什么 try_reach 全部失败？

挑一个最简单的例子（链 #1 步2：纯质子转移，只改 2 个原子的电荷），
逐步看执行器到底给了什么。
"""
import sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

V5 = r"D:\dsh vm工作区\chem-toolbox-repo\技能\有机算子求解v5\project"
if V5 not in sys.path:
    sys.path.insert(0, V5)

from orgop.core.float_mol import FloatMol

# 链 #1 步2：三乙胺从环 N 上接走质子
# 简化版本：CC[NH+](CC)CC  +  ...N(H)-ring  →  CC[NH+](CC)CC 拿走 H
# 直接构造一个最小案例：NH4+ + NH2- → NH3 + NH3
r = "[NH4+:1].[NH2-:2]"
p = "[NH3:1].[NH3:2]"

rmol = Chem.MolFromSmiles(r)
pmol = Chem.MolFromSmiles(p)
print("R:", Chem.MolToSmiles(rmol))
print("P:", Chem.MolToSmiles(pmol))

fm = FloatMol.from_rdkit(rmol)
print("\nFloatMol 原子:")
for i, a in enumerate(fm.atoms):
    print(f"  idx{i} elem={a.elem} charge={a.charge} rad={a.nrad} h={a.h_hint}")
print("FloatMol 导出:", fm.to_smiles())

# 检查 H 是否被 RDKit 隐式化
print("\nR 各原子 H 数:")
for a in rmol.GetAtoms():
    print(f"  idx{a.GetIdx()} {a.GetSymbol()} map={a.GetAtomMapNum()} "
          f"charge={a.GetFormalCharge()} H={a.GetTotalNumHs()}")

print("\n这就是问题所在：")
print("RDKit 把 [NH4+] 的 4 个 H 全部隐式化，FloatMol 看不到它们，")
print("所以无法执行「质子从一个 N 搬到另一个 N」这个动作。")

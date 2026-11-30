# -*- coding: utf-8 -*-
"""修正：ResonanceMolSupplier 对纯芳香分子只返回 1 个（它给的是共振式，不是 Kekulé 式）。

真正的 Kekulé 枚举要用 Chem.ResonanceMolSupplier 之前先 Kekulize，
或者直接枚举「环内单双键排布」。

更可靠的方法：对芳香环做「环内键级分配枚举」——
把环上的芳香键替换成 1 或 2，检查价态合法，得到所有 Kekulé 式。
"""
from itertools import product

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


def kekule_forms(smi, cap=64):
    """枚举环内键级的单双键分配，返回合法的 Kekulé SMILES 集合"""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    # 环上的键
    ring_bonds = [b for b in mol.GetBonds() if b.IsInRing() and b.GetIsAromatic()]
    n = len(ring_bonds)
    if n == 0:
        return {Chem.MolToSmiles(mol, kekuleSmiles=True)}
    if n > 20:
        return {"TOO_MANY"}

    out = set()
    for combo in product([1, 2], repeat=n):
        m = Chem.RWMol(mol)
        ok = True
        for b, order in zip(ring_bonds, combo):
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bb = m.GetBondBetweenAtoms(i, j)
            bb.SetBondType(Chem.BondType.DOUBLE if order == 2 else Chem.BondType.SINGLE)
        # 清除芳香标记后尝试 sanitize
        for a in m.GetAtoms():
            a.SetIsAromatic(False)
        for b in m.GetBonds():
            b.SetIsAromatic(False)
        mm = m.GetMol()
        try:
            Chem.SanitizeMol(mm)
        except Exception:
            continue
        try:
            s = Chem.MolToSmiles(mm, kekuleSmiles=True)
        except Exception:
            continue
        out.add(s)
        if len(out) >= cap:
            break
    return out


CASES = {
    "苯": "c1ccccc1",
    "吡啶": "c1ccncc1",
    "吡咯": "c1cc[nH]c1",
    "呋喃": "c1ccoc1",
    "噻吩": "c1ccsc1",
    "咪唑": "c1c[nH]cn1",
    "萘": "c1ccc2ccccc2c1",
    "吲哚": "c1ccc2[nH]ccc2c1",
    "喹啉": "c1ccc2ncccc2c1",
}


def main():
    print(f"{'环':<10} {'环上芳香键数':>10} {'合法Kekulé式':>12}  示例")
    print("-" * 78)
    for name, smi in CASES.items():
        mol = Chem.MolFromSmiles(smi)
        nb = sum(1 for b in mol.GetBonds() if b.IsInRing() and b.GetIsAromatic())
        forms = kekule_forms(smi)
        print(f"{name:<10} {nb:>10} {len(forms):>12}  {sorted(forms)[0] if forms else '-'}")

    print("\n解读：")
    print("  式数 = 1 → 无歧义")
    print("  式数 > 1 → 需要记录选了哪个，否则箭头可能指错")


if __name__ == "__main__":
    main()

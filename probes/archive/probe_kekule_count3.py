# -*- coding: utf-8 -*-
"""修正 v3：正确枚举 Kekulé 式。

上一版 v2 有 bug：允许了累积双键（C=C=C），得到 13 个「合法」苯式，
化学上是错的。正确约束：
  - 环内每个原子最多一个双键
  - 每个碳（有 H 或取代基的）在环内恰好一个双键
  - 杂原子按价态约束
"""
from itertools import combinations

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


def kekule_forms(smi, cap=64):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    ring = mol.GetRingInfo().AtomRings()
    if not ring:
        return {Chem.MolToSmiles(mol, kekuleSmiles=True)}
    # 取最大环（简单处理）
    ring = max(ring, key=len)
    n = len(ring)
    ring_set = set(ring)
    bonds = []
    for k in range(n):
        i, j = ring[k], ring[(k + 1) % n]
        b = mol.GetBondBetweenAtoms(i, j)
        if b is None:
            return None
        bonds.append((i, j))

    # 候选双键位置：环上每隔一个，即完美匹配
    # 对偶数环，有 2 种交替；对奇数环，需考虑杂原子
    out = set()
    for start in (0, 1):
        combo = []
        for k in range(start, n, 2):
            combo.append(k)
        if len(combo) * 2 != n:
            continue  # 未覆盖全部
        m = Chem.RWMol(mol)
        ok = True
        for k, (i, j) in enumerate(bonds):
            order = 2 if k in combo else 1
            bb = m.GetBondBetweenAtoms(i, j)
            bb.SetBondType(Chem.BondType.DOUBLE if order == 2 else Chem.BondType.SINGLE)
        for a in m.GetAtoms():
            a.SetIsAromatic(False)
        for b in m.GetBonds():
            b.SetIsAromatic(False)
        mm = m.GetMol()
        try:
            Chem.SanitizeMol(mm)
            s = Chem.MolToSmiles(mm, kekuleSmiles=True)
            out.add(s)
        except Exception:
            continue
    return out if out else {"<无合法Kekulé式>"}


CASES = {
    "苯": "c1ccccc1",
    "吡啶": "c1ccncc1",
    "吡嗪": "c1cnccn1",
    "吡咯": "c1cc[nH]c1",
    "呋喃": "c1ccoc1",
    "噻吩": "c1ccsc1",
    "咪唑": "c1c[nH]cn1",
    "萘": "c1ccc2ccccc2c1",
}


def main():
    print(f"{'环':<10} {'环原子数':>8} {'合法Kekulé式':>12}  示例")
    print("-" * 80)
    for name, smi in CASES.items():
        mol = Chem.MolFromSmiles(smi)
        ring = max(mol.GetRingInfo().AtomRings(), key=len)
        forms = kekule_forms(smi)
        ex = sorted(forms)[0] if forms else "-"
        print(f"{name:<10} {len(ring):>8} {len(forms):>12}  {ex}")

    print("\n说明：此枚举只处理「单个环」，稠环的完整枚举更复杂。")
    print("苯型六元环 → 2 个等价式（这就是需要记录选择的原因）")


if __name__ == "__main__":
    main()

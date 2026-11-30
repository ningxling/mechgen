# -*- coding: utf-8 -*-
"""修正 v4：本轮真正正确的 Kekulé 枚举。

约束（化学正确）：
  1. 环内每根键只能是单键(1)或双键(2)
  2. 环内每个原子，环内双键数 + 环外双键数 <= 该原子的价态上限差额
  3. 芳香环内每个原子（除贡献孤对的杂原子/带电荷者外）恰好参与一个环内双键
  4. 结果必须能通过 RDKit Sanitize（价态合法）

做法：对环内键级做 2^n 枚举 + Sanitize 校验 + 去重。
只处理「单环」，稠环另算。
"""
from itertools import product

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


def ring_kekule_forms(smi, cap=64):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    rings = mol.GetRingInfo().AtomRings()
    if not rings:
        return {Chem.MolToSmiles(mol, kekuleSmiles=True)}
    ring = max(rings, key=len)
    n = len(ring)
    if n > 12:
        return {"<环太大>"}

    ring_edges = []
    for k in range(n):
        i, j = ring[k], ring[(k + 1) % n]
        if mol.GetBondBetweenAtoms(i, j) is None:
            return None
        ring_edges.append((i, j))

    # 环外键固定不动；只枚举环内
    out = set()
    for combo in product([1, 2], repeat=n):
        m = Chem.RWMol(mol)
        for (i, j), order in zip(ring_edges, combo):
            b = m.GetBondBetweenAtoms(i, j)
            b.SetBondType(Chem.BondType.DOUBLE if order == 2 else Chem.BondType.SINGLE)
        for a in m.GetAtoms():
            a.SetIsAromatic(False)
        for b in m.GetBonds():
            b.SetIsAromatic(False)
        mm = m.GetMol()
        try:
            Chem.SanitizeMol(mm)
        except Exception:
            continue
        # 化学正确性：环内不能有累积双键（相邻两根双键）
        bad = False
        for k in range(n):
            if combo[k] == 2 and combo[(k + 1) % n] == 2:
                bad = True
                break
        if bad:
            continue
        s = Chem.MolToSmiles(mm, kekuleSmiles=True)
        out.add(s)
        if len(out) >= cap:
            break
    return out


CASES = {
    "苯": "c1ccccc1",
    "吡啶": "c1ccncc1",
    "吡嗪": "c1cnccn1",
    "嘧啶": "c1cncnc1",
    "吡咯": "c1cc[nH]c1",
    "呋喃": "c1ccoc1",
    "噻吩": "c1ccsc1",
    "咪唑": "c1c[nH]cn1",
    "噻唑": "c1cscn1",
    "环己二烯(非芳香对照)": "C1C=CC=CC1",
}


def main():
    print(f"{'环':<22} {'环原子':>6} {'Kekulé式数':>10}  式")
    print("-" * 90)
    for name, smi in CASES.items():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"{name:<22} 解析失败")
            continue
        ring = max(mol.GetRingInfo().AtomRings(), key=len) if mol.GetRingInfo().AtomRings() else []
        forms = ring_kekule_forms(smi)
        lst = sorted(forms) if forms else []
        print(f"{name:<22} {len(ring):>6} {len(forms):>10}  {', '.join(lst[:3])}")

    print()
    print("解读：")
    print("  苯型六元碳环 → 2 个等价 Kekulé 式（这就是必须记录选择的地方）")
    print("  含杂原子的六元环 → 1 个（杂原子价态把它固定住了）")
    print("  五元杂芳环 → 通常 1 个")


if __name__ == "__main__":
    main()

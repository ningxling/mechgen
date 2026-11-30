# -*- coding: utf-8 -*-
"""每种芳环有几个等价 Kekulé 式？

用户的规则是「只有苯型六元环需要离域式」。
真正决定要不要双表示的，可能是「这个环有几个合法 Kekulé 式」——
多于 1 个就要选择，选择错了箭头就指错。

针对 FlowER 里出现过的环，枚举 Kekulé 式并计数。
"""
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

# 代表性片段（用最小芳香分子测）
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
    "噁唑": "c1cocn1",
    "萘": "c1ccc2ccccc2c1",
    "吲哚": "c1ccc2[nH]ccc2c1",
    "喹啉": "c1ccc2ncccc2c1",
    "苯并噻吩": "c1ccc2sccc2c1",
    "吡啶酮": "O=c1cccc[nH]1",
}


def count_kekule(smi, cap=20):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    try:
        supp = Chem.ResonanceMolSupplier(m, Chem.KEKULE_ALL)
        seen = set()
        for mm in supp:
            key = Chem.MolToSmiles(mm, kekuleSmiles=True)
            seen.add(key)
            if len(seen) >= cap:
                break
        return len(seen), len(m.GetRingInfo().AtomRings())
    except Exception as e:
        return f"ERR:{e}", None


def main():
    print(f"{'环类型':<12} {'SMILES':<24} {'Kekulé式数':>10} {'环数':>5}")
    print("-" * 58)
    for name, smi in CASES.items():
        n, nr = count_kekule(smi)
        print(f"{name:<12} {smi:<24} {str(n):>10} {str(nr):>5}")

    print("\n解读：")
    print("  =1  → 只有一个 Kekulé 式，不存在选择歧义，用 Kekulé 即可")
    print("  >1  → 有多个等价式，必须记录选择或并行枚举")


if __name__ == "__main__":
    main()

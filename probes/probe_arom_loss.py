# -*- coding: utf-8 -*-
"""量化「五元杂芳环不当作芳香」这个决定的实际代价。

问题：如果把吡咯/呋喃/噻吩/咪唑当作普通环（非芳香），会丢掉什么？

具体测：在这些环上，到底有多少步真正「改变了环的芳香性」——
即 R 里是芳香的，P 里对应环不再芳香（或反之）。
只有这类步，不识别芳香才会丢失信息。
"""
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
NLINES = 60000
MAX_STEPS = 3000


def ring_signature(mol, ring):
    """用原子 map 号集合标识一个环（跨分子比对用）"""
    maps = [mol.GetAtomWithIdx(i).GetAtomMapNum() for i in ring]
    if not all(maps):
        return None
    return tuple(sorted(maps))


def classify(mol, ring):
    elems = [mol.GetAtomWithIdx(i).GetSymbol() for i in ring]
    n = len(ring)
    if n == 5 and any(e != "C" for e in elems):
        return "五元杂芳环"
    if n == 6 and all(e == "C" for e in elems):
        return "六元碳环"
    if n == 6 and any(e != "C" for e in elems):
        return "六元杂环"
    return None


def main():
    z = zipfile.ZipFile(FLOWER)
    groups = defaultdict(list)
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= NLINES:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    z.close()

    stat = Counter()
    steps = 0
    examples = []

    for num, chain in list(groups.items()):
        if steps >= MAX_STEPS:
            break
        for st in chain:
            if ">>" not in st:
                continue
            rs, ps = st.split(">>", 1)
            rmol = Chem.MolFromSmiles(rs)
            pmol = Chem.MolFromSmiles(ps)
            if rmol is None or pmol is None:
                continue
            steps += 1

            # R 侧的环，按 map 签名索引
            r_rings = {}
            for ring in rmol.GetRingInfo().AtomRings():
                sig = ring_signature(rmol, ring)
                if sig:
                    r_rings[sig] = (ring, rmol)

            p_rings = {}
            for ring in pmol.GetRingInfo().AtomRings():
                sig = ring_signature(pmol, ring)
                if sig:
                    p_rings[sig] = (ring, pmol)

            for sig, (ring, mol) in r_rings.items():
                cls = classify(mol, ring)
                if cls is None:
                    continue
                stat[f"{cls}_出现"] += 1
                was_arom = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
                if not was_arom:
                    continue
                # 看 P 里同一个环
                if sig not in p_rings:
                    stat[f"{cls}_产物中消失"] += 1
                    continue
                pring, pmol2 = p_rings[sig]
                still = all(pmol2.GetAtomWithIdx(i).GetIsAromatic() for i in pring)
                if not still:
                    stat[f"{cls}_芳香性丧失"] += 1
                    if len(examples) < 5:
                        examples.append((cls, num, st[:150]))

    print(f"统计步数: {steps}\n")
    print(f"{'环类型':<14} {'出现':>8} {'芳香性丧失':>10} {'丧失率':>8} {'产物中消失':>10}")
    print("-" * 58)
    for cls in ("五元杂芳环", "六元碳环", "六元杂环"):
        tot = stat[f"{cls}_出现"]
        lost = stat[f"{cls}_芳香性丧失"]
        gone = stat[f"{cls}_产物中消失"]
        rate = f"{lost/tot*100:.2f}%" if tot else "-"
        print(f"{cls:<14} {tot:>8} {lost:>10} {rate:>8} {gone:>10}")

    print("\n例（芳香性丧失）:")
    for e in examples:
        print(f"  [{e[0]}] 链{e[1]}: {e[2]}...")


if __name__ == "__main__":
    main()

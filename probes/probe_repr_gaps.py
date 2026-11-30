# -*- coding: utf-8 -*-
"""分子表示还差什么：自由基 / 立体 / 多组分 / 试剂是否携带"""
import csv
import io
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

PS = Chem.SmilesParserParams()
PS.removeHs = False

PMECH = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"
FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"


def stats(smiles):
    m = Chem.MolFromSmiles(smiles, PS)
    if m is None:
        return None
    rad = sum(a.GetNumRadicalElectrons() for a in m.GetAtoms())
    stereo_center = sum(1 for a in m.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)
    stereo_bond = sum(1 for b in m.GetBonds() if b.GetStereo() != Chem.BondStereo.STEREONONE)
    ncomp = len([x for x in smiles.split(".") if x])
    return dict(rad=rad, center=stereo_center, bond=stereo_bond, ncomp=ncomp)


def pmech_stats():
    z = zipfile.ZipFile(PMECH)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    n = rad = center = bond = 0
    for r in rows:
        smi = r[0].split(" ")[0]
        if ">>" not in smi:
            continue
        for side in smi.split(">>"):
            s = stats(side)
            if s is None:
                continue
            if side == smi.split(">>")[0]:
                n += 1
            if s["rad"] > 0:
                rad += 1
            if s["center"] > 0:
                center += 1
            if s["bond"] > 0:
                bond += 1
    z.close()
    print("=== PMechDB 手工集（R 侧统计）===")
    print(f"  反应数: {n}")
    print(f"  含自由基: {rad} ({rad/max(n,1)*100:.1f}%)")
    print(f"  含手性中心: {center} ({center/max(n,1)*100:.1f}%)")
    print(f"  含立体键: {bond} ({bond/max(n,1)*100:.1f}%)")


def flower_stats(nlines=5000):
    z = zipfile.ZipFile(FLOWER)
    groups = defaultdict(list)
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= nlines:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    z.close()

    tot = rad = center = 0
    for num, steps in groups.items():
        for st in steps:
            for side in st.split(">>"):
                s = stats(side)
                if s is None:
                    continue
                tot += 1
                if s["rad"] > 0:
                    rad += 1
                if s["center"] > 0:
                    center += 1
    print("=== FlowER 抽样（每侧统计）===")
    print(f"  侧数: {tot}")
    print(f"  含自由基: {rad} ({rad/max(tot,1)*100:.1f}%)")
    print(f"  含手性中心: {center} ({center/max(tot,1)*100:.1f}%)")

    # 多组分：试剂是否跨步携带
    persist = Counter()
    for num, steps in groups.items():
        if len(steps) < 2:
            continue
        for k in range(len(steps) - 1):
            p1 = {x for x in steps[k].split(">>")[1].split(".") if x}
            r2 = {x for x in steps[k + 1].split(">>")[0].split(".") if x}
            if not p1 or not r2:
                continue
            inter = len(p1 & r2)
            persist["全是旧组分" if inter == len(r2) else "有新组分"] += 1
    print("  步间组分关系:", dict(persist))


if __name__ == "__main__":
    pmech_stats()
    print()
    flower_stats()

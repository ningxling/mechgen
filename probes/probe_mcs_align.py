# -*- coding: utf-8 -*-
"""探针：MCS 对齐能把多少 PMechDB 条目救回来？

背景（已诊断）：
  PMechDB 的 map 只标了「反应中心」，占 25%。
  剩下 75% 是旁观原子（溶剂、反离子、配体）。
  之前的策略假设「旁观原子两侧同构」，实测 12.8% 不成立——
  因为有些反应的旁观原子其实参与了（比如溶剂变成亲核试剂），
  或者芳香化/去芳香化改变了图结构。

改用 MCS（最大公共子结构）配对：先找两侧的最大公共骨架，
把对应原子配上号，剩下的各自独立编号。

测：
  1. MCS 配对的成功率
  2. 配对后 Δ 重建率
  3. MCS 超时率（大分子可能很慢）
"""
import csv
import io
import sys
import zipfile
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import from_rdkit, diff, apply

PS = Chem.SmilesParserParams()
PS.removeHs = False

ZIP = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"
N = 1500   # 抽样测


def prep(mol):
    """去 H、清 map、去芳香标记、芳香键转单键，用于 MCS。"""
    m = Chem.RemoveHs(Chem.Mol(mol))
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
        a.SetIsAromatic(False)
    for b in m.GetBonds():
        b.SetIsAromatic(False)
        if b.GetBondType() == Chem.BondType.AROMATIC:
            b.SetBondType(Chem.BondType.SINGLE)
    m.UpdatePropertyCache(strict=False)
    return m


def mcs_align(rmol, pmol, timeout=5):
    """用 MCS 给两侧原子配对。返回 (r2, p2, n_paired) 或 None。"""
    a = prep(rmol)
    b = prep(pmol)
    try:
        mcs = rdFMCS.FindMCS(
            [a, b], timeout=timeout,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrder,
            ringMatchesRingOnly=False,
            completeRingsOnly=False,
        )
    except Exception:
        return None
    if mcs.canceled or not mcs.smartsString:
        return None
    q = Chem.MolFromSmarts(mcs.smartsString)
    if q is None:
        return None
    ma = a.GetSubstructMatch(q)
    mb = b.GetSubstructMatch(q)
    if not ma or not mb:
        return None

    # a/b 的索引 → rmol/pmol 的索引（RemoveHs 后重点原子顺序不变）
    r_out = Chem.RWMol(rmol)
    p_out = Chem.RWMol(pmol)
    for at in r_out.GetAtoms():
        at.SetAtomMapNum(0)
    for at in p_out.GetAtoms():
        at.SetAtomMapNum(0)

    nxt = 1
    for ia, ib in zip(ma, mb):
        r_out.GetAtomWithIdx(ia).SetAtomMapNum(nxt)
        p_out.GetAtomWithIdx(ib).SetAtomMapNum(nxt)
        nxt += 1

    for at in r_out.GetAtoms():
        if not at.GetAtomMapNum():
            at.SetAtomMapNum(nxt)
            nxt += 1
    for at in p_out.GetAtoms():
        if not at.GetAtomMapNum():
            at.SetAtomMapNum(nxt)
            nxt += 1

    return r_out.GetMol(), p_out.GetMol(), len(ma)


def main():
    z = zipfile.ZipFile(ZIP)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:][:N]
    z.close()

    stat = Counter()
    rebuild_ok = 0
    rebuild_tot = 0

    for r in rows:
        if len(r) < 2:
            continue
        smi = r[0].split(" ")[0]
        if ">>" not in smi:
            continue
        stat["样本"] += 1
        rs, pss = smi.split(">>", 1)
        rm = Chem.MolFromSmiles(rs, PS)
        pm = Chem.MolFromSmiles(pss, PS)
        if rm is None or pm is None:
            stat["解析失败"] += 1
            continue
        res = mcs_align(rm, pm)
        if res is None:
            stat["MCS 失败"] += 1
            continue
        r2, p2, paired = res
        stat["MCS 成功"] += 1
        stat["配对原子总数"] += paired

        rg = from_rdkit(r2)
        pg = from_rdkit(p2)
        if rg is None or pg is None:
            stat["Kekulé化失败"] += 1
            continue
        d = diff(rg, pg)
        reb = apply(rg, d)
        rebuild_tot += 1
        if reb is not None and reb.signature() == pg.signature():
            rebuild_ok += 1
        else:
            stat["Δ重建失败"] += 1

    print(f"样本 {stat['样本']}")
    print(f"  MCS 成功    {stat['MCS 成功']} ({stat['MCS 成功']/stat['样本']*100:.2f}%)")
    print(f"  MCS 失败    {stat['MCS 失败']}")
    print(f"  Kekulé失败  {stat['Kekulé化失败']}")
    print(f"\n  Δ 重建成功  {rebuild_ok}/{rebuild_tot} = "
          f"{rebuild_ok/max(rebuild_tot,1)*100:.2f}%")


if __name__ == "__main__":
    main()

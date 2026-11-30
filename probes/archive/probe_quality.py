# -*- coding: utf-8 -*-
"""Probe 4: 洗数据前先量化「脏」在哪。

对 PMechDB 手工 curated 12,799 条逐项检查：
  A. SMILES 能否解析
  B. R/P 两侧 map 号是否一致
  C. map 号是否唯一（同一 map 出现在两个原子上 = 冲突）
  D. 箭头码引用的 map 是否都存在
  E. 元素/电荷是否守恒
  F. RDKit 价态是否合法
"""
import csv
import io
import zipfile
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

ZIP = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"


def parse_arrows(code):
    out = []
    for part in code.split(";"):
        part = part.strip()
        if "=" not in part:
            continue
        lhs, rhs = part.split("=", 1)
        try:
            out.append((tuple(int(x) for x in lhs.split(",") if x.strip()),
                        tuple(int(x) for x in rhs.split(",") if x.strip())))
        except ValueError:
            pass
    return out


def elem_count(mol):
    c = Counter()
    for a in mol.GetAtoms():
        c[a.GetSymbol()] += 1
        c["H"] += a.GetTotalNumHs()
    return c


def main():
    z = zipfile.ZipFile(ZIP)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:]

    n = 0
    bad = Counter()
    examples = {}

    def note(kind, row):
        bad[kind] += 1
        if kind not in examples:
            examples[kind] = row[0][:120]

    for r in rows:
        if len(r) < 2 or ">>" not in r[0]:
            bad["no_arrow_format"] += 1
            continue
        n += 1
        cell = r[0]
        parts = cell.split(" ")
        smi = parts[0]
        code = parts[1] if len(parts) > 1 else ""
        if ">>" not in smi:
            note("no_arrow_symbol", r)
            continue
        rs, ps = smi.split(">>", 1)
        rmol = Chem.MolFromSmiles(rs)
        pmol = Chem.MolFromSmiles(ps)
        if rmol is None:
            note("r_unparseable", r)
            continue
        if pmol is None:
            note("p_unparseable", r)
            continue

        rmap = [a.GetAtomMapNum() for a in rmol.GetAtoms() if a.GetAtomMapNum()]
        pmap = [a.GetAtomMapNum() for a in pmol.GetAtoms() if a.GetAtomMapNum()]
        if not rmap:
            note("no_maps_reactant", r)
        if len(set(rmap)) != len(rmap):
            note("dup_map_reactant", r)
        if set(rmap) != set(pmap):
            note("map_mismatch", r)
            continue

        arrows = parse_arrows(code)
        if not arrows:
            note("empty_arrows", r)
        refs = set()
        for s, k in arrows:
            refs.update(s)
            refs.update(k)
        if not refs <= set(rmap):
            note("arrow_refs_missing_atom", r)

        # element balance
        if elem_count(rmol) != elem_count(pmol):
            note("not_balanced", r)

        # charge balance
        rc = sum(a.GetFormalCharge() for a in rmol.GetAtoms())
        pc = sum(a.GetFormalCharge() for a in pmol.GetAtoms())
        if rc != pc:
            note("charge_not_conserved", r)

    print(f"total rows: {len(rows)}, parsed: {n}")
    for k, v in bad.most_common():
        print(f"  {k:<26} {v:>6}  ({v / len(rows) * 100:.2f}%)")
        print(f"      e.g. {examples[k]}")
    z.close()


if __name__ == "__main__":
    main()

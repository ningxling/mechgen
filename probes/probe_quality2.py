# -*- coding: utf-8 -*-
"""Probe 5: 同上，但保留显式 H（removeHs=False）。

上一版报了 40.39% "箭头引用了不存在的原子"——
根因是 RDKit 默认 removeHs=True 把带 map 号的 [H:20] 删掉了。
这是**解析器 bug**，不是数据 bug。修掉后重测真实脏数据率。
"""
import csv
import io
import zipfile
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

ZIP = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"
PS = Chem.SmilesParserParams()
PS.removeHs = False
PS.sanitize = True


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

    bad = Counter()
    examples = {}

    def note(kind, row):
        bad[kind] += 1
        if kind not in examples:
            examples[kind] = row[0][:130]

    for r in rows:
        if len(r) < 2 or ">>" not in r[0]:
            note("no_arrow_format", r)
            continue
        parts = r[0].split(" ")
        smi = parts[0]
        code = parts[1] if len(parts) > 1 else ""
        rs, ps = smi.split(">>", 1)
        rmol = Chem.MolFromSmiles(rs, PS)
        pmol = Chem.MolFromSmiles(ps, PS)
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

        if elem_count(rmol) != elem_count(pmol):
            note("not_balanced", r)
        rc = sum(a.GetFormalCharge() for a in rmol.GetAtoms())
        pc = sum(a.GetFormalCharge() for a in pmol.GetAtoms())
        if rc != pc:
            note("charge_not_conserved", r)

    print(f"total rows: {len(rows)}")
    clean = len(rows) - sum(bad.values())
    print(f"fully clean: {clean} ({clean/len(rows)*100:.2f}%)")
    for k, v in bad.most_common():
        print(f"  {k:<26} {v:>6}  ({v / len(rows) * 100:.2f}%)")
        print(f"      e.g. {examples[k]}")
    z.close()


if __name__ == "__main__":
    main()

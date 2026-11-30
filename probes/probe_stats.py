# -*- coding: utf-8 -*-
"""Stats: reaction-center size from R/P diff, arrow count, condition coverage."""
import csv
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

PATH = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\pmechdb_test.csv"


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def split_col0(cell):
    parts = cell.split(" ")
    return parts[0], (parts[1] if len(parts) > 1 else "")


def parse_arrows(code):
    out = []
    for chunk in code.split(";"):
        chunk = chunk.strip()
        if not chunk or "=" not in chunk:
            continue
        left, right = chunk.split("=", 1)
        out.append(([int(x) for x in left.split(",") if x.strip()],
                    [int(x) for x in right.split(",") if x.strip()]))
    return out


def diff_atoms(r_smi, p_smi):
    rmol = Chem.MolFromSmiles(r_smi)
    pmol = Chem.MolFromSmiles(p_smi)
    if rmol is None or pmol is None:
        return None, None
    rmap = {a.GetAtomMapNum(): a for a in rmol.GetAtoms() if a.GetAtomMapNum()}
    pmap = {a.GetAtomMapNum(): a for a in pmol.GetAtoms() if a.GetAtomMapNum()}
    changed = set()
    for m in set(rmap) & set(pmap):
        ra, pa = rmap[m], pmap[m]
        if ra.GetFormalCharge() != pa.GetFormalCharge():
            changed.add(m)
        if ra.GetTotalNumHs() != pa.GetTotalNumHs():
            changed.add(m)
        rb = sum(b.GetBondTypeAsDouble() for b in ra.GetBonds())
        pb = sum(b.GetBondTypeAsDouble() for b in pa.GetBonds())
        if abs(rb - pb) > 1e-6:
            changed.add(m)
    return changed, rmol.GetNumAtoms()


def main():
    header, body = read_rows(PATH)
    # body[0] is the real header, skip it
    data = body[1:]
    n_parse = 0
    sizes = []
    totals = []
    arrow_n = Counter()
    solvents = Counter()
    temps = Counter()
    for row in data:
        if len(row) < 3:
            continue
        smi, codes = split_col0(row[0])
        if ">>" not in smi:
            continue
        r_smi, p_smi = smi.split(">>", 1)
        changed, n_atoms = diff_atoms(r_smi, p_smi)
        if changed is None:
            continue
        n_parse += 1
        sizes.append(len(changed))
        totals.append(n_atoms)
        arrow_n[len(parse_arrows(codes))] += 1
        solvents[row[1]] += 1
        temps[row[2]] += 1
    import statistics as st
    print(f"parsed: {n_parse}")
    print(f"changed atoms: mean={st.mean(sizes):.2f} median={st.median(sizes)} "
          f"p90={sorted(sizes)[int(len(sizes)*0.9)]} max={max(sizes)}")
    print(f"total atoms: mean={st.mean(totals):.1f} median={st.median(totals)} p90={sorted(totals)[int(len(totals)*0.9)]}")
    print(f"ratio changed/total: mean={sum(s/t for s,t in zip(sizes,totals))/len(sizes):.3f}")
    print("arrow counts:", sorted(arrow_n.items())[:10])
    print("solvents:", solvents.most_common(15))
    print("temps:", temps.most_common(10))


if __name__ == "__main__":
    main()

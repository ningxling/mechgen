# -*- coding: utf-8 -*-
"""Probe 2: bond-level graph diff (not just per-atom bond-order sum).

Flags every atom incident to a bond whose order appears/disappears/changes,
plus charge / H-count changes. This is the true 'reaction center' superset.
"""
import csv
import statistics as st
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


def mol_maps(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None
    amap = {a.GetAtomMapNum(): a for a in mol.GetAtoms() if a.GetAtomMapNum()}
    bmap = {}
    for b in mol.GetBonds():
        m1, m2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if m1 and m2:
            bmap[(min(m1, m2), max(m1, m2))] = b.GetBondTypeAsDouble()
    return mol, amap, bmap


def diff_atoms(r_smi, p_smi):
    rmol, rmap, rb = mol_maps(r_smi)
    pmol, pmap, pb = mol_maps(p_smi)
    if rmol is None or pmol is None:
        return None, None
    changed = set()
    for m in set(rmap) & set(pmap):
        ra, pa = rmap[m], pmap[m]
        if ra.GetFormalCharge() != pa.GetFormalCharge():
            changed.add(m)
        if ra.GetTotalNumHs() != pa.GetTotalNumHs():
            changed.add(m)
    for key in set(rb) | set(pb):
        if abs(rb.get(key, 0.0) - pb.get(key, 0.0)) > 1e-6:
            changed.update(key)
    return changed, rmol.GetNumAtoms()


def main():
    header, body = read_rows(PATH)
    data = body[1:]
    n_parse = 0
    sizes, totals = [], []
    miss = 0
    ep_tot = 0
    full = 0
    examples = []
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
        arrows = parse_arrows(codes)
        eps = set()
        for src, snk in arrows:
            eps.update(src)
            eps.update(snk)
        n_parse += 1
        sizes.append(len(changed))
        totals.append(n_atoms)
        ep_tot += len(eps)
        miss += len(eps - changed)
        if eps and eps <= changed:
            full += 1
        elif len(eps - changed) > 0 and len(examples) < 5:
            examples.append((r_smi[:80], p_smi[:80], codes, sorted(eps - changed)))
    print(f"parsed: {n_parse}")
    print(f"endpoint recall: {ep_tot - miss}/{ep_tot} = {(ep_tot-miss)/max(ep_tot,1):.4f}")
    print(f"rows where ALL endpoints in changed set: {full}/{n_parse} = {full/max(n_parse,1):.4f}")
    print(f"changed atoms: mean={st.mean(sizes):.2f} median={st.median(sizes)} "
          f"p90={sorted(sizes)[int(len(sizes)*0.9)]} max={max(sizes)}")
    print(f"changed/total: {sum(s/t for s,t in zip(sizes,totals))/len(sizes):.3f}")
    print("missed examples:", examples)


if __name__ == "__main__":
    main()

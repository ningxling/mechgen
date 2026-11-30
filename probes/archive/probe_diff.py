# -*- coding: utf-8 -*-
"""Feasibility probe: does graph-diff between R and P recover arrow endpoints?

Reads PMechDB test CSV (col0 = SMIRKS + arrows, then conditions columns).
"""
import csv
import sys
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

PATH = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\pmechdb_test.csv"


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    body = rows[1:]
    return header, body


def split_col0(cell):
    """col0 = '<smirks> <arrowcodes>' (space separated)."""
    parts = cell.split(" ")
    return parts[0], (parts[1] if len(parts) > 1 else "")


def parse_arrows(code):
    """arrowcodes like '10=20;20,21=21' -> list of (src_atoms, snk_atoms)."""
    out = []
    for chunk in code.split(";"):
        chunk = chunk.strip()
        if not chunk or "=" not in chunk:
            continue
        left, right = chunk.split("=", 1)
        src = [int(x) for x in left.split(",") if x.strip()]
        snk = [int(x) for x in right.split(",") if x.strip()]
        out.append((src, snk))
    return out


def mol_by_map(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    d = {}
    for atom in mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m:
            d[m] = atom
    return mol, d


def diff_atoms(r_smi, p_smi):
    """Atoms (by map) whose charge / H count / bond-order sum changes."""
    rmol, rmap = mol_by_map(r_smi)
    pmol, pmap = mol_by_map(p_smi)
    if rmol is None or pmol is None:
        return None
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
    return changed


def main():
    header, body = read_rows(PATH)
    print("header:", header)
    print("rows:", len(body))
    n = 0
    hit_tot = 0
    ep_tot = 0
    rows_ok = 0
    rows_full = 0
    cond = Counter()
    for row in body[:500]:
        if len(row) < 2:
            continue
        smi, codes = split_col0(row[0])
        cond[(row[1] if len(row) > 1 else "", row[2] if len(row) > 2 else "")] += 1
        if ">>" not in smi:
            continue
        r_smi, p_smi = smi.split(">>", 1)
        changed = diff_atoms(r_smi, p_smi)
        if changed is None:
            continue
        arrows = parse_arrows(codes)
        if not arrows:
            continue
        endpoints = set()
        for src, snk in arrows:
            endpoints.update(src)
            endpoints.update(snk)
        # only endpoints that exist in both maps
        rows_ok += 1
        hit = len(endpoints & changed)
        hit_tot += hit
        ep_tot += len(endpoints)
        if endpoints and endpoints <= changed:
            rows_full += 1
        n += 1
    print(f"parsed rows: {n}, rows_ok: {rows_ok}")
    print(f"endpoint recall: {hit_tot}/{ep_tot} = {hit_tot / max(ep_tot,1):.4f}")
    print(f"rows where ALL endpoints in changed set: {rows_full}/{rows_ok} = {rows_full / max(rows_ok,1):.4f}")
    print("top conditions:", cond.most_common(8))


if __name__ == "__main__":
    main()

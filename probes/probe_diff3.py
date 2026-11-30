# -*- coding: utf-8 -*-
"""Probe 3: diff + 1-shell (and aromatic-ring closure) recall / size."""
import csv
import statistics as st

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


def analyze(smiles):
    r_smi, p_smi = smiles.split(">>", 1)
    rmol = Chem.MolFromSmiles(r_smi)
    pmol = Chem.MolFromSmiles(p_smi)
    if rmol is None or pmol is None:
        return None
    rmap = {a.GetAtomMapNum(): a for a in rmol.GetAtoms() if a.GetAtomMapNum()}
    pmap = {a.GetAtomMapNum(): a for a in pmol.GetAtoms() if a.GetAtomMapNum()}

    def bonds(mol):
        d = {}
        for b in mol.GetBonds():
            m1, m2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
            if m1 and m2:
                d[(min(m1, m2), max(m1, m2))] = b.GetBondTypeAsDouble()
        return d

    rb, pb = bonds(rmol), bonds(pmol)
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
    # 1-shell on reactant graph
    shell = set(changed)
    for m in changed:
        a = rmap.get(m)
        if a is not None:
            for nb in a.GetNeighbors():
                if nb.GetAtomMapNum():
                    shell.add(nb.GetAtomMapNum())
    # aromatic ring closure: add all map atoms in aromatic rings touched
    rings = set(shell)
    for ring in rmol.GetRingInfo().AtomRings():
        maps = [rmol.GetAtomWithIdx(i).GetAtomMapNum() for i in ring]
        if not all(maps):
            continue
        if any(m in shell for m in maps) and any(
                rmol.GetBondBetweenAtoms(ring[i], ring[(i + 1) % len(ring)]).GetIsAromatic()
                for i in range(len(ring))):
            rings.update(maps)
    return changed, shell, rings


def main():
    _, body = read_rows(PATH)
    data = body[1:]
    n = 0
    miss0 = miss1 = miss2 = 0
    ep = 0
    s0, s1, s2 = [], [], []
    full1 = full2 = 0
    for row in data:
        if len(row) < 3:
            continue
        smi, codes = split_col0(row[0])
        if ">>" not in smi:
            continue
        res = analyze(smi)
        if res is None:
            continue
        changed, shell, rings = res
        arrows = parse_arrows(codes)
        eps = set()
        for src, snk in arrows:
            eps.update(src)
            eps.update(snk)
        if not eps:
            continue
        n += 1
        ep += len(eps)
        miss0 += len(eps - changed)
        miss1 += len(eps - shell)
        miss2 += len(eps - rings)
        s0.append(len(changed)); s1.append(len(shell)); s2.append(len(rings))
        if eps <= shell:
            full1 += 1
        if eps <= rings:
            full2 += 1
    print(f"rows: {n}, endpoints: {ep}")
    print(f"recall raw diff: {(ep-miss0)/ep:.4f}  +1shell: {(ep-miss1)/ep:.4f}  +ring: {(ep-miss2)/ep:.4f}")
    print(f"all-endpoints coverage: 1shell {full1/n:.4f}  ring {full2/n:.4f}")
    print(f"size raw   mean={st.mean(s0):.1f} median={st.median(s0)} p90={sorted(s0)[int(n*.9)]}")
    print(f"size shell mean={st.mean(s1):.1f} median={st.median(s1)} p90={sorted(s1)[int(n*.9)]}")
    print(f"size ring  mean={st.mean(s2):.1f} median={st.median(s2)} p90={sorted(s2)[int(n*.9)]}")


if __name__ == "__main__":
    main()

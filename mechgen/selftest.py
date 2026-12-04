# -*- coding: utf-8 -*-
"""P0 验收测试。

验收标准（设计文档V2.md）：
  1. Δ 重建 ≥ 97%
  2. PMechDB 解析 ≥ 99%
  3. 图往返（RDKit → Graph → RDKit）不丢信息
  4. Kekulé 化失败率可控
  5. 价态检查能对已知合法分子返回空

运行：
  python selftest.py            # 单元测试
  python selftest.py full       # 加上 PMechDB / FlowER 全量验证
"""
import sys
from pathlib import Path
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mechgen.core import (Delta, apply, aromatic_rings,
                          check_valence, diff, from_rdkit, graph_smiles, to_rdkit)

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK]   {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


# ---------------------------------------------------------------------------
def test_roundtrip():
    print("\n=== 1. 图往返 ===")
    cases = [
        ("苯", "C1=CC=CC=C1"),
        ("乙醛", "CC=O"),
        ("羧酸根", "CC(=O)[O-]"),
        ("铵", "[NH4+]"),
        ("吡啶", "c1ccncc1"),
        ("吡咯", "c1cc[nH]c1"),
        ("萘", "c1ccc2ccccc2c1"),
        ("自由基", "[CH3]"),
        ("三键", "CC#N"),
        ("稠环吲哚", "c1ccc2[nH]ccc2c1"),
    ]
    for name, smi in cases:
        m = Chem.MolFromSmiles(smi)
        g = from_rdkit(m)
        ok = g is not None
        back = graph_smiles(g) if ok else None
        same = (back == Chem.MolToSmiles(m)) if back else False
        check(f"{name} 往返一致", ok and same, f"in={smi} out={back}")


def test_explicit_h():
    print("\n=== 2. 显式 H ===")
    m = Chem.MolFromSmiles("[H][O+]([H])[H]", Chem.SmilesParserParams())
    ps = Chem.SmilesParserParams()
    ps.removeHs = False
    m = Chem.MolFromSmiles("[H:1][O+:2]([H:3])[H:4]", ps)
    g = from_rdkit(m)
    check("H 作为独立原子存在", g is not None and
          sum(1 for a in g.atoms.values() if a.elem == "H") == 3,
          f"atoms={list(g.atoms) if g else None}")

    # 质子转移：H 从 O 搬到 N
    r = from_rdkit(Chem.MolFromSmiles("[H:1][O-:2].[NH3:3]", ps))
    p = from_rdkit(Chem.MolFromSmiles("[O-:2].[NH3:3][H:1]", ps))
    if r and p:
        d = diff(r, p)
        rebuilt = apply(r, d)
        check("质子转移 Δ 可重建",
              rebuilt is not None and rebuilt.signature() == p.signature())


def test_delta():
    print("\n=== 3. Δ 基础 ===")
    ps = Chem.SmilesParserParams()
    ps.removeHs = False

    r = from_rdkit(Chem.MolFromSmiles("C[C:1]=[O:2].[OH-:3]", ps))
    p = from_rdkit(Chem.MolFromSmiles("C[C:1]([O-:2])[OH:3]", ps))
    if r and p:
        d = diff(r, p)
        rebuilt = apply(r, d)
        check("1,2-加成 Δ 可重建",
              rebuilt is not None and rebuilt.signature() == p.signature())

    # 空 delta
    g = from_rdkit(Chem.MolFromSmiles("CC"))
    d0 = diff(g, g)
    check("相同图 Δ 为空", d0.is_empty())
    check("空 Δ 应用后不变", apply(g, d0).signature() == g.signature())

    # 非法 Δ
    bad = Delta(atom_changes=[("#nonexistent", 1, 0, 0)])
    check("引用不存在原子返回 None", apply(g, bad) is None)


def test_valence():
    print("\n=== 4. 价态检查 ===")
    for smi in ("CC", "C=O", "CC(=O)[O-]", "[NH4+]", "c1ccccc1", "CC#N"):
        g = from_rdkit(Chem.MolFromSmiles(smi))
        bad = check_valence(g) if g else ["graph None"]
        check(f"{smi} 价态合法", not bad, str(bad))

    # 五价碳应当被检出（人为把一个 C 的 H 数改成 5）
    g = from_rdkit(Chem.MolFromSmiles("CC"))
    first = sorted(g.atoms)[0]
    old = g.atoms[first]
    g.atoms[first] = type(old)("C", 0, 0, 5, 0)
    bad = check_valence(g)
    check("五价碳被检出", bool(bad), str(bad))


def test_aromatic():
    print("\n=== 5. 芳香判定 ===")
    m = Chem.MolFromSmiles("c1ccccc1")
    rings = aromatic_rings(m)
    check("苯判为芳香", all(x[1] for x in rings))

    m = Chem.MolFromSmiles("c1cc[nH]c1")
    rings = aromatic_rings(m)
    check("吡咯不判芳香（按决定）", all(not x[1] for x in rings))

    m = Chem.MolFromSmiles("c1ccc2ccccc2c1")
    rings = aromatic_rings(m)
    check("萘的环判为芳香", all(x[1] for x in rings))

    m = Chem.MolFromSmiles("C1CCCCC1")
    rings = aromatic_rings(m)
    check("环己烷不判芳香", all(not x[1] for x in rings))


# ---------------------------------------------------------------------------
def test_pmechdb():
    print("\n=== 6. PMechDB 解析（验收 ≥ 99%）===")
    z = zipfile.ZipFile(r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip")
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    import csv, io
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    z.close()

    ps = Chem.SmilesParserParams()
    ps.removeHs = False

    stat = Counter()
    n = 0
    delta_ok = 0
    delta_tot = 0
    d_atoms, d_bonds = [], []

    for r in rows:
        cell = r[0]
        smi = cell.split(" ")[0]
        if ">>" not in smi:
            continue
        n += 1
        rs, pss = smi.split(">>", 1)
        rm = Chem.MolFromSmiles(rs, ps)
        pm = Chem.MolFromSmiles(pss, ps)
        if rm is None or pm is None:
            stat["SMILES 解析失败"] += 1
            continue
        rg = from_rdkit(rm)
        pg = from_rdkit(pm)
        if rg is None:
            stat["R Kekulé化失败"] += 1
            continue
        if pg is None:
            stat["P Kekulé化失败"] += 1
            continue
        stat["解析成功"] += 1

        # Δ 重建 —— 只在「两侧都有 map」的子图上比较
        # 原因：PMechDB 原子映射不完整（mean 25%），未映射原子的索引在 R/P 间无对应
        d = diff(rg, pg)
        delta_tot += 1
        ra = {k: a for k, a in rg.atoms.items() if a.map_id}
        pa = {k: a for k, a in pg.atoms.items() if a.map_id}
        rb = {k: v for k, v in rg.bonds.items() if k[0] in ra and k[1] in ra}
        pb = {k: v for k, v in pg.bonds.items() if k[0] in pa and k[1] in pa}
        from mechgen.core import Graph
        g_r = Graph(dict(ra), dict(rb)).canonical()
        g_p = Graph(dict(pa), dict(pb)).canonical()
        dsub = diff(g_r, g_p)
        rebuilt = apply(g_r, dsub)
        if rebuilt is not None and rebuilt.signature() == g_p.signature():
            delta_ok += 1
        else:
            stat["Δ重建失败"] += 1
        na, nb = dsub.size()
        d_atoms.append(na)
        d_bonds.append(nb)

    ok = stat["解析成功"]
    print(f"  总条数 {n}，解析成功 {ok} ({ok/n*100:.2f}%)")
    for k, v in stat.most_common():
        if k != "解析成功":
            print(f"    {k}: {v}")
    check("PMechDB 解析 ≥ 99%", ok / n >= 0.99, f"{ok/n*100:.2f}%")

    print(f"  Δ 重建（仅已映射原子子图）: "
          f"{delta_ok}/{delta_tot} = {delta_ok/max(delta_tot,1)*100:.2f}%")
    check("PMechDB Δ 重建 ≥ 97%", delta_ok / max(delta_tot, 1) >= 0.97,
          f"{delta_ok/max(delta_tot,1)*100:.2f}%")

    if d_atoms:
        import statistics as st
        print(f"  Δ 规模: 原子 mean={st.mean(d_atoms):.2f} "
              f"median={st.median(d_atoms):.0f} max={max(d_atoms)}")


# ---------------------------------------------------------------------------
def main():
    print("=" * 66)
    print("P0 地基验收")
    print("=" * 66)

    test_roundtrip()
    test_explicit_h()
    test_delta()
    test_valence()
    test_aromatic()

    if len(sys.argv) > 1 and sys.argv[1] == "full":
        test_pmechdb()

    print("\n" + "=" * 66)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    print("=" * 66)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

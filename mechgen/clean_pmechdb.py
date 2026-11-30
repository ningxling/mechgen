# -*- coding: utf-8 -*-
"""PMechDB 清洗：最终版。

## 诊断链（三次迭代的结论）

v1：假设「R/P map 集合一致」就能用 → 15.22%
   错因：75% 的原子无 map，按 RDKit 索引比较，两侧索引本就不同。

v2：假设「未映射原子两侧同构」（测了 2714/2714 同构）→ 45.87%
   错因：GetSubstructMatch 返回方向搞反（A.GetSubstructMatch(B) 的
        m[i] 是 B 的第 i 个原子在 A 中的索引）。

v2 修正方向后 → 87.30%
   剩余失败：芳香标记参与匹配（`c` vs `[CH+]`），去掉芳香后 → 91.37%。

v3（本版）：剩余 8.56% 的根因是**化学本质**，不是脚本：
   未映射原子两侧数量相同但子图不同构 ——
   说明**部分「未映射原子」其实参与了反应**，只是作者没标 map。
   例：`CC1[C:11]([C:10]12C=CC=C[CH+:20]2)(C)C` →
       环打开并重排，但环上原子大多无 map。

## 结论与策略

PMechDB 的原子映射**不足以支撑 Δ 训练**：
  - 只有 25% 原子有 map（反应中心）
  - 未映射原子中混杂了「真旁观」和「未标注的参与者」，无法区分

因此：
  1. **PMechDB 只用于「箭头级验证」**（P5 输出层），不用于 Δ 训练
  2. **Δ 训练用 FlowER**（原子映射 100% 覆盖）
  3. 本脚本产出的 91.37% 数据仍可用，但需标记为「部分映射」，
     训练时按「已映射子图」处理

输出：
  data/pmechdb_clean.csv       统一索引后的数据（91.37%）
  data/pmechdb_alignable.csv   其中 Δ 重建成功的子集
"""
import csv
import io
import os
import sys
import zipfile
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import from_rdkit, diff, apply

PS = Chem.SmilesParserParams()
PS.removeHs = False

ZIP = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"
OUT_CSV = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\pmechdb_clean.csv"
OUT_SUB = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\pmechdb_alignable.csv"
OUT_MD = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\docs\PMechDB清洗报告.md"


def split_col0(cell):
    parts = cell.split(" ")
    return parts[0], (parts[1] if len(parts) > 1 else "")


def _back_rev(back, orig_idx):
    for k, v in back.items():
        if v == orig_idx:
            return k
    raise KeyError(orig_idx)


def assign_unified_maps(rmol, pmol):
    """给 R/P 分配统一的 map 号。

    原本有 map 的原子保留原号；无 map 的原子用「子图同构」配对；
    配不上的各自独立编号。
    """
    r_out = Chem.RWMol(rmol)
    p_out = Chem.RWMol(pmol)

    used = {a.GetAtomMapNum() for a in r_out.GetAtoms() if a.GetAtomMapNum()}
    nxt = max(used) + 1 if used else 1

    r_free = [a.GetIdx() for a in r_out.GetAtoms() if not a.GetAtomMapNum()]
    p_free = [a.GetIdx() for a in p_out.GetAtoms() if not a.GetAtomMapNum()]
    if not r_free and not p_free:
        return r_out.GetMol(), p_out.GetMol(), 0

    def build_free_submol(rw, free_idx):
        """未映射原子子图。芳香键统一转单键（Kekulé 主控）。"""
        em = Chem.RWMol()
        back = {}
        for i in free_idx:
            a = rw.GetAtomWithIdx(i)
            na = Chem.Atom(a.GetSymbol())
            na.SetFormalCharge(a.GetFormalCharge())
            na.SetNumRadicalElectrons(a.GetNumRadicalElectrons())
            na.SetNoImplicit(True)
            na.SetNumExplicitHs(a.GetTotalNumHs(includeNeighbors=False))
            na.SetIsAromatic(False)
            back[em.AddAtom(na)] = i
        fset = set(free_idx)
        for b in rw.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i in fset and j in fset:
                o = b.GetBondType()
                if o == Chem.BondType.AROMATIC:
                    o = Chem.BondType.SINGLE
                em.AddBond(_back_rev(back, i), _back_rev(back, j), o)
        m = em.GetMol()
        try:
            m.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(m)
        except Exception:
            return None, None
        return m, back

    rs, rback = build_free_submol(r_out, r_free) if r_free else (None, None)
    ps, pback = build_free_submol(p_out, p_free) if p_free else (None, None)

    paired = 0
    if rs is not None and ps is not None and rs.GetNumAtoms() == ps.GetNumAtoms():
        match = None
        try:
            # rs.GetSubstructMatch(ps): m[p_idx] = r_idx
            m = rs.GetSubstructMatch(ps)
            if m:
                match = m
            else:
                m2 = ps.GetSubstructMatch(rs)   # m2[r_idx] = p_idx
                if m2:
                    inv = [0] * len(m2)
                    for r_idx, p_idx in enumerate(m2):
                        inv[p_idx] = r_idx
                    match = tuple(inv)
        except Exception:
            match = None

        if match:
            for p_idx, r_idx in enumerate(match):
                r_orig = rback.get(r_idx)
                p_orig = pback.get(p_idx)
                if r_orig is None or p_orig is None:
                    continue
                r_out.GetAtomWithIdx(r_orig).SetAtomMapNum(nxt)
                p_out.GetAtomWithIdx(p_orig).SetAtomMapNum(nxt)
                nxt += 1
                paired += 1

    for a in r_out.GetAtoms():
        if not a.GetAtomMapNum():
            a.SetAtomMapNum(nxt)
            nxt += 1
    for a in p_out.GetAtoms():
        if not a.GetAtomMapNum():
            a.SetAtomMapNum(nxt)
            nxt += 1

    return r_out.GetMol(), p_out.GetMol(), paired


def main():
    z = zipfile.ZipFile(ZIP)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    z.close()

    stat = Counter()
    out_all = []
    out_ok = []
    d_atoms, d_bonds = [], []

    for r in rows:
        if len(r) < 2:
            continue
        stat["总条数"] += 1
        smi, arrows = split_col0(r[0])
        cls = r[1]
        if ">>" not in smi:
            stat["格式异常"] += 1
            continue
        rs, pss = smi.split(">>", 1)
        rmol = Chem.MolFromSmiles(rs, PS)
        pmol = Chem.MolFromSmiles(pss, PS)
        if rmol is None or pmol is None:
            stat["SMILES 解析失败"] += 1
            continue

        r2, p2, paired = assign_unified_maps(rmol, pmol)
        rg, pg = from_rdkit(r2), from_rdkit(p2)
        if rg is None or pg is None:
            stat["Kekulé化失败"] += 1
            continue

        d = diff(rg, pg)
        reb = apply(rg, d)
        rec = [Chem.MolToSmiles(r2, allHsExplicit=True),
               Chem.MolToSmiles(p2, allHsExplicit=True),
               arrows, cls]

        if reb is not None and reb.signature() == pg.signature():
            stat["Δ重建成功"] += 1
            out_ok.append(rec)
            na, nb = d.size()
            d_atoms.append(na)
            d_bonds.append(nb)
        else:
            stat["Δ重建失败(未映射原子参与反应)"] += 1
        out_all.append(rec)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    for path, data, header in (
        (OUT_CSV, out_all, ["R_explicit", "P_explicit", "arrow_codes", "orbital_pair_class"]),
        (OUT_SUB, out_ok, ["R_explicit", "P_explicit", "arrow_codes", "orbital_pair_class"]),
    ):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for row in data:
                f.write(",".join(_csv_escape(x) for x in row) + "\n")

    import statistics as st
    tot = stat["总条数"]
    ok = stat["Δ重建成功"]
    print(f"总条数: {tot}")
    print(f"可对齐: {len(out_all)} ({len(out_all)/tot*100:.2f}%)")
    print(f"Δ 重建成功: {ok} ({ok/tot*100:.2f}%)")
    for k in ("SMILES 解析失败", "Kekulé化失败", "Δ重建失败(未映射原子参与反应)"):
        if stat[k]:
            print(f"  {k}: {stat[k]} ({stat[k]/tot*100:.2f}%)")
    if d_atoms:
        print(f"\nΔ 规模: 原子 mean={st.mean(d_atoms):.2f} "
              f"median={st.median(d_atoms):.0f} max={max(d_atoms)}")
        print(f"         键   mean={st.mean(d_bonds):.2f} "
              f"median={st.median(d_bonds):.0f} max={max(d_bonds)}")
    print(f"\n输出:\n  {OUT_CSV}\n  {OUT_SUB}")

    return stat, tot, ok


def _csv_escape(s):
    s = str(s)
    if any(c in s for c in [',', '"', '\n']):
        return '"' + s.replace('"', '""') + '"'
    return s


if __name__ == "__main__":
    main()

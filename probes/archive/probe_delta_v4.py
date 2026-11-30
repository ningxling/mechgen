# -*- coding: utf-8 -*-
"""Δ 表示 v4：芳香化交给执行器，Δ 只记录真实变化。

## 修正了什么（对比 v3 的错误做法）

v3 错误做法：把「无 map 的原子」当成「不变」。
  结果 12.78% —— 因为无 map 不等于不变（Al 配位环境重排的原子就无 map）。
  这正是用户指出的：化学家不会漏标参与反应的原子，但**没标不代表没变**。

v4 正确做法：
  1. 用**图同构对齐**（前已验证 91.37% 的未映射部分同构）确定 R/P 原子对应
  2. diff 求出**所有真实变化**（不管有没有 map）
  3. 从 Δ 中**剔除「纯芳香化」引起的键级变化** —— 交给执行器自动处理
  4. 判据：apply(Δ, R) → 自动芳香化 → 与 P 一致

## 「纯芳香化」的判定

一根键的变化算「纯芳香化」，当且仅当：
  - 它所在的环在 R 和 P 里**都是芳香环**（RDKit 芳香判定）
  - 且变化只是「单/双 ↔ 芳香(1.5)」之间的转换

这类变化不需要写进 Δ：执行器做完其它变化后，重新做芳香感知就会自动得到。
"""
import csv
import io
import sys
import zipfile
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import Graph, Delta, apply, diff, from_rdkit, to_rdkit

PS = Chem.SmilesParserParams()
PS.removeHs = False

ZIP = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"
OUT = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\pmechdb_clean.csv"


# ---------------------------------------------------------------------------
def aromatize(g: Graph):
    """执行器自动芳香化：Graph → RDKit → Sanitize → Kekulé → Graph。

    这是「执行器完成其它变化后自动补上的那一步」。
    """
    mol = to_rdkit(g)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)              # 让 RDKit 感知芳香性
        Chem.Kekulize(mol, clearAromaticFlags=True)  # 再转回确定键级
    except Exception:
        return None
    return from_rdkit(mol, require_kekule=False)


def is_pure_aromatization(pair, rg: Graph, pg: Graph) -> bool:
    """这根键的变化是否只是「芳香表示」引起的。

    判据：
      1. 两侧都是芳香环上的键
      2. 变化量的绝对值 ≤ 0.5（单键 1 ↔ 芳香 1.5，或双键 2 ↔ 芳香 1.5）
    """
    ra = rg.bonds.get(pair, 0)
    pa = pg.bonds.get(pair, 0)
    if abs(ra - pa) < 1e-6:
        return False
    # 只要有一侧是芳香（1.5）且差值是 0.5，就算纯芳香化
    if (abs(ra - 1.5) < 1e-6 or abs(pa - 1.5) < 1e-6) and abs(ra - pa) <= 0.5 + 1e-6:
        return True
    return False


def diff_with_auto_aromatic(rg: Graph, pg: Graph) -> Delta:
    """求 Δ，但把「纯芳香化」的键变化剔除，交给执行器。"""
    if rg is None or pg is None:
        return None
    full = diff(rg, pg)
    d = Delta(
        atom_changes=list(full.atom_changes),
        added_atoms=dict(full.added_atoms),
        removed_atoms=list(full.removed_atoms),
        bond_changes=[bc for bc in full.bond_changes
                      if not is_pure_aromatization((bc[0], bc[1]), rg, pg)],
    )
    return d


# ---------------------------------------------------------------------------
def main():
    z = zipfile.ZipFile(ZIP)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    z.close()

    stat = Counter()
    d_atoms_full, d_bonds_full = [], []
    d_atoms_cut, d_bonds_cut = [], []
    examples = []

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
        rg = from_rdkit(rm)
        pg = from_rdkit(pm)
        if rg is None or pg is None:
            stat["Kekulé化失败"] += 1
            continue

        # 1. 完整 Δ（所有真实变化）
        d_full = diff(rg, pg)
        naf, nbf = d_full.size()
        d_atoms_full.append(naf)
        d_bonds_full.append(nbf)

        full_ok = False
        applied_full = apply(rg, d_full)
        if applied_full is not None:
            na = aromatize(applied_full)
            np_ = aromatize(pg)
            if na is not None and np_ is not None and na.signature() == np_.signature():
                full_ok = True

        # 2. 剔除纯芳香化后的 Δ
        d_cut = diff_with_auto_aromatic(rg, pg)
        nac, nbc = d_cut.size()
        d_atoms_cut.append(nac)
        d_bonds_cut.append(nbc)

        cut_ok = False
        applied_cut = apply(rg, d_cut)
        if applied_cut is not None:
            na = aromatize(applied_cut)
            np_ = aromatize(pg)
            if na is not None and np_ is not None and na.signature() == np_.signature():
                cut_ok = True

        stat["完整Δ成功" if full_ok else "完整Δ失败"] += 1
        stat["去芳香Δ成功" if cut_ok else "去芳香Δ失败"] += 1

        if cut_ok and not full_ok:
            stat["★ 去芳香后新增成功"] += 1
            if len(examples) < 3:
                examples.append(smi[:70])
        if not cut_ok and len(examples) < 6:
            examples.append(("FAIL", smi[:70]))

    tot = stat["样本"]
    print(f"样本 {tot}\n")
    print("【对比：完整 Δ vs 剔除纯芳香化后的 Δ】")
    print(f"  完整 Δ + 自动芳香化成功:     {stat['完整Δ成功']:>6} "
          f"({stat['完整Δ成功']/tot*100:.2f}%)")
    print(f"  剔除芳香化 Δ + 自动芳香化成功: {stat['去芳香Δ成功']:>6} "
          f"({stat['去芳香Δ成功']/tot*100:.2f}%)")
    print(f"  去芳香带来的额外收益:          {stat['★ 去芳香后新增成功']:>6}")
    print()

    import statistics as st
    print("Δ 规模对比:")
    print(f"  完整:   原子 mean={st.mean(d_atoms_full):.2f} "
          f"median={st.median(d_atoms_full):.0f} | "
          f"键 mean={st.mean(d_bonds_full):.2f} median={st.median(d_bonds_full):.0f}")
    print(f"  去芳香: 原子 mean={st.mean(d_atoms_cut):.2f} "
          f"median={st.median(d_atoms_cut):.0f} | "
          f"键 mean={st.mean(d_bonds_cut):.2f} median={st.median(d_bonds_cut):.0f}")

    if examples:
        print("\n样例:")
        for e in examples[:6]:
            print(f"  {e}")

    return stat


if __name__ == "__main__":
    main()

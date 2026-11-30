# -*- coding: utf-8 -*-
"""验证 FlowER 链的每一步是不是真基元步。

方法：
  1. 从 R 和 P 的图差分推出「候选箭头」（源原子/汇原子）
  2. 用 orgop 执行器把这些箭头作用到 R 上
  3. 看能否得到 P

判据：
  - 执行成功且产物 == P  → 真基元步（可被箭头表达）
  - 执行失败或产物不符   → 不是基元步，或需多次箭头

注意：FlowER 用芳香键 1.5，orgop 的 executor 支持 1.5，但 PMechDB 的箭头语义
（10,11=10,20 这种）需要 map 号对应。这里直接用 R/P 的 map 对齐来推箭头，
不依赖箭头码格式。
"""
import csv
import io
import json
import os
import random
import sys
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

V5 = r"D:\dsh vm工作区\chem-toolbox-repo\技能\有机算子求解v5\project"
if V5 not in sys.path:
            sys.path.insert(0, V5)

from orgop.core.float_mol import FloatMol
from orgop.core.float_executor import (FOrb, move_atom_electrons,
                                       move_bond_electrons, _finalize)
from orgop.core import resonance_repair

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
OUT = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\验证报告.json"
SEED = 20261129
NLINES = 60000


# ---------------------------------------------------------------------------
# 1. 差分：找出「哪个原子的环境变了」
# ---------------------------------------------------------------------------
def atom_env(mol):
    """{map: (elem, charge, radicals, {nbr_map: order})}"""
    d = {}
    for a in mol.GetAtoms():
        mp = a.GetAtomMapNum()
        if not mp:
            continue
        nbrs = {}
        for b in a.GetBonds():
            o = b.GetOtherAtom(a).GetAtomMapNum()
            if o:
                nbrs[o] = round(b.GetBondTypeAsDouble(), 2)
        d[mp] = (a.GetSymbol(), a.GetFormalCharge(),
                 a.GetNumRadicalElectrons(), nbrs)
    return d


def diff_arrows(rmol, pmol):
    """从差分推出候选箭头（简化版：每个变化原子作为汇/源候选）。

    返回 [(kind, src_maps, snk_maps)]，kind ∈ {'atom','bond'}。
    这是「覆盖性」候选集，不是唯一解。
    """
    re_ = atom_env(rmol)
    pe_ = atom_env(pmol)
    keys = set(re_) & set(pe_)
    changed = []
    for k in keys:
        if re_[k] != pe_[k]:
            changed.append(k)
    lost_bonds = []
    new_bonds = []
    for k in keys:
        rb = re_[k][3]
        pb = pe_[k][3]
        for nb in set(rb) | set(pb):
            if nb not in keys:
                continue
            if nb < k:
                continue  # 只处理一次
            ro, po = rb.get(nb, 0), pb.get(nb, 0)
            if abs(ro - po) > 1e-6:
                if ro > po:
                    lost_bonds.append((k, nb, ro, po))
                else:
                    new_bonds.append((k, nb, ro, po))
    return changed, lost_bonds, new_bonds


# ---------------------------------------------------------------------------
# 2. 用执行器试「还原产物」
# ---------------------------------------------------------------------------
def try_reach(rmol, pmol):
    """尝试用 move_* 函数从 rmol 得到 pmol。

    策略：对每根变化键，按「键级增减 + 电荷方向」调用执行器。
    这是最朴素的尝试，不做完整枚举——目的只是判断「这步是否单步可达」。
    """
    fm = FloatMol.from_rdkit(rmol)
    r2f = {}
    for i in range(rmol.GetNumAtoms()):
        mp = rmol.GetAtomWithIdx(i).GetAtomMapNum()
        if mp:
            r2f[mp] = i

    target = Chem.MolToSmiles(pmol)
    changed, lost, new = diff_arrows(rmol, pmol)
    if not changed and not lost and not new:
        return "no_change", None

    # 只处理最简单情况：单根键级变化 + 电荷补偿
    attempts = []
    for (i, j, ro, po) in lost + new:
        if i not in r2f or j not in r2f:
            continue
        attempts.append(("bond", r2f[i], r2f[j], ro, po))

    for kind, i, j, ro, po in attempts[:4]:
        work = fm.copy() if hasattr(fm, "copy") else FloatMol.from_rdkit(rmol)
        try:
            if ro > po:
                # 降键级：电子流到某一端
                for tgt in (i, j):
                    w = FloatMol.from_rdkit(rmol)
                    if move_bond_electrons(w, i, j, tgt, electrons=2):
                        f = _finalize(w, "test")
                        if f is not None and f.canon_smiles() == target:
                            return "ok", f"bond {i}-{j} -> atom {tgt}"
            else:
                # 升键级：从某一端孤对流入键
                for src in (i, j):
                    w = FloatMol.from_rdkit(rmol)
                    if move_atom_electrons(w, src, j if src == i else i,
                                           electrons=2):
                        f = _finalize(w, "test")
                        if f is not None and f.canon_smiles() == target:
                            return "ok", f"atom {src} -> bond {i}-{j}"
        except Exception as e:
            continue
    return "unreached", None


# ---------------------------------------------------------------------------
# 3. 主流程
# ---------------------------------------------------------------------------
def main():
    z = zipfile.ZipFile(FLOWER)
    groups = defaultdict(list)
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= NLINES:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    z.close()

    cand = [(k, v) for k, v in groups.items() if 2 <= len(v) <= 4]
    random.seed(SEED)
    picks = random.sample(cand, min(10, len(cand)))

    report = []
    stat = Counter()
    for idx, (num, steps) in enumerate(picks, 1):
        chain = {"idx": idx, "flow_id": num, "steps": []}
        for k, st in enumerate(steps, 1):
            if ">>" not in st:
                continue
            rs, ps = st.split(">>", 1)
            rmol = Chem.MolFromSmiles(rs)
            pmol = Chem.MolFromSmiles(ps)
            if rmol is None or pmol is None:
                chain["steps"].append({"step": k, "status": "parse_fail"})
                stat["parse_fail"] += 1
                continue
            status, how = try_reach(rmol, pmol)
            changed, lost, new = diff_arrows(rmol, pmol)
            chain["steps"].append({
                "step": k,
                "status": status,
                "how": how,
                "n_changed_atoms": len(changed),
                "n_lost_bonds": len(lost),
                "n_new_bonds": len(new),
                "is_last_noop": status == "no_change",
            })
            stat[status] += 1
        report.append(chain)

    print("=== 统计 ===")
    for k, v in stat.most_common():
        print(f"  {k:<14} {v}")
    print()
    print("=== 逐步详情 ===")
    for ch in report:
        print(f"链 #{ch['idx']} ({ch['flow_id']}):")
        for s in ch["steps"]:
            flag = " [收尾空步]" if s.get("is_last_noop") else ""
            print(f"  步{s['step']}: {s['status']:<12} "
                  f"改{s.get('n_changed_atoms','?')}原子 "
                  f"断{s.get('n_lost_bonds','?')}键 "
                  f"成{s.get('n_new_bonds','?')}键  {s.get('how') or ''}{flag}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"stat": dict(stat), "chains": report}, f,
                  ensure_ascii=False, indent=2)
    print(f"\n[已保存] {OUT}")


if __name__ == "__main__":
    main()

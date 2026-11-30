# -*- coding: utf-8 -*-
"""成本测量：一个真实中间体，枚举并执行所有候选电子转移要多久？

这决定了架构是否可行：
  - 如果单状态 < 100ms → 「全枚举 + 模型打分 + 执行 top-N」可行
  - 如果单状态 > 5s    → 必须先做学出来的粗筛，连枚举都要省
"""
import time
import zipfile
from collections import defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

import sys
V5 = r"D:\dsh vm工作区\chem-toolbox-repo\技能\有机算子求解v5\project"
sys.path.insert(0, V5)

from orgop.core.polar_proposer import PolarProposer
from orgop.core.orbital_model import (lone_pair_atoms, pi_bond_atoms,
                                      empty_orbital_atoms)
from orgop.core.executor_oc import apply_orbital_pair

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"


def get_one_intermediate():
    z = zipfile.ZipFile(FLOWER)
    groups = defaultdict(list)
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= 20000:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    z.close()
    for num, chain in groups.items():
        if len(chain) < 3:
            continue
        rs = chain[0].split(">>")[0]
        mol = Chem.MolFromSmiles(rs)
        if mol is None:
            continue
        n = mol.GetNumHeavyAtoms()
        if 10 <= n <= 30:  # 中等大小，便于观察
            return num, rs, mol
    return None, None, None


def main():
    num, smi, mol = get_one_intermediate()
    if mol is None:
        print("没找到合适的例子")
        return
    print(f"样本: 链 {num}, 重原子 {mol.GetNumHeavyAtoms()}")

    lp = set(lone_pair_atoms(mol)) if lone_pair_atoms(mol) else set()
    pi = set(pi_bond_atoms(mol)) if pi_bond_atoms(mol) else set()
    em = set(empty_orbital_atoms(mol)) if empty_orbital_atoms(mol) else set()
    print(f"  孤对原子 {len(lp)}, π原子 {len(pi)}, 空轨道原子 {len(em)}")

    # 候选源/汇：孤对 + π + 空轨道
    src_atoms = sorted(lp | pi)
    snk_atoms = sorted(pi | em)
    print(f"  候选源原子 {len(src_atoms)}, 候选汇原子 {len(snk_atoms)}")

    # 1. 计时：枚举轨道对（PolarProposer）
    t0 = time.time()
    pairs = []
    try:
        for s, k in PolarProposer(mol, src_atoms, snk_atoms):
            pairs.append((s, k))
            if len(pairs) >= 200:
                break
    except Exception as e:
        print(f"  PolarProposer 出错: {e}")
    t1 = time.time()
    print(f"\n[1] 枚举轨道对: {len(pairs)} 个, 耗时 {t1-t0:.2f}s "
          f"({(t1-t0)/max(len(pairs),1)*1000:.1f}ms/个)")

    # 2. 计时：执行（apply_orbital_pair）
    t2 = time.time()
    ok = 0
    n_exec = min(50, len(pairs))
    for s, k in pairs[:n_exec]:
        try:
            out = apply_orbital_pair(mol, s, k)
            ok += len(out)
        except Exception:
            pass
    t3 = time.time()
    print(f"[2] 执行 {n_exec} 个候选: 产出 {ok} 个产物, "
          f"耗时 {t3-t2:.2f}s ({(t3-t2)/max(n_exec,1)*1000:.1f}ms/个)")

    # 3. 外推
    per_state_enum = (t1 - t0)
    per_exec = (t3 - t2) / max(n_exec, 1)
    print(f"\n[3] 外推（单状态）:")
    print(f"    全枚举 950 对:      ~{per_state_enum/max(len(pairs),1)*950:.1f}s")
    print(f"    执行 950 个:        ~{per_exec*950:.1f}s")
    print(f"    合计（全枚举+全执行）: ~{per_exec*950 + per_state_enum/max(len(pairs),1)*950:.1f}s")
    print(f"    只执行 top-50:      ~{per_exec*50:.2f}s + 打分")


if __name__ == "__main__":
    main()

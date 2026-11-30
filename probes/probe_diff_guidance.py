# -*- coding: utf-8 -*-
"""关键测量：用「当前状态 vs 最终产物」的差分，能否预测下一步真正变化的原子？

如果答案是「能」，那么候选生成就不需要盲目枚举所有原子对，
而是可以只枚举「差分指向的原子」——分支因子会小一个数量级。

测法（在多步链上）：
  for 每条链，每一步 k:
      当前状态 S_k（原始反应物 = S_0）
      最终产物 P
      下一步真正变化的原子集合 A_{k+1}（从 S_k → S_{k+1} 的差分得到）
      P 的差分集合 D_k = diff(S_k, P)

  指标：
      recall    = |A ∩ D| / |A|       下一步变化的原子，有多少在 D 里
      precision = |A ∩ D| / |D|       D 里有多少真的在下一步变化
      size      = |D|                 候选空间的规模
"""
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
NLINES = 60000
MAX_CHAINS = 600


def env(mol):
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


def diff_set(env_a, env_b):
    """两个状态之间变化的原子 map 集合"""
    keys = set(env_a) & set(env_b)
    out = {k for k in keys if env_a[k] != env_b[k]}
    out |= (set(env_a) ^ set(env_b))
    return out


def parse_state(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, None
    return mol, env(mol)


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

    stat = Counter()
    recs = []
    pres = []
    sizes = []
    chains = 0

    for num, steps in list(groups.items()):
        if chains >= MAX_CHAINS:
            break
        # 去掉收尾空步
        real = []
        prev = None
        for st in steps:
            if ">>" not in st:
                continue
            r, p = st.split(">>", 1)
            _, renv = parse_state(r)
            _, penv = parse_state(p)
            if renv is None or penv is None:
                break
            if diff_set(renv, penv):
                real.append((r, p, renv, penv))
        if len(real) < 2:
            continue
        chains += 1

        # 最终产物 = 最后一步的产物
        _, P = parse_state(real[-1][1])

        for k in range(len(real) - 1):
            # S_k = 第 k 步的反应物（首步是全部起始物）
            _, S_k = parse_state(real[k][0])
            _, P_k = parse_state(real[k][1])          # 本步产物
            _, R_next = parse_state(real[k + 1][0])   # 下一步反应物
            # 下一步真正变化的原子（本步产物 → 下一步反应物，再算下一步内部）
            _, P_next = parse_state(real[k + 1][1])
            A = diff_set(P_k, P_next) | diff_set(R_next, P_next)
            A = diff_set(S_k, P_next) - diff_set(S_k, P_k) | diff_set(P_k, P_next)

            # 差分：S_k vs 最终产物
            D = diff_set(S_k, P)
            # 本步真正变化的原子
            A_step = diff_set(S_k, P_k)

            stat["步数"] += 1
            sizes.append(len(D))
            if not D:
                stat["差分空"] += 1
                continue
            hit = len(A & D)
            stat["A 总"] += len(A)
            stat["A∩D"] += hit
            if A:
                rec = hit / len(A)
                recs.append(rec)
                stat["recall=1"] += (1 if abs(rec - 1) < 1e-9 else 0)

    print(f"链数: {chains}, 步数: {stat['步数']}\n")
    if recs:
        import statistics as st
        print("【当前状态 vs 最终产物 的差分，能预测下一步变化吗】")
        print(f"  recall  mean={st.mean(recs):.3f} median={st.median(recs):.3f}")
        print(f"  recall=1 的步占比: {stat['recall=1']}/{len(recs)} = "
              f"{stat['recall=1']/len(recs)*100:.1f}%")
        print(f"  差分集合大小 |D|: mean={st.mean(sizes):.1f} "
              f"median={st.median(sizes):.0f} max={max(sizes)}")
        print()
        print("对照：如果盲目枚举所有原子对，候选空间 = n*(n-1)/2")
        print("      用差分指导，候选空间 = |D|^2 / 2")
        print(f"      例：n=44 → 盲目 946；若 |D|≈{int(st.median(sizes))} → "
              f"差分指导 {int(st.median(sizes))**2//2}")


if __name__ == "__main__":
    main()

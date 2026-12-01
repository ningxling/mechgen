# -*- coding: utf-8 -*-
"""实验：共振式规范化能否缩小大 Δ（2026-12-01）。

## 背景

val 的 663 个 Δ>=7 原始步里，543 个（81.9%）含 >=4 处键级交替。
渲染核实（链 11 第 4 步）：真实化学只有「Cl⁻ 离去」一件事，
其余 5 处键级变化是**正电荷在共轭体系离域**导致的表示重排。

## 本实验问的问题

把每个状态规范化到「唯一的共振式」后，Δ 是否变小？

⚠️ 不预设答案。两个状态是**不同分子**（有真实的键断裂），
各自取规范形式未必让差异减少——必须实测。

## 规范化规则（确定性）

对每个分子枚举共振式，取「去 map 规范 SMILES 字典序最小」的那个。
该规则只依赖分子本身，与上下文无关，所以对同一电子结构给出同一形式。

## 正确性不变量（必须全过）

1. 元素组成不变
2. 总电荷不变
3. 原子 map 号集合不变（否则 diff 会错位）
4. 重原子骨架连接不变（共振只动键级/电荷，不动骨架）

用法：
    python probes/exp_resonance_canon.py --sample 40
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph

DATA = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower"
MAX_FORMS = 128


def canon_resonance(g: C.Graph):
    """返回 (规范化后的 Graph, 共振式数) 或 (原图, -1) 表示失败。"""
    m = C.to_rdkit(g)
    if m is None:
        return g, -1
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return g, -1
    # 记住 map 号 → 原子索引
    idx2key = {}
    for a in m.GetAtoms():
        n = a.GetAtomMapNum()
        if n:
            idx2key[a.GetIdx()] = f"m{n}"
    try:
        sup = Chem.ResonanceMolSupplier(
            m, Chem.KEKULE_ALL | Chem.ALLOW_CHARGE_SEPARATION, MAX_FORMS)
        forms = list(sup)
    except Exception:
        return g, -1
    if not forms:
        return g, -1

    best = None
    best_smi = None
    for f in forms:
        try:
            cp = Chem.Mol(f)
            for a in cp.GetAtoms():
                a.SetAtomMapNum(0)
            s = Chem.MolToSmiles(cp)
        except Exception:
            continue
        if best_smi is None or s < best_smi:
            best_smi, best = s, f
    if best is None:
        return g, -1

    # 用选中的共振式重建 Graph（保留 map 号）
    atoms = {}
    for a in best.GetAtoms():
        key = idx2key.get(a.GetIdx())
        if key is None:
            return g, -1
        atoms[key] = C.Atom(
            elem=a.GetSymbol(), charge=a.GetFormalCharge(),
            n_h=0, radicals=a.GetNumRadicalElectrons(),
            map_id=a.GetAtomMapNum())
    bonds = {}
    for b in best.GetBonds():
        k1 = idx2key.get(b.GetBeginAtomIdx())
        k2 = idx2key.get(b.GetEndAtomIdx())
        if k1 is None or k2 is None:
            return g, -1
        o = int(b.GetBondTypeAsDouble())
        bonds[(k1, k2)] = o
    return C.Graph(atoms=atoms, bonds=bonds), len(forms)


def skeleton(g: C.Graph):
    """重原子骨架（忽略键级、忽略 H）。"""
    hs = {k for k, a in g.atoms.items() if a.elem == "H"}
    return frozenset(tuple(sorted((a, b))) for (a, b), o in g.bonds.items()
                     if o > 0 and a not in hs and b not in hs)


def invariants(a: C.Graph, b: C.Graph):
    bad = []
    if C.element_tally(a) != C.element_tally(b):
        bad.append("元素组成变了")
    if sum(x.charge for x in a.atoms.values()) != sum(x.charge for x in b.atoms.values()):
        bad.append("总电荷变了")
    if set(a.atoms) != set(b.atoms):
        bad.append("map号集合变了")
    if skeleton(a) != skeleton(b):
        bad.append("重原子骨架变了")
    return bad


def align_resonance(ref: C.Graph, target: C.Graph):
    """在 target 的共振式里挑「离 ref 最近」的一个。

    ★ 这才是正确做法（2026-12-01 实测修正）。

    第一版做的是「各自取字典序最小的规范形式」，实测**反而更差**：
    30 个样本里 13 步变小(−38)、9 步变大(+43)，净 +5。
    原因：两个状态是**不同分子**，各自规范化并不最小化它们之间的差异。

    正确做法与 H 归一化同构——**对齐**而非规范化：
    在 target 的共振式集合里选使 diff(ref, ·) 最小的那个。

    ★ 单调性保证：只要枚举包含输入式本身，结果就不会比原式差。
      （下方 has_original 会验证这一点）

    安全性：共振式的元素组成/总电荷/重原子骨架完全相同（不变量已验证），
    所以这是**同一分子的不同写法**之间的选择，不改变分子身份。
    """
    m = C.to_rdkit(target)
    if m is None:
        return target, -1, False
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return target, -1, False
    idx2key = {}
    for a in m.GetAtoms():
        n = a.GetAtomMapNum()
        if n:
            idx2key[a.GetIdx()] = f"m{n}"
    try:
        sup = Chem.ResonanceMolSupplier(
            m, Chem.KEKULE_ALL | Chem.ALLOW_CHARGE_SEPARATION, MAX_FORMS)
        forms = list(sup)
    except Exception:
        return target, -1, False
    if not forms:
        return target, -1, False

    def to_graph(frm):
        atoms = {}
        for a in frm.GetAtoms():
            key = idx2key.get(a.GetIdx())
            if key is None:
                return None
            atoms[key] = C.Atom(
                elem=a.GetSymbol(), charge=a.GetFormalCharge(),
                n_h=0, radicals=a.GetNumRadicalElectrons(),
                map_id=a.GetAtomMapNum())
        bonds = {}
        for b in frm.GetBonds():
            k1 = idx2key.get(b.GetBeginAtomIdx())
            k2 = idx2key.get(b.GetEndAtomIdx())
            if k1 is None or k2 is None:
                return None
            bonds[(k1, k2)] = int(b.GetBondTypeAsDouble())
        return C.Graph(atoms=atoms, bonds=bonds)

    st_none = [0]
    best_g, best_s = target, sum(C.diff(ref, target).size())
    has_original = False
    tgt_skel = skeleton(target)
    tgt_tally = C.element_tally(target)
    tgt_charge = sum(x.charge for x in target.atoms.values())
    for f in forms:
        if f is None:          # ResonanceMolSupplier 可能产出 None 项
            st_none[0] += 1
            continue
        g = to_graph(f)
        if g is None:
            continue
        # 安全闸门：必须与原式同分子
        if (set(g.atoms) != set(target.atoms)
                or C.element_tally(g) != tgt_tally
                or sum(x.charge for x in g.atoms.values()) != tgt_charge
                or skeleton(g) != tgt_skel):
            continue
        if g.signature() == target.signature():
            has_original = True
        try:
            s = sum(C.diff(ref, g).size())
        except C.ElementMismatchError:
            continue
        if s < best_s:
            best_g, best_s = g, s
    return best_g, len(forms), has_original


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=40)
    ap.add_argument("--min-size", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    pool = []
    for rec in read_split(DATA, "val"):
        if not rec.get("graph0"):
            continue
        cn = (rec.get("provenance") or {}).get("source_chain_num")
        cur = dict_to_graph(rec["graph0"])
        for i, x in enumerate(rec.get("deltas") or []):
            d = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if x.get("kind") == "original" and sum(d.size()) >= a.min_size:
                pool.append((cn, i, cur, nxt, d))
            cur = nxt
    rng = random.Random(a.seed)
    samp = rng.sample(pool, min(a.sample, len(pool)))
    print(f"Δ>={a.min_size} 的原始步共 {len(pool)}，抽 {len(samp)} 个")

    st = Counter()
    gains = []
    ex = []
    t0 = time.time()
    for cn, i, before, after, d in samp:
        s0 = sum(d.size())
        a2, na, has_orig = align_resonance(before, after)
        if na < 0:
            st["枚举失败"] += 1
            continue
        bad = invariants(after, a2)
        if bad:
            st["★不变量破坏"] += 1
            if st["★不变量破坏"] <= 3:
                print(f"  链{cn} 第{i}步: {bad}")
            continue
        if not has_orig:
            st["⚠枚举未含原式"] += 1
        s1 = sum(C.diff(before, a2).size())
        gains.append(s0 - s1)
        st["成功比较"] += 1
        if s1 < s0:
            st["Δ变小"] += 1
            if s0 - s1 >= 4 and len(ex) < 8:
                ex.append((cn, i, s0, s1))
        elif s1 == s0:
            st["Δ不变"] += 1
        else:
            st["★Δ变大(不应发生)"] += 1

    el = time.time() - t0
    print()
    for k, v in st.most_common():
        print(f"  {k:22} {v}")
    if gains:
        pos = [g for g in gains if g > 0]
        neg = [g for g in gains if g < 0]
        print()
        print(f"  净减少 {sum(gains)} 处，平均 {sum(gains)/len(gains):+.2f}/步")
        print(f"  变小 {len(pos)} 步（共减 {sum(pos)}），"
              f"变大 {len(neg)} 步（共增 {-sum(neg)}）")
    if ex:
        print()
        for cn, i, s0, s1 in ex:
            print(f"    链{cn} 第{i}步: {s0} → {s1}")
    print(f"  耗时 {el:.1f}s（{el/max(len(samp),1):.2f}s/步）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

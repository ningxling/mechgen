# -*- coding: utf-8 -*-
"""上游数据（FlowER 的 R→P 映射）体检。

## 为什么单独体检

FlowER 的每一行是 `R>>P`，作者用 RXNMapper 之类工具做了原子映射。
映射本身的质量决定了我们的 Δ 能不能成立。

已发现的映射问题：
1. **链内 map 号改元素**（val 0.07%、test 0.13%）
   —— 同一个 map 号在不同步代表不同元素
2. **非机理聚合块**（链号 PC/PM/RS/RC，34,103 行）
   —— 把多个无关反应拼在一起

## 本脚本查 8 件事

**单步内（同一行的 R vs P）**
  U1. map 号集合是否一致（R 有的 P 也有）—— 不一致说明原子凭空增删
  U2. 同一 map 号的元素是否一致（单步内）
  U3. 元素守恒（总量）
  U4. 电荷守恒
  U5. 单侧分子内是否有重复 map 号
  U6. 是否有 map 号为 0 的原子（未映射）

**分子结构**
  U7. 键级是否合法（1/2/3，不含 1.5）
  U8. 价态是否合法

## 输出

按 split 汇总，每项给比例和样例。
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.flower import _open_flower_text

FLOWER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
PS = Chem.SmilesParserParams()
PS.removeHs = False


def _parse(smi: str) -> Optional[Chem.Mol]:
    return Chem.MolFromSmiles(smi, PS)


def _map_info(m: Chem.Mol) -> Dict[int, str]:
    """map 号 → 元素（若重复，后一个覆盖）。"""
    out: Dict[int, str] = {}
    for a in m.GetAtoms():
        mp = a.GetAtomMapNum()
        if mp:
            out[mp] = a.GetSymbol()
    return out


def _dup_maps(m: Chem.Mol) -> List[int]:
    seen = defaultdict(int)
    for a in m.GetAtoms():
        mp = a.GetAtomMapNum()
        if mp:
            seen[mp] += 1
    return [k for k, v in seen.items() if v > 1]


def _has_bad_order(m: Chem.Mol) -> bool:
    """是否有「非法」键级。

    ★ 芳香键（AROMATIC, 1.5）是**合法**的——FlowER 的 SMILES 用芳香小写
      （c1ccccc1），RDKit 解析后就是 1.5。把它当非法会误报 95%
      （2026-11-30 实测，是审计脚本自己的 bug）。
      真正非法的只有「既不是 1/2/3，也不是芳香」的键。
    """
    for b in m.GetBonds():
        if b.GetBondType() == Chem.BondType.AROMATIC:
            continue
        v = b.GetBondTypeAsDouble()
        if abs(v - round(v)) > 1e-6:
            return True
    return False


def _valence_bad(m: Chem.Mol) -> int:
    """返回价态不合法的原子数（用 RDKit 自己的判断）。"""
    n = 0
    for a in m.GetAtoms():
        try:
            _ = a.GetTotalValence()
        except Exception:
            n += 1
    return n


def check(split: str, max_lines: Optional[int] = None,
          verbose: bool = True) -> Dict[str, Any]:
    stat = Counter()
    samples: Dict[str, List[str]] = defaultdict(list)
    t0 = time.time()

    text = _open_flower_text(FLOWER, split)
    n_line = 0
    # 链级：map 号 → 元素
    cur_num: Optional[str] = None
    chain_map: Dict[int, str] = {}
    chain_conflicts: List[str] = []

    def flush_chain():
        if cur_num is None:
            return
        if chain_conflicts:
            stat["U9_链内map改元素"] += 1
            if len(samples["U9"]) < 5:
                samples["U9"].append(f"链 {cur_num}: {chain_conflicts[:4]}")
        else:
            stat["U9_正常链"] += 1

    try:
        for line in text:
            n_line += 1
            if max_lines and n_line > max_lines:
                break
            s = line.rstrip("\n")
            if "|" not in s or ">>" not in s:
                continue
            body, num = s.rsplit("|", 1)
            num = num.strip()
            if num != cur_num:
                flush_chain()
                cur_num = num
                chain_map = {}
                chain_conflicts = []

            rs, ps = body.split(">>", 1)
            stat["行"] += 1
            if rs == ps:
                stat["空步"] += 1
                continue
            rm, pm = _parse(rs), _parse(ps)
            if rm is None or pm is None:
                stat["解析失败"] += 1
                continue
            stat["有效步"] += 1

            rmap, pmap = _map_info(rm), _map_info(pm)

            # U1 map 集合一致
            if set(rmap) != set(pmap):
                stat["U1_map集合不同"] += 1
                if len(samples["U1"]) < 3:
                    only_r = sorted(set(rmap) - set(pmap))[:3]
                    only_p = sorted(set(pmap) - set(rmap))[:3]
                    samples["U1"].append(
                        f"链{num}: 只在R={only_r} 只在P={only_p}")

            # U2 单步内同 map 号元素一致
            diff_elem = [(k, rmap[k], pmap[k]) for k in (set(rmap) & set(pmap))
                         if rmap[k] != pmap[k]]
            if diff_elem:
                stat["U2_单步内元素不一致"] += 1
                if len(samples["U2"]) < 3:
                    samples["U2"].append(f"链{num}: {diff_elem[:3]}")

            # U3 元素守恒
            ta = Counter()
            tb = Counter()
            for m, t in ((rm, ta), (pm, tb)):
                for a in m.GetAtoms():
                    t[a.GetSymbol()] += 1
            if ta != tb:
                stat["U3_元素不守恒"] += 1
                if len(samples["U3"]) < 3:
                    d = {k: (ta.get(k, 0), tb.get(k, 0))
                         for k in set(ta) | set(tb) if ta.get(k) != tb.get(k)}
                    samples["U3"].append(f"链{num}: {d}")

            # U4 电荷守恒
            qa = sum(a.GetFormalCharge() for a in rm.GetAtoms())
            qb = sum(a.GetFormalCharge() for a in pm.GetAtoms())
            if qa != qb:
                stat["U4_电荷不守恒"] += 1
                if len(samples["U4"]) < 3:
                    samples["U4"].append(f"链{num}: {qa} → {qb}")

            # U5 单侧重复 map
            dr, dp = _dup_maps(rm), _dup_maps(pm)
            if dr or dp:
                stat["U5_重复map号"] += 1
                if len(samples["U5"]) < 3:
                    samples["U5"].append(f"链{num}: R重复{dr[:3]} P重复{dp[:3]}")

            # U6 未映射原子
            ur = sum(1 for a in rm.GetAtoms() if not a.GetAtomMapNum())
            up_ = sum(1 for a in pm.GetAtoms() if not a.GetAtomMapNum())
            if ur or up_:
                stat["U6_未映射原子"] += 1
                if len(samples["U6"]) < 3:
                    samples["U6"].append(f"链{num}: R={ur} P={up_}")

            # U7 非法键级
            if _has_bad_order(rm) or _has_bad_order(pm):
                stat["U7_非法键级"] += 1
                if len(samples["U7"]) < 3:
                    samples["U7"].append(f"链{num}")

            # U8 价态
            vb = _valence_bad(rm) + _valence_bad(pm)
            if vb:
                stat["U8_价态违规"] += 1

            # U9 链内 map 元素一致性
            for mp, el in list(rmap.items()) + list(pmap.items()):
                prev = chain_map.get(mp)
                if prev is None:
                    chain_map[mp] = el
                elif prev != el:
                    chain_conflicts.append(f"m{mp}:{prev}→{el}")
        flush_chain()
    finally:
        text.close()

    el = time.time() - t0
    stat["elapsed_sec"] = round(el, 1)

    if verbose:
        print(f"\n{'='*70}")
        print(f"{split}: {n_line:,} 行, {stat['有效步']:,} 有效步, 耗时 {el:.0f}s")
        print(f"{'='*70}")
        total = max(stat["有效步"], 1)
        checks = [
            ("U1 map 集合不同（原子凭空增删）", "U1_map集合不同"),
            ("U2 单步内同 map 改元素", "U2_单步内元素不一致"),
            ("U3 元素不守恒", "U3_元素不守恒"),
            ("U4 电荷不守恒", "U4_电荷不守恒"),
            ("U5 同一分子内重复 map 号", "U5_重复map号"),
            ("U6 存在未映射原子", "U6_未映射原子"),
            ("U7 非法键级（1.5 等）", "U7_非法键级"),
            ("U8 价态违规", "U8_价态违规"),
        ]
        for label, key in checks:
            v = stat[key]
            flag = "✓" if v == 0 else "✗"
            print(f"  {flag} {label:34} {v:>8,}  {v/total*100:>6.2f}%")
        chains = stat["U9_正常链"] + stat["U9_链内map改元素"]
        v9 = stat["U9_链内map改元素"]
        print(f"  {'✓' if v9 == 0 else '✗'} {'U9 链内 map 改元素':34} "
              f"{v9:>8,}  {v9/max(chains,1)*100:>6.2f}%  (共 {chains:,} 链)")
        if samples:
            print(f"\n  样例:")
            for k, v in samples.items():
                for x in v[:2]:
                    print(f"    [{k}] {x}")

    return dict(stat)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-lines", type=int, default=None)
    a = ap.parse_args(argv)
    check(a.split, max_lines=a.max_lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())

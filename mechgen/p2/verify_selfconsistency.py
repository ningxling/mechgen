# -*- coding: utf-8 -*-
"""数据自洽性全量体检。

## 验什么

对每条记录、每一步，检查：

    apply(graph0, Δ₁..Δᵢ) 的 signature  ==  记录里第 i 步的 expect

其中 `expect = sha256(signature)[:8]`。

**这是最基本的一条**：如果它不成立，说明 diff/apply/serialize
这三者有一处不自洽，数据就是错的。

## 为什么单独查

之前的「100% 可重放」只检查了 `apply` **不返回 None**，
没检查结果**是否等于目标**。两者差别很大：
- apply 成功但结果错了 → 仍然是坏数据
- 例如 `diff` 漏记录某个字段时，apply 会"成功"地少改一点

## 还要查的

1. `expect` 与实际重放结果是否一致（核心）
2. Δ 里的键引用是否都在当前状态里
3. Δ 里的 atom_changes 引用的原子是否存在
4. 重放过程中的价态违规数（不阻断但记录）
5. 记录内部字段一致性（n_steps vs len(deltas)）

用法：
    python -m mechgen.p2.verify_selfconsistency [--split val]
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.io import SPLITS, list_shards, read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph, expect_of

DATA_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")


def check_split(split: str, verbose: bool = True) -> Dict[str, Any]:
    stat = Counter()
    bad_examples = []
    t0 = time.time()

    for rec in read_split(DATA_DIR, split):
        st = rec.get("status")
        stat[f"status:{st}"] += 1

        # 特殊块 / 失败链没有 graph0，跳过重放
        if not rec.get("graph0"):
            stat["no_graph0"] += 1
            continue

        deltas = rec.get("deltas") or []
        stat["chains"] += 1

        # 字段一致性
        if rec.get("n_steps") != len(deltas):
            stat["BAD:n_steps_mismatch"] += 1
            if len(bad_examples) < 5:
                bad_examples.append(
                    (rec["chain_id"], "n_steps", rec.get("n_steps"), len(deltas)))

        cur = dict_to_graph(rec["graph0"])
        for i, d in enumerate(deltas):
            stat["steps"] += 1
            dd = dict_to_delta(d)

            # 2) Δ 引用检查
            for (a, b, o) in dd.bond_changes:
                if a not in cur.atoms or b not in cur.atoms:
                    stat["BAD:bond_ref_missing"] += 1
            for (k, *_r) in dd.atom_changes:
                if k not in cur.atoms:
                    stat["BAD:atom_ref_missing"] += 1
            for k in dd.removed_atoms:
                if k not in cur.atoms:
                    stat["BAD:removed_missing"] += 1

            # 1) 核心：apply 后 signature 是否等于 expect
            nxt, probs = C.apply_checked(cur, dd, strict_valence=False)
            if nxt is None:
                stat["BAD:apply_failed"] += 1
                if len(bad_examples) < 5:
                    bad_examples.append((rec["chain_id"], i, "apply", probs[:2]))
                break

            if expect_of(nxt) != d.get("expect"):
                stat["BAD:expect_mismatch"] += 1
                if len(bad_examples) < 5:
                    bad_examples.append(
                        (rec["chain_id"], i, "expect",
                         expect_of(nxt), d.get("expect")))
            else:
                stat["expect_ok"] += 1

            # 4) 价态违规（不阻断，记录数量）
            v = C.valence_violation_keys(nxt)
            if v:
                stat["steps_with_valence_violation"] += 1
                stat["valence_violation_atoms"] += len(v)
                for k in v:
                    stat[f"valence_element:{nxt.atoms[k].elem}"] += 1

            cur = nxt

    el = time.time() - t0
    stat["elapsed_sec"] = round(el, 1)
    if verbose:
        print(f"\n=== {split} ===")
        print(f"  链 {stat['chains']:,}  步 {stat['steps']:,}  耗时 {el:.0f}s")
        print(f"  expect 一致: {stat['expect_ok']:,}")
        bad = {k: v for k, v in stat.items() if k.startswith("BAD:")}
        if bad:
            print(f"  ✗ 问题: {bad}")
        else:
            print(f"  ✓ 无 BAD 项")
        if stat["steps_with_valence_violation"]:
            print(f"  ⚠ 含价态违规的步: {stat['steps_with_valence_violation']:,} "
                  f"({stat['steps_with_valence_violation']/max(stat['steps'],1)*100:.3f}%)")
            elems = {k.split(":")[1]: v for k, v in stat.items()
                     if k.startswith("valence_element:")}
            print(f"    按元素: {elems}")
        for ex in bad_examples:
            print(f"    例: {ex}")

    return dict(stat)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None, choices=list(SPLITS) + [None])
    a = ap.parse_args(argv)

    print("=" * 76)
    print("数据自洽性体检：apply(状态, Δ) 是否精确等于 expect")
    print("=" * 76)

    splits = [a.split] if a.split else list(SPLITS)
    total = Counter()
    for sp in splits:
        if not list_shards(DATA_DIR, sp):
            continue
        st = check_split(sp)
        for k, v in st.items():
            if isinstance(v, (int, float)):
                total[k] += v

    print("\n" + "=" * 76)
    print(f"合计: 链 {total['chains']:,}  步 {total['steps']:,}  "
          f"expect 一致 {total['expect_ok']:,}")
    bad = {k: v for k, v in total.items() if k.startswith("BAD:")}
    if bad:
        print(f"✗ 存在不自洽: {bad}")
    else:
        print("✓ 全部自洽")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

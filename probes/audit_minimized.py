# -*- coding: utf-8 -*-
"""最小化数据独立全量验收：并行读源+最小化，逐链验化学身份/连续性/expect。

验收标准（用户决策3）：
  - 每个新状态去map化学身份 == 原状态（重映射不改化学）；
  - 新链自洽（apply→expect）+ 连续；
  - graph0 不变；无图记录原样保留；
  - 统计 Δ 缩减、重原子交换数。
零 BAD 才通过。流式有界内存。
"""
from __future__ import annotations
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.io import read_split, SPLITS, list_shards
from mechgen.p2.minimize_chain import verify_chain
from mechgen.p2.schema import dict_to_delta
from mechgen.p2.audit_mapping import _size


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(ROOT / "data" / "flower_split_v1"))
    ap.add_argument("--minimized", default=str(ROOT / "data" / "flower_minimized_v1"))
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--changed-only", action="store_true",
                    help="只完整重放改动的链；未改动链仅确认与源字节一致（阶段3已验）")
    a = ap.parse_args(argv)
    splits = a.splits or SPLITS
    grand = Counter()
    all_bad = 0
    for sp in splits:
        if not list_shards(Path(a.minimized), sp):
            continue
        n = 0; bad = 0; gain = 0; min_steps = 0; heavy = 0; n_changed = 0; n_unchanged = 0
        bad_examples = []
        src_iter = read_split(a.source, sp)
        min_iter = read_split(a.minimized, sp)
        for orig, new in zip(src_iter, min_iter):
            n += 1
            if orig["chain_id"] != new["chain_id"]:
                bad += 1; bad_examples.append((orig["chain_id"], "chain_id 错位")); continue
            mm = (new.get("meta") or {}).get("minimized") or {}
            changed = mm.get("gain_total", 0) > 0
            if a.changed_only and not changed:
                # 未改动链：化学内容必须与源完全一致（否则说明被意外改动）
                if orig.get("graph0") != new.get("graph0") or orig.get("deltas") != new.get("deltas"):
                    bad += 1
                    if len(bad_examples) < 5:
                        bad_examples.append((orig["chain_id"], "未改动链却与源不一致"))
                n_unchanged += 1
                continue
            n_changed += 1
            probs = verify_chain(orig, new)
            if probs:
                bad += 1
                if len(bad_examples) < 5:
                    bad_examples.append((orig["chain_id"], probs[:2]))
            gain += mm.get("gain_total", 0)
            min_steps += mm.get("minimized", 0)
            heavy += mm.get("heavy_swaps", 0)
        grand["chains"] += n; grand["bad"] += bad; grand["gain"] += gain
        grand["min_steps"] += min_steps; grand["heavy"] += heavy
        grand["changed"] += n_changed; grand["unchanged"] += n_unchanged
        all_bad += bad
        print(f"{sp}: 链{n} 改动{n_changed} 未改动{n_unchanged} BAD{bad} "
              f"Δ总减{gain} 最小化步{min_steps} 重原子交换{heavy}")
        for cid, pr in bad_examples:
            print("   BAD", cid, pr)
    print(f"\n合计 链{grand['chains']} 改动{grand['changed']} 未改动{grand['unchanged']} "
          f"BAD{all_bad} Δ总减{grand['gain']} 最小化步{grand['min_steps']} 重原子交换{grand['heavy']}")
    print("✓ 验收通过（零BAD）" if all_bad == 0 else "✗ 验收失败")
    return 0 if all_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

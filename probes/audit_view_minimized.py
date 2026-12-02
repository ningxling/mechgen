# -*- coding: utf-8 -*-
"""最小化训练视图 changed-only 验收。

未改动链：新视图对必须与已验过的防泄漏视图(split-v1)逐字段一致（跳过重放）。
改动链：完整重放 apply→expect + 终点判等。只驻留改动链上下文。
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split, SPLITS, read_shard
from mechgen.p2.schema import dict_to_graph, dict_to_delta, expect_of
from mechgen.p2 import training_view as TV

NEW_ROOT = Path(r"D:\dsh vm工作区\.tmp\mechgen-training-view-minimized-v1")
OLD_ROOT = Path(r"D:\dsh vm工作区\.tmp\mechgen-training-view-split-v1")
MIN_DATA = ROOT / "data" / "flower_minimized_v1"
OLD_DATA = ROOT / "data" / "flower_split_v1"


def changed_ids(split):
    s = set()
    for rec in read_split(str(MIN_DATA), split):
        mm = (rec.get("meta") or {}).get("minimized") or {}
        if mm.get("gain_total", 0) > 0:
            s.add(rec["chain_id"])
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=None)
    a = ap.parse_args(argv)
    splits = a.splits or SPLITS
    tot_bad = 0
    for sp in splits:
        ch = changed_ids(sp)
        # 只驻留改动链上下文
        info = TV._validate_manifest(NEW_ROOT, MIN_DATA, sp, False)["splits"][sp]
        ctx = {}
        for rec in read_shard(NEW_ROOT / sp / info["context_file"], strict=True):
            if rec.get("chain_id") in ch:
                ctx[rec["chain_id"]] = rec
        new_it = TV.iter_pairs(NEW_ROOT, MIN_DATA, sp, attach_context=False)
        old_it = TV.iter_pairs(OLD_ROOT, OLD_DATA, sp, attach_context=False)
        n = 0; nch = 0; nun = 0; bad = 0; term = 0
        examples = []
        for np, op in zip(new_it, old_it):
            n += 1
            cid = np["chain_id"]
            if np["chain_id"] != op["chain_id"] or np["step"] != op["step"]:
                bad += 1; examples.append((cid, "链/步错位")); continue
            if cid not in ch:
                # 未改动：逐字段一致
                if (np.get("state") != op.get("state") or np.get("delta") != op.get("delta")
                        or np.get("expect") != op.get("expect")
                        or np.get("is_terminal") != op.get("is_terminal")):
                    bad += 1
                    if len(examples) < 5:
                        examples.append((cid, "未改动链对与旧视图不一致"))
                nun += 1
                continue
            nch += 1
            try:
                state = dict_to_graph(np["state"]); dd = dict_to_delta(np["delta"])
                nxt, why = C.apply_checked(state, dd, strict_valence=False)
                if nxt is None:
                    raise ValueError(f"apply失败 {why}")
                if expect_of(nxt) != np["expect"]:
                    raise ValueError("expect不符")
                if np.get("is_terminal"):
                    tgt = dict_to_graph(ctx[cid]["target_graph"])
                    if nxt.signature() != tgt.signature():
                        raise ValueError("终点不符")
                    term += 1
            except Exception as e:
                bad += 1
                if len(examples) < 5:
                    examples.append((cid, str(e)))
        tot_bad += bad
        print(f"{sp}: 对{n} 改动{nch} 未改动{nun} 终点{term} BAD{bad}")
        for cid, e in examples:
            print("   BAD", cid, e)
    print("✓ 视图验收通过（零BAD）" if tot_bad == 0 else "✗ 视图验收失败")
    return 0 if tot_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""从已写盘的主数据生成统计报告（stats_parse.json）。

用于：
1. build 因崩溃未能输出统计时补救
2. 定期复核

不改动主数据，只读。
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.p2.io import SPLITS, list_shards, load_index, read_split

OUT_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")


def collect(out_dir: Path, split: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "split": split, "chains": 0, "steps": 0,
        "status": Counter(), "breaks": Counter(),
        "empty_steps": 0, "parse_fail_mols": 0,
        "steps_by_kind": Counter(),
        "heavy_atoms": [],
        "shards": len(list_shards(out_dir, split)),
    }
    for rec in read_split(out_dir, split):
        out["chains"] += 1
        ds = rec.get("deltas") or []
        out["steps"] += len(ds)
        st = rec.get("status", "?")
        out["status"][st] += 1
        for d in ds:
            out["steps_by_kind"][d.get("kind", "?")] += 1
        diag = (rec.get("meta") or {}).get("diag") or {}
        out["empty_steps"] += diag.get("n_empty", 0)
        out["parse_fail_mols"] += diag.get("n_parse_fail", 0)
        for b in diag.get("breaks") or []:
            out["breaks"][b] += 1
        ha = (rec.get("meta") or {}).get("heavy_atoms")
        if isinstance(ha, int):
            out["heavy_atoms"].append(ha)

    out["status"] = dict(out["status"])
    out["breaks"] = dict(out["breaks"])
    out["steps_by_kind"] = dict(out["steps_by_kind"])
    ha = out.pop("heavy_atoms")
    if ha:
        ha.sort()
        out["heavy_atoms_stats"] = {
            "n": len(ha), "min": ha[0], "max": ha[-1],
            "median": ha[len(ha) // 2],
        }
    idx = load_index(out_dir, split) or {}
    out["index_total"] = idx.get("total_records")
    out["index_duplicates"] = idx.get("duplicate_chain_ids", 0)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    out_dir = Path(a.out)

    allst: Dict[str, Any] = {}
    grand = {"chains": 0, "steps": 0, "status": Counter(), "breaks": Counter()}
    for sp in SPLITS:
        if not list_shards(out_dir, sp):
            continue
        st = collect(out_dir, sp)
        allst[sp] = st
        grand["chains"] += st["chains"]
        grand["steps"] += st["steps"]
        for k, v in st["status"].items():
            grand["status"][k] += v
        for k, v in st["breaks"].items():
            grand["breaks"][k] += v
        print(f"{sp:6} 链 {st['chains']:>8,}  步 {st['steps']:>9,}  "
              f"shards {st['shards']}")

    allst["_total"] = {
        "chains": grand["chains"], "steps": grand["steps"],
        "status": dict(grand["status"]),
        "breaks": dict(grand["breaks"]),
    }
    p = out_dir / "stats_parse.json"
    p.write_text(json.dumps(allst, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    print(f"\n总计 链 {grand['chains']:,}  步 {grand['steps']:,}")
    print(f"status {dict(grand['status'])}")
    print(f"已写入 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

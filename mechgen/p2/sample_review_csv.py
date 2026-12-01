# -*- coding: utf-8 -*-
"""阶段 7：分层抽样 CSV（流式蓄水池采样，确定性种子，内存有界）。

按 Δ 规模/类型分层抽样步，供化学复核与审计追溯。只读，不改数据。
"""
from __future__ import annotations
import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mechgen.p2.io import SPLITS, list_shards, read_split

CATEGORIES = ["ordinary_d1_3", "medium_d4_8", "big_d9plus", "bridge", "defect"]


def _size(d):
    return len(d.get("atom") or []) + len(d.get("bond") or [])


def _category(rec, d):
    st = rec.get("status", "?")
    if st in ("map_conflict", "delta_fail", "special_block"):
        return "defect"
    if d.get("kind") == "bridge":
        return "bridge"
    sz = _size(d)
    if sz >= 9:
        return "big_d9plus"
    if sz >= 4:
        return "medium_d4_8"
    return "ordinary_d1_3"


def sample(data_dir: Path, per_cat: int, seed: int):
    rng = random.Random(seed)
    reservoir = {c: [] for c in CATEGORIES}
    seen = {c: 0 for c in CATEGORIES}
    for sp in SPLITS:
        if not list_shards(data_dir, sp):
            continue
        for rec in read_split(str(data_dir), sp):
            meta = rec.get("meta") or {}
            for i, d in enumerate(rec.get("deltas") or []):
                cat = _category(rec, d)
                row = {
                    "chain_id": rec["chain_id"], "split": sp, "step": i,
                    "kind": d.get("kind"), "delta_size": _size(d),
                    "status": rec.get("status"),
                    "fingerprint": meta.get("fingerprint", ""),
                    "heavy_atoms": meta.get("heavy_atoms", ""),
                    "category": cat,
                }
                seen[cat] += 1
                res = reservoir[cat]
                if len(res) < per_cat:
                    res.append(row)
                else:
                    j = rng.randint(0, seen[cat] - 1)
                    if j < per_cat:
                        res[j] = row
    rows = [r for c in CATEGORIES for r in reservoir[c]]
    return rows, seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="阶段7：分层抽样 CSV")
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_split_v1"))
    ap.add_argument("--per-cat", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    data_dir = Path(a.data)
    rows, seen = sample(data_dir, a.per_cat, a.seed)
    out = Path(a.out) if a.out else data_dir / "sample_review.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["category", "chain_id", "split", "step",
                                          "kind", "delta_size", "status",
                                          "fingerprint", "heavy_atoms"])
        w.writeheader()
        w.writerows(rows)
    print("各层总体步数:", seen)
    print(f"抽样 {len(rows)} 行（每层≤{a.per_cat}）→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

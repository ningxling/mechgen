# -*- coding: utf-8 -*-
"""阶段 7：最终综合统计（流式有界内存，跑防泄漏新切分）。

汇总：链/步/status、original/bridge 双分母比例、原始步 Δ 规模分布、
heavy_atoms、指纹去重（阶段5）、独立 benchmark（阶段6）。只读，不改数据。
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mechgen.p2.io import SPLITS, list_shards, load_index, read_split


def _delta_size(d: Dict[str, Any]) -> int:
    # 序列化 delta 用短键 atom/bond（对应 Delta.atom_changes/bond_changes）；
    # 与 Delta.size() 及阶段3报告口径一致：原子变化数 + 键变化数。
    return len(d.get("atom") or []) + len(d.get("bond") or [])


def collect(data_dir: Path, split: str) -> Dict[str, Any]:
    out = {
        "split": split, "chains": 0, "steps": 0,
        "status": Counter(), "steps_by_kind": Counter(),
        "chains_with_bridge": 0, "heavy_atoms": [],
        "orig_delta_hist": Counter(), "orig_delta_ge9": 0,
        "orig_delta_ge12": 0, "orig_delta_max": 0,
        "orig_atom_bond_total": 0,
        "shards": len(list_shards(data_dir, split)),
    }
    for rec in read_split(str(data_dir), split):
        out["chains"] += 1
        ds = rec.get("deltas") or []
        out["steps"] += len(ds)
        out["status"][rec.get("status", "?")] += 1
        has_bridge = False
        for d in ds:
            kind = d.get("kind", "?")
            out["steps_by_kind"][kind] += 1
            if kind == "bridge":
                has_bridge = True
            elif kind == "original":
                sz = _delta_size(d)
                out["orig_delta_hist"][sz] += 1
                out["orig_atom_bond_total"] += sz
                out["orig_delta_ge9"] += sz >= 9
                out["orig_delta_ge12"] += sz >= 12
                out["orig_delta_max"] = max(out["orig_delta_max"], sz)
        out["chains_with_bridge"] += has_bridge
        ha = (rec.get("meta") or {}).get("heavy_atoms")
        if isinstance(ha, int):
            out["heavy_atoms"].append(ha)
    ha = out.pop("heavy_atoms")
    if ha:
        ha.sort()
        out["heavy_atoms_stats"] = {"n": len(ha), "min": ha[0], "max": ha[-1],
                                    "median": ha[len(ha) // 2]}
    out["orig_delta_hist"] = {str(k): v for k, v in sorted(out["orig_delta_hist"].items())}
    out["status"] = dict(out["status"])
    out["steps_by_kind"] = dict(out["steps_by_kind"])
    idx = load_index(data_dir, split) or {}
    out["index_total"] = idx.get("total_records")
    out["index_duplicates"] = idx.get("duplicate_chain_ids", 0)
    return out


def build(data_dir: Path, fp_manifest: Path, bench_manifest: Path) -> Dict[str, Any]:
    data_dir = Path(data_dir)
    allst = {}
    grand = {"chains": 0, "steps": 0, "status": Counter(),
             "steps_by_kind": Counter(), "chains_with_bridge": 0,
             "orig_delta_ge9": 0, "orig_delta_ge12": 0, "orig_delta_max": 0,
             "orig_atom_bond_total": 0, "orig_delta_hist": Counter()}
    for sp in SPLITS:
        if not list_shards(data_dir, sp):
            continue
        st = collect(data_dir, sp)
        allst[sp] = st
        grand["chains"] += st["chains"]
        grand["steps"] += st["steps"]
        grand["chains_with_bridge"] += st["chains_with_bridge"]
        grand["orig_delta_ge9"] += st["orig_delta_ge9"]
        grand["orig_delta_ge12"] += st["orig_delta_ge12"]
        grand["orig_delta_max"] = max(grand["orig_delta_max"], st["orig_delta_max"])
        grand["orig_atom_bond_total"] += st["orig_atom_bond_total"]
        for k, v in st["status"].items():
            grand["status"][k] += v
        for k, v in st["steps_by_kind"].items():
            grand["steps_by_kind"][k] += v
        for k, v in st["orig_delta_hist"].items():
            grand["orig_delta_hist"][int(k)] += v
        print(f"{sp:6} 链 {st['chains']:>8,} 步 {st['steps']:>9,} "
              f"original {st['steps_by_kind'].get('original',0):>9,} "
              f"bridge {st['steps_by_kind'].get('bridge',0):>8,}", flush=True)

    orig = grand["steps_by_kind"].get("original", 0)
    bridge = grand["steps_by_kind"].get("bridge", 0)
    total_steps = grand["steps"]
    total_chains = grand["chains"]
    grand_out = {
        "chains": total_chains, "steps": total_steps,
        "status": dict(grand["status"]),
        "steps_by_kind": dict(grand["steps_by_kind"]),
        "original_steps": orig, "bridge_steps": bridge,
        "chains_with_bridge": grand["chains_with_bridge"],
        "bridge_chain_proportion": round(grand["chains_with_bridge"] / total_chains, 4) if total_chains else 0,
        "bridge_step_proportion": round(bridge / total_steps, 4) if total_steps else 0,
        "orig_atom_bond_total": grand["orig_atom_bond_total"],
        "orig_delta_ge9": grand["orig_delta_ge9"],
        "orig_delta_ge12": grand["orig_delta_ge12"],
        "orig_delta_max": grand["orig_delta_max"],
        "orig_delta_hist": {str(k): v for k, v in sorted(grand["orig_delta_hist"].items())},
    }
    allst["_total"] = grand_out
    if Path(fp_manifest).exists():
        allst["_fingerprint"] = json.loads(Path(fp_manifest).read_text(encoding="utf-8"))
    if Path(bench_manifest).exists():
        allst["_benchmark"] = json.loads(Path(bench_manifest).read_text(encoding="utf-8"))
    return allst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="阶段7：最终综合统计")
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_split_v1"))
    ap.add_argument("--fp", default=str(ROOT / "data" / "fingerprint_split_parallel_v1" / "manifest.json"))
    ap.add_argument("--bench", default=str(ROOT / "data" / "benchmark_independent_v1" / "manifest.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    data_dir = Path(a.data)
    allst = build(data_dir, Path(a.fp), Path(a.bench))
    out = Path(a.out) if a.out else data_dir / "stats_final.json"
    out.write_text(json.dumps(allst, ensure_ascii=False, indent=2), encoding="utf-8")
    t = allst["_total"]
    print(f"\n总计 链 {t['chains']:,} 步 {t['steps']:,}")
    print(f"original {t['original_steps']:,} bridge {t['bridge_steps']:,}")
    print(f"含bridge链比例 {t['bridge_chain_proportion']:.1%}  bridge步比例 {t['bridge_step_proportion']:.1%}")
    print(f"原始步 Δ≥9 {t['orig_delta_ge9']:,}  Δ≥12 {t['orig_delta_ge12']:,}  max {t['orig_delta_max']}")
    print(f"已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

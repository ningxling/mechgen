# -*- coding: utf-8 -*-
"""全量链级最小Δ → 提议层 data/flower_minimized_v1（源数据不动）。

用户决策3：Δ≥8 original 步无约束最小Δ，permutation 传播保持连续。
无图记录/最小化失败记录原样保留（兜底，不静默丢）。流式有界内存。
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mechgen.p2.io import read_split, SPLITS, ChainWriter, list_shards
from mechgen.p2.minimize_chain import minimize_chain


def build(data_dir: Path, out_dir: Path, min_size: int = 8, splits=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = splits or SPLITS
    summary = {}
    for sp in splits:
        if not list_shards(data_dir, sp):
            continue
        t0 = time.time()
        st = {"chains": 0, "minimized_steps": 0, "gain_total": 0,
              "heavy_swaps": 0, "no_graph_kept": 0, "fallback_original": 0}
        with ChainWriter(out_dir, sp) as w:
            for rec in read_split(str(data_dir), sp):
                st["chains"] += 1
                new, stats = minimize_chain(rec, min_size)
                if new is None:
                    if stats.get("skip") == "no_graph":
                        st["no_graph_kept"] += 1
                        w.write(rec)
                    else:
                        st["fallback_original"] += 1
                        w.write(rec)
                    continue
                st["minimized_steps"] += stats.get("minimized", 0)
                st["gain_total"] += stats.get("gain_total", 0)
                st["heavy_swaps"] += stats.get("heavy_swaps", 0)
                w.write(new)
                if st["chains"] % 20000 == 0:
                    print(f"  {sp}: {st['chains']} 链 …", flush=True)
        st["seconds"] = round(time.time() - t0, 1)
        summary[sp] = st
        print(f"{sp}: 链{st['chains']} 最小化步{st['minimized_steps']} "
              f"总减{st['gain_total']} 重原子交换{st['heavy_swaps']} "
              f"无图保留{st['no_graph_kept']} 兜底{st['fallback_original']} "
              f"用时{st['seconds']}s", flush=True)
    man = {"source": str(data_dir), "min_size": min_size,
           "version": "minimized-unconstrained-v1", "splits": summary}
    (out_dir / "minimize_manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_split_v1"))
    ap.add_argument("--out", default=str(ROOT / "data" / "flower_minimized_v1"))
    ap.add_argument("--min-size", type=int, default=8)
    ap.add_argument("--splits", nargs="*", default=None)
    a = ap.parse_args(argv)
    build(Path(a.data), Path(a.out), a.min_size, a.splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

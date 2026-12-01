# -*- coding: utf-8 -*-
"""P3 数据准备：最终 train 字段覆盖直方图（开工清单硬项）。

决定首版提议器支持哪些动作类型（规范§3.5）：
  - 全量统计 original 步各 Δ 字段类型覆盖（atom/bond/add/del/chiral/iso/stereo/dir）；
  - 抽样重放精确分解 atom 子字段（charge/radical/n_h 真实变化）与状态级覆盖。
零覆盖字段单列，不静默宣称学会。只读，流式有界内存。
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph

FIELDS = ["atom", "bond", "add", "del", "chiral", "iso", "stereo", "dir"]


def coverage(data_dir: Path, split: str = "train", sample_replay: int = 2000):
    field_steps = Counter()
    field_entries = Counter()
    orig_steps = 0
    chains = 0
    # 抽样重放：atom 子字段真实变化 + 状态级覆盖
    sub_changed = Counter()      # charge/radical/n_h 实际变化的原子次数
    sub_nonzero_new = Counter()  # 新值非零（上界）
    state_atoms = 0
    state_nonzero = Counter()    # charge/radical/isotope/chiral 非零原子
    replayed_chains = 0
    replayed_steps = 0

    for rec in read_split(str(data_dir), split):
        if not rec.get("graph0"):
            continue
        chains += 1
        do_replay = replayed_chains < sample_replay
        cur = dict_to_graph(rec["graph0"]) if do_replay else None
        if do_replay:
            replayed_chains += 1
        for d in rec.get("deltas") or []:
            if d.get("kind") != "original":
                if do_replay:
                    dd = dict_to_delta(d)
                    nxt, _ = C.apply_checked(cur, dd, strict_valence=False)
                    if nxt is not None:
                        cur = nxt
                continue
            orig_steps += 1
            for f in FIELDS:
                v = d.get(f)
                if v:
                    field_steps[f] += 1
                    field_entries[f] += len(v)
            if do_replay:
                replayed_steps += 1
                # 状态级覆盖
                for a in cur.atoms.values():
                    state_atoms += 1
                    if a.charge:
                        state_nonzero["charge"] += 1
                    if a.radicals:
                        state_nonzero["radical"] += 1
                    if a.isotope:
                        state_nonzero["isotope"] += 1
                    if a.chiral:
                        state_nonzero["chiral"] += 1
                # atom 子字段真实变化
                for (k, c, r, nh) in d.get("atom") or []:
                    old = cur.atoms.get(k)
                    if old is not None:
                        if c != old.charge:
                            sub_changed["charge"] += 1
                        if r != old.radicals:
                            sub_changed["radical"] += 1
                        if nh != old.n_h:
                            sub_changed["n_h"] += 1
                    if c:
                        sub_nonzero_new["charge"] += 1
                    if r:
                        sub_nonzero_new["radical"] += 1
                    if nh:
                        sub_nonzero_new["n_h"] += 1
                dd = dict_to_delta(d)
                nxt, _ = C.apply_checked(cur, dd, strict_valence=False)
                if nxt is not None:
                    cur = nxt

    return {
        "split": split, "chains": chains, "original_steps": orig_steps,
        "field_steps": dict(field_steps), "field_entries": dict(field_entries),
        "zero_coverage_fields": [f for f in FIELDS if field_steps[f] == 0],
        "sample_replay": {"chains": replayed_chains, "steps": replayed_steps,
                          "state_atoms": state_atoms,
                          "atom_subfield_changed": dict(sub_changed),
                          "atom_subfield_nonzero_new": dict(sub_nonzero_new),
                          "state_nonzero_atoms": dict(state_nonzero)},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P3 train 字段覆盖直方图")
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_split_v1"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--sample-replay", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "data" / "p3_field_coverage.json"))
    a = ap.parse_args(argv)
    rep = coverage(Path(a.data), a.split, a.sample_replay)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

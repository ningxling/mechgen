# -*- coding: utf-8 -*-
"""只读诊断缓存候选池：gold 状态召回、精确 Δ 召回、proposal 排名及分层上限。

不注入 gold、不修改缓存、不依赖模型/RDKit。用于决定全量预计算前是否需改候选生成器。
"""
from __future__ import annotations
import argparse, json, time
from collections import defaultdict
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3.precompute import read_cache


def dkey(d):
    """与 candidate.canonical_delta_key 对齐，另保留 dir（当前不支持）。"""
    atom = tuple(sorted((str(k), int(c), int(r), int(nh)) for k, c, r, nh in (d.get("atom") or [])))
    bond = tuple(sorted((min(str(i), str(j)), max(str(i), str(j)), int(o)) for i, j, o in (d.get("bond") or [])))
    add = tuple(sorted((d.get("add") or {}).keys()))
    rem = tuple(sorted(str(x) for x in (d.get("del") or [])))
    chir = tuple(sorted((str(k), int(v)) for k, v in (d.get("chiral") or [])))
    iso = tuple(sorted((str(k), int(v)) for k, v in (d.get("iso") or [])))
    stereo = tuple(sorted((min(str(i), str(j)), max(str(i), str(j)), int(v)) for i, j, v in (d.get("stereo") or [])))
    direc = tuple((str(i), str(j), int(v)) for i, j, v in (d.get("dir") or []))
    return atom, bond, add, rem, chir, iso, stereo, direc


def unsupported(d):
    out = []
    for short, name in (("add", "add_atom"), ("del", "remove_atom"), ("chiral", "chiral"),
                        ("iso", "isotope"), ("stereo", "stereo"), ("dir", "dir")):
        if d.get(short):
            out.append(name)
    return out


class Agg:
    def __init__(self):
        self.n = self.hit = self.delta = 0
        self.cands = 0
        self.pos = defaultdict(int)
    def add(self, hit, delta, nc, rank):
        self.n += 1; self.hit += int(hit); self.delta += int(delta); self.cands += nc
        if hit:
            for k in (1, 5, 10, 20, 50, 100, 128):
                if rank is not None and rank < k:
                    self.pos[k] += 1
    def out(self):
        return {"n": self.n, "gold_state_recall": round(self.hit / max(self.n, 1), 4),
                "gold_delta_recall": round(self.delta / max(self.n, 1), 4),
                "avg_candidates": round(self.cands / max(self.n, 1), 1),
                "proposal_hit@k": {str(k): round(v / max(self.n, 1), 4) for k, v in sorted(self.pos.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    groups = defaultdict(Agg)
    cats = defaultdict(int)
    t0 = time.time(); n = 0
    for rec in read_cache(Path(a.cache)):
        gd = rec["gold_delta"]; cands = rec["candidates"]
        gsig = rec.get("gold_next_sig"); gkey = dkey(gd)
        hit_rank = next((i for i, (_cd, valid, sig) in enumerate(cands)
                         if valid and sig is not None and sig == gsig), None)
        delta_rank = next((i for i, (cd, _valid, _sig) in enumerate(cands) if dkey(cd) == gkey), None)
        hit = hit_rank is not None; delta = delta_rank is not None
        na = len(gd.get("atom") or []); nb = len(gd.get("bond") or [])
        ns = na + nb
        uns = unsupported(gd)
        keys = {
            "all": "all",
            "kind": str(rec.get("kind")),
            "supported": "unsupported:" + "+".join(uns) if uns else "supported:atom/bond/radical",
            "delta_size": str(ns) if ns <= 8 else ">8",
            "bond_changes": str(nb) if nb <= 4 else ">4",
            "atom_changes": str(na) if na <= 4 else ">4",
            "step": "0" if int(rec.get("step", 0)) == 0 else ">0",
            "candidate_count": ("0" if not cands else "1-31" if len(cands) < 32 else
                                 "32-63" if len(cands) < 64 else "64-95" if len(cands) < 96 else
                                 "96-127" if len(cands) < 128 else "128"),
        }
        for field, value in keys.items():
            groups[(field, value)].add(hit, delta, len(cands), hit_rank)
        cats["state_hit"] += int(hit)
        cats["delta_present_state_mismatch"] += int(delta and not hit)
        cats["delta_absent"] += int(not delta)
        cats["gold_unsupported"] += int(bool(uns))
        cats["gold_size_gt8"] += int(ns > 8)
        n += 1
        if n % 1000 == 0:
            print(f"  已分析 {n} 步", flush=True)
        if a.limit and n >= a.limit:
            break
    result = {"cache": a.cache, "steps": n, "seconds": round(time.time() - t0, 1),
              "categories": dict(cats),
              "groups": {field: {value: agg.out() for (f, value), agg in groups.items() if f == field}
                         for field in sorted({f for f, _v in groups})}}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"steps": n, "categories": result["categories"],
                      "overall": result["groups"]["all"]["all"]}, ensure_ascii=False, indent=2))
    print("written", out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

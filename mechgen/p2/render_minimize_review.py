# -*- coding: utf-8 -*-
"""大Δ最小化抽样复核包：原始Δ vs 最小化Δ 结构对比 + 闸门拒绝对照。

只读源数据，渲染到 docs/化学审查/最小化复核1/。供用户化学复核最小化是否合理。
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p2.audit_mapping import _swap_labels, _size
from mechgen.p2.minimize_large_delta import improve_mapping_gated, minimize_step
from mechgen.p2.render_delta_pair import save_pair


def _load_step(data_dir: Path, split: str, chain_id: str, step: int):
    for rec in read_split(str(data_dir), split):
        if rec["chain_id"] != chain_id:
            continue
        g = dict_to_graph(rec["graph0"])
        for i, dd in enumerate(rec["deltas"] or []):
            nxt, _ = C.apply_checked(g, dict_to_delta(dd), strict_valence=False)
            if nxt is None:
                return None
            if i == step:
                return rec, g, nxt
            g = nxt
    return None


def render_case(data_dir, split, chain_id, step, out_dir, tag, use_gate=True) -> Dict:
    loaded = _load_step(data_dir, split, chain_id, step)
    if loaded is None:
        return {"ok": False, "reason": "load_fail"}
    rec, rg, pg = loaded
    d0 = C.diff(rg, pg)
    res = minimize_step(rg, pg, use_gate=use_gate)
    swaps = res["swaps"]
    pg_min = pg
    for (a, b) in swaps:
        pg_min = _swap_labels(pg_min, a, b)
    d_min = C.diff(rg, pg_min)
    cdir = out_dir / tag
    save_pair(rg, d0, pg, cdir / "orig", "orig")
    save_pair(rg, d_min, pg_min, cdir / "min", "min")
    heavy = [(a, b) for (a, b) in swaps if pg.atoms[a].elem != "H"]
    return {
        "ok": True, "chain_id": chain_id, "step": step,
        "source_chain_num": (rec.get("provenance") or {}).get("source_chain_num"),
        "status": rec.get("status"),
        "delta_original": res["delta_original"], "delta_minimized": _size(d_min),
        "gain": res["delta_original"] - _size(d_min),
        "swaps": swaps, "heavy_swaps": heavy,
        "rejected_reaction_center_gain": res["rejected_reaction_center_gain"],
        "use_gate": use_gate,
        "images": {
            "orig_breaking": f"{tag}/orig/orig_C_breaking.png",
            "orig_forming": f"{tag}/orig/orig_D_forming.png",
            "min_breaking": f"{tag}/min/min_C_breaking.png",
            "min_forming": f"{tag}/min/min_D_forming.png",
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_split_v1"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--sample-json", default=str(ROOT / "data" / "p3_minimize_sample.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "化学审查" / "最小化复核1"))
    ap.add_argument("--n-reduced", type=int, default=16)
    ap.add_argument("--n-rejected", type=int, default=8)
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = json.loads(Path(a.sample_json).read_text(encoding="utf-8"))
    results = sample["results"]
    reduced = sorted([r for r in results if r["gain"] >= 2], key=lambda r: -r["gain"])[:a.n_reduced]
    rejected = sorted([r for r in results if r["rejected_reaction_center_gain"] >= 2 and r["gain"] < 2],
                      key=lambda r: -r["rejected_reaction_center_gain"])[:a.n_rejected]
    cases = []
    for i, r in enumerate(reduced, 1):
        tag = f"R{i:02d}"
        info = render_case(Path(a.data), a.split, r["chain_id"], r["step"], out_dir, tag)
        info["class"] = "reduced_spectator"
        cases.append(info)
        print(f"{tag} 链{info.get('source_chain_num')} Δ{info.get('delta_original')}→{info.get('delta_minimized')} swaps={info.get('swaps')}")
    for i, r in enumerate(rejected, 1):
        tag = f"X{i:02d}"
        info = render_case(Path(a.data), a.split, r["chain_id"], r["step"], out_dir, tag)
        info["class"] = "rejected_reaction_center"
        cases.append(info)
        print(f"{tag} 链{info.get('source_chain_num')} Δ{info.get('delta_original')} 闸门拒绝改善{info.get('rejected_reaction_center_gain')}")
    manifest = {"split": a.split, "min_size": 8, "cases": cases,
                "summary": sample["summary"]}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # markdown 清单
    lines = ["# 大Δ最小化抽样复核（Δ≥8，带闸门）", "",
             f"数据：{a.split}；阈值 Δ≥8。颜色：橙=断键 蓝=键级降 绿=新键 红=键级升 紫=原子属性 青=变化H。",
             "", "## A. 被安全缩小的案例（旁观子系统重映射，请核最小化是否化学合理）", ""]
    for c in cases:
        if c["class"] != "reduced_spectator" or not c.get("ok"):
            continue
        lines.append(f"### {c['chain_id']} 第{c['step']+1}步（源链{c['source_chain_num']}，{c['status']}）")
        lines.append(f"Δ {c['delta_original']} → {c['delta_minimized']}（减{c['gain']}）；交换 {c['swaps']}；重原子交换 {c['heavy_swaps']}")
        lines.append(f"**原始断键** ![]({c['images']['orig_breaking']}) **最小化断键** ![]({c['images']['min_breaking']})")
        lines.append(f"**原始成键** ![]({c['images']['orig_forming']}) **最小化成键** ![]({c['images']['min_forming']})")
        lines.append("")
    lines += ["## B. 闸门拒绝的案例（反应中心重原子，原映射保留；请核原映射是否确实正确）", ""]
    for c in cases:
        if c["class"] != "rejected_reaction_center" or not c.get("ok"):
            continue
        lines.append(f"### {c['chain_id']} 第{c['step']+1}步（源链{c['source_chain_num']}，{c['status']}）")
        lines.append(f"Δ {c['delta_original']}；无约束最小Δ可减{c['rejected_reaction_center_gain']}，**闸门拒绝**（反应中心）")
        lines.append(f"**原始断键** ![]({c['images']['orig_breaking']}) **原始成键** ![]({c['images']['orig_forming']})")
        lines.append("")
    (out_dir / "审查清单.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n复核包：{out_dir}（{len(cases)} 案例）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""生成一批供化学家审查的定向 Δ 案例。

只负责选例、重放校验、出图和整理元数据，**不自动判断化学合理性**。
默认 val 26 例，六类分层 + 已确认的疑似配对缺陷对照。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image

import mechgen.core as C
from mechgen.p2.audit_big_delta import decompose
from mechgen.p2.detect_substituent_relocation import detect
from mechgen.p2.io import read_split
from mechgen.p2.render_delta_pair import save_pair
from mechgen.p2.schema import dict_to_delta, dict_to_graph, expect_of

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "flower"
DEFAULT_OUT = ROOT / "docs" / "化学审查" / "批次1"

CATEGORY_ORDER = (
    "defect", "radical_charge", "h_transfer", "big_delta",
    "order_changes", "bridge", "ordinary",
)
QUOTAS = {
    "defect": 2,
    "radical_charge": 4,
    "h_transfer": 4,
    "big_delta": 4,
    "order_changes": 4,
    "bridge": 4,
    "ordinary": 4,
}
QUESTIONS = {
    "defect": "这是疑似配对缺陷对照：取代基换位与再芳香化是否在同一步内显得不合理？",
    "radical_charge": "电荷/自由基的归属、迁移方向与键变化是否化学一致？",
    "h_transfer": "青色 H 的给体、受体及伴随电荷/键变化是否构成合理的氢转移？",
    "big_delta": "大 Δ 是一个合理事件、多个基元步的压缩，还是前后配对错误？",
    "order_changes": "集中的单双键变化是共振/再芳香化表示，还是实际机理或配对有问题？",
    "bridge": "只审查桥接的前后状态能否由数据断裂解释；暂不决定是否用于训练。",
    "ordinary": "这一步是否像合理的基元变化，还是遗漏了必要中间过程？",
}


def _atom_key(k: Any) -> str:
    return str(k)


def _bond_signature(d: C.Delta) -> Tuple:
    """键端点也无序，供去重/测试使用。"""
    out = []
    for a, b, o in d.bond_changes:
        aa, bb = sorted((_atom_key(a), _atom_key(b)))
        out.append((aa, bb, int(o)))
    return tuple(sorted(out))


def descriptor(rec: Dict[str, Any], step: int, before: C.Graph,
               delta: C.Delta, after: C.Graph) -> Dict[str, Any]:
    """提取选例所需的可观测特征，不推断化学结论。"""
    comp = decompose(before, after, delta)
    changed_radical = any(before.atoms[k].radicals != nr or
                          before.atoms[k].charge != nc
                          for k, nc, nr, _nh in delta.atom_changes
                          if k in before.atoms)
    present_radical = any(a.radicals for a in before.atoms.values()) or \
                        any(a.radicals for a in after.atoms.values())
    stat = {
        "size": sum(delta.size()),
        "kind": (rec["deltas"][step].get("kind") or ""),
        "n_order": len(comp["order_only"]),
        "n_h": len(comp["h_transfer"]),
        "has_radical_change": changed_radical,
        "has_radical": present_radical,
        "n_defect": len(detect(before, after)),
        "comp": comp,
    }
    return stat


def eligible_cases(data_dir: Path, split: str,
                   limit_chains: Optional[int] = None
                   ) -> Iterable[Dict[str, Any]]:
    """流式重放，所有 case 均先验证 expect；失败直接报错，不静默跳过。"""
    n_chains = 0
    for rec in read_split(str(data_dir), split):
        if not rec.get("graph0"):
            continue
        n_chains += 1
        if limit_chains is not None and n_chains > limit_chains:
            break
        cur = dict_to_graph(rec["graph0"])
        for i, dd_dict in enumerate(rec.get("deltas") or []):
            dd = dict_to_delta(dd_dict)
            nxt, why = C.apply_checked(cur, dd, strict_valence=False)
            if nxt is None:
                raise RuntimeError(
                    f"{rec.get('chain_id')} 第{i}步无法重放: {why}")
            expected = dd_dict.get("expect")
            if expected and expect_of(nxt) != expected:
                raise RuntimeError(
                    f"{rec.get('chain_id')} 第{i}步 expect 不匹配")
            desc = descriptor(rec, i, cur, dd, nxt)
            yield {"rec": rec, "step": i, "before": cur,
                   "delta": dd, "after": nxt, "desc": desc}
            cur = nxt


def _case_id(case: Dict[str, Any]) -> Tuple[str, int]:
    return case["rec"]["chain_id"], case["step"]


def classify(case: Dict[str, Any]) -> List[str]:
    d = case["desc"]
    k = d["kind"]
    cats = []
    if d["n_defect"]:
        cats.append("defect")
    if d["has_radical_change"] or d["has_radical"]:
        cats.append("radical_charge")
    if k == "original" and d["n_h"]:
        cats.append("h_transfer")
    if k == "original" and d["size"] >= 7:
        cats.append("big_delta")
    if k == "original" and d["n_order"] >= 4:
        cats.append("order_changes")
    if k == "bridge":
        cats.append("bridge")
    if (k == "original" and d["size"] <= 4 and not d["n_h"]
            and not d["n_order"] and not d["has_radical"]
            and not d["n_defect"]):
        cats.append("ordinary")
    return cats


def _rank_key(case: Dict[str, Any], category: str):
    d = case["desc"]
    cid = case["rec"]["chain_id"]
    step = case["step"]
    stable = hashlib.sha256(f"{cid}:{step}".encode()).hexdigest()
    if category == "ordinary":
        return (stable, cid, step)
    if category == "defect":
        return (-d["n_defect"], -d["size"], cid, step)
    if category == "radical_charge":
        return (-d["has_radical_change"], -d["has_radical"],
                d["kind"] != "original", -d["size"], cid, step)
    if category == "h_transfer":
        return (-d["n_h"], -d["size"], cid, step)
    if category == "order_changes":
        return (-d["n_order"], -d["size"], cid, step)
    return (-d["size"], stable, cid, step)


def select_cases(cases: Iterable[Dict[str, Any]], max_cases: int = 26,
                 quotas: Optional[Dict[str, int]] = None,
                 allow_partial: bool = False,
                 max_per_chain: int = 2) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    quotas = dict(quotas or QUOTAS)
    pools = defaultdict(list)
    for case in cases:
        case = dict(case)
        case["categories"] = classify(case)
        for cat in case["categories"]:
            pools[cat].append(case)
    if max_per_chain <= 0:
        raise ValueError("max_per_chain 必须为正")
    chosen: List[Dict[str, Any]] = []
    used = set()
    chain_counts = defaultdict(int)
    shortages = {}
    for cat in CATEGORY_ORDER:
        picked = 0
        for case in sorted(pools.get(cat, []), key=lambda x: _rank_key(x, cat)):
            if len(chosen) >= max_cases:
                break
            if picked >= quotas.get(cat, 0):
                break
            if _case_id(case) in used:
                continue
            cid = case["rec"]["chain_id"]
            if chain_counts[cid] >= max_per_chain:
                continue
            selected = dict(case)
            selected["category"] = cat
            chosen.append(selected)
            used.add(_case_id(case))
            chain_counts[cid] += 1
            picked += 1
        if picked < quotas.get(cat, 0):
            shortages[cat] = quotas[cat] - picked
    report = {
        "pool_sizes": {k: len(v) for k, v in pools.items()},
        "shortages": shortages,
        "distinct_chains": len({x["rec"]["chain_id"] for x in chosen}),
        "distinct_steps": len(used),
    }
    if shortages and not allow_partial:
        raise RuntimeError(f"分层选例不足: {shortages}；可用 --allow-partial 明示接受")
    if len(chosen) > max_cases:
        chosen = chosen[:max_cases]
    return chosen, report


def _delta_details(case: Dict[str, Any]) -> Dict[str, Any]:
    before, delta = case["before"], case["delta"]
    bonds = []
    for a, b, new_o in sorted(delta.bond_changes):
        old = before.bonds.get((a, b), before.bonds.get((b, a), 0))
        bonds.append({"atoms": [a, b], "old_order": old, "new_order": new_o})
    atoms = [{"atom": k, "charge": c, "radicals": r, "n_h": h}
             for k, c, r, h in sorted(delta.atom_changes)]
    return {"atom_changes": atoms, "bond_changes": bonds,
            "chiral_changes": list(delta.chiral_changes),
            "isotope_changes": list(delta.isotope_changes),
            "stereo_changes": list(delta.stereo_changes),
            "dir_changes": list(delta.dir_changes),
            "added_atoms": sorted(delta.added_atoms),
            "removed_atoms": sorted(delta.removed_atoms)}


def _metadata(case: Dict[str, Any], number: int, image: str,
              raw_files: List[str], render_reason: Optional[str]) -> Dict[str, Any]:
    rec, step, d = case["rec"], case["step"], case["desc"]
    diag = (rec.get("meta") or {}).get("diag") or {}
    return {
        "number": number,
        "category": case["category"],
        "question": QUESTIONS[case["category"]],
        "chain_id": rec["chain_id"],
        "source_chain_num": (rec.get("provenance") or {}).get("source_chain_num"),
        "source_line": (rec.get("provenance") or {}).get("source_line"),
        "step_zero_based": step,
        "step_human": step + 1,
        "kind": d["kind"],
        "status": rec.get("status"),
        "n_chain_steps": len(rec.get("deltas") or []),
        "delta_size_atoms_plus_bonds": d["size"],
        "order_only": d["n_order"],
        "h_transfer_count": d["n_h"],
        "defect_hits": d["n_defect"],
        "has_radical": d["has_radical"],
        "has_radical_change": d["has_radical_change"],
        "chain_diag": {k: diag.get(k) for k in
                       ("n_h_normalized", "n_res_aligned", "res_saved", "n_break", "breaks")},
        "image": image,
        "raw_images": raw_files,
        "render_reason": render_reason,
        "delta": _delta_details(case),
        "observed_decompose": d["comp"],
    }


def _contact(raw_dir: Path, files: List[str], out: Path) -> Optional[str]:
    chosen = [f for f in files if "C_breaking" in f or "D_forming" in f]
    if not chosen:
        chosen = [f for f in files if "A_before" in f or "B_after" in f]
    if not chosen:
        return None
    imgs = [Image.open(raw_dir / f).convert("RGB") for f in chosen[:2]]
    w = sum(im.width for im in imgs)
    h = max(im.height for im in imgs)
    canvas = Image.new("RGB", (w, h), "white")
    x = 0
    for im in imgs:
        canvas.paste(im, (x, 0))
        x += im.width
    canvas.save(out)
    for im in imgs:
        im.close()
    return out.name


def render_batch(cases: List[Dict[str, Any]], out_dir: Path,
                 size=(1700, 1100)) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest, errors = [], []
    for number, case in enumerate(cases, 1):
        tag = f"case{number:02d}"
        res = save_pair(case["before"], case["delta"], case["after"],
                        raw_dir, tag, size=size)
        files = list(res.get("files") or [])
        if not res.get("ok") and not files:
            errors.append({"chain_id": case["rec"]["chain_id"],
                           "step": case["step"], "reason": res.get("reason")})
            continue
        image = _contact(raw_dir, files, out_dir / f"{tag}.png")
        if image is None:
            errors.append({"chain_id": case["rec"]["chain_id"],
                           "step": case["step"], "reason": "无合成图"})
            continue
        manifest.append(_metadata(case, number, image,
                                  [f"raw/{f}" for f in files], res.get("reason")))
    return manifest, errors


def write_report(out_dir: Path, manifest: List[Dict[str, Any]],
                 selection: Dict[str, Any], errors: List[Dict[str, Any]],
                 data_dir: Path, split: str) -> None:
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir), "split": split,
        "selection": selection, "cases": manifest, "errors": errors,
        "note": "仅生成审查材料，不对化学合理性自动下结论。",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 第一批结构式化学审查", "",
             f"- 数据：`{data_dir}`（{split}）",
             f"- 成功出图：**{len(manifest)}** 个案例；失败 {len(errors)} 个。",
             "- 颜色：橙=断键，蓝=键级下降，绿=新键，红=键级上升，紫=原子属性变化，青=参与变化的 H。",
             "- raw/ 下保留各状态原图和变化高亮图；这里只读图审查，不自动下结论。", "",
             "| # | 类别 | 链 / 步 | kind | Δ | 审查问题 |",
             "|---:|---|---|---|---:|---|"]
    for c in manifest:
        q = c["question"].replace("|", "\\|")
        lines.append(f"| {number_link(c)} | {c['category']} | 链{c['source_chain_num']} / 第{c['step_human']}步 | {c['kind']} | {c['delta_size_atoms_plus_bonds']} | {q} |")
    lines += ["", "---", ""]
    for c in manifest:
        lines += [f"<a id=\"case-{c['number']:02d}\"></a>", "",
                  f"## {c['number']:02d}. {c['category']} — 链{c['source_chain_num']} 第{c['step_human']}步", "",
                  f"- chain_id：`{c['chain_id']}`",
                  f"- kind：`{c['kind']}`；Δ = {c['delta_size_atoms_plus_bonds']}；order-only = {c['order_only']}；H transfer = {c['h_transfer_count']}",
                  f"- **{c['question']}**", "",
                  f"![case{c['number']:02d}](case{c['number']:02d}.png)", ""]
    if errors:
        lines += ["## 出图失败", "", "```json", json.dumps(errors, ensure_ascii=False, indent=2), "```"]
    (out_dir / "审查清单.md").write_text("\n".join(lines), encoding="utf-8")


def number_link(c: Dict[str, Any]) -> str:
    return f"[{c['number']:02d}](#case-{c['number']:02d})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成分层结构式化学审查包")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--split", default="val", choices=("train", "val", "test"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit-chains", type=int, default=None,
                    help="仅工具测试用：最多扫描这么多含图链")
    ap.add_argument("--max-cases", type=int, default=26)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args(argv)
    if args.max_cases <= 0:
        ap.error("--max-cases 必须为正")
    data_dir, out_dir = Path(args.data), Path(args.out)
    cases, selection = select_cases(
        eligible_cases(data_dir, args.split, args.limit_chains),
        max_cases=args.max_cases, allow_partial=args.allow_partial)
    manifest, errors = render_batch(cases, out_dir)
    write_report(out_dir, manifest, selection, errors, data_dir, args.split)
    print(f"选中 {len(cases)}，出图 {len(manifest)}，失败 {len(errors)}")
    print(f"选例统计: {selection}")
    print(f"审查清单: {out_dir / '审查清单.md'}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""阶段 6：独立中间体路径 benchmark 适配（先支持全量在本地的 oMe-Gold）。

独立评测，**绝不进入训练**。oMe-Gold 无原子映射（858 步仅 4 步含 map），
因此评测模式是「状态身份匹配」（canonical isomeric SMILES / 图签名），
不是 Δ 重建。指标协议见 docs/P2阶段6_独立benchmark协议.md。

去污染：用与 FlowER 相同的共振不变反应指纹，检查 oMe 反应是否落在
FlowER 训练集指纹集合内；命中者标记，评测在去污染子集上报告。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

import mechgen.core as C
from mechgen.p2 import reaction_fingerprint as F
from mechgen.p2 import training_view as TV
from mechgen.p2.io import read_shard

BENCH_VERSION = "independent-state-v1"
# 本 RDKit 版本 MolFromSmiles 不接受 removeHs 关键字，须用 SmilesParserParams。
_PS = Chem.SmilesParserParams()
_PS.removeHs = False   # 质子转移中间体（如 [CH2-]、[H] 转移）须保留显式 H
_PS.sanitize = True


def _mol(smi: str) -> Optional[Chem.Mol]:
    try:
        return Chem.MolFromSmiles(smi, _PS)
    except Exception:
        return None


def canonical_identity(smi: str) -> Optional[str]:
    """分子身份：芳香/Kekulé 归一、保留立体与互变异构差异的 canonical SMILES。"""
    m = _mol(smi)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def _combine_graph(smiles_list: List[str]) -> Optional[C.Graph]:
    mols = []
    for s in smiles_list:
        m = _mol(s)
        if m is None:
            return None
        mols.append(m)
    if not mols:
        return None
    combined = mols[0]
    for m in mols[1:]:
        combined = Chem.CombineMols(combined, m)
    try:
        Chem.SanitizeMol(combined)
        return C.from_rdkit(combined, fill_missing_maps=True)
    except Exception:
        return None


def load_ome_gold(path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = []
    for r in raw:
        steps = []
        for s in r.get("mechanism", []):
            smi = s.get("intermediate_smiles")
            steps.append({
                "step": s.get("step"),
                "intermediate_smiles": smi,
                "intermediate_identity": canonical_identity(smi) if smi else None,
                "type": s.get("type"),
                "subtype": s.get("subtype"),
                "has_atom_map": bool(smi and ":" in smi),
            })
        reactants = r.get("reactants_smiles", [])
        products = r.get("products_smiles", [])
        cases.append({
            "case_id": f"omegold:{r['reaction_id']}",
            "source": "oMe-Gold",
            "level": r.get("level"),
            "name": r.get("name"),
            "reactants_smiles": reactants,
            "reactants_identity": [canonical_identity(s) for s in reactants],
            "final_product_smiles": products[0] if products else None,
            "final_product_identity": canonical_identity(products[0]) if products else None,
            "conditions_raw": r.get("conditions"),
            "conditions_availability": "coarse_text",
            "n_steps": r.get("mechanism_step_nums", len(steps)),
            "steps": steps,
            "has_atom_map": any(s["has_atom_map"] for s in steps),
            "eval_mode": "state_identity",
        })
    return cases


def flower_train_fingerprints(assign_path: Path) -> set:
    fps = set()
    for rec in read_shard(Path(assign_path), strict=True):
        if rec.get("new_split") == "train":
            fps.add(rec["fingerprint"])
    return fps


def decontaminate(cases: List[Dict[str, Any]], train_fps: set) -> Dict[str, Any]:
    overlap = 0
    fp_fail = 0
    for case in cases:
        gi = _combine_graph(case["reactants_smiles"])
        gp = _combine_graph([case["final_product_smiles"]]) if case["final_product_smiles"] else None
        if gi is None or gp is None:
            case["decontamination"] = {"reaction_fp": None, "overlap_train": False,
                                       "status": "fingerprint_failed"}
            fp_fail += 1
            continue
        fp, _ = F.reaction_fingerprint(gi, gp)
        hit = fp in train_fps
        case["decontamination"] = {"reaction_fp": fp, "overlap_train": hit,
                                   "status": "ok"}
        overlap += hit
    return {"cases": len(cases), "overlap_train": overlap,
            "fingerprint_failed": fp_fail,
            "clean_cases": len(cases) - overlap}


def build_benchmark(ome_path: Path, assign_path: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = load_ome_gold(ome_path)
    train_fps = flower_train_fingerprints(assign_path)
    decon = decontaminate(cases, train_fps)
    levels = Counter(c["level"] for c in cases)
    types = Counter(s["type"] for c in cases for s in c["steps"])
    ident_fail = sum(1 for c in cases for s in c["steps"]
                     if s["intermediate_smiles"] and s["intermediate_identity"] is None)
    with TV._writer(out_dir / "benchmark.jsonl.zst") as write:
        for c in cases:
            write({"v": 1, **c})
    report = {
        "bench_version": BENCH_VERSION,
        "source": "oMe-Gold",
        "eval_only": True,
        "eval_mode": "state_identity",
        "cases": len(cases),
        "steps": sum(c["n_steps"] for c in cases),
        "mapped_steps": sum(s["has_atom_map"] for c in cases for s in c["steps"]),
        "levels": dict(levels),
        "step_types": dict(types),
        "intermediate_identity_failures": ident_fail,
        "decontamination": decon,
        "flower_train_fingerprints": len(train_fps),
        "note": ("oMe-Gold 与 FlowER 的 SMILES 写法不同，精确指纹重叠可能低估模板级重叠；"
                 "196 例为冒烟规模，正式比较需更大 FlowER test held-out。350/Fukuyama 全量待获取。"),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="阶段6：独立 benchmark 适配")
    ap.add_argument("--ome", default=str(root / "data" / "external" / "ome_bench" / "oMe_Gold.json"))
    ap.add_argument("--assign", default=str(root / "data" / "fingerprint_split_parallel_v1" / "assignments.jsonl.zst"))
    ap.add_argument("--out", default=str(root / "data" / "benchmark_independent_v1"))
    a = ap.parse_args(argv)
    rep = build_benchmark(Path(a.ome), Path(a.assign), Path(a.out))
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

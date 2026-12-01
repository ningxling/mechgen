# -*- coding: utf-8 -*-
"""阶段 5：表示相对稳健的反应指纹与确定性切分。

指纹只负责反应身份/防泄漏，**不改写机理 Graph 或 Δ**。

canonical_resonance_smiles 不重建 Graph，只比较完整 RDKit 分子的
去 map canonical isomeric SMILES，避免早期实验函数丢同位素/手性/stereo。
遇到立体信息或异常输入时不盲目做共振规范化，保留原规范形式并记录。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

import mechgen.core as C
from mechgen.p2 import training_view as TV
from mechgen.p2.io import read_shard
from mechgen.p2.schema import dict_to_graph

FINGERPRINT_VERSION = "canonical-resonance-v1"
SPLIT_VERSION = "fingerprint-hash-80-10-10-v1"
MAX_FORMS = 128
MAX_ATOMS = 200


def _smiles_without_maps(m: Chem.Mol) -> str:
    cp = Chem.Mol(m)
    for a in cp.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(cp, isomericSmiles=True)


def _safe_form(original: Chem.Mol, form: Chem.Mol) -> bool:
    """共振候选的廉价结构不变量；H 和重原子键连接均不可改变。"""
    if form.GetNumAtoms() != original.GetNumAtoms():
        return False
    q0 = q1 = 0
    for a0 in original.GetAtoms():
        i = a0.GetIdx()
        a1 = form.GetAtomWithIdx(i)
        if (a0.GetSymbol() != a1.GetSymbol()
                or a0.GetAtomMapNum() != a1.GetAtomMapNum()
                or a0.GetIsotope() != a1.GetIsotope()):
            return False
        q0 += a0.GetFormalCharge()
        q1 += a1.GetFormalCharge()
    if q0 != q1:
        return False
    b0 = frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                   for b in original.GetBonds())
    b1 = frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                   for b in form.GetBonds())
    return b0 == b1


def _has_stereo(g: C.Graph) -> bool:
    return bool(g.stereo_bonds or g.stereo_atoms
                or any(a.chiral for a in g.atoms.values()))


def canonical_resonance_smiles(g: C.Graph,
                               max_forms: int = MAX_FORMS
                               ) -> Tuple[str, Dict[str, Any]]:
    """返回 (去 map 规范 SMILES, 诊断)。永不因共振规范化改变化学身份。

    安全策略：
      - 输入含手性/E–Z 时不枚举，保留原 isomeric SMILES；
      - 候选必须保持原子身份、map、同位素、总电荷和完整连接骨架；
      - 枚举失败/截断/空集退回原图，并在 info 中如实标记。
    """
    info = {"n_atoms": len(g.atoms), "n_forms": 0, "n_accepted": 0,
            "changed": False, "fallback": None}
    if not g.atoms:
        raise ValueError("空图没有可用的反应指纹")
    m = C.to_rdkit(g)
    if m is None:
        info["fallback"] = "to_rdkit_failed"
        return "GRAPH:" + g.signature(), info
    try:
        Chem.SanitizeMol(m)
        base = _smiles_without_maps(m)
    except Exception:
        info["fallback"] = "sanitize_or_smiles_failed"
        return "GRAPH:" + g.signature(), info
    if _has_stereo(g):
        info["fallback"] = "stereo_passthrough"
        return base, info
    if len(g.atoms) > MAX_ATOMS:
        info["fallback"] = "too_many_atoms"
        return base, info
    try:
        sup = Chem.ResonanceMolSupplier(
            m, Chem.KEKULE_ALL | Chem.ALLOW_CHARGE_SEPARATION, max_forms)
        forms = list(sup)
    except Exception:
        info["fallback"] = "resonance_failed"
        return base, info
    info["n_forms"] = len(forms)
    best = base
    for f in forms:
        if f is None or not _safe_form(m, f):
            continue
        info["n_accepted"] += 1
        try:
            s = _smiles_without_maps(f)
        except Exception:
            continue
        if s < best:
            best = s
    info["changed"] = best != base
    return best, info


def reaction_fingerprint(initial: C.Graph, target: C.Graph
                         ) -> Tuple[str, Dict[str, Any]]:
    """首步反应物 + 末步目标产物的完整内容哈希。"""
    si, ii = canonical_resonance_smiles(initial)
    st, it = canonical_resonance_smiles(target)
    payload = (si + "\n>>\n" + st).encode("utf-8")
    full = hashlib.sha256(payload).hexdigest()
    return full[:24], {
        "full_sha256": full,
        "initial": ii, "target": it,
    }


def assign_split(fingerprint: str) -> str:
    """8:1:1，按指纹而不是按行或步随机切分。"""
    if not fingerprint or len(fingerprint) < 8:
        raise ValueError("指纹不能为空或过短")
    h = hashlib.sha256((SPLIT_VERSION + ":" + fingerprint).encode()).hexdigest()
    bucket = int(h[:16], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _contexts(data_dir: Path, view_root: Path, split: str) -> Iterator[Dict[str, Any]]:
    m = TV._validate_manifest(view_root, data_dir, split)
    info = m["splits"][split]
    for rec in read_shard(view_root / split / info["context_file"], strict=True):
        if rec.get("_type") != "chain_context_v2":
            raise ValueError("上下文类型错误")
        yield rec


def build_assignments(data_dir: Path, view_root: Path, out_dir: Path,
                      splits=("train", "val", "test"),
                      limit_per_split: Optional[int] = None) -> Dict[str, Any]:
    """为每条链保存 fingerprint、原 split 和新 split，并统计重复/泄漏。"""
    data_dir, view_root, out_dir = Path(data_dir), Path(view_root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stat = {
        "chains": 0, "matrix": Counter(), "fallback": Counter(),
        "cache_hits": 0, "canonical_calls": 0, "res_changed": 0,
        "partial": limit_per_split is not None,
    }
    cache: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    fp_seen: Dict[str, set] = defaultdict(set)
    fp_chains: Dict[str, list] = defaultdict(list)
    chain_seen = set()

    def canon(g: C.Graph) -> Tuple[str, Dict[str, Any]]:
        key = g.signature()
        if key in cache:
            stat["cache_hits"] += 1
            return cache[key]
        text, info = canonical_resonance_smiles(g)
        cache[key] = (text, info)
        stat["canonical_calls"] += 1
        stat["res_changed"] += bool(info.get("changed"))
        if info.get("fallback"):
            stat["fallback"][info["fallback"]] += 1
        return text, info

    with TV._writer(out_dir / "assignments.jsonl.zst") as write:
        for split in splits:
            n = 0
            for ctx in _contexts(data_dir, view_root, split):
                if limit_per_split is not None and n >= limit_per_split:
                    break
                n += 1
                cid = ctx["chain_id"]
                if cid in chain_seen:
                    raise ValueError(f"chain_id 重复: {cid}")
                chain_seen.add(cid)
                initial = dict_to_graph(ctx["initial_graph"])
                target = dict_to_graph(ctx["target_graph"])
                si, _ii = canon(initial)
                st, _it = canon(target)
                payload = (si + "\n>>\n" + st).encode("utf-8")
                full = hashlib.sha256(payload).hexdigest()
                fp = full[:24]
                new = assign_split(fp)
                write({"chain_id": cid, "old_split": split,
                       "new_split": new, "fingerprint": fp,
                       "reaction_sha256": full})
                stat["chains"] += 1
                stat["matrix"][f"{split}->{new}"] += 1
                fp_seen[fp].add(split)
                if len(fp_chains[fp]) < 20:
                    fp_chains[fp].append(cid)
                if stat["chains"] % 10000 == 0:
                    print(f"  指纹 {stat['chains']:,} 链", flush=True)
    repeated = {fp: sorted(ids) for fp, ids in fp_seen.items() if len(ids) > 1}
    # fp_chains 对每个指纹最多存20个；只用于小规模审计，精确重复数以seen链重算。
    fp_chain_counts = Counter()
    for rec in read_shard(out_dir / "assignments.jsonl.zst", strict=True):
        fp_chain_counts[rec["fingerprint"]] += 1
    report = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "split_version": SPLIT_VERSION,
        "data_fingerprint": TV.data_fingerprint(data_dir),
        "chains": stat["chains"],
        "partial": stat["partial"],
        "matrix": dict(stat["matrix"]),
        "fallback": dict(stat["fallback"]),
        "cache_hits": stat["cache_hits"],
        "canonical_calls": stat["canonical_calls"],
        "resonance_changed": stat["res_changed"],
        "unique_fingerprints": len(fp_chain_counts),
        "chains_sharing_fingerprint": sum(n for n in fp_chain_counts.values() if n > 1),
        "fingerprint_groups_with_multiple_chains": sum(1 for n in fp_chain_counts.values() if n > 1),
        "fingerprints_crossing_original_splits": len(repeated),
        "cross_split_examples": [
            {"fingerprint": fp, "old_splits": sorted(repeated[fp]),
             "chain_ids": fp_chains[fp]} for fp in sorted(repeated)[:20]],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="阶段5：反应指纹与哈希切分")
    ap.add_argument("--data", default=str(root / "data" / "flower"))
    ap.add_argument("--view", default=str(TV.DEFAULT_ROOT))
    ap.add_argument("--out", default=str(root / "data" / "fingerprint_split_v1"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit-per-split", type=int, default=None)
    a = ap.parse_args(argv)
    rep = build_assignments(Path(a.data), Path(a.view), Path(a.out),
                            tuple(a.splits), a.limit_per_split)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

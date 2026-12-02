# -*- coding: utf-8 -*-
"""链级无约束最小 Δ（Δ≥8 original 步）：标签交换 permutation 向后续步传播保持连续。

用户决策3（2026-12-02）：拆旁观闸门，反应中心重原子也可交换（复核均正确）。
核心不变量：
  - graph0 不变；每步最小化产生的标签交换组成 permutation，传播到后续步的 Δ 与状态；
  - 化学身份守恒：每个新状态去 map 规范 SMILES == 原状态（重映射不改化学）；
  - 连续性：new next_state == 下一步 new current_state；
  - 只在提议层产出新数据目录，绝不改源。
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split, SPLITS
from mechgen.p2.schema import dict_to_graph, dict_to_delta, delta_to_dict, expect_of
from mechgen.p2.audit_mapping import _swap_labels, _size, improve_mapping


def _key_map_id(k: str) -> int:
    if k.startswith("m") and k[1:].isdigit():
        return int(k[1:])
    return 0


def remap_graph(g: C.Graph, perm: Dict[str, str]) -> C.Graph:
    atoms = {}
    for k, a in g.atoms.items():
        nk = perm.get(k, k)
        atoms[nk] = C.Atom(a.elem, a.charge, a.radicals, a.n_h,
                           _key_map_id(nk) or a.map_id, a.isotope, a.chiral)
    bonds = {}
    for (i, j), o in g.bonds.items():
        bonds[tuple(sorted((perm.get(i, i), perm.get(j, j))))] = o
    stereo = {tuple(sorted((perm.get(i, i), perm.get(j, j)))): v
              for (i, j), v in g.stereo_bonds.items()}
    return C.Graph(atoms=atoms, bonds=bonds, stereo_bonds=stereo)


def remap_delta(d: C.Delta, perm: Dict[str, str]) -> C.Delta:
    def rk(k):
        return perm.get(k, k)
    return C.Delta(
        atom_changes=[(rk(k), c, r, nh) for (k, c, r, nh) in d.atom_changes],
        bond_changes=[(rk(i), rk(j), o) for (i, j, o) in d.bond_changes],
        added_atoms={rk(k): v for k, v in d.added_atoms.items()},
        removed_atoms=[rk(k) for k in d.removed_atoms],
        chiral_changes=[(rk(k), v) for (k, v) in d.chiral_changes],
        isotope_changes=[(rk(k), v) for (k, v) in d.isotope_changes],
        stereo_changes=[(rk(i), rk(j), v) for (i, j, v) in d.stereo_changes],
        dir_changes=[(rk(i), rk(j), v) for (i, j, v) in d.dir_changes],
    )


def _compose_swap(perm: Dict[str, str], a: str, b: str) -> Dict[str, str]:
    """当前标号 a↔b 交换：perm 的值里 a↔b 互换。"""
    return {k: (b if v == a else a if v == b else v) for k, v in perm.items()}


def chem_identity(g: C.Graph) -> Optional[str]:
    try:
        m = C.to_rdkit(g)
        if m is None:
            return None
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
    except Exception:
        return None


def minimize_chain(rec: Dict[str, Any], min_size: int = 8
                   ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """返回 (新记录, 统计)。新记录 graph0 不变，deltas 重映射+最小化。"""
    if not rec.get("graph0"):
        return None, {"skip": "no_graph"}
    graph0 = dict_to_graph(rec["graph0"])
    all_keys = list(graph0.atoms.keys())
    perm = {k: k for k in all_keys}
    cur = graph0
    new_deltas = []
    stats = {"steps": 0, "minimized": 0, "gain_total": 0, "heavy_swaps": 0}
    orig_id = chem_identity(graph0)
    for dd in rec.get("deltas") or []:
        d_orig = dict_to_delta(dd)
        d_cur = remap_delta(d_orig, perm)
        nxt, probs = C.apply_checked(cur, d_cur, strict_valence=False)
        if nxt is None:
            return None, {"skip": f"apply_fail:{probs[:1]}"}
        kind = dd.get("kind", "original")
        if kind == "original" and _size(d_cur) >= min_size:
            d0 = C.diff(cur, nxt)
            s0, smin, swaps = improve_mapping(cur, nxt, d0)
            nxt_min = nxt
            for (a, b) in swaps:
                nxt_min = _swap_labels(nxt_min, a, b)
                perm = _compose_swap(perm, a, b)
                if nxt.atoms[a].elem != "H":
                    stats["heavy_swaps"] += 1
            d_new = C.diff(cur, nxt_min)
            stats["minimized"] += 1
            stats["gain_total"] += s0 - _size(d_new)
            cur = nxt_min
        else:
            d_new = d_cur
            cur = nxt
        # 化学身份守恒校验
        if chem_identity(cur) is None:
            return None, {"skip": "chem_identity_fail"}
        new_deltas.append(delta_to_dict(d_new, expect=expect_of(cur), kind=kind))
        stats["steps"] += 1
    new_rec = dict(rec)
    new_rec["deltas"] = new_deltas
    new_rec["n_steps"] = len(new_deltas)
    meta = dict(new_rec.get("meta") or {})
    meta["minimized"] = {"threshold": min_size, **stats}
    new_rec["meta"] = meta
    return new_rec, stats


def verify_chain(orig: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    """验证：逐步化学身份与原链一致 + 连续性 + 自洽。"""
    problems = []
    if not orig.get("graph0"):
        # 无图记录原样保留，无化学可验；仅查未被改动
        if orig.get("deltas") != new.get("deltas"):
            problems.append("无图记录被改动")
        return problems
    go = dict_to_graph(orig["graph0"])
    gn = dict_to_graph(new["graph0"])
    if chem_identity(go) != chem_identity(gn):
        problems.append("graph0 化学身份改变")
    for i, (do, dn) in enumerate(zip(orig.get("deltas") or [], new.get("deltas") or [])):
        no, _ = C.apply_checked(go, dict_to_delta(do), strict_valence=False)
        nn, probs = C.apply_checked(gn, dict_to_delta(dn), strict_valence=False)
        if nn is None:
            problems.append(f"step{i} new apply fail"); break
        if probs:
            problems.append(f"step{i} new problems {probs[:1]}")
        if expect_of(nn) != dn.get("expect"):
            problems.append(f"step{i} expect 不符")
        if chem_identity(no) != chem_identity(nn):
            problems.append(f"step{i} 化学身份与原链不一致")
        go, gn = no, nn
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="链级无约束最小Δ（提议层）")
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_split_v1"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    n = 0; nmin = 0; gain = 0; bad = 0
    for rec in read_split(a.data, a.split):
        if a.limit and n >= a.limit:
            break
        new, stats = minimize_chain(rec, a.min_size)
        n += 1
        if new is None:
            bad += 1
            continue
        nmin += stats.get("minimized", 0)
        gain += stats.get("gain_total", 0)
        if a.verify:
            probs = verify_chain(rec, new)
            if probs:
                bad += 1
                if bad <= 5:
                    print("BAD", rec["chain_id"], probs[:2])
    print(f"链 {n}  最小化步 {nmin}  总减少 {gain}  失败 {bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

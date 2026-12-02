# -*- coding: utf-8 -*-
"""大 Δ（≥8）带闸门最小化：只在旁观子系统重映射，反应中心重原子保留原映射。

安全边界（用户确认链2460反例成立）：
  - H 交换恒安全（可证明等价）；
  - 重原子交换仅当两端原子都属于「旁观碎片」——其碎片化学身份在前后
    物种多重集里不变（case07 的 H3O+/OH- 过闸；链2460 酰氯 Cl 属反应中心，不过闸）。
只在提议层产出，绝不改源数据。复用 audit_mapping 的 _swap_labels/_size。
"""
from __future__ import annotations
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p2.audit_mapping import _size, _swap_labels, _changed_atoms, improve_mapping


def _fragments(g: C.Graph) -> List[Tuple[set, str]]:
    """连通碎片 → (原子键集合, 去map规范SMILES)。"""
    adj = defaultdict(set)
    for (i, j) in g.bonds:
        adj[i].add(j); adj[j].add(i)
    seen = set()
    out = []
    for k in g.atoms:
        if k in seen:
            continue
        comp = set()
        stack = [k]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            stack.extend(adj[x] - comp)
        seen |= comp
        sub = C.Graph(atoms={a: g.atoms[a] for a in comp},
                      bonds={p: o for p, o in g.bonds.items() if p[0] in comp and p[1] in comp})
        smi = _frag_smiles(sub)
        out.append((comp, smi))
    return out


def _frag_smiles(sub: C.Graph) -> str:
    try:
        m = C.to_rdkit(sub)
        if m is None:
            return "?"
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
    except Exception:
        return "?"


def spectator_eligible(rg: C.Graph, pg: C.Graph) -> set:
    """pg 中可参与重原子交换的原子：其碎片身份属前后共有物种（旁观）。"""
    rg_types = Counter(s for _, s in _fragments(rg))
    pg_frags = _fragments(pg)
    pg_types = Counter(s for _, s in pg_frags)
    spectator = {t: min(rg_types[t], pg_types[t]) for t in rg_types if t in pg_types}
    eligible = set()
    for comp, smi in pg_frags:
        if spectator.get(smi, 0) > 0:
            eligible |= comp
    return eligible


def improve_mapping_gated(rg: C.Graph, pg: C.Graph, d0: C.Delta,
                          max_iter: int = 6, max_pairs: int = 240
                          ) -> Tuple[int, int, List[Tuple[str, str]], set]:
    """带闸门贪心最小化。H 恒允许；重原子仅旁观 eligible。返回 (S0,Smin,swaps,eligible)。"""
    eligible = spectator_eligible(rg, pg)
    s0 = _size(d0)
    best = s0
    cur = pg
    swaps: List[Tuple[str, str]] = []
    for _ in range(max_iter):
        # 每轮重算变化集，允许交换后级联重排（如 O 交换后 H 需跟随）
        changed = _changed_atoms(C.diff(rg, cur))
        by_elem = defaultdict(list)
        for mid, at in cur.atoms.items():
            by_elem[at.elem].append(mid)
        improved = False
        tried = 0
        for elem, mids in sorted(by_elem.items()):
            if len(mids) < 2:
                continue
            mids = sorted(mids)
            for ii in range(len(mids)):
                for jj in range(ii + 1, len(mids)):
                    a, b = mids[ii], mids[jj]
                    if a not in changed and b not in changed:
                        continue
                    # 闸门：重原子必须两端都旁观 eligible
                    if elem != "H" and not (a in eligible and b in eligible):
                        continue
                    tried += 1
                    if tried > max_pairs:
                        break
                    cand = _swap_labels(cur, a, b)
                    try:
                        s = _size(C.diff(rg, cand))
                    except C.ElementMismatchError:
                        continue
                    if s < best:
                        best = s; cur = cand; swaps.append((a, b)); improved = True
                        break
                if improved or tried > max_pairs:
                    break
            if improved or tried > max_pairs:
                break
        if not improved:
            break
    return s0, best, swaps, eligible


def minimize_step(rg: C.Graph, pg: C.Graph, use_gate: bool = True) -> Dict[str, Any]:
    d0 = C.diff(rg, pg)
    if use_gate:
        s0, smin, swaps, eligible = improve_mapping_gated(rg, pg, d0)
    else:
        s0, smin, swaps = improve_mapping(rg, pg, d0)
        eligible = set()
    # 对照另一模式
    if use_gate:
        _, s_uncon, _ = improve_mapping(rg, pg, d0)
        rejected = smin - s_uncon
    else:
        _, s_gated, _, _ = improve_mapping_gated(rg, pg, d0)
        rejected = s_gated - smin   # 无闸门比闸门多减的（反应中心）
    heavy_swaps = [(a, b) for (a, b) in swaps if pg.atoms.get(a) and pg.atoms[a].elem != "H"]
    return {
        "delta_original": s0, "delta_minimized": smin, "gain": s0 - smin,
        "swaps": swaps, "heavy_swaps": heavy_swaps,
        "rejected_reaction_center_gain": rejected,
        "n_spectator_eligible": len(eligible), "use_gate": use_gate,
    }


def iter_big_original(data_dir: Path, split: str, min_size: int = 8):
    for rec in read_split(str(data_dir), split):
        if not rec.get("graph0"):
            continue
        cur = dict_to_graph(rec["graph0"])
        for idx, dd in enumerate(rec.get("deltas") or []):
            d = dict_to_delta(dd)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if dd.get("kind") == "original" and _size(d) >= min_size:
                yield rec, idx, cur, nxt, _size(d)
            cur = nxt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="大Δ带闸门最小化（提议层，不改源）")
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_split_v1"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-size", type=int, default=8)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", default=str(ROOT / "data" / "p3_minimize_sample.json"))
    a = ap.parse_args(argv)
    pool = list(iter_big_original(Path(a.data), a.split, a.min_size))
    rng = random.Random(a.seed)
    if a.sample and len(pool) > a.sample:
        pool = rng.sample(pool, a.sample)
    results = []
    gain_hist = Counter()
    n_reduced = 0
    n_heavy = 0
    n_rejected = 0
    for rec, idx, rg, pg, s0 in pool:
        r = minimize_step(rg, pg)
        r["chain_id"] = rec["chain_id"]; r["step"] = idx
        r["source_chain_num"] = (rec.get("provenance") or {}).get("source_chain_num")
        r["status"] = rec.get("status")
        results.append(r)
        gain_hist[min(r["gain"], 20)] += 1
        n_reduced += r["gain"] >= 2
        n_heavy += bool(r["heavy_swaps"])
        n_rejected += r["rejected_reaction_center_gain"] >= 2
    summary = {
        "split": a.split, "min_size": a.min_size, "pool_total": len(pool),
        "n_reduced_gain_ge2": n_reduced, "n_with_heavy_swap": n_heavy,
        "n_rejected_reaction_center_ge2": n_rejected,
        "gain_hist": {str(k): v for k, v in sorted(gain_hist.items())},
    }
    out = {"summary": summary, "results": results}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Per-site max symmetry pooling and post-search choice (choice_v3 / gate_v3).

Zero torch import.
"""
from __future__ import annotations

import math

from . import core as C
from .chem import key as chem_key


def unmapped_state_key(g, *, fallback_key=None) -> str:
    """Canonical unmapped chemical state key using core.to_rdkit."""
    try:
        from rdkit import Chem

        m = C.to_rdkit(g)
        if m is not None:
            for a in m.GetAtoms():
                a.SetAtomMapNum(0)
            return "smi:" + Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    except Exception:
        pass
    fb = chem_key if fallback_key is None else fallback_key
    return "exact:" + fb(g)


def _bond_delta_raw(g_prev, g_next):
    keys = set(g_prev.bonds) | set(g_next.bonds)
    out = []
    for pair in sorted(keys):
        o0 = int(g_prev.bonds.get(pair, 0))
        o1 = int(g_next.bonds.get(pair, 0))
        if o0 != o1:
            out.append((pair[0], pair[1], o0, o1))
    return out


def is_pure_h_transfer(g_prev, g_next):
    """Return (True, h_atom_id) iff delta is solely breaking H-X (1->0) and forming H-Y (0->1)."""
    if g_prev is None or g_next is None:
        return False, None
    bd = _bond_delta_raw(g_prev, g_next)
    if len(bd) != 2:
        return False, None
    cleaves = [(u, v) for u, v, o0, o1 in bd if o0 == 1 and o1 == 0]
    forms = [(u, v) for u, v, o0, o1 in bd if o0 == 0 and o1 == 1]
    if len(cleaves) != 1 or len(forms) != 1:
        return False, None
    shared = set(cleaves[0]) & set(forms[0])
    if len(shared) != 1:
        return False, None
    h_id = next(iter(shared))
    atom = g_prev.atoms.get(h_id)
    if atom is None or atom.elem != "H":
        return False, None
    return True, h_id


def pool_sym_scores(pool, id_to_ukey) -> dict[str, float]:
    """Aggregate child scores within one pool by canonical unmapped state using max."""
    grouped: dict[str, list[float]] = {}
    for ch in pool["children"]:
        cid = ch["id"]
        score = ch["score"]
        if not math.isfinite(score):
            raise ValueError(f"nonfinite score for child {cid}")
        uk = id_to_ukey[cid]
        grouped.setdefault(uk, []).append(float(score))
    return {uk: max(scs) for uk, scs in grouped.items()}


def competing_children_v3(pool, id_to_ukey, *, parent_graph=None, id_to_graph=None, eps: float = 1e-5):
    """Return list of competing non-goal child IDs under per-site max pooling + H-shuttle guard."""
    pooled = pool_sym_scores(pool, id_to_ukey)
    goals = [ch for ch in pool["children"] if ch["closed"] == "goal"]
    if not goals:
        return []
    best_goal = max(pooled[id_to_ukey[ch["id"]]] for ch in goals)
    best_goal_kids = [ch for ch in goals if abs(pooled[id_to_ukey[ch["id"]]] - best_goal) <= eps]
    goal_h_id = None
    if parent_graph is not None and id_to_graph is not None:
        h_ids = set()
        all_pure = True
        for ch in best_goal_kids:
            ok, hid = is_pure_h_transfer(parent_graph, id_to_graph.get(ch["id"]))
            if not ok:
                all_pure = False
                break
            h_ids.add(hid)
        if all_pure and len(h_ids) == 1:
            goal_h_id = next(iter(h_ids))

    comp = []
    for ch in pool["children"]:
        if ch["closed"] is not None:
            continue
        cid = ch["id"]
        if pooled[id_to_ukey[cid]] <= best_goal + eps:
            continue
        if goal_h_id is not None:
            ok, hid = is_pure_h_transfer(parent_graph, id_to_graph.get(cid))
            if ok and hid == goal_h_id:
                continue
        comp.append(cid)
    return comp


def gate_v3(pool, id_to_ukey, *, parent_graph=None, id_to_graph=None, eps: float = 1e-5) -> bool:
    return bool(
        competing_children_v3(pool, id_to_ukey, parent_graph=parent_graph, id_to_graph=id_to_graph, eps=eps)
    )


def _route_suffix_pooled(route, start_depth, info):
    return sum(info[nid][1] for nid in route[start_depth:])


def choose_v3(routes, pools, id_to_ukey, *, id_to_graph=None, parent_graphs=None, eps: float = 1e-5):
    """Deterministic post-search selection with per-site max pooling and single-H shuttle rejection."""
    if not routes:
        return None, []
    info = {}
    for batch, pool in enumerate(pools):
        pooled = pool_sym_scores(pool, id_to_ukey)
        for ch in pool["children"]:
            cid = ch["id"]
            if cid in info:
                raise ValueError(f"duplicate frozen candidate {cid}")
            uk = id_to_ukey[cid]
            info[cid] = (batch, pooled[uk], float(ch["score"]), uk, ch.get("closed"))

    options = list(range(len(routes)))
    trace = []
    depth = 0
    while len(options) > 1:
        if any(len(routes[k]) <= depth for k in options):
            trace.append(dict(depth=depth, reason="prefix_or_duplicate"))
            break
        ids = list(dict.fromkeys(routes[k][depth] for k in options))
        if len(ids) > 1:
            batches = {info[i][0] for i in ids}
            record = dict(depth=depth, children=ids)
            if len(batches) > 1:
                trace.append(dict(**record, reason="different_batches"))
                break
            batch = next(iter(batches))
            pg = parent_graphs.get(batch) if parent_graphs is not None else None
            filtered_ids = list(ids)
            shuttle_dropped = []
            if pg is not None and id_to_graph is not None:
                direct_goal_ids = [
                    i for i in ids
                    if any(len(routes[k]) == depth + 1 and routes[k][depth] == i for k in options)
                    and info[i][4] == "goal"
                ]
                if direct_goal_ids:
                    best_dg = max(info[i][1] for i in direct_goal_ids)
                    top_dg = [i for i in direct_goal_ids if abs(info[i][1] - best_dg) <= eps]
                    h_ids = set()
                    all_pure = True
                    for i in top_dg:
                        ok, hid = is_pure_h_transfer(pg, id_to_graph.get(i))
                        if not ok:
                            all_pure = False
                            break
                        h_ids.add(hid)
                    if all_pure and len(h_ids) == 1:
                        gh = next(iter(h_ids))
                        keep = []
                        for i in filtered_ids:
                            if i in direct_goal_ids:
                                keep.append(i)
                                continue
                            ok, hid = is_pure_h_transfer(pg, id_to_graph.get(i))
                            if ok and hid == gh:
                                cand_routes = [k for k in options if routes[k][depth] == i]
                                best_cand_suf = max(_route_suffix_pooled(routes[k], depth, info) for k in cand_routes)
                                if best_cand_suf < best_dg - eps:
                                    shuttle_dropped.append(i)
                                    continue
                            keep.append(i)
                        if keep and shuttle_dropped:
                            filtered_ids = keep
                            options = [k for k in options if routes[k][depth] in filtered_ids]
                            trace.append(dict(**record, reason="no_proton_shuttle", dropped=shuttle_dropped, kept=keep))
                            if len(options) <= 1:
                                break
                            ids = filtered_ids

            top = max(info[i][1] for i in ids)
            best = [i for i in ids if top - info[i][1] <= eps]
            if len(best) > 1:
                options = [k for k in options if routes[k][depth] in best]
                trace.append(dict(**record, reason="tie_first", band=best))
                break
            options = [k for k in options if routes[k][depth] == best[0]]
            trace.append(dict(**record, reason="sym_local_score", winner=best[0]))
        depth += 1
    return options[0], trace

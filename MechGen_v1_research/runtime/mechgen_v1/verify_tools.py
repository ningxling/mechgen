"""Zero-torch verification, certificate replay, and chemistry inspection tools.

Checks:
  1. verify_result: .sha256 sidecar, record_sha256, ckpt_sha256, optional input_sha256,
     full routes.verify replay of every path, and offline choice_v3 recomputation.
  2. replay_certificate: standalone verification of a single path certificate.
  3. inspect_result: structured report covering intermediates, bond changes,
     electron ownership, resonance switches/witnesses, atom provenance + bounded
     isomorphism ambiguity, and recommended vs alternative paths.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

from . import choice_v3 as cv3
from .chem import apply_switch, components, key as chem_key, replay
from .localize import canon_json_bytes, digest_bytes, endpoint, graph_to_smiles, inputs_ok, safe_path
from .routes import verify as routes_verify, _context as routes_context
from .terminal import Endpoint, Proof, Work, correspondences, decode

assert "torch" not in sys.modules, "verify_tools must remain zero-torch"

LOCKED_CKPT_SHA256 = "45688d284e0632b8837db91785a44e349e64c51fc0f4e1c53f020dc203c593f6"


class IntegrityError(RuntimeError):
    """Raised on any tamper, sidecar, binding, input, replay, or choice mismatch."""


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load_result_raw(result_path: Path) -> dict:
    result_path = Path(result_path)
    side = result_path.with_name(result_path.name + ".sha256")
    if not result_path.is_file() or not side.is_file():
        raise IntegrityError(f"Missing result file or .sha256 sidecar: {result_path}")
    actual_sha = _sha256_file(result_path)
    recorded_sha = side.read_text(encoding="ascii").strip()
    if actual_sha != recorded_sha:
        raise IntegrityError(f"Sidecar SHA-256 mismatch: {actual_sha} != {recorded_sha}")
    raw_bytes = result_path.read_bytes()
    try:
        if result_path.name.endswith(".gz"):
            raw_bytes = gzip.decompress(raw_bytes)
        obj = json.loads(raw_bytes)
    except Exception as exc:
        raise IntegrityError(f"Corrupt result payload in {result_path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise IntegrityError("Result payload must be a JSON object")
    return obj


def _build_id_maps_pure(start_g, rep: dict, calls: list):
    gs = {chem_key(start_g): start_g}
    id_uk = {}
    id_g = {}
    parent_gs = {}
    for bi, (pool, (_, batch)) in enumerate(zip(rep["trace710"]["pools"], calls)):
        gn = gs[pool["source"]]
        parent_gs[bi] = gn
        for j, _, k in pool["accepted"]:
            if k not in gs:
                gs[k] = replay(gn, batch["rows"][j]["ops"])
        for ch in pool["children"]:
            g_ch = gs[ch["anchor"]]
            uk = cv3.unmapped_state_key(g_ch, fallback_key=chem_key)
            id_uk[ch["id"]] = uk
            id_g[ch["id"]] = g_ch
    return id_uk, id_g, parent_gs


def verify_result(result_path: Path, input_path: Path | None = None, *, check_ckpt_sha: bool = True) -> dict:
    """Strict fail-closed zero-torch verification of a MechGen v1.0 run result."""
    assert "torch" not in sys.modules
    obj = _load_result_raw(result_path)

    rec_sha = obj.get("record_sha256")
    if not isinstance(rec_sha, str) or len(rec_sha) != 64:
        raise IntegrityError("Missing or malformed record_sha256")
    stripped = {k: v for k, v in obj.items() if k != "record_sha256"}
    recomputed_sha = digest_bytes(canon_json_bytes(stripped))
    if rec_sha != recomputed_sha:
        raise IntegrityError(f"record_sha256 mismatch: {rec_sha} != {recomputed_sha}")

    if check_ckpt_sha and obj.get("ckpt_sha256") != LOCKED_CKPT_SHA256:
        raise IntegrityError(f"ckpt_sha256 mismatch: {obj.get('ckpt_sha256')} != {LOCKED_CKPT_SHA256}")

    try:
        start_g = decode(obj["initial"])
        goal_g = decode(obj["goal"])
        inputs_ok(start_g, goal_g)
    except Exception as exc:
        raise IntegrityError(f"Invalid embedded endpoints: {exc}") from exc

    if input_path is not None:
        in_raw = Path(input_path).read_bytes()
        in_sha = digest_bytes(in_raw)
        if obj.get("input_sha256") != in_sha:
            raise IntegrityError(f"input_sha256 mismatch against {input_path}: {obj.get('input_sha256')} != {in_sha}")
        in_obj = json.loads(in_raw)
        s_in = decode(in_obj["initial"])
        t_in = decode(in_obj["goal"])
        if chem_key(s_in) != chem_key(start_g) or chem_key(t_in) != chem_key(goal_g):
            raise IntegrityError("Embedded endpoints do not match supplied input file")

    rep = obj.get("report")
    if not isinstance(rep, dict):
        raise IntegrityError("Missing report object")
    if rep.get("reached") != bool(rep.get("paths")):
        raise IntegrityError("Inconsistent reached flag vs paths")
    max_exp = int(obj["budget"]["max_expansions"])
    if len(rep.get("events", [])) > max_exp:
        raise IntegrityError(f"Event count {len(rep['events'])} exceeds budget max_expansions {max_exp}")

    ep = endpoint(start_g, goal_g, "F0")
    for idx, p in enumerate(rep["paths"]):
        try:
            safe_path(start_g, ep, p)
        except Exception as exc:
            raise IntegrityError(f"Path {idx} replay/proof verification failed: {exc}") from exc

    try:
        id_uk, id_g, parent_gs = _build_id_maps_pure(start_g, rep, obj["calls"])
        tr = rep["trace710"]
        got_idx, got_trace = cv3.choose_v3(tr["routes"], tr["pools"], id_uk, id_to_graph=id_g, parent_graphs=parent_gs)
    except Exception as exc:
        raise IntegrityError(f"choice_v3 recomputation failed: {exc}") from exc

    if got_idx != obj.get("choice_idx") or got_trace != obj.get("choice_trace"):
        raise IntegrityError(
            f"choice_v3 mismatch: recomputed idx={got_idx} vs recorded {obj.get('choice_idx')}"
        )

    assert "torch" not in sys.modules
    return dict(
        ok=True,
        result_path=str(result_path),
        record_sha256=rec_sha,
        reached=bool(rep["reached"]),
        reason=rep["reason"],
        n_paths=len(rep["paths"]),
        events=len(rep["events"]),
        recommended_idx=got_idx if got_idx is not None else rep.get("recommended"),
    )


def replay_certificate(result_path: Path, path_index: int | None = None) -> dict:
    """Zero-torch standalone replay of one or all path certificates from a verified result."""
    assert "torch" not in sys.modules
    obj = _load_result_raw(result_path)
    start_g = decode(obj["initial"])
    goal_g = decode(obj["goal"])
    ep = endpoint(start_g, goal_g, "F0")
    paths = obj["report"]["paths"]
    if not paths:
        return dict(ok=True, replayed=0, note="No paths to replay (unreached)")
    if path_index is None:
        idxs = list(range(len(paths)))
    else:
        idxs = [path_index]
    details = []
    for i in idxs:
        p = paths[i]
        steps = [{k: row[k] for k in ("switch", "source", "ops", "destination")} for row in p["steps"]]
        full_path = dict(**routes_context(ep), steps=steps, depth=p["depth"], match=p["match"])
        g_end = routes_verify(ep, full_path)
        details.append(dict(path_index=i, depth=p["depth"], match_status=p["match"]["status"], end_smi=graph_to_smiles(g_end)))
    return dict(ok=True, replayed=len(details), paths=details)


def _bond_deltas(g_before, g_after) -> list[dict]:
    out = []
    for pair in sorted(set(g_before.bonds) | set(g_after.bonds)):
        o0 = int(g_before.bonds.get(pair, 0))
        o1 = int(g_after.bonds.get(pair, 0))
        if o0 != o1:
            out.append(dict(
                pair=list(pair),
                elems=[g_before.atoms[pair[0]].elem, g_before.atoms[pair[1]].elem],
                from_order=o0,
                to_order=o1,
                delta=o1 - o0,
            ))
    return out


def _charge_deltas(g_before, g_after) -> list[dict]:
    out = []
    for k in sorted(g_before.atoms):
        q0 = int(g_before.atoms[k].charge)
        q1 = int(g_after.atoms[k].charge)
        if q0 != q1:
            out.append(dict(atom=k, elem=g_before.atoms[k].elem, from_q=q0, to_q=q1))
    return out


def _color_symmetry_orbits(g, *, skeleton: bool = False) -> dict[str, list[str]]:
    """Compute exact graph symmetry orbits via RDKit CanonicalRankAtoms(breakTies=False)."""
    from rdkit import Chem

    if skeleton:
        color = {i: (a.elem, a.isotope, a.n_h) for i, a in g.atoms.items()}
    else:
        color = {i: (a.elem, a.charge, a.isotope, a.n_h) for i, a in g.atoms.items()}
    ids = {c: n for n, c in enumerate(sorted(set(color.values())), 1)}
    mol = Chem.RWMol()
    idx = {}
    for i in sorted(g.atoms):
        a = Chem.Atom(0)
        a.SetNoImplicit(True)
        a.SetIsotope(ids[color[i]])
        idx[i] = mol.AddAtom(a)
    for (i, j), n in g.bonds.items():
        btype = Chem.BondType.SINGLE if skeleton else Chem.BondType.values[n]
        mol.AddBond(idx[i], idx[j], btype)
    mol.UpdatePropertyCache(strict=False)
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False, includeIsotopes=True)
    by_rank: dict[int, list[str]] = defaultdict(list)
    for i, ridx in idx.items():
        by_rank[int(ranks[ridx])].append(i)
    out = {}
    for members in by_rank.values():
        sm = sorted(members)
        for m in sm:
            out[m] = sm
    return out


def _atom_provenance(ep: Endpoint, g_end, match_dict: dict, center_atoms: set[str], max_maps: int = 64) -> dict:
    """Compute primary mapping and symmetry-orbit provenance ambiguity on the final graph."""
    primary = dict(match_dict.get("mapping", []))
    inv_primary = {goal_id: src_id for src_id, goal_id in primary.items()}
    skeleton = (match_dict.get("status") == "resonance")

    # Compute exact automorphism orbits on g_end (under exact bond orders, plus skeleton orbits if resonance).
    orbits = _color_symmetry_orbits(g_end, skeleton=False)
    if skeleton:
        skel_orbits = _color_symmetry_orbits(g_end, skeleton=True)
    else:
        skel_orbits = orbits

    ambiguous_atoms = []
    unique_count = 0
    center_detail = []
    for goal_id in sorted(ep.goal.atoms):
        p_src = inv_primary.get(goal_id)
        if p_src is None:
            continue
        exact_cands = orbits[p_src]
        skel_cands = skel_orbits[p_src]
        cands = skel_cands if skeleton else exact_cands
        is_amb = len(cands) > 1
        if is_amb:
            ambiguous_atoms.append(dict(
                goal_atom=goal_id,
                elem=ep.goal.atoms[goal_id].elem,
                candidates=cands,
                exact_orbit_size=len(exact_cands),
                resonance_orbit_size=len(skel_cands),
            ))
        else:
            unique_count += 1
        if p_src in center_atoms:
            center_detail.append(dict(
                goal_atom=goal_id,
                primary_source=p_src,
                elem=ep.goal.atoms[goal_id].elem,
                source_candidates=cands,
                ambiguous=is_amb,
            ))

    return dict(
        primary_mapping_size=len(primary),
        skeleton_mode=skeleton,
        method="exact_and_skeleton_automorphism_orbits",
        unique_provenance_atoms=unique_count,
        ambiguous_provenance_atoms=len(ambiguous_atoms),
        ambiguous_sample=ambiguous_atoms[:20],
        reaction_center_provenance=center_detail,
        reaction_center_ambiguous_count=sum(1 for x in center_detail if x["ambiguous"]),
    )


def inspect_result(result_path: Path, *, max_maps: int = 64) -> dict:
    """Zero-torch chemical inspection of recommended and alternative paths."""
    assert "torch" not in sys.modules
    ver = verify_result(result_path)
    obj = _load_result_raw(result_path)
    start_g = decode(obj["initial"])
    goal_g = decode(obj["goal"])
    ep = endpoint(start_g, goal_g, "F0")
    rep = obj["report"]
    paths = rep["paths"]
    first_idx = rep.get("recommended")
    choice_idx = obj.get("choice_idx")
    rec_idx = choice_idx if choice_idx is not None else first_idx

    inspected_paths = []
    for idx, p in enumerate(paths):
        g_cur = ep.initial
        intermediates = [
            dict(
                stage="initial",
                step=0,
                smi=graph_to_smiles(g_cur),
                n_fragments=len(list(components(g_cur))),
                nonzero_charges={k: a.charge for k, a in sorted(g_cur.atoms.items()) if a.charge != 0},
            )
        ]
        steps_detail = []
        center_atoms: set[str] = set()
        total_lp = 0.0
        for s_idx, st in enumerate(p["steps"], 1):
            sw = st.get("switch", [])
            ops = st["ops"]
            total_lp += float(st.get("score", 0.0))
            g_sw = apply_switch(g_cur, sw) if sw else g_cur
            g_nxt = replay(g_sw, ops)
            for u, v, _, _ in ops:
                center_atoms.add(u)
                center_atoms.add(v)
            elec_owners = [
                dict(
                    op_index=oi,
                    pair=[u, v],
                    elems=[g_sw.atoms[u].elem, g_sw.atoms[v].elem],
                    kind=k,
                    owner=w,
                    owner_elem=g_sw.atoms[w].elem,
                )
                for oi, (u, v, k, w) in enumerate(ops)
            ]
            steps_detail.append(dict(
                step=s_idx,
                n_ops=len(ops),
                input_resonance_switch=sw,
                bond_changes=_bond_deltas(g_sw, g_nxt),
                electron_ownership=elec_owners,
                charge_deltas=_charge_deltas(g_sw, g_nxt),
                model_lp=float(st.get("score", 0.0)),
                product_smi=graph_to_smiles(g_nxt),
            ))
            intermediates.append(dict(
                stage="final" if s_idx == len(p["steps"]) else f"intermediate_{s_idx}",
                step=s_idx,
                smi=graph_to_smiles(g_nxt),
                n_fragments=len(list(components(g_nxt))),
                nonzero_charges={k: a.charge for k, a in sorted(g_nxt.atoms.items()) if a.charge != 0},
            ))
            g_cur = g_nxt

        match_info = p["match"]
        ep.verify(g_cur, Proof(**match_info))
        prov = _atom_provenance(ep, g_cur, match_info, center_atoms, max_maps=max_maps)
        role = (
            "recommended_and_first" if (idx == rec_idx and idx == first_idx)
            else "recommended" if idx == rec_idx
            else "first_hit_replaced" if idx == first_idx
            else "alternative"
        )
        inspected_paths.append(dict(
            path_index=idx,
            role=role,
            depth=p["depth"],
            ops_per_step=[len(st["ops"]) for st in p["steps"]],
            total_model_lp=round(total_lp, 6),
            intermediates=intermediates,
            steps=steps_detail,
            resonance=dict(
                has_input_switch=any(bool(st.get("switch")) for st in p["steps"]),
                terminal_status=match_info["status"],
                terminal_reason=match_info["reason"],
                terminal_witness=match_info["witness"],
            ),
            atom_provenance=prov,
        ))

    return dict(
        verified=ver,
        initial_smi=graph_to_smiles(ep.initial),
        goal_smi=graph_to_smiles(ep.goal),
        selection=dict(
            reached=bool(rep["reached"]),
            reason=rep["reason"],
            events=len(rep["events"]),
            n_paths=len(paths),
            first_idx=first_idx,
            recommended_idx=rec_idx,
            reselected=bool(rep["reached"] and rec_idx != first_idx),
            competing=obj.get("competing") or [],
            choice_trace=obj.get("choice_trace") or [],
        ),
        paths=inspected_paths,
    )

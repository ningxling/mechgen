"""Zero-torch offline HTML/SVG visualization for MechGen v1.0 (`mechgen-v1 render`).

Two modes:
  1. Input check mode (`render_input_check`):
     Renders initial/goal 2D SVG fragments and produces an element/hydrogen/charge
     conservation table plus closed-shell/structural gate checks reusing
     `check_source`, `filter_problems`, `malformed_problems`, and `check_atom_fields`.
  2. Output report mode (`render_result_report`):
     Runs strict zero-torch `verify_result` first (fail-closed), then renders a
     single-file offline HTML report with verification badges, overall reaction card,
     one-click spectator folding, recommended/first-hit/alternative path switching and
     side-by-side comparison (`choice_trace`), per-step bond/charge highlighting,
     structured `(u, v, kind, owner)` electron ownership lists (no speculative curved
     arrows), `input_resonance_switch` & terminal witness expansion, interactive
     final->initial atom provenance hover with full symmetry-orbit highlighting, and
     offline export of per-step composite SVGs and `inspect.json`.

Strictly zero `torch` import and zero external CDN dependencies.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import html as _html
import json
from pathlib import Path
import re
import sys

from . import core as C
from . import state_comparator as sc
from .chem import apply_switch, components, key as chem_key, replay, select
from .localize import (
    ELEM2IDX,
    check_source,
    endpoint,
    graph_to_smiles,
    inventory,
    smiles_to_graph,
)
from .state_comparator import filter_problems, malformed_problems
from .terminal import Proof, decode
from .verify_tools import (
    LOCKED_CKPT_SHA256,
    _bond_deltas,
    _charge_deltas,
    _color_symmetry_orbits,
    _load_result_raw,
    inspect_result,
    verify_result,
)

assert "torch" not in sys.modules, "render must remain zero-torch"

_ATOM_PALETTE = {
    6: (0.11, 0.16, 0.22),   # C
    7: (0.11, 0.31, 0.85),   # N
    8: (0.76, 0.15, 0.13),   # O
    9: (0.05, 0.50, 0.28),   # F
    14: (0.45, 0.42, 0.35),  # Si
    15: (0.76, 0.42, 0.08),  # P
    16: (0.68, 0.54, 0.05),  # S
    17: (0.02, 0.44, 0.26),  # Cl
    35: (0.52, 0.14, 0.14),  # Br
    53: (0.42, 0.15, 0.55),  # I
}

_COLOR_FORM = (0.11, 0.43, 0.27, 0.45)     # green
_COLOR_CLEAVE = (0.78, 0.16, 0.16, 0.45)   # red
_COLOR_CHARGE = (0.85, 0.55, 0.05, 0.45)   # amber
_COLOR_PROBLEM = (0.82, 0.18, 0.18, 0.45)  # red

_ATOM_TOKEN_RE = re.compile(r"\b(m\d+|#r?\d+|h\d+)\b")
_SVG_DIM_RE = re.compile(r"width=['\"](\d+(?:\.\d+)?)(?:px)?['\"]\s+height=['\"](\d+(?:\.\d+)?)(?:px)?['\"]")
_SVG_VB_RE = re.compile(r"viewBox=['\"]0\s+0\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)['\"]")


def _safe_json_for_script(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _svg_hash(svg: str) -> str:
    return hashlib.sha256(svg.encode("utf-8")).hexdigest()[:20]


def _svg_dims(svg: str) -> tuple[float, float]:
    m = _SVG_DIM_RE.search(svg)
    if m:
        return float(m.group(1)), float(m.group(2))
    mv = _SVG_VB_RE.search(svg)
    if mv:
        return float(mv.group(1)), float(mv.group(2))
    return 240.0, 140.0


def _safe_smiles(g) -> str:
    if g is None or not g.atoms:
        return ""
    try:
        return graph_to_smiles(g)
    except Exception:
        return "<smiles_unavailable>"


def _extract_problem_atoms(g, messages: list[str]) -> set[str]:
    bad: set[str] = set()
    for k, a in g.atoms.items():
        if a.elem not in ELEM2IDX or a.elem in ("PAD", "OTHER"):
            bad.add(k)
        if a.radicals:
            bad.add(k)
        if a.n_h < 0 or (a.elem == "H" and a.n_h != 0):
            bad.add(k)
    for msg in messages:
        for tok in _ATOM_TOKEN_RE.findall(str(msg)):
            if tok in g.atoms:
                bad.add(tok)
    return bad


def _permissive_graph_from_json(data) -> tuple[C.Graph | None, list[str]]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return None, ["Graph payload must be a JSON object"]
    for req in ("atoms", "bonds"):
        if req not in data or not isinstance(data[req], list):
            return None, [f"Missing or invalid list field: {req}"]
    if data.get("stereo"):
        errors.append("Unsupported non-empty stereo field")
    atoms: dict[str, C.Atom] = {}
    for idx, row in enumerate(data["atoms"]):
        if not isinstance(row, (list, tuple)) or len(row) != 8:
            errors.append(f"Invalid atom entry at index {idx}")
            continue
        k, e, q, r, h, m, iso, ch = row
        if k in atoms:
            errors.append(f"Duplicate atom id: {k}")
        try:
            atoms[str(k)] = C.Atom(str(e), q, r, h, m, iso, ch)
        except Exception as exc:
            errors.append(f"Atom {k} construction failed: {exc}")
    bonds: dict[tuple[str, str], int] = {}
    for idx, row in enumerate(data["bonds"]):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            errors.append(f"Invalid bond entry at index {idx}")
            continue
        i, j, n = row
        pair = tuple(sorted((str(i), str(j))))
        if pair in bonds:
            errors.append(f"Duplicate bond edge: {pair}")
        bonds[pair] = n
    return C.Graph(atoms=atoms, bonds=bonds), errors


def _permissive_smiles_to_graph(text: str) -> tuple[C.Graph | None, list[str]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not text or not isinstance(text, str):
        return None, ["Empty SMILES"]
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    params.allowCXSMILES = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(text, params)
    errors: list[str] = []
    if mol is None:
        params.sanitize = False
        mol = Chem.MolFromSmiles(text, params)
        if mol is None:
            return None, [f"Cannot parse SMILES: {text!r}"]
        errors.append("SMILES required sanitize=False fallback")
        try:
            mol.UpdatePropertyCache(strict=False)
        except Exception:
            pass
    try:
        mol_h = Chem.AddHs(mol)
    except Exception:
        mol_h = mol
    atoms: dict[str, C.Atom] = {}
    for idx, a in enumerate(mol_h.GetAtoms(), 1):
        sym = a.GetSymbol()
        if sym == "*":
            sym = "OTHER"
            errors.append(f"Wildcard atom at position {idx}")
        nh = int(a.GetTotalNumHs(includeNeighbors=False)) if sym != "H" else 0
        atoms[f"m{idx}"] = C.Atom(
            elem=sym,
            charge=int(a.GetFormalCharge()),
            radicals=int(a.GetNumRadicalElectrons()),
            n_h=nh,
            map_id=idx,
            isotope=int(a.GetIsotope()),
            chiral=int(a.GetChiralTag()),
        )
    bt_map = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
    }
    bonds: dict[tuple[str, str], int] = {}
    for b in mol_h.GetBonds():
        u = f"m{b.GetBeginAtomIdx() + 1}"
        v = f"m{b.GetEndAtomIdx() + 1}"
        bt = b.GetBondType()
        if bt in bt_map:
            bonds[tuple(sorted((u, v)))] = bt_map[bt]
        elif bt == Chem.BondType.AROMATIC:
            bonds[tuple(sorted((u, v)))] = 1
            errors.append(f"Unkekulized aromatic bond {u}-{v}")
        else:
            bonds[tuple(sorted((u, v)))] = 1
            errors.append(f"Unsupported bond type {bt} on {u}-{v}")
    return C.Graph(atoms=atoms, bonds=bonds), errors


def _graph_components_safe(g: C.Graph) -> list[frozenset[str]]:
    if not g.atoms:
        return []
    adj: dict[str, list[str]] = {k: [] for k in g.atoms}
    for u, v in g.bonds:
        if u in adj and v in adj and u != v:
            adj[u].append(v)
            adj[v].append(u)
    left = set(g.atoms)
    comps: list[frozenset[str]] = []
    while left:
        seed = min(left)
        stack = [seed]
        found: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in found:
                continue
            found.add(cur)
            for nb in adj[cur]:
                if nb not in found:
                    stack.append(nb)
        left -= found
        comps.append(frozenset(found))
    comps.sort(key=lambda c: (-len(c), min(c)))
    return comps


def _subgraph_safe(g: C.Graph, node_set: frozenset[str]) -> C.Graph:
    atoms = {k: g.atoms[k] for k in node_set if k in g.atoms}
    bonds = {
        (u, v): o
        for (u, v), o in g.bonds.items()
        if u in atoms and v in atoms and u != v
    }
    return C.Graph(atoms=atoms, bonds=bonds)


def _render_component_svg(
    comp_g: C.Graph,
    *,
    keep_h_ids: set[str] | None = None,
    highlight_bonds: dict[tuple[str, str], tuple[float, float, float, float]] | None = None,
    highlight_atoms: dict[str, tuple[float, float, float, float]] | None = None,
    interactive: bool = True,
) -> dict:
    """Render one connected component Graph to an annotated 2D RDKit SVG."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    RDLogger.DisableLog("rdApp.*")
    keep_h = keep_h_ids or set()
    hb_in = {tuple(sorted(p)): c for p, c in (highlight_bonds or {}).items()}
    ha_in = dict(highlight_atoms or {})

    # Build adjacency for H-folding decisions
    adj: dict[str, list[tuple[str, int]]] = {k: [] for k in comp_g.atoms}
    for (u, v), o in comp_g.bonds.items():
        if u in adj and v in adj and u != v:
            adj[u].append((v, int(o)))
            adj[v].append((u, int(o)))

    folded_to: dict[str, str] = {}
    fold_count: dict[str, int] = defaultdict(int)
    for k in sorted(comp_g.atoms):
        a = comp_g.atoms[k]
        if a.elem != "H":
            continue
        if k in keep_h or k in ha_in:
            continue
        if a.charge != 0 or a.radicals != 0 or a.isotope != 0 or a.n_h != 0:
            continue
        nbs = adj[k]
        if len(nbs) != 1:
            continue
        nb_id, order = nbs[0]
        if order != 1:
            continue
        if tuple(sorted((k, nb_id))) in hb_in:
            continue
        nb_atom = comp_g.atoms.get(nb_id)
        if nb_atom is None or nb_atom.elem != "C":
            continue
        folded_to[k] = nb_id
        fold_count[nb_id] += 1

    # Build RDKit RWMol with explicit AtomMapNum(0)
    rw = Chem.RWMol()
    mid_to_ridx: dict[str, int] = {}
    visible_mids: list[str] = []
    for mid in sorted(comp_g.atoms):
        if mid in folded_to:
            continue
        a = comp_g.atoms[mid]
        try:
            at = Chem.Atom(a.elem) if a.elem not in ("OTHER", "PAD") else Chem.Atom(0)
        except Exception:
            at = Chem.Atom(0)
        try:
            at.SetFormalCharge(int(a.charge))
        except Exception:
            pass
        try:
            at.SetNumRadicalElectrons(max(0, int(a.radicals)))
        except Exception:
            pass
        if isinstance(a.isotope, int) and a.isotope > 0:
            at.SetIsotope(a.isotope)
        at.SetAtomMapNum(0)
        if a.elem != "H":
            at.SetNoImplicit(True)
            extra_h = max(0, int(a.n_h)) if isinstance(a.n_h, int) else 0
            at.SetNumExplicitHs(extra_h + fold_count[mid])
        ridx = rw.AddAtom(at)
        mid_to_ridx[mid] = ridx
        visible_mids.append(mid)

    bt_map = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    pair_to_bidx: dict[tuple[str, str], int] = {}
    for (u, v), o in sorted(comp_g.bonds.items()):
        if u in folded_to or v in folded_to:
            continue
        if u not in mid_to_ridx or v not in mid_to_ridx:
            continue
        bt = bt_map.get(int(o), Chem.BondType.SINGLE) if isinstance(o, int) else Chem.BondType.SINGLE
        bidx = rw.AddBond(mid_to_ridx[u], mid_to_ridx[v], bt) - 1
        pair_to_bidx[tuple(sorted((u, v)))] = bidx

    mol = rw.GetMol()
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        Chem.FastFindRings(mol)
    except Exception:
        pass

    coords_ok = False
    try:
        rdDepictor.Compute2DCoords(mol)
        coords_ok = mol.GetNumConformers() > 0
    except Exception:
        coords_ok = False
    if not coords_ok:
        try:
            conf = Chem.Conformer(mol.GetNumAtoms())
            import math
            n = max(1, mol.GetNumAtoms())
            for idx in range(mol.GetNumAtoms()):
                ang = 2.0 * math.pi * idx / n
                conf.SetAtomPosition(idx, (1.5 * math.cos(ang), 1.5 * math.sin(ang), 0.0))
            mol.AddConformer(conf, assignId=True)
        except Exception:
            pass

    # Compute adaptive canvas size from 2D span
    n_vis = len(visible_mids)
    if n_vis <= 1:
        w, h = 88, 72
    elif n_vis <= 3:
        w, h = 128, 92
    else:
        xs, ys = [], []
        if mol.GetNumConformers() > 0:
            conf = mol.GetConformer()
            for i in range(mol.GetNumAtoms()):
                p = conf.GetAtomPosition(i)
                xs.append(p.x)
                ys.append(p.y)
        span_x = (max(xs) - min(xs)) if xs else 2.0
        span_y = (max(ys) - min(ys)) if ys else 2.0
        scale = 34.0
        w = int(max(130, min(520, span_x * scale + 78)))
        h = int(max(92, min(320, span_y * scale + 68)))

    # Map highlights to RDKit atom/bond indices
    hl_atoms: list[int] = []
    hl_atom_colors: dict[int, tuple[float, float, float, float]] = {}
    for mid, color in ha_in.items():
        target = folded_to.get(mid, mid)
        if target in mid_to_ridx:
            ridx = mid_to_ridx[target]
            if ridx not in hl_atom_colors:
                hl_atoms.append(ridx)
            hl_atom_colors[ridx] = color

    hl_bonds: list[int] = []
    hl_bond_colors: dict[int, tuple[float, float, float, float]] = {}
    for pair, color in hb_in.items():
        if pair in pair_to_bidx:
            bidx = pair_to_bidx[pair]
            if bidx not in hl_bond_colors:
                hl_bonds.append(bidx)
            hl_bond_colors[bidx] = color

    draw_mol = mol
    try:
        draw_mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=False, addChiralHs=False)
        if draw_mol.GetNumAtoms() != mol.GetNumAtoms():
            draw_mol = mol
    except Exception:
        draw_mol = mol

    drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.9
    opts.padding = 0.14
    opts.clearBackground = True
    opts.addAtomIndices = False
    opts.addStereoAnnotation = False
    opts.highlightRadius = 0.34
    opts.highlightBondWidthMultiplier = 10
    opts.fillHighlights = True
    opts.updateAtomPalette(_ATOM_PALETTE)
    try:
        drawer.DrawMolecule(
            draw_mol,
            highlightAtoms=hl_atoms,
            highlightAtomColors=hl_atom_colors,
            highlightBonds=hl_bonds,
            highlightBondColors=hl_bond_colors,
        )
    except Exception:
        # Last-resort plain draw without highlights
        drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
        drawer.drawOptions().bondLineWidth = 1.9
        drawer.DrawMolecule(draw_mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    # Inject interactive transparent hit-circles and halo rings at exact 2D coordinates
    if interactive and visible_mids:
        layer_parts = ['<g class="atom-hit-layer">']
        for mid in visible_mids:
            ridx = mid_to_ridx[mid]
            try:
                pt = drawer.GetDrawCoords(ridx)
                cx, cy = float(pt.x), float(pt.y)
            except Exception:
                continue
            elem = _html.escape(comp_g.atoms[mid].elem, quote=True)
            mid_esc = _html.escape(mid, quote=True)
            layer_parts.append(
                f'<circle class="atom-halo" data-mid="{mid_esc}" cx="{cx:.1f}" cy="{cy:.1f}" '
                f'r="12" fill="none" stroke="none" stroke-width="2.6"/>'
            )
            layer_parts.append(
                f'<circle class="atom-hit" data-mid="{mid_esc}" data-elem="{elem}" cx="{cx:.1f}" cy="{cy:.1f}" '
                f'r="11" fill="transparent" style="cursor:pointer"/>'
            )
        layer_parts.append("</g>")
        inject = "\n".join(layer_parts) + "\n</svg>"
        if "</svg>" in svg:
            svg = svg.replace("</svg>", inject, 1)

    sw, sh = _svg_dims(svg)
    return dict(
        svg=svg,
        width=sw,
        height=sh,
        atom_ids=sorted(comp_g.atoms.keys()),
        visible_atoms=visible_mids,
        folded_to=folded_to,
        smi=_safe_smiles(comp_g),
    )


def _hydrogen_breakdown(g: C.Graph) -> dict:
    explicit_h = sum(1 for a in g.atoms.values() if a.elem == "H")
    implicit_h = sum(int(a.n_h) for a in g.atoms.values() if isinstance(a.n_h, int))
    return dict(explicit=explicit_h, implicit=implicit_h, total=explicit_h + implicit_h)


def _check_endpoint_gate(g: C.Graph | None, extra_errors: list[str]) -> dict:
    if g is None:
        return dict(
            ok=False,
            atom_count=0,
            malformed=list(extra_errors),
            atom_fields=[],
            closed_shell=[],
            check_source_error="Endpoint could not be parsed into a graph",
            problem_atoms=[],
        )
    malformed: list[str] = list(extra_errors)
    atom_fields: list[str] = []
    closed_shell: list[str] = []
    cs_err: str | None = None
    try:
        malformed.extend(malformed_problems(g))
    except Exception as exc:
        malformed.append(f"malformed_problems error: {exc}")
    try:
        atom_fields.extend(C.check_atom_fields(g))
    except Exception as exc:
        atom_fields.append(f"check_atom_fields error: {exc}")
    try:
        closed_shell.extend(filter_problems(g))
    except Exception as exc:
        closed_shell.append(f"filter_problems error: {exc}")
    try:
        check_source(g)
    except Exception as exc:
        cs_err = str(exc)

    all_msgs = malformed + atom_fields + closed_shell + ([cs_err] if cs_err else [])
    prob_atoms = sorted(_extract_problem_atoms(g, all_msgs))
    ok = (cs_err is None) and (not malformed) and (not atom_fields) and (not closed_shell)
    return dict(
        ok=ok,
        atom_count=len(g.atoms),
        malformed=malformed,
        atom_fields=atom_fields,
        closed_shell=closed_shell,
        check_source_error=cs_err,
        problem_atoms=prob_atoms,
    )


def diagnose_inputs(
    *,
    input_path: Path | None = None,
    start_smiles: str | None = None,
    goal_smiles: str | None = None,
) -> dict:
    """Zero-torch conservation & closed-shell gate diagnosis of an input pair."""
    assert "torch" not in sys.modules
    label = ""
    s_g: C.Graph | None = None
    t_g: C.Graph | None = None
    s_err: list[str] = []
    t_err: list[str] = []
    top_errors: list[str] = []

    if input_path is not None:
        p = Path(input_path)
        label = p.name
        raw = json.loads(p.read_bytes())
        if not isinstance(raw, dict):
            top_errors.append("Input JSON root must be an object")
        else:
            keys = sorted(raw.keys())
            if set(keys) != {"initial", "goal"}:
                top_errors.append(f"Expected strictly keys ['goal', 'initial'], got {keys}")
            if "initial" in raw:
                try:
                    s_g = decode(raw["initial"])
                except Exception as exc:
                    s_err.append(f"decode(initial): {exc}")
                    s_g, perm_e = _permissive_graph_from_json(raw["initial"])
                    s_err.extend(perm_e)
            if "goal" in raw:
                try:
                    t_g = decode(raw["goal"])
                except Exception as exc:
                    t_err.append(f"decode(goal): {exc}")
                    t_g, perm_e = _permissive_graph_from_json(raw["goal"])
                    t_err.extend(perm_e)
    elif start_smiles is not None and goal_smiles is not None:
        label = f"{start_smiles} >> {goal_smiles}"
        try:
            s_g = smiles_to_graph(start_smiles, target=False)
        except Exception as exc:
            s_err.append(f"smiles_to_graph(start): {exc}")
            s_g, perm_e = _permissive_smiles_to_graph(start_smiles)
            s_err.extend(perm_e)
        try:
            t_g = smiles_to_graph(goal_smiles, target=True)
        except Exception as exc:
            t_err.append(f"smiles_to_graph(goal): {exc}")
            t_g, perm_e = _permissive_smiles_to_graph(goal_smiles)
            t_err.extend(perm_e)
    else:
        raise ValueError("Provide either input_path OR both start_smiles and goal_smiles")

    s_gate = _check_endpoint_gate(s_g, s_err)
    t_gate = _check_endpoint_gate(t_g, t_err)

    # Element tally table
    s_elem = C.element_tally(s_g) if s_g is not None else {}
    t_elem = C.element_tally(t_g) if t_g is not None else {}
    all_elems = sorted(set(s_elem) | set(t_elem))
    elem_rows = []
    elem_ok = True
    for el in all_elems:
        c0 = int(s_elem.get(el, 0))
        c1 = int(t_elem.get(el, 0))
        d = c1 - c0
        row_ok = (d == 0)
        if not row_ok:
            elem_ok = False
        elem_rows.append(dict(elem=el, initial=c0, goal=c1, delta=d, ok=row_ok))

    # Hydrogen & Charge conservation
    s_h = _hydrogen_breakdown(s_g) if s_g is not None else dict(explicit=0, implicit=0, total=0)
    t_h = _hydrogen_breakdown(t_g) if t_g is not None else dict(explicit=0, implicit=0, total=0)
    h_delta = t_h["total"] - s_h["total"]
    h_ok = (h_delta == 0)

    s_q = C.total_charge(s_g) if (s_g is not None and all(isinstance(a.charge, int) for a in s_g.atoms.values())) else None
    t_q = C.total_charge(t_g) if (t_g is not None and all(isinstance(a.charge, int) for a in t_g.atoms.values())) else None
    q_delta = (t_q - s_q) if (s_q is not None and t_q is not None) else None
    q_ok = (q_delta == 0)

    # Isotope check (matches localize.inventory)
    inv_ok = False
    if s_g is not None and t_g is not None and s_gate["ok"] and t_gate["ok"]:
        try:
            inv_ok = (inventory(s_g) == inventory(t_g))
        except Exception:
            inv_ok = False
    iso_ok = True
    if s_g is not None and t_g is not None:
        s_iso = Counter((a.elem, a.isotope, a.n_h) for a in s_g.atoms.values())
        t_iso = Counter((a.elem, a.isotope, a.n_h) for a in t_g.atoms.values())
        iso_ok = (s_iso == t_iso)

    # Namespace isolation
    shared_ids = sorted(set(s_g.atoms) & set(t_g.atoms)) if (s_g is not None and t_g is not None) else []
    ns_ok = (len(shared_ids) == 0)
    ns_hint = None
    if not ns_ok:
        src_arg = str(input_path.name) if input_path is not None else "case.json"
        ns_hint = f"mechgen-v1 localize --input-json {src_arg} --out localized.json"

    # Build fragment SVGs (highlight problem atoms red)
    images: dict[str, str] = {}

    def _pack_side(g: C.Graph | None, prob_atoms: list[str]) -> list[dict]:
        if g is None or not g.atoms:
            return []
        prob_set = set(prob_atoms)
        hl_atoms = {aid: _COLOR_PROBLEM for aid in prob_set}
        out = []
        for comp in _graph_components_safe(g):
            sub_g = _subgraph_safe(g, comp)
            sub_ha = {aid: col for aid, col in hl_atoms.items() if aid in comp}
            rendered = _render_component_svg(
                sub_g,
                keep_h_ids=prob_set & comp,
                highlight_atoms=sub_ha,
                interactive=True,
            )
            hid = _svg_hash(rendered["svg"])
            images[hid] = rendered["svg"]
            out.append(dict(
                img=hid,
                width=rendered["width"],
                height=rendered["height"],
                atom_ids=rendered["atom_ids"],
                problem_atoms=sorted(prob_set & comp),
                smi=rendered["smi"],
                charge=sum(a.charge for a in sub_g.atoms.values() if isinstance(a.charge, int)),
                n_atoms=len(sub_g.atoms),
            ))
        return out

    init_mols = _pack_side(s_g, s_gate["problem_atoms"])
    goal_mols = _pack_side(t_g, t_gate["problem_atoms"])

    ok = (
        not top_errors
        and s_gate["ok"]
        and t_gate["ok"]
        and elem_ok
        and h_ok
        and q_ok
        and iso_ok
        and ns_ok
        and inv_ok
    )
    return dict(
        mode="input_check",
        ok=bool(ok),
        label=label,
        source=dict(
            input_path=str(input_path) if input_path is not None else None,
            start_smiles=start_smiles,
            goal_smiles=goal_smiles,
        ),
        top_errors=top_errors,
        initial_smi=_safe_smiles(s_g),
        goal_smi=_safe_smiles(t_g),
        conservation=dict(
            elements=elem_rows,
            elements_ok=elem_ok,
            hydrogen=dict(initial=s_h, goal=t_h, delta=h_delta, ok=h_ok),
            charge=dict(initial=s_q, goal=t_q, delta=q_delta, ok=q_ok),
            isotope_nh_ok=iso_ok,
            inventory_ok=inv_ok,
        ),
        gates=dict(
            initial=s_gate,
            goal=t_gate,
            namespace=dict(ok=ns_ok, shared_count=len(shared_ids), shared_sample=shared_ids[:24], hint=ns_hint),
        ),
        init_mols=init_mols,
        goal_mols=goal_mols,
        images=images,
    )


def _input_check_html(diag: dict) -> str:
    payload = _safe_json_for_script(diag)
    title = _html.escape(f"MechGen 输入体检 — {diag['label']}")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:#eef2f5;--card:#fff;--ink:#162b3b;--mute:#52697a;--line:#cfdce3;--accent:#135d58;--ok:#1b6e44;--ok-bg:#e7f7ee;--bad:#a62d28;--bad-bg:#fdeceb;--warn:#b25618;--mid:#8a5e00;--mid-bg:#fff8e1;--info:#23588f}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 "Microsoft YaHei","PingFang SC",system-ui,sans-serif}}
.wrap{{max-width:1360px;margin:0 auto;padding:12px 16px 48px}}
header.top{{position:sticky;top:0;z-index:20;background:rgba(238,242,245,.96);backdrop-filter:blur(6px);border-bottom:1px solid var(--line);padding:10px 0 8px;margin-bottom:12px}}
.top-row{{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;justify-content:space-between}}
h1{{font-size:18px;margin:0;font-weight:700}}
.sub{{font-size:12px;color:var(--mute)}}
button{{font:inherit;border:1px solid #b8cbd4;border-radius:7px;background:#fff;padding:5px 10px;cursor:pointer}}
button:hover{{border-color:var(--accent)}}
button.primary{{background:var(--accent);color:#fff;border-color:var(--accent)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:14px 16px;margin-bottom:12px}}
.badge{{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:700;background:#e4edf2;color:#355064}}
.badge-ok{{background:var(--ok-bg);color:var(--ok);border:1px solid #a7dfc0}}
.badge-bad{{background:var(--bad-bg);color:var(--bad);border:1px solid #f2b7b4}}
.badge-warn{{background:var(--mid-bg);color:var(--mid);border:1px solid #ebd28f}}
.overview-grid{{display:grid;grid-template-columns:1fr auto 1fr;gap:12px;align-items:center;margin-top:8px}}
@media(max-width:860px){{.overview-grid{{grid-template-columns:1fr}}.arrow-big{{transform:rotate(90deg)}}}}
.arrow-big{{font-size:24px;color:var(--accent);font-weight:700;text-align:center}}
.mol-box{{border:1px solid #e1eaee;border-radius:9px;padding:8px;background:#fbfdfe;min-height:92px}}
.mol-box-title{{font-size:12px;color:var(--mute);margin-bottom:6px;display:flex;justify-content:space-between;align-items:center}}
.mols{{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:8px}}
.part{{display:flex;flex-direction:column;align-items:center;justify-content:center;padding:5px;border-radius:8px;border:1.5px solid #e6eef2;background:#fff;max-width:100%}}
.part.problem{{border-color:var(--bad);background:#fff6f6}}
.part svg{{max-width:100%;height:auto;display:block}}
.part-meta{{font-size:11px;color:var(--mute);margin-top:2px;font-family:ui-monospace,Consolas,monospace}}
.smi-box{{margin-top:6px;padding:5px 7px;border-radius:6px;background:#f4f7f9;font-family:ui-monospace,Consolas,monospace;font-size:11px;word-break:break-all;color:#31495b}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}}
th,td{{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}}
th{{background:#f4f8fa;font-weight:700}}
tr.row-bad td{{background:var(--bad-bg);color:var(--bad);font-weight:600}}
td.num{{font-family:ui-monospace,Consolas,monospace;text-align:right}}
.delta-bad{{background:var(--bad-bg);color:var(--bad);font-weight:700}}
.delta-ok{{background:var(--ok-bg);color:var(--ok);font-weight:600}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px}}
.err-list{{margin:4px 0 0;padding-left:18px;font-size:12px;color:var(--bad)}}
code.cmd{{display:inline-block;margin-top:4px;padding:3px 8px;border-radius:5px;background:#f1f5f9;font-family:ui-monospace,Consolas,monospace;font-size:12px;color:#0f172a}}
.chk{{font-size:12px;color:#324a5c;display:inline-flex;align-items:center;gap:4px;cursor:pointer}}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="top-row">
      <div>
        <h1>MechGen v1.0 输入守恒与闭壳层体检</h1>
        <div class="sub" id="subLine">单文件离线诊断 · 零 torch · 零外网 CDN</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <label class="chk"><input type="checkbox" id="showSmi" checked>显示 SMILES</label>
        <button class="primary" id="exportBtn">导出体检 JSON</button>
      </div>
    </div>
  </header>
  <main id="view"></main>
</div>
<script>
const DATA = {payload};
function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
}}
function fmtDelta(d) {{
  if (d === null || d === undefined) return "N/A";
  return d > 0 ? `+${{d}}` : `${{d}}`;
}}
function renderMols(list) {{
  if (!list || !list.length) return `<div class="sub">无可用结构（解析失败）</div>`;
  return list.map(m => {{
    const cls = (m.problem_atoms && m.problem_atoms.length) ? "part problem" : "part";
    const qTxt = m.charge ? ` q=${{m.charge > 0 ? "+" + m.charge : m.charge}}` : "";
    const pTxt = (m.problem_atoms && m.problem_atoms.length) ? ` · 问题原子: ${{esc(m.problem_atoms.join(","))}}` : "";
    return `<div class="${{cls}}">${{DATA.images[m.img] || ""}}<div class="part-meta">${{m.n_atoms}} atoms${{esc(qTxt)}}${{pTxt}}</div></div>`;
  }}).join("");
}}
function gateRow(name, g) {{
  const issues = [];
  if (g.check_source_error) issues.push(`check_source: ${{g.check_source_error}}`);
  (g.malformed || []).forEach(x => issues.push(`畸形: ${{x}}`));
  (g.atom_fields || []).forEach(x => issues.push(`字段: ${{x}}`));
  (g.closed_shell || []).forEach(x => issues.push(`闭壳层: ${{x}}`));
  const badge = g.ok ? `<span class="badge badge-ok">PASS</span>` : `<span class="badge badge-bad">FAIL</span>`;
  const detail = g.ok
    ? `闭壳层通过，原子数 ${{g.atom_count}}`
    : `<ul class="err-list">${{issues.map(x => `<li>${{esc(x)}}</li>`).join("")}}</ul>`;
  return `<tr class="${{g.ok ? "" : "row-bad"}}"><td><strong>${{esc(name)}}</strong></td><td>${{badge}}</td><td>${{detail}}</td></tr>`;
}}
function render() {{
  const showSmi = document.getElementById("showSmi").checked;
  const c = DATA.conservation;
  const g = DATA.gates;
  const ns = g.namespace;
  const overallBadge = DATA.ok
    ? `<span class="badge badge-ok">✓ 全部通过（可进入 search）</span>`
    : `<span class="badge badge-bad">✗ 未通过入口检查</span>`;
  const topErrHtml = (DATA.top_errors && DATA.top_errors.length)
    ? `<ul class="err-list">${{DATA.top_errors.map(x => `<li>${{esc(x)}}</li>`).join("")}}</ul>` : "";

  const statusCard = `<div class="card">
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
      <strong style="font-size:16px">${{esc(DATA.label)}}</strong>
      ${{overallBadge}}
      <span class="badge">元素 ${{c.elements_ok ? "守恒" : "不守恒"}}</span>
      <span class="badge">氢 ${{c.hydrogen.ok ? "守恒" : "不守恒"}}</span>
      <span class="badge">电荷 ${{c.charge.ok ? "守恒" : "不守恒"}}</span>
      <span class="badge">命名空间 ${{ns.ok ? "隔离" : "冲突"}}</span>
    </div>
    ${{topErrHtml}}
    <div class="overview-grid">
      <div class="mol-box">
        <div class="mol-box-title"><span>初态 (initial) · ${{g.initial.atom_count}} 原子</span><span>${{g.initial.ok ? "✓" : "红框=问题原子"}}</span></div>
        <div class="mols">${{renderMols(DATA.init_mols)}}</div>
        ${{showSmi ? `<div class="smi-box">${{esc(DATA.initial_smi)}}</div>` : ""}}
      </div>
      <div class="arrow-big">→</div>
      <div class="mol-box">
        <div class="mol-box-title"><span>末态 (goal) · ${{g.goal.atom_count}} 原子</span><span>${{g.goal.ok ? "✓" : "红框=问题原子"}}</span></div>
        <div class="mols">${{renderMols(DATA.goal_mols)}}</div>
        ${{showSmi ? `<div class="smi-box">${{esc(DATA.goal_smi)}}</div>` : ""}}
      </div>
    </div>
  </div>`;

  const elemRows = c.elements.map(r => `<tr class="${{r.ok ? "" : "row-bad"}}">
    <td><strong>${{esc(r.elem)}}</strong></td>
    <td class="num">${{r.initial}}</td>
    <td class="num">${{r.goal}}</td>
    <td class="num ${{r.ok ? "delta-ok" : "delta-bad"}}">${{fmtDelta(r.delta)}}</td>
    <td>${{r.ok ? `<span class="badge badge-ok">守恒</span>` : `<span class="badge badge-bad">差 ${{fmtDelta(r.delta)}}</span>`}}</td>
  </tr>`).join("");

  const consCard = `<div class="card">
    <strong>守恒体检表（元素 / 氢专项 / 总电荷）</strong>
    <table>
      <thead><tr><th>检查项</th><th style="text-align:right">初态</th><th style="text-align:right">末态</th><th style="text-align:right">差值 Δ (末-初)</th><th>结论</th></tr></thead>
      <tbody>
        ${{elemRows}}
        <tr class="${{c.hydrogen.ok ? "" : "row-bad"}}">
          <td><strong>氢总计 (显式 + 隐式 n_h)</strong></td>
          <td class="num">${{c.hydrogen.initial.total}} (${{c.hydrogen.initial.explicit}}+${{c.hydrogen.initial.implicit}})</td>
          <td class="num">${{c.hydrogen.goal.total}} (${{c.hydrogen.goal.explicit}}+${{c.hydrogen.goal.implicit}})</td>
          <td class="num ${{c.hydrogen.ok ? "delta-ok" : "delta-bad"}}">${{fmtDelta(c.hydrogen.delta)}}</td>
          <td>${{c.hydrogen.ok ? `<span class="badge badge-ok">守恒</span>` : `<span class="badge badge-bad">差 ${{fmtDelta(c.hydrogen.delta)}}</span>`}}</td>
        </tr>
        <tr class="${{c.charge.ok ? "" : "row-bad"}}">
          <td><strong>总形式电荷</strong></td>
          <td class="num">${{c.charge.initial ?? "N/A"}}</td>
          <td class="num">${{c.charge.goal ?? "N/A"}}</td>
          <td class="num ${{c.charge.ok ? "delta-ok" : "delta-bad"}}">${{fmtDelta(c.charge.delta)}}</td>
          <td>${{c.charge.ok ? `<span class="badge badge-ok">守恒</span>` : `<span class="badge badge-bad">差 ${{fmtDelta(c.charge.delta)}}</span>`}}</td>
        </tr>
        <tr class="${{c.isotope_nh_ok ? "" : "row-bad"}}">
          <td><strong>(元素, 同位素, n_h) 账本</strong></td>
          <td colspan="3">复用 localize.inventory 严格核对</td>
          <td>${{c.isotope_nh_ok ? `<span class="badge badge-ok">一致</span>` : `<span class="badge badge-bad">不一致</span>`}}</td>
        </tr>
      </tbody>
    </table>
  </div>`;

  const nsDetail = ns.ok
    ? "初末态原子 ID 命名空间完全隔离"
    : `发现 <strong>${{ns.shared_count}}</strong> 个共享 ID：<code>${{esc(ns.shared_sample.join(", "))}}${{ns.shared_count > ns.shared_sample.length ? " ..." : ""}}</code><br>修复命令：<code class="cmd">${{esc(ns.hint)}}</code>`;
  const gateCard = `<div class="card">
    <strong>闭壳层与入口闸门（check_source / filter_problems / malformed_problems / check_atom_fields）</strong>
    <table>
      <thead><tr><th style="width:160px">对象</th><th style="width:90px">状态</th><th>详情</th></tr></thead>
      <tbody>
        ${{gateRow("初态 (initial)", g.initial)}}
        ${{gateRow("末态 (goal)", g.goal)}}
        <tr class="${{ns.ok ? "" : "row-bad"}}">
          <td><strong>命名空间隔离</strong></td>
          <td>${{ns.ok ? `<span class="badge badge-ok">PASS</span>` : `<span class="badge badge-bad">FAIL</span>`}}</td>
          <td>${{nsDetail}}</td>
        </tr>
      </tbody>
    </table>
  </div>`;

  document.getElementById("view").innerHTML = statusCard + consCard + gateCard;
}}
document.getElementById("showSmi").onchange = render;
document.getElementById("exportBtn").onclick = () => {{
  const copy = Object.assign({{}}, DATA);
  delete copy.images;
  const blob = new Blob([JSON.stringify(copy, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "input_check.json";
  a.click();
  URL.revokeObjectURL(a.href);
}};
render();
</script>
</body>
</html>
"""


def render_input_check(
    out_path: Path,
    *,
    input_path: Path | None = None,
    start_smiles: str | None = None,
    goal_smiles: str | None = None,
) -> dict:
    """Generate a single-file offline HTML input-check report and return a summary dict."""
    assert "torch" not in sys.modules
    diag = diagnose_inputs(input_path=input_path, start_smiles=start_smiles, goal_smiles=goal_smiles)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_input_check_html(diag), encoding="utf-8", newline="\n")
    return dict(
        mode="input_check",
        ok=diag["ok"],
        out=str(out_path),
        label=diag["label"],
        elements_ok=diag["conservation"]["elements_ok"],
        hydrogen_ok=diag["conservation"]["hydrogen"]["ok"],
        charge_ok=diag["conservation"]["charge"]["ok"],
        namespace_ok=diag["gates"]["namespace"]["ok"],
        initial_gate_ok=diag["gates"]["initial"]["ok"],
        goal_gate_ok=diag["gates"]["goal"]["ok"],
        shared_ids=diag["gates"]["namespace"]["shared_count"],
        top_errors=diag["top_errors"],
    )


def _full_atom_provenance(ep, g_end: C.Graph, match_dict: dict, center_atoms: set[str]) -> dict:
    """Full (untruncated) provenance lookup for interactive final->initial orbit hover."""
    primary = dict(match_dict.get("mapping", []))
    inv_primary = {goal_id: src_id for src_id, goal_id in primary.items()}
    skeleton = (match_dict.get("status") == "resonance")

    orbits = _color_symmetry_orbits(g_end, skeleton=False)
    skel_orbits = _color_symmetry_orbits(g_end, skeleton=True) if skeleton else orbits

    goal_to_prov: dict[str, dict] = {}
    src_to_goals: dict[str, list[str]] = defaultdict(list)
    for goal_id in sorted(ep.goal.atoms):
        p_src = inv_primary.get(goal_id)
        if p_src is None:
            continue
        exact_cands = orbits[p_src]
        skel_cands = skel_orbits[p_src]
        cands = skel_cands if skeleton else exact_cands
        is_amb = len(cands) > 1
        goal_to_prov[goal_id] = dict(
            elem=ep.goal.atoms[goal_id].elem,
            primary_source=p_src,
            source_candidates=cands,
            ambiguous=is_amb,
            exact_orbit_size=len(exact_cands),
            resonance_orbit_size=len(skel_cands),
            is_center=(p_src in center_atoms),
        )
        for s_id in cands:
            src_to_goals[s_id].append(goal_id)

    center = [v for v in goal_to_prov.values() if v["is_center"]]
    n_ambiguous = sum(v["ambiguous"] for v in center)
    return dict(
        center_unique_count=len(center) - n_ambiguous,
        center_ambiguous_count=n_ambiguous,
        skeleton_mode=skeleton,
        goal_to_prov=goal_to_prov,
        src_to_goals={k: sorted(v) for k, v in sorted(src_to_goals.items())},
        unique_count=sum(1 for v in goal_to_prov.values() if not v["ambiguous"]),
        ambiguous_count=sum(1 for v in goal_to_prov.values() if v["ambiguous"]),
    )


def _apply_witness_safe(g: C.Graph, witness: list | tuple) -> tuple[C.Graph | None, str | None]:
    if not witness:
        return g, None
    try:
        return apply_switch(g, witness), None
    except Exception:
        try:
            cur = g
            for mv in witness:
                cur = sc._apply_move(cur, tuple(mv))
            return cur, None
        except Exception as exc:
            return None, str(exc)


def _build_report_payload(result_path: Path, *, input_path: Path | None = None, max_maps: int = 64) -> dict:
    # Mandatory fail-closed zero-torch verification first.
    ver = verify_result(result_path, input_path=input_path)
    insp = inspect_result(result_path, max_maps=max_maps)
    obj = _load_result_raw(result_path)

    start_g = decode(obj["initial"])
    goal_g = decode(obj["goal"])
    ep = endpoint(start_g, goal_g, "F0")
    rep = obj["report"]
    paths = rep["paths"]

    images: dict[str, str] = {}

    def _store(rendered: dict) -> str:
        hid = _svg_hash(rendered["svg"])
        if hid not in images:
            images[hid] = rendered["svg"]
        return hid

    # Collect union of touched/center atoms across all paths so overview SVGs keep reaction H visible.
    overview_keep_init: set[str] = set()
    overview_keep_goal: set[str] = set()
    path_payloads: list[dict] = []

    for idx, p in enumerate(paths):
        p_insp = insp["paths"][idx]
        g_cur = ep.initial
        path_touched: set[str] = set()
        for st in p["steps"]:
            for u, v, _, _ in st.get("switch", []):
                path_touched.add(u)
                path_touched.add(v)
            for u, v, _, _ in st["ops"]:
                path_touched.add(u)
                path_touched.add(v)

        steps_viz = []
        center_atoms: set[str] = set()
        for s_idx, st in enumerate(p["steps"], 1):
            sw = st.get("switch", [])
            ops = st["ops"]
            g_before_sw = g_cur
            g_sw = apply_switch(g_cur, sw) if sw else g_cur
            g_nxt = replay(g_sw, ops)

            st_insp = p_insp["steps"][s_idx - 1]
            b_deltas = st_insp["bond_changes"]
            c_deltas = st_insp["charge_deltas"]
            elec_owners = st_insp["electron_ownership"]

            step_touched: set[str] = set()
            for u, v, _, _ in ops:
                center_atoms.add(u)
                center_atoms.add(v)
                step_touched.add(u)
                step_touched.add(v)
            for bd in b_deltas:
                step_touched.update(bd["pair"])
            for cd in c_deltas:
                step_touched.add(cd["atom"])
            path_touched.update(step_touched)

            # Input resonance switch visualization (if non-empty)
            switch_viz = None
            if sw:
                sw_touched: set[str] = set()
                sw_before_hl_b: dict[tuple[str, str], tuple[float, float, float, float]] = {}
                sw_after_hl_b: dict[tuple[str, str], tuple[float, float, float, float]] = {}
                sw_after_hl_a: dict[str, tuple[float, float, float, float]] = {}
                sw_moves_detail = []
                for u, v, kind, owner in sw:
                    sw_touched.add(u)
                    sw_touched.add(v)
                    sw_moves_detail.append(dict(
                        pair=[u, v],
                        elems=[g_before_sw.atoms[u].elem, g_before_sw.atoms[v].elem],
                        kind=kind,
                        owner=owner,
                        owner_elem=g_before_sw.atoms[owner].elem,
                    ))
                for bd in _bond_deltas(g_before_sw, g_sw):
                    pr = tuple(sorted(bd["pair"]))
                    if bd["delta"] < 0:
                        sw_before_hl_b[pr] = _COLOR_CLEAVE
                    elif bd["delta"] > 0:
                        sw_after_hl_b[pr] = _COLOR_FORM
                for cd in _charge_deltas(g_before_sw, g_sw):
                    sw_after_hl_a[cd["atom"]] = _COLOR_CHARGE
                sw_before_mols = []
                sw_after_mols = []
                for comp in components(g_before_sw):
                    if comp & sw_touched:
                        sub_g = select(g_before_sw, comp)
                        r = _render_component_svg(
                            sub_g,
                            keep_h_ids=sw_touched & comp,
                            highlight_bonds={k: v for k, v in sw_before_hl_b.items() if k[0] in comp and k[1] in comp},
                        )
                        sw_before_mols.append(dict(img=_store(r), width=r["width"], height=r["height"], atom_ids=r["atom_ids"], smi=r["smi"]))
                for comp in components(g_sw):
                    if comp & sw_touched:
                        sub_g = select(g_sw, comp)
                        r = _render_component_svg(
                            sub_g,
                            keep_h_ids=sw_touched & comp,
                            highlight_bonds={k: v for k, v in sw_after_hl_b.items() if k[0] in comp and k[1] in comp},
                            highlight_atoms={k: v for k, v in sw_after_hl_a.items() if k in comp},
                        )
                        sw_after_mols.append(dict(img=_store(r), width=r["width"], height=r["height"], atom_ids=r["atom_ids"], smi=r["smi"]))
                switch_viz = dict(
                    moves=sw_moves_detail,
                    before_mols=sw_before_mols,
                    after_mols=sw_after_mols,
                )

            # Main step bond/charge highlights: red on before (cleave/decrease), green on after (form/increase)
            before_hl_b: dict[tuple[str, str], tuple[float, float, float, float]] = {}
            after_hl_b: dict[tuple[str, str], tuple[float, float, float, float]] = {}
            after_hl_a: dict[str, tuple[float, float, float, float]] = {}
            for bd in b_deltas:
                pr = tuple(sorted(bd["pair"]))
                if bd["delta"] < 0:
                    before_hl_b[pr] = _COLOR_CLEAVE
                elif bd["delta"] > 0:
                    after_hl_b[pr] = _COLOR_FORM
            for cd in c_deltas:
                after_hl_a[cd["atom"]] = _COLOR_CHARGE

            before_active = []
            for comp in sorted(components(g_sw), key=lambda c: (-len(c), min(c))):
                if comp & step_touched:
                    sub_g = select(g_sw, comp)
                    r = _render_component_svg(
                        sub_g,
                        keep_h_ids=step_touched & comp,
                        highlight_bonds={k: v for k, v in before_hl_b.items() if k[0] in comp and k[1] in comp},
                    )
                    before_active.append(dict(
                        img=_store(r), width=r["width"], height=r["height"],
                        atom_ids=r["atom_ids"], folded_to=r["folded_to"], smi=r["smi"],
                    ))

            after_active = []
            step_spectators = []
            for comp in sorted(components(g_nxt), key=lambda c: (-len(c), min(c))):
                sub_g = select(g_nxt, comp)
                if comp & step_touched:
                    r = _render_component_svg(
                        sub_g,
                        keep_h_ids=step_touched & comp,
                        highlight_bonds={k: v for k, v in after_hl_b.items() if k[0] in comp and k[1] in comp},
                        highlight_atoms={k: v for k, v in after_hl_a.items() if k in comp},
                    )
                    after_active.append(dict(
                        img=_store(r), width=r["width"], height=r["height"],
                        atom_ids=r["atom_ids"], folded_to=r["folded_to"], smi=r["smi"],
                    ))
                else:
                    r = _render_component_svg(sub_g, keep_h_ids=set())
                    step_spectators.append(dict(
                        img=_store(r), width=r["width"], height=r["height"],
                        atom_ids=r["atom_ids"], folded_to=r["folded_to"], smi=r["smi"],
                    ))

            steps_viz.append(dict(
                step=s_idx,
                n_ops=st_insp["n_ops"],
                model_lp=st_insp["model_lp"],
                bond_changes=b_deltas,
                charge_deltas=c_deltas,
                electron_ownership=elec_owners,
                input_resonance_switch=switch_viz,
                before_active=before_active,
                after_active=after_active,
                spectators=step_spectators,
                product_smi=st_insp["product_smi"],
            ))
            g_cur = g_nxt

        # Terminal proof + full provenance
        match_info = p["match"]
        ep.verify(g_cur, Proof(**match_info))
        prov_full = _full_atom_provenance(ep, g_cur, match_info, center_atoms)
        overview_keep_init.update(center_atoms)
        for gid, pinfo in prov_full["goal_to_prov"].items():
            if pinfo["is_center"]:
                overview_keep_goal.add(gid)

        # Terminal resonance witness visual diff
        witness_raw = match_info.get("witness") or []
        witness_viz = None
        if match_info["status"] == "resonance" and witness_raw:
            g_wit, wit_err = _apply_witness_safe(g_cur, witness_raw)
            wit_moves = []
            wit_touched: set[str] = set()
            for mv in witness_raw:
                u, v, kind, owner = mv
                wit_touched.add(u)
                wit_touched.add(v)
                wit_moves.append(dict(
                    pair=[u, v],
                    elems=[g_cur.atoms[u].elem, g_cur.atoms[v].elem],
                    kind=kind,
                    owner=owner,
                    owner_elem=g_cur.atoms[owner].elem,
                ))
            wb_mols = []
            wa_mols = []
            if g_wit is not None:
                wb_hl_b = {}
                wa_hl_b = {}
                wa_hl_a = {}
                for bd in _bond_deltas(g_cur, g_wit):
                    pr = tuple(sorted(bd["pair"]))
                    if bd["delta"] < 0:
                        wb_hl_b[pr] = _COLOR_CLEAVE
                    elif bd["delta"] > 0:
                        wa_hl_b[pr] = _COLOR_FORM
                for cd in _charge_deltas(g_cur, g_wit):
                    wa_hl_a[cd["atom"]] = _COLOR_CHARGE
                for comp in sorted(components(g_cur), key=lambda c: (-len(c), min(c))):
                    if comp & wit_touched:
                        r = _render_component_svg(
                            select(g_cur, comp),
                            keep_h_ids=wit_touched & comp,
                            highlight_bonds={k: v for k, v in wb_hl_b.items() if k[0] in comp and k[1] in comp},
                        )
                        wb_mols.append(dict(img=_store(r), width=r["width"], height=r["height"], atom_ids=r["atom_ids"], smi=r["smi"]))
                for comp in sorted(components(g_wit), key=lambda c: (-len(c), min(c))):
                    if comp & wit_touched:
                        r = _render_component_svg(
                            select(g_wit, comp),
                            keep_h_ids=wit_touched & comp,
                            highlight_bonds={k: v for k, v in wa_hl_b.items() if k[0] in comp and k[1] in comp},
                            highlight_atoms={k: v for k, v in wa_hl_a.items() if k in comp},
                        )
                        wa_mols.append(dict(img=_store(r), width=r["width"], height=r["height"], atom_ids=r["atom_ids"], smi=r["smi"]))
            witness_viz = dict(moves=wit_moves, error=wit_err, before_mols=wb_mols, after_mols=wa_mols)

        # Compute per-path active vs spectator atoms in initial and goal
        active_goal_atoms = sorted(
            gid for gid, pinfo in prov_full["goal_to_prov"].items()
            if any(cand in path_touched for cand in pinfo["source_candidates"])
        )

        path_payloads.append(dict(
            path_index=idx,
            role=p_insp["role"],
            depth=p_insp["depth"],
            ops_per_step=p_insp["ops_per_step"],
            total_model_lp=p_insp["total_model_lp"],
            steps=steps_viz,
            resonance=dict(
                has_input_switch=p_insp["resonance"]["has_input_switch"],
                terminal_status=match_info["status"],
                terminal_reason=match_info["reason"],
                witness_len=len(witness_raw),
                witness_viz=witness_viz,
            ),
            provenance=prov_full,
            active_init_atoms=sorted(path_touched),
            active_goal_atoms=active_goal_atoms,
        ))

    # Render Overview Initial and Goal fragments
    init_mols = []
    for comp in sorted(components(ep.initial), key=lambda c: (-len(c), min(c))):
        sub_g = select(ep.initial, comp)
        r = _render_component_svg(sub_g, keep_h_ids=overview_keep_init & comp)
        init_mols.append(dict(
            img=_store(r), width=r["width"], height=r["height"],
            atom_ids=r["atom_ids"], folded_to=r["folded_to"], smi=r["smi"],
        ))
    goal_mols = []
    for comp in sorted(components(ep.goal), key=lambda c: (-len(c), min(c))):
        sub_g = select(ep.goal, comp)
        r = _render_component_svg(sub_g, keep_h_ids=overview_keep_goal & comp)
        goal_mols.append(dict(
            img=_store(r), width=r["width"], height=r["height"],
            atom_ids=r["atom_ids"], folded_to=r["folded_to"], smi=r["smi"],
        ))

    return dict(
        mode="result_report",
        meta=dict(
            result_name=Path(result_path).name,
            input_name=Path(input_path).name if input_path is not None else None,
            schema=obj.get("schema"),
            seed=obj.get("seed"),
            wall_sec=obj.get("wall"),
            ckpt_sha256=obj.get("ckpt_sha256"),
            ckpt_ok=(obj.get("ckpt_sha256") == LOCKED_CKPT_SHA256),
            controller=obj.get("controller"),
            budget=obj.get("budget"),
            input_bound=(input_path is not None),
        ),
        verified=ver,
        initial_smi=insp["initial_smi"],
        goal_smi=insp["goal_smi"],
        selection=insp["selection"],
        init_mols=init_mols,
        goal_mols=goal_mols,
        paths=path_payloads,
        images=images,
        inspect_export=insp,
    )


def _result_report_html(payload_obj: dict) -> str:
    payload = _safe_json_for_script(payload_obj)
    title = _html.escape(f"MechGen 机理报告 — {payload_obj['meta']['result_name']}")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:#eef2f5;--card:#fff;--ink:#162b3b;--mute:#52697a;--line:#cfdce3;--accent:#135d58;--ok:#1b6e44;--ok-bg:#e7f7ee;--bad:#a62d28;--bad-bg:#fdeceb;--warn:#b25618;--mid:#8a5e00;--mid-bg:#fff8e1;--info:#23588f;--sym:#7c3aed;--sym-bg:#f3e8ff}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 "Microsoft YaHei","PingFang SC",system-ui,sans-serif}}
.wrap{{max-width:1480px;margin:0 auto;padding:12px 16px 56px}}
header.top{{position:sticky;top:0;z-index:30;background:rgba(238,242,245,.96);backdrop-filter:blur(6px);border-bottom:1px solid var(--line);padding:10px 0 8px;margin-bottom:12px}}
.top-row{{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;justify-content:space-between}}
h1{{font-size:18px;margin:0;font-weight:700}}
.sub{{font-size:12px;color:var(--mute)}}
.toolbar{{display:flex;flex-wrap:wrap;gap:7px;align-items:center}}
button,select{{font:inherit;border:1px solid #b8cbd4;border-radius:7px;background:#fff;padding:4px 9px;cursor:pointer;color:var(--ink)}}
button:hover,select:hover{{border-color:var(--accent)}}
button.primary{{background:var(--accent);color:#fff;border-color:var(--accent)}}
button.active{{background:var(--accent);color:#fff;border-color:var(--accent)}}
.chk{{font-size:12px;color:#324a5c;display:inline-flex;align-items:center;gap:4px;cursor:pointer}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:14px 16px;margin-bottom:12px}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;background:#e4edf2;color:#355064}}
.badge-ok{{background:var(--ok-bg);color:var(--ok);border:1px solid #a7dfc0}}
.badge-bad{{background:var(--bad-bg);color:var(--bad);border:1px solid #f2b7b4}}
.badge-warn{{background:var(--mid-bg);color:var(--mid);border:1px solid #ebd28f}}
.badge-info{{background:#e8f1fb;color:var(--info);border:1px solid #b7d2f0}}
.badge-sym{{background:var(--sym-bg);color:var(--sym);border:1px solid #d8b4fe}}
.verify-strip{{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;margin-top:6px}}
.mono{{font-family:ui-monospace,Consolas,monospace;font-size:12px}}
.overview-grid{{display:grid;grid-template-columns:1fr auto 1fr;gap:12px;align-items:center;margin-top:8px}}
@media(max-width:900px){{.overview-grid{{grid-template-columns:1fr}}.arrow-big{{transform:rotate(90deg)}}}}
.arrow-big{{font-size:24px;color:var(--accent);font-weight:700;text-align:center}}
.mol-box{{border:1px solid #e1eaee;border-radius:9px;padding:8px;background:#fbfdfe;min-height:92px}}
.mol-box-title{{font-size:12px;color:var(--mute);margin-bottom:4px;display:flex;justify-content:space-between;align-items:center;gap:6px}}
.mols{{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:8px}}
.part{{display:flex;flex-direction:column;align-items:center;justify-content:center;padding:5px;border-radius:8px;border:1.5px solid #e6eef2;background:#fff;max-width:100%}}
.part.active{{border-color:#e59430;background:#fffdf9}}
.part.spec{{border-style:dashed;border-color:#c6d5de;opacity:.88}}
.part svg{{max-width:100%;height:auto;display:block}}
.part-tag{{font-size:10px;color:var(--mute);margin-top:2px}}
.prov-banner{{margin-top:8px;padding:7px 10px;border-radius:8px;background:#f4f8fa;border:1px solid var(--line);font-size:12px;min-height:34px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
.prov-banner.sym{{background:var(--sym-bg);border-color:#c084fc;color:#4c1d95}}
.prov-banner.uniq{{background:var(--ok-bg);border-color:#86efac;color:var(--ok)}}
.path-pills{{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}}
.path-pill{{font-size:12px;padding:5px 10px;border-radius:8px;border:1px solid #c2d2db;background:#fff;display:inline-flex;align-items:center;gap:6px}}
.path-pill.active{{background:var(--accent);color:#fff;border-color:var(--accent)}}
.path-pill.active .badge{{background:rgba(255,255,255,.22);color:#fff;border-color:transparent}}
.trace-box{{margin-top:10px;padding:8px 10px;border-radius:8px;background:#f8fafc;border:1px solid var(--line);font-size:12px}}
.trace-list{{margin:4px 0 0;padding-left:18px}}
.compare-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px;align-items:start}}
.col-head{{background:#f4f8fa;border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;font-weight:700}}
.step-card{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:10px}}
.step-head{{display:flex;flex-wrap:wrap;gap:6px 8px;align-items:center;margin-bottom:6px;justify-content:space-between}}
.step-head-left{{display:flex;flex-wrap:wrap;gap:5px 7px;align-items:center}}
.pill-delta{{font-size:11px;padding:1px 6px;border-radius:5px;font-family:ui-monospace,Consolas,monospace;font-weight:700}}
.pill-form{{background:var(--ok-bg);color:var(--ok)}}
.pill-cleave{{background:var(--bad-bg);color:var(--bad)}}
.pill-chg{{background:var(--mid-bg);color:var(--mid)}}
.step-pair{{display:grid;grid-template-columns:1fr auto 1fr;gap:8px;align-items:center;margin-top:4px}}
@media(max-width:700px){{.step-pair{{grid-template-columns:1fr}}}}
.step-arrow{{font-size:18px;font-weight:700;color:var(--accent);text-align:center}}
.step-pane{{border:1px solid #e1eaee;border-radius:8px;padding:6px;background:#fbfdfe}}
.step-pane-title{{font-size:11px;color:var(--mute);margin-bottom:4px}}
.spec-strip{{margin-top:6px;padding:6px 8px;border-radius:7px;background:#f8fafc;border:1px dashed #cbd5e1}}
.ops-table{{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}}
.ops-table th,.ops-table td{{border:1px solid #dde7ec;padding:4px 7px;text-align:left}}
.ops-table th{{background:#f4f8fa}}
.ops-table tr.op-row{{cursor:pointer}}
.ops-table tr.op-row:hover{{background:#eef6f6}}
.smi-box{{margin-top:5px;padding:5px 7px;border-radius:6px;background:#f4f7f9;font-family:ui-monospace,Consolas,monospace;font-size:11px;word-break:break-all;color:#31495b}}
details.box{{margin-top:8px;border:1px solid var(--line);border-radius:8px;padding:6px 10px;background:#fafcfd}}
details.box summary{{cursor:pointer;font-size:12px;font-weight:700;color:#2c4a5e}}
pre.raw{{margin:6px 0 0;padding:8px;border-radius:6px;background:#0f172a;color:#e2e8f0;font-size:11px;overflow:auto;max-height:240px}}
.halo-goal{{stroke:#0f766e !important;fill:rgba(15,118,110,0.16) !important}}
.halo-src-uniq{{stroke:#1b6e44 !important;fill:rgba(27,110,68,0.18) !important}}
.halo-src-sym{{stroke:#7c3aed !important;fill:rgba(124,58,237,0.18) !important;stroke-dasharray:4 2}}
.halo-op-end{{stroke:#0f766e !important;fill:rgba(15,118,110,0.15) !important}}
.halo-op-owner{{stroke:#d97706 !important;fill:rgba(217,119,6,0.22) !important;stroke-width:3px !important}}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="top-row">
      <div>
        <h1>MechGen v1.0 机理搜索报告</h1>
        <div class="verify-strip" id="verifyStrip"></div>
      </div>
      <div class="toolbar">
        <label class="chk"><input type="checkbox" id="showSpec" checked>显示旁观分子</label>
        <label class="chk"><input type="checkbox" id="showSmi">显示 SMILES</label>
        <button id="modeSingleBtn" class="active">单路径详览</button>
        <button id="modeCmpBtn">并排对比</button>
        <button id="cmpRecFirstBtn" style="display:none">对比推荐 vs 首达</button>
        <button class="primary" id="exportInspectBtn">导出 inspect.json</button>
      </div>
    </div>
  </header>
  <main id="view"></main>
</div>
<script>
const DATA = {payload};
const SEL = DATA.selection;
let viewMode = "single";
let activeIdx = (SEL.recommended_idx !== null && SEL.recommended_idx !== undefined) ? SEL.recommended_idx : 0;
let leftIdx = activeIdx;
let rightIdx = (SEL.reselected && SEL.first_idx !== null) ? SEL.first_idx : (DATA.paths.length > 1 ? (activeIdx === 0 ? 1 : 0) : activeIdx);

const ROLE_ZH = {{
  recommended_and_first: ["推荐 & 首达", "badge-ok"],
  recommended: ["推荐（已改选）", "badge-ok"],
  first_hit_replaced: ["首达（被改选）", "badge-warn"],
  alternative: ["备选路径", "badge-info"],
}};

function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
}}
function shortSha(s) {{
  if (!s) return "N/A";
  return s.length > 16 ? `${{s.slice(0,12)}}…${{s.slice(-6)}}` : s;
}}
function renderVerifyStrip() {{
  const v = DATA.verified;
  const m = DATA.meta;
  const reachedBadge = SEL.reached
    ? `<span class="badge badge-ok">REACHED (${{esc(SEL.reason)}})</span>`
    : `<span class="badge badge-warn">UNREACHED (${{esc(SEL.reason)}})</span>`;
  const ckptBadge = m.ckpt_ok
    ? `<span class="badge badge-ok">ckpt_sha256 ✓</span>`
    : `<span class="badge badge-bad">ckpt_sha256 ✗</span>`;
  const inBadge = m.input_bound ? `<span class="badge badge-info">input_sha256 已绑定</span>` : "";
  document.getElementById("verifyStrip").innerHTML = `
    <span class="badge badge-ok">✓ VERIFIED (zero-torch)</span>
    ${{reachedBadge}}
    ${{ckptBadge}}
    ${{inBadge}}
    <span class="badge mono" title="${{esc(v.record_sha256)}}">record: ${{esc(shortSha(v.record_sha256))}}</span>
    <span class="badge">events=${{SEL.events}}</span>
    <span class="badge">paths=${{SEL.n_paths}}</span>
    <span class="badge">wall=${{esc(m.wall_sec)}}s</span>
    <span class="sub">${{esc(m.result_name)}}</span>
  `;
}}
function translateTraceItem(tr) {{
  const d = tr.depth;
  if (tr.reason === "sym_local_score") {{
    return `深度 ${{d}}：按对称等价位点局部最高分选择候选 <code>${{esc(tr.winner)}}</code>（候选：<code>${{esc((tr.children || []).join(", "))}}</code>）`;
  }}
  if (tr.reason === "no_proton_shuttle") {{
    return `深度 ${{d}}：触发单质子往返（proton shuttle）剔除，移除 <code>${{esc((tr.dropped || []).join(", "))}}</code>，保留 <code>${{esc((tr.kept || []).join(", "))}}</code>`;
  }}
  if (tr.reason === "tie_first") {{
    return `深度 ${{d}}：得分在 ε 容差内并列，保留先达路径（并列：<code>${{esc((tr.band || []).join(", "))}}</code>）`;
  }}
  if (tr.reason === "prefix_or_duplicate") {{
    return `深度 ${{d}}：存在前缀或重复关系，终止继续比较`;
  }}
  if (tr.reason === "different_batches") {{
    return `深度 ${{d}}：分叉候选来自不同扩展批次，保留先达顺序`;
  }}
  return `深度 ${{d}}：${{esc(tr.reason)}}`;
}}
function resolveFolded(mols, aid) {{
  for (const m of mols) {{
    if (m.folded_to && m.folded_to[aid]) return m.folded_to[aid];
  }}
  return aid;
}}
function clearHalos(scope) {{
  const root = scope || document;
  root.querySelectorAll(".atom-halo").forEach(el => {{
    el.classList.remove("halo-goal", "halo-src-uniq", "halo-src-sym", "halo-op-end", "halo-op-owner");
  }});
}}
function highlightOverviewGoal(goalId, pathObj) {{
  const ov = document.getElementById("overviewCard");
  if (!ov || !pathObj) return;
  clearHalos(ov);
  const prov = pathObj.provenance.goal_to_prov[goalId];
  const banner = document.getElementById("provBanner");
  if (!prov) {{
    banner.className = "prov-banner";
    banner.textContent = `原子 ${{goalId}} 无映射信息`;
    return;
  }}
  const gTarget = resolveFolded(DATA.goal_mols, goalId);
  ov.querySelectorAll(`.ov-goal .atom-halo[data-mid="${{gTarget}}"]`).forEach(el => el.classList.add("halo-goal"));
  const cls = prov.ambiguous ? "halo-src-sym" : "halo-src-uniq";
  prov.source_candidates.forEach(sid => {{
    const sTarget = resolveFolded(DATA.init_mols, sid);
    ov.querySelectorAll(`.ov-init .atom-halo[data-mid="${{sTarget}}"]`).forEach(el => el.classList.add(cls));
  }});
  if (prov.ambiguous) {{
    banner.className = "prov-banner sym";
    banner.innerHTML = `<span class="badge badge-sym">对称等效（轨道大小 ${{prov.source_candidates.length}}）</span> 终态 <strong>${{esc(goalId)}}</strong> (${{esc(prov.elem)}}) ← 初态候选 <code>[${{esc(prov.source_candidates.join(", "))}}]</code>（主映射 <code>${{esc(prov.primary_source)}}</code>）`;
  }} else {{
    banner.className = "prov-banner uniq";
    banner.innerHTML = `<span class="badge badge-ok">唯一溯源</span> 终态 <strong>${{esc(goalId)}}</strong> (${{esc(prov.elem)}}) ← 初态 <strong>${{esc(prov.primary_source)}}</strong>`;
  }}
}}
function highlightOverviewInit(srcId, pathObj) {{
  const ov = document.getElementById("overviewCard");
  if (!ov || !pathObj) return;
  clearHalos(ov);
  const goals = pathObj.provenance.src_to_goals[srcId] || [];
  const banner = document.getElementById("provBanner");
  if (!goals.length) {{
    banner.className = "prov-banner";
    banner.textContent = `初态原子 ${{srcId}} 未匹配到终态`;
    return;
  }}
  const anyAmb = goals.length > 1 || goals.some(g => pathObj.provenance.goal_to_prov[g]?.ambiguous);
  const sTarget = resolveFolded(DATA.init_mols, srcId);
  ov.querySelectorAll(`.ov-init .atom-halo[data-mid="${{sTarget}}"]`).forEach(el => el.classList.add(anyAmb ? "halo-src-sym" : "halo-src-uniq"));
  goals.forEach(gid => {{
    const gTarget = resolveFolded(DATA.goal_mols, gid);
    ov.querySelectorAll(`.ov-goal .atom-halo[data-mid="${{gTarget}}"]`).forEach(el => el.classList.add("halo-goal"));
  }});
  banner.className = anyAmb ? "prov-banner sym" : "prov-banner uniq";
  banner.innerHTML = anyAmb
    ? `<span class="badge badge-sym">对称等效</span> 初态 <strong>${{esc(srcId)}}</strong> → 终态候选 <code>[${{esc(goals.join(", "))}}]</code>`
    : `<span class="badge badge-ok">唯一溯源</span> 初态 <strong>${{esc(srcId)}}</strong> → 终态 <strong>${{esc(goals[0])}}</strong>`;
}}
function renderMolList(mols, extraClass, activeAtomSet, showSpec, tagMode) {{
  return mols.map(m => {{
    const isActive = activeAtomSet ? m.atom_ids.some(id => activeAtomSet.has(id)) : true;
    if (!showSpec && activeAtomSet && !isActive) return "";
    const cls = ["part", extraClass || ""];
    if (activeAtomSet) cls.push(isActive ? "active" : "spec");
    const tag = (tagMode && activeAtomSet && !isActive) ? `<div class="part-tag">spectator</div>` : "";
    return `<div class="${{cls.join(" ")}}">${{DATA.images[m.img] || ""}}${{tag}}</div>`;
  }}).join("");
}}
function extractSvgInner(svgText) {{
  const i = svgText.indexOf(">");
  const j = svgText.lastIndexOf("</svg>");
  if (i === -1 || j === -1) return svgText;
  return svgText.slice(i + 1, j);
}}
function exportStepSvg(pathIdx, stepIdx) {{
  const p = DATA.paths[pathIdx];
  if (!p) return;
  const st = p.steps[stepIdx];
  if (!st) return;
  const pad = 16;
  const gap = 12;
  const headerH = 54;
  let beforeW = 0, beforeH = 0;
  st.before_active.forEach(m => {{ beforeW += m.width + gap; beforeH = Math.max(beforeH, m.height); }});
  let afterW = 0, afterH = 0;
  st.after_active.forEach(m => {{ afterW += m.width + gap; afterH = Math.max(afterH, m.height); }});
  const arrowW = 48;
  const molH = Math.max(beforeH, afterH, 100);
  const opsH = 26 + st.electron_ownership.length * 18;
  const totalW = Math.max(640, pad * 2 + beforeW + arrowW + afterW);
  const totalH = headerH + molH + opsH + pad * 2;
  const bondTxt = st.bond_changes.map(b => `${{b.pair[0]}}-${{b.pair[1]}}(${{b.elems[0]}}-${{b.elems[1]}}): ${{b.from_order}}→${{b.to_order}}`).join("  ");
  const chgTxt = st.charge_deltas.map(c => `${{c.atom}}(${{c.elem}}): ${{c.from_q}}→${{c.to_q}}`).join("  ");
  const chunks = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${{totalW}}" height="${{totalH}}" viewBox="0 0 ${{totalW}} ${{totalH}}">`,
    `<rect width="${{totalW}}" height="${{totalH}}" fill="#ffffff"/>`,
    `<text x="${{pad}}" y="24" font-family="sans-serif" font-size="14" font-weight="bold" fill="#162b3b">Path #${{p.path_index}} Step ${{st.step}} (ops=${{st.n_ops}}, model_lp=${{st.model_lp.toFixed(3)}})</text>`,
    `<text x="${{pad}}" y="42" font-family="monospace" font-size="11" fill="#52697a">${{esc(bondTxt)}}${{chgTxt ? "   |  chg: " + esc(chgTxt) : ""}}</text>`,
  ];
  let cx = pad;
  st.before_active.forEach(m => {{
    const dy = headerH + (molH - m.height) / 2;
    chunks.push(`<g transform="translate(${{cx.toFixed(1)}},${{dy.toFixed(1)}})">${{extractSvgInner(DATA.images[m.img])}}</g>`);
    cx += m.width + gap;
  }});
  chunks.push(`<text x="${{(cx + arrowW / 2 - gap / 2).toFixed(1)}}" y="${{(headerH + molH / 2 + 6).toFixed(1)}}" text-anchor="middle" font-family="sans-serif" font-size="24" font-weight="bold" fill="#135d58">→</text>`);
  cx += arrowW;
  st.after_active.forEach(m => {{
    const dy = headerH + (molH - m.height) / 2;
    chunks.push(`<g transform="translate(${{cx.toFixed(1)}},${{dy.toFixed(1)}})">${{extractSvgInner(DATA.images[m.img])}}</g>`);
    cx += m.width + gap;
  }});
  let oy = headerH + molH + 22;
  chunks.push(`<text x="${{pad}}" y="${{oy}}" font-family="sans-serif" font-size="12" font-weight="bold" fill="#162b3b">Electron ownership (u, v, kind, owner):</text>`);
  st.electron_ownership.forEach(o => {{
    oy += 18;
    chunks.push(`<text x="${{pad + 8}}" y="${{oy}}" font-family="monospace" font-size="11" fill="#334155">#${{o.op_index}} (${{esc(o.pair[0])}}[${{esc(o.elems[0])}}], ${{esc(o.pair[1])}}[${{esc(o.elems[1])}}], ${{esc(o.kind)}}, owner=${{esc(o.owner)}}[${{esc(o.owner_elem)}}])</text>`);
  }});
  chunks.push(`</svg>`);
  const blob = new Blob([chunks.join("\\n")], {{ type: "image/svg+xml" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `path${{p.path_index}}_step${{st.step}}.svg`;
  a.click();
  URL.revokeObjectURL(a.href);
}}
function renderPathColumn(p, showSpec, showSmi) {{
  const [roleTxt, roleCls] = ROLE_ZH[p.role] || [p.role, "badge"];
  const stepsHtml = p.steps.map((st, sIdx) => {{
    const bondPills = st.bond_changes.map(b => {{
      const cls = b.delta > 0 ? "pill-form" : "pill-cleave";
      return `<span class="pill-delta ${{cls}}">${{esc(b.pair[0])}}–${{esc(b.pair[1])}}(${{esc(b.elems[0])}}–${{esc(b.elems[1])}}): ${{b.from_order}}→${{b.to_order}}</span>`;
    }}).join(" ");
    const chgPills = st.charge_deltas.map(q =>
      `<span class="pill-delta pill-chg">${{esc(q.atom)}}(${{esc(q.elem)}}): ${{q.from_q}}→${{q.to_q}}</span>`
    ).join(" ");
    let switchHtml = "";
    if (st.input_resonance_switch) {{
      const sw = st.input_resonance_switch;
      const mvList = sw.moves.map(m => `<li><code>(${{esc(m.pair[0])}}[${{esc(m.elems[0])}}], ${{esc(m.pair[1])}}[${{esc(m.elems[1])}}], ${{esc(m.kind)}}, owner=${{esc(m.owner)}}[${{esc(m.owner_elem)}}])</code></li>`).join("");
      switchHtml = `<details class="box">
        <summary>共振预调整 input_resonance_switch（${{sw.moves.length}} move）</summary>
        <div class="step-pair" style="margin-top:6px">
          <div class="step-pane"><div class="step-pane-title">调整前</div><div class="mols">${{renderMolList(sw.before_mols, "", null, true, false)}}</div></div>
          <div class="step-arrow">→</div>
          <div class="step-pane"><div class="step-pane-title">调整后</div><div class="mols">${{renderMolList(sw.after_mols, "", null, true, false)}}</div></div>
        </div>
        <ul class="trace-list">${{mvList}}</ul>
      </details>`;
    }}
    const specHtml = (showSpec && st.spectators && st.spectators.length)
      ? `<div class="spec-strip"><div class="sub">旁观分子（${{st.spectators.length}} 片段，可顶部一键折叠）</div><div class="mols">${{renderMolList(st.spectators, "spec", null, true, false)}}</div></div>`
      : "";
    const opsRows = st.electron_ownership.map(o =>
      `<tr class="op-row" data-pidx="${{p.path_index}}" data-sidx="${{sIdx}}" data-u="${{esc(o.pair[0])}}" data-v="${{esc(o.pair[1])}}" data-owner="${{esc(o.owner)}}">
        <td class="mono">${{o.op_index}}</td>
        <td class="mono">(${{esc(o.pair[0])}}, ${{esc(o.pair[1])}})</td>
        <td>${{esc(o.elems[0])}}–${{esc(o.elems[1])}}</td>
        <td><span class="pill-delta ${{o.kind === "FORM" ? "pill-form" : "pill-cleave"}}">${{esc(o.kind)}}</span></td>
        <td class="mono"><strong>${{esc(o.owner)}}</strong> (${{esc(o.owner_elem)}})</td>
      </tr>`
    ).join("");
    return `<div class="step-card" id="step_${{p.path_index}}_${{sIdx}}">
      <div class="step-head">
        <div class="step-head-left">
          <strong>第 ${{st.step}} 步</strong>
          ${{bondPills}}
          ${{chgPills}}
          <span class="badge">${{st.n_ops}} op</span>
          <span class="badge mono">lp=${{st.model_lp.toFixed(3)}}</span>
        </div>
        <button data-exp-p="${{p.path_index}}" data-exp-s="${{sIdx}}">导出单步 SVG</button>
      </div>
      ${{switchHtml}}
      <div class="step-pair">
        <div class="step-pane">
          <div class="step-pane-title">步前（红标断键 / 降键级）</div>
          <div class="mols">${{renderMolList(st.before_active, "active", null, true, false)}}</div>
        </div>
        <div class="step-arrow">→</div>
        <div class="step-pane">
          <div class="step-pane-title">步后（绿标成键 / 升键级 · 琥珀标电荷变化）</div>
          <div class="mols">${{renderMolList(st.after_active, "active", null, true, false)}}</div>
        </div>
      </div>
      ${{specHtml}}
      <table class="ops-table">
        <thead><tr><th>#</th><th>(u, v)</th><th>元素</th><th>kind</th><th>owner 电子归属</th></tr></thead>
        <tbody>${{opsRows}}</tbody>
      </table>
      <div class="sub" style="margin-top:3px">悬停任意行高亮 u / v / owner；严格展示离散 (u, v, kind, owner)，不无依据推断弯箭头。</div>
      ${{showSmi ? `<div class="smi-box">${{esc(st.product_smi)}}</div>` : ""}}
    </div>`;
  }}).join("");

  let termHtml = "";
  if (p.resonance.terminal_status === "resonance") {{
    const wv = p.resonance.witness_viz;
    const mvRows = (wv && wv.moves) ? wv.moves.map((m, mi) =>
      `<tr><td class="mono">${{mi + 1}}</td><td class="mono">(${{esc(m.pair[0])}}, ${{esc(m.pair[1])}})</td><td>${{esc(m.elems[0])}}–${{esc(m.elems[1])}}</td><td>${{esc(m.kind)}}</td><td class="mono">${{esc(m.owner)}} (${{esc(m.owner_elem)}})</td></tr>`
    ).join("") : "";
    const diffHtml = (wv && wv.before_mols && wv.before_mols.length)
      ? `<div class="step-pair" style="margin-top:6px">
          <div class="step-pane"><div class="step-pane-title">终态原始 Kekulé</div><div class="mols">${{renderMolList(wv.before_mols, "", null, true, false)}}</div></div>
          <div class="step-arrow">≈</div>
          <div class="step-pane"><div class="step-pane-title">经见证移动后</div><div class="mols">${{renderMolList(wv.after_mols, "", null, true, false)}}</div></div>
        </div>`
      : "";
    termHtml = `<div class="card" style="margin-bottom:10px;background:#f8fbff;border-color:#bfd6f2">
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <span class="badge badge-info">终态匹配：resonance</span>
        <span class="sub">reason=${{esc(p.resonance.terminal_reason)}} · witness=${{p.resonance.witness_len}} move</span>
      </div>
      <details class="box" open>
        <summary>展开终态共振见证（terminal_witness）</summary>
        ${{diffHtml}}
        <table class="ops-table"><thead><tr><th>#</th><th>(u, v)</th><th>元素</th><th>kind</th><th>owner</th></tr></thead><tbody>${{mvRows}}</tbody></table>
      </details>
    </div>`;
  }} else {{
    termHtml = `<div class="card" style="margin-bottom:10px;background:var(--ok-bg);border-color:#a7dfc0">
      <span class="badge badge-ok">终态匹配：exact</span>
      <span class="sub" style="margin-left:8px">reason=${{esc(p.resonance.terminal_reason)}}（无需共振见证移动）</span>
    </div>`;
  }}

  return `<div>
    <div class="col-head">
      <span>路径 #${{p.path_index}} <span class="badge ${{roleCls}}">${{esc(roleTxt)}}</span></span>
      <span class="mono" style="font-size:11px">depth=${{p.depth}} · ops=[${{p.ops_per_step.join(",")}}] · lp=${{p.total_model_lp.toFixed(3)}} · ${{esc(p.resonance.terminal_status)}}</span>
    </div>
    ${{stepsHtml}}
    ${{termHtml}}
  </div>`;
}}
function render() {{
  renderVerifyStrip();
  const showSpec = document.getElementById("showSpec").checked;
  const showSmi = document.getElementById("showSmi").checked;
  const hasMulti = DATA.paths.length >= 2;
  document.getElementById("modeSingleBtn").classList.toggle("active", viewMode === "single");
  document.getElementById("modeCmpBtn").classList.toggle("active", viewMode === "compare");
  document.getElementById("modeCmpBtn").style.display = hasMulti ? "" : "none";
  const rfBtn = document.getElementById("cmpRecFirstBtn");
  rfBtn.style.display = (hasMulti && SEL.reselected) ? "" : "none";

  const ovPath = DATA.paths.length ? DATA.paths[viewMode === "compare" ? leftIdx : activeIdx] : null;
  const initAct = ovPath ? new Set(ovPath.active_init_atoms) : null;
  const goalAct = ovPath ? new Set(ovPath.active_goal_atoms) : null;
  const nInitSpec = ovPath ? DATA.init_mols.filter(m => !m.atom_ids.some(id => initAct.has(id))).length : 0;
  const nGoalSpec = ovPath ? DATA.goal_mols.filter(m => !m.atom_ids.some(id => goalAct.has(id))).length : 0;

  let centerTableHtml = "";
  if (ovPath) {{
    const centerRows = Object.entries(ovPath.provenance.goal_to_prov)
      .filter(([, v]) => v.is_center)
      .map(([gid, v]) => `<tr class="prov-row" data-gid="${{esc(gid)}}" style="cursor:pointer">
        <td class="mono"><strong>${{esc(gid)}}</strong> (${{esc(v.elem)}})</td>
        <td class="mono">${{esc(v.primary_source)}}</td>
        <td class="mono">[${{esc(v.source_candidates.join(", "))}}]</td>
        <td>${{v.ambiguous ? `<span class="badge badge-sym">对称等效 (${{v.source_candidates.length}})</span>` : `<span class="badge badge-ok">唯一</span>`}}</td>
      </tr>`).join("");
    centerTableHtml = `<details class="box">
      <summary>反应中心原子溯源（唯一 ${{ovPath.provenance.center_unique_count}} / 对称等效 ${{ovPath.provenance.center_ambiguous_count}} · 悬停行联动高亮）</summary>
      <table class="ops-table"><thead><tr><th>终态原子</th><th>主映射初态</th><th>等价轨道全部候选</th><th>状态</th></tr></thead><tbody>${{centerRows || '<tr><td colspan="4">无</td></tr>'}}</tbody></table>
    </details>`;
  }}

  const overviewCard = `<div class="card" id="overviewCard">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;justify-content:space-between">
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <strong>总反应式</strong>
        <span class="badge">初态片段 ${{DATA.init_mols.length}}（旁观 ${{nInitSpec}}）</span>
        <span class="badge">终态片段 ${{DATA.goal_mols.length}}（旁观 ${{nGoalSpec}}）</span>
      </div>
      <div class="sub">橙框=反应活跃片段 · 虚线=旁观分子</div>
    </div>
    <div class="overview-grid">
      <div class="mol-box ov-init">
        <div class="mol-box-title"><span>初始反应物 (initial)</span></div>
        <div class="mols">${{renderMolList(DATA.init_mols, "", initAct, showSpec, true)}}</div>
        ${{showSmi ? `<div class="smi-box">${{esc(DATA.initial_smi)}}</div>` : ""}}
      </div>
      <div class="arrow-big">→</div>
      <div class="mol-box ov-goal">
        <div class="mol-box-title"><span>目标产物 (goal · 悬停原子溯源)</span></div>
        <div class="mols">${{renderMolList(DATA.goal_mols, "", goalAct, showSpec, true)}}</div>
        ${{showSmi ? `<div class="smi-box">${{esc(DATA.goal_smi)}}</div>` : ""}}
      </div>
    </div>
    <div class="prov-banner" id="provBanner">提示：悬停终态（或初态）任意原子查看溯源；存在 <code>atom_provenance</code> 对称轨道歧义时将同时高亮整条等价轨道并标注「对称等效」。</div>
    ${{centerTableHtml}}
  </div>`;

  if (!SEL.reached || !DATA.paths.length) {{
    document.getElementById("view").innerHTML = overviewCard + `<div class="card" style="border-color:#ebd28f;background:#fffbeb">
      <strong>未达目标（UNREACHED）</strong>
      <div class="sub" style="margin-top:4px">终止原因：<code>${{esc(SEL.reason)}}</code> · 已扩展事件数：<code>${{SEL.events}}</code> · max_expansions=<code>${{esc(DATA.meta.budget?.max_expansions)}}</code></div>
    </div>`;
    return;
  }}

  const pills = DATA.paths.map(p => {{
    const [rt] = ROLE_ZH[p.role] || [p.role];
    const isAct = (viewMode === "single" && p.path_index === activeIdx);
    return `<button class="path-pill ${{isAct ? "active" : ""}}" data-pick="${{p.path_index}}">
      <strong>#${{p.path_index}}</strong>
      <span class="badge">${{esc(rt)}}</span>
      <span class="mono">d=${{p.depth}} ${{esc(p.resonance.terminal_status)}}</span>
    </button>`;
  }}).join("");

  const traceItems = (SEL.choice_trace || []).map(tr => `<li>${{translateTraceItem(tr)}}</li>`).join("");
  const reSelNote = SEL.reselected
    ? `<span class="badge badge-warn">choice_v3 已改选：首达 #${{SEL.first_idx}} → 推荐 #${{SEL.recommended_idx}}</span>`
    : `<span class="badge badge-ok">推荐即首达（#${{SEL.recommended_idx}}）</span>`;

  const cmpControls = (viewMode === "compare" && hasMulti)
    ? `<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:8px">
        <label class="sub">左栏：<select id="leftSel">${{DATA.paths.map(p => `<option value="${{p.path_index}}" ${{p.path_index === leftIdx ? "selected" : ""}}>#${{p.path_index}} (${{esc((ROLE_ZH[p.role] || [p.role])[0])}}, d=${{p.depth}})</option>`).join("")}}</select></label>
        <label class="sub">右栏：<select id="rightSel">${{DATA.paths.map(p => `<option value="${{p.path_index}}" ${{p.path_index === rightIdx ? "selected" : ""}}>#${{p.path_index}} (${{esc((ROLE_ZH[p.role] || [p.role])[0])}}, d=${{p.depth}})</option>`).join("")}}</select></label>
      </div>`
    : "";

  const selCard = `<div class="card">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <strong>路径选择与 choice_v3 决策</strong>
      ${{reSelNote}}
    </div>
    <div class="path-pills">${{pills}}</div>
    ${{cmpControls}}
    <div class="trace-box">
      <strong>改选与排序依据（choice_trace）：</strong>
      ${{traceItems ? `<ul class="trace-list">${{traceItems}}</ul>` : `<span class="sub">仅单条候选路径，无需分叉改选。</span>`}}
      <details style="margin-top:5px"><summary class="sub" style="cursor:pointer">查看原始 choice_trace JSON</summary><pre class="raw">${{esc(JSON.stringify(SEL.choice_trace || [], null, 2))}}</pre></details>
    </div>
  </div>`;

  const bodyHtml = viewMode === "compare" && hasMulti
    ? `<div class="compare-grid">${{renderPathColumn(DATA.paths[leftIdx], showSpec, showSmi)}}${{renderPathColumn(DATA.paths[rightIdx], showSpec, showSmi)}}</div>`
    : renderPathColumn(DATA.paths[activeIdx], showSpec, showSmi);

  document.getElementById("view").innerHTML = overviewCard + selCard + bodyHtml;

  // Wire path picker pills
  document.querySelectorAll("[data-pick]").forEach(b => b.onclick = () => {{
    const idx = Number(b.dataset.pick);
    if (viewMode === "compare") {{ leftIdx = idx; }} else {{ activeIdx = idx; }}
    render();
  }});
  const ls = document.getElementById("leftSel");
  if (ls) ls.onchange = e => {{ leftIdx = Number(e.target.value); render(); }};
  const rs = document.getElementById("rightSel");
  if (rs) rs.onchange = e => {{ rightIdx = Number(e.target.value); render(); }};

  // Wire step SVG exports
  document.querySelectorAll("[data-exp-p]").forEach(b => b.onclick = () => {{
    exportStepSvg(Number(b.dataset.expP), Number(b.dataset.expS));
  }});

  // Wire overview provenance hover (goal atoms & initial atoms)
  const ov = document.getElementById("overviewCard");
  if (ov && ovPath) {{
    ov.querySelectorAll(".ov-goal .atom-hit").forEach(el => {{
      el.onmouseenter = () => highlightOverviewGoal(el.dataset.mid, ovPath);
    }});
    ov.querySelectorAll(".ov-init .atom-hit").forEach(el => {{
      el.onmouseenter = () => highlightOverviewInit(el.dataset.mid, ovPath);
    }});
    ov.querySelectorAll(".prov-row").forEach(row => {{
      row.onmouseenter = () => highlightOverviewGoal(row.dataset.gid, ovPath);
    }});
    ov.onmouseleave = () => clearHalos(ov);
  }}

  // Wire electron ownership row hover -> highlight u/v/owner in that step's SVGs
  document.querySelectorAll(".op-row").forEach(row => {{
    row.onmouseenter = () => {{
      const card = document.getElementById(`step_${{row.dataset.pidx}}_${{row.dataset.sidx}}`);
      if (!card) return;
      clearHalos(card);
      const u = row.dataset.u, v = row.dataset.v, w = row.dataset.owner;
      card.querySelectorAll(`.atom-halo[data-mid="${{u}}"], .atom-halo[data-mid="${{v}}"]`).forEach(el => el.classList.add("halo-op-end"));
      card.querySelectorAll(`.atom-halo[data-mid="${{w}}"]`).forEach(el => el.classList.add("halo-op-owner"));
    }};
    row.onmouseleave = () => {{
      const card = document.getElementById(`step_${{row.dataset.pidx}}_${{row.dataset.sidx}}`);
      if (card) clearHalos(card);
    }};
  }});
}}

document.getElementById("showSpec").onchange = render;
document.getElementById("showSmi").onchange = render;
document.getElementById("modeSingleBtn").onclick = () => {{ viewMode = "single"; render(); }};
document.getElementById("modeCmpBtn").onclick = () => {{ if (DATA.paths.length >= 2) {{ viewMode = "compare"; render(); }} }};
document.getElementById("cmpRecFirstBtn").onclick = () => {{
  if (SEL.reselected) {{
    leftIdx = SEL.recommended_idx;
    rightIdx = SEL.first_idx;
    viewMode = "compare";
    render();
  }}
}};
document.getElementById("exportInspectBtn").onclick = () => {{
  const blob = new Blob([JSON.stringify(DATA.inspect_export, null, 2) + "\\n"], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "inspect.json";
  a.click();
  URL.revokeObjectURL(a.href);
}};
render();
</script>
</body>
</html>
"""


def render_result_report(
    result_path: Path,
    out_path: Path,
    *,
    input_path: Path | None = None,
    max_maps: int = 64,
) -> dict:
    """Verify (zero-torch, fail-closed) and render a single-file offline HTML report."""
    assert "torch" not in sys.modules
    payload = _build_report_payload(Path(result_path), input_path=input_path, max_maps=max_maps)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_result_report_html(payload), encoding="utf-8", newline="\n")
    ver = payload["verified"]
    sel = payload["selection"]
    return dict(
        mode="result_report",
        ok=True,
        verified=True,
        out=str(out_path),
        result_path=str(result_path),
        record_sha256=ver["record_sha256"],
        reached=sel["reached"],
        reason=sel["reason"],
        n_paths=sel["n_paths"],
        recommended_idx=sel["recommended_idx"],
        first_idx=sel["first_idx"],
        reselected=sel["reselected"],
        images=len(payload["images"]),
    )

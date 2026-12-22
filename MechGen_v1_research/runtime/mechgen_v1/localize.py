"""Endpoint localization, SMILES conversion, inventory checks, and deterministic batch seeds.

Zero torch import.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from unittest.mock import patch

from . import core as C
from .chem import validate
from .routes import _context, verify
from .state_comparator import MAIN_GROUP_VALENCE, filter_problems, malformed_problems
from .terminal import Endpoint, Unsupported, check, decode, encode, key, remap

_METALS = (
    "Pd", "Pt", "Ni", "Cu", "Fe", "Zn", "Rh", "Ir", "Ru",
    "Ag", "Au", "Ti", "Co", "Mn", "Cr", "V", "Mo", "W",
    "Sn", "Pb", "Bi", "Sb", "As", "Se", "Te", "Ge", "Ga",
    "In", "Tl", "Cd", "Hg", "Li", "Na", "K", "Rb", "Cs",
    "Mg", "Ca", "Sr", "Ba", "Al", "Sc", "Y", "Zr", "Hf",
    "Nb", "Ta", "Re", "Os", "Tc", "Gd", "Eu", "Tb", "Yb",
)
ELEMS = tuple(sorted(set(MAIN_GROUP_VALENCE) | set(_METALS))) + ("OTHER", "PAD")
ELEM2IDX = {e: i for i, e in enumerate(ELEMS)}


def canon_json_bytes(x) -> bytes:
    return json.dumps(x, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest_bytes(buf: bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def check_source(g) -> None:
    if not 1 <= len(g.atoms) <= 192:
        raise ValueError("unsupported atom count (1..192)")
    if any(a.elem not in ELEM2IDX or a.elem in ("PAD", "OTHER") or a.radicals for a in g.atoms.values()):
        raise ValueError("unsupported element or radical")
    bad = malformed_problems(g) + C.check_atom_fields(g)
    if bad:
        raise ValueError(("UNCOMPARABLE", bad[:3]))
    # 闭壳层入口闸：apply_op 只保证 E 的奇偶性不变（ΔE ∈ {-2, 0, +2}），
    # 所以「所有可达状态都是闭壳层」这个结论的前提是**初末态本身闭壳层**。
    # radicals 字段为 0 并不蕴含这一点：E 为奇数的隐藏自由基与超八隅的第二周期
    # 原子都能通过上面的检查。这里按 filter_problems 的同一判据把它们挡在入口。
    shell = filter_problems(g)
    if shell:
        raise ValueError(("NOT_CLOSED_SHELL", shell[:3]))


def localize(g, target: bool = False):
    """Canonical rank of a colored, non-sanitized copy. No input IDs or opposite endpoint."""
    from rdkit import Chem

    check(g)
    color = {i: (a.elem, a.charge, a.isotope, a.n_h) for i, a in g.atoms.items()}
    ids = {c: n for n, c in enumerate(sorted(set(color.values())), 1)}
    mol = Chem.RWMol()
    idx = {}
    for i in g.atoms:
        a = Chem.Atom(0)
        a.SetNoImplicit(True)
        a.SetIsotope(ids[color[i]])
        idx[i] = mol.AddAtom(a)
    for (i, j), n in g.bonds.items():
        mol.AddBond(idx[i], idx[j], Chem.BondType.values[n])
    mol.UpdatePropertyCache(strict=False)
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=True, includeChirality=False, includeIsotopes=True)
    p = {i: f"m{ranks[j] + (1001 if target else 1)}" for i, j in idx.items()}
    return remap(g, p), p


def smiles_to_graph(text: str, target: bool = False):
    """Convert an unmapped, non-stereo SMILES into a localized closed-shell Graph with explicit H."""
    from rdkit import Chem

    if not text or len(text) > 8192 or any(c.isspace() or c in "@/\\|:>*" for c in text):
        raise Unsupported("one unmapped, non-stereo SMILES per endpoint")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    params.allowCXSMILES = False
    mol = Chem.MolFromSmiles(text, params)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"cannot parse SMILES: {text!r}")
    if any(
        a.GetAtomMapNum() or a.GetNumRadicalElectrons() or not a.GetAtomicNum() or a.GetChiralTag()
        for a in mol.GetAtoms()
    ):
        raise Unsupported("mapped, radical, wildcard or stereo atom")
    if any(
        str(b.GetBondType()) not in ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC") or b.GetStereo()
        for b in mol.GetBonds()
    ):
        raise Unsupported("bond type or stereo")
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True), params)
    mol = Chem.AddHs(mol)
    if mol.GetNumAtoms() > 192:
        raise Unsupported("more than 192 atoms after adding H")
    for i, a in enumerate(mol.GetAtoms(), 1):
        a.SetAtomMapNum(i)
    g = C.from_rdkit(mol)
    if g is None or any(a.n_h for a in g.atoms.values()):
        raise Unsupported("cannot materialize all H and integer bonds")
    out, _ = localize(g, target=target)
    check_source(out)
    return out


def graph_to_smiles(g) -> str:
    """Canonical unmapped no-H SMILES for display/inspection."""
    from rdkit import Chem

    m = C.to_rdkit(g)
    if m is None:
        return "<rdkit_failed>"
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    try:
        m = Chem.RemoveHs(m, sanitize=True)
    except Exception:
        m = Chem.RemoveHs(m, sanitize=False)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def inventory(g):
    return Counter((a.elem, a.isotope, a.n_h) for a in g.atoms.values()), C.total_charge(g)


def inputs_ok(s, t) -> None:
    check_source(s)
    check_source(t)
    if not s.atoms.keys().isdisjoint(t.atoms):
        raise ValueError("use independent ID namespaces (e.g. run localize first)")
    if inventory(s) != inventory(t):
        raise ValueError("full system requires equal atom inventory, hydrogen counts and total charge")


def endpoint(s, t, arm: str = "F0") -> Endpoint:
    inputs_ok(s, t)
    if arm != "F0":
        raise ValueError("MechGen v1.0 runtime supports only free unmapped mode (F0)")
    return Endpoint(s, t)


def batch_seed(base: int, meta) -> int:
    src, n, mode, prev = meta
    return int(digest_bytes(canon_json_bytes([base, src, n, mode, prev]))[:8], 16) % 2_000_000_000


def safe_path(s, ep_or_goal, path: dict):
    ep = ep_or_goal if isinstance(ep_or_goal, Endpoint) else Endpoint(s, ep_or_goal)
    if (path["initial"], path["goal"], path["mode"]) != (key(ep.initial), key(ep.goal), ep.mode):
        raise ValueError("path endpoints or mode do not match input")
    steps = [{k: row[k] for k in ("switch", "source", "ops", "destination")} for row in path["steps"]]
    full_path = dict(**_context(ep), steps=steps, depth=path["depth"], match=path["match"])
    return verify(ep, full_path)


@contextmanager
def g2(net):
    """Symmetrize (i, j) bond pair order for kind_logits/which_logits matching G2/G2.6 training."""
    if net is None:
        yield
        return
    k, w = net.kind_logits, net.which_logits
    with (
        patch.object(net, "kind_logits", lambda h, i, j, o: k(h, i.minimum(j), i.maximum(j), o)),
        patch.object(net, "which_logits", lambda h, i, j, o, t: w(h, i.minimum(j), i.maximum(j), o, t)),
    ):
        yield

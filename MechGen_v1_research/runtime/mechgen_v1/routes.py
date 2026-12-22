"""Versioned JSON path certificates. Input switch, reaction edits, and terminal proof are distinct.

Zero torch import.
"""
from __future__ import annotations

from dataclasses import asdict

from .chem import replay
from .terminal import Proof, apply_switch, key, sc


def _context(ep) -> dict:
    return dict(
        version="792.1",
        initial=key(ep.initial),
        goal=key(ep.goal),
        mode=ep.mode,
        locks=sorted(map(list, ep.locks.items())),
        reference=sorted(map(list, ep.ref.items())),
        resonance=ep.resonance,
    )


def advance(g, switch, ops):
    for seq in (switch, ops):
        for i, j, kind, owner in seq:
            if (
                i not in g.atoms or j not in g.atoms or i >= j
                or kind not in ("FORM", "CLEAVE") or owner not in (i, j)
            ):
                raise ValueError("invalid operation")
    if len(switch) > sc.RESONANCE_MAX_DEPTH or any(
        g.atoms[i].elem == "H" or g.atoms[j].elem == "H" for i, j, _, _ in switch
    ):
        raise ValueError("invalid input switch")
    source = apply_switch(g, switch)
    dst = replay(source, ops)
    return dst, dict(source=key(source), switch=switch, ops=ops, destination=key(dst))


def certify(ep, steps) -> dict:
    """Build a fresh certificate from a sequence of {ops, switch?} records."""
    g, trace = ep.initial, []
    for step in steps:
        g, row = advance(g, step.get("switch", []), step["ops"])
        trace.append(row)
    proof = ep.match(g)
    if not proof.ok:
        raise ValueError((proof.status, proof.reason))
    return dict(**_context(ep), steps=trace, depth=len(trace), match=asdict(proof))


def verify(ep, path: dict):
    """Rebuild in initial IDs. Mapping is applied to the target only, after the final edit."""
    try:
        if any(path[k] != v for k, v in _context(ep).items()):
            raise ValueError("wrong endpoints or constraints")
        if type(path["depth"]) is not int or path["depth"] != len(path["steps"]):
            raise ValueError("depth mismatch")
        g = ep.initial
        for step in path["steps"]:
            g, actual = advance(g, step["switch"], step["ops"])
            if actual != step:
                raise ValueError("changed step")
        ep.verify(g, Proof(**path["match"]))
        return g
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("invalid path format") from exc

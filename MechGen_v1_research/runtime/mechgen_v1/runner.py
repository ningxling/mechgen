"""MechGen v1.0 standalone inference runner (G2.6 ep2.0 + F0_v2 + adaptive_v3 / choice_v3).

Enforces:
  - SHA-256 verification of g26_ep2.0.pt (45688d28...)
  - CPU threads <= 8, deterministic algorithms, torch.inference_mode()
  - Windows x64 2,048 MiB Job Object memory guard & Local\\MechGen793Heavy mutex
  - Tamper-evident JSON / JSON.GZ output with record_sha256 + .sha256 sidecar
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

from . import choice_v3 as cv3
from . import guard
from .chem import key as chem_key, replay
from .controller import guarded_search
from .localize import canon_json_bytes, digest_bytes, endpoint, g2, inputs_ok, safe_path
from .session import Limits
from .terminal import decode, encode

LOCKED_CKPT_SHA256 = "45688d284e0632b8837db91785a44e349e64c51fc0f4e1c53f020dc203c593f6"
LOCKED_MODEL_CFG = dict(d_model=256, n_layers=6, n_heads=8, n_params=5224038, minimality=False)
DEFAULT_THREADS = 8
MAX_THREADS = 8
DEFAULT_BUDGET = dict(
    max_depth=10,
    max_expansions=10,
    seconds=90.0,
    capacity=128,
    batches_per_node=2,
    proof_moves=256,
    max_forms=256,
    extra_cap=2,
)
DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "g26_ep2.0.pt"


def sha256_file(path: Path) -> str:
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _build_id_maps(start_g, rep: dict, calls: list):
    gs = {chem_key(start_g): start_g}
    id_uk = {}
    id_g = {}
    parent_gs = {}
    key_fallbacks = []
    for bi, (pool, (_, batch)) in enumerate(zip(rep["trace710"]["pools"], calls)):
        gn = gs[pool["source"]]
        parent_gs[bi] = gn
        for j, _, k in pool["accepted"]:
            if k not in gs:
                gs[k] = replay(gn, batch["rows"][j]["ops"])
        for ch in pool["children"]:
            g_ch = gs[ch["anchor"]]
            uk = cv3.unmapped_state_key(g_ch, fallback_key=chem_key)
            if uk.startswith("exact:"):
                key_fallbacks.append(dict(batch=bi, child_id=ch["id"], uk=uk))
            id_uk[ch["id"]] = uk
            id_g[ch["id"]] = g_ch
    return id_uk, id_g, parent_gs, key_fallbacks


def load_generator(weights_path: Path, threads: int = DEFAULT_THREADS):
    if not (1 <= threads <= MAX_THREADS):
        raise ValueError(f"threads must be in 1..{MAX_THREADS}, got {threads}")
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    actual_sha = sha256_file(weights_path)
    if actual_sha != LOCKED_CKPT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {actual_sha} != {LOCKED_CKPT_SHA256}")

    guard.install()
    guard.safe()

    import torch
    from . import model_ops as mo
    from . import run_state as rs
    from .model_net import MechGenModel

    mo.USE_MINIMALITY = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)
    assert torch.get_num_threads() == threads
    ck = rs.read_checkpoint(
        weights_path,
        argparse.Namespace(d_model=256, n_layers=6, n_heads=8, minimality=False),
        resume=False,
    )
    gen = MechGenModel(256, 6, 8).eval().requires_grad_(False)
    gen.load_state_dict(ck["model"], strict=True)
    assert gen.n_params() == LOCKED_MODEL_CFG["n_params"] and not mo.USE_MINIMALITY
    return gen, actual_sha


def run_search(
    start_g,
    goal_g,
    *,
    seed: int = 71230001,
    weights_path: Path = DEFAULT_WEIGHTS,
    budget: dict | None = None,
    threads: int = DEFAULT_THREADS,
    input_sha256: str | None = None,
    generator=None,
    ckpt_sha256: str | None = None,
) -> dict:
    """Execute one deterministic MechGen v1.0 search run and return a tamper-evident record."""
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled (do not pass -O)")
    if type(seed) is not int or seed <= 0:
        raise ValueError(f"seed must be a positive integer, got {seed!r}")
    inputs_ok(start_g, goal_g)
    ep = endpoint(start_g, goal_g, "F0")

    cfg = dict(DEFAULT_BUDGET)
    if budget:
        unknown = set(budget) - set(DEFAULT_BUDGET)
        if unknown:
            raise ValueError(f"Unknown budget keys: {sorted(unknown)}")
        cfg.update(budget)
    limits = Limits(
        max_depth=int(cfg["max_depth"]),
        max_expansions=int(cfg["max_expansions"]),
        seconds=float(cfg["seconds"]),
        capacity=int(cfg["capacity"]),
        batches_per_node=int(cfg["batches_per_node"]),
        proof_moves=int(cfg["proof_moves"]),
        max_forms=int(cfg["max_forms"]),
    )
    extra_cap = int(cfg["extra_cap"])
    if extra_cap < 0:
        raise ValueError("extra_cap must be >= 0")

    if input_sha256 is None:
        input_sha256 = digest_bytes(canon_json_bytes({"initial": encode(start_g), "goal": encode(goal_g)}))

    with guard.compute_slot():
        guard.install()
        guard.safe()
        if generator is None:
            generator, ckpt_sha256 = load_generator(weights_path, threads=threads)
        elif ckpt_sha256 is None:
            ckpt_sha256 = LOCKED_CKPT_SHA256

        import torch

        calls = []
        t0 = time.monotonic()
        with torch.inference_mode(), g2(generator):
            rep, competing = guarded_search(
                generator, start_g, goal_g, limits=limits, seed=seed, extra_cap=extra_cap, calls_log=calls
            )
        wall = time.monotonic() - t0
        assert rep["reached"] == bool(rep["paths"]) and len(rep["events"]) <= limits.max_expansions
        assert len(calls) + rep["dispatch"].get("reused_batches", 0) == len(rep["events"])
        for p in rep["paths"]:
            safe_path(start_g, ep, p)

        id_uk, id_g, parent_gs, key_fbs = _build_id_maps(start_g, rep, calls)
        tr = rep["trace710"]
        c_idx, c_trace = cv3.choose_v3(tr["routes"], tr["pools"], id_uk, id_to_graph=id_g, parent_graphs=parent_gs)

        record = dict(
            schema="mechgen_v1_run_v1",
            ckpt_sha256=ckpt_sha256,
            model_cfg=dict(LOCKED_MODEL_CFG),
            controller=dict(name="adaptive_v3", choice="choice_v3", f0_version="F0_v2", mode="free"),
            input_sha256=input_sha256,
            initial=encode(start_g),
            goal=encode(goal_g),
            seed=seed,
            threads=threads,
            budget=dict(cfg),
            wall=round(float(wall), 4),
            memory=guard.status(),
            competing=competing,
            choice_idx=c_idx,
            choice_trace=c_trace,
            key_fallbacks=key_fbs,
            report=rep,
            calls=calls,
        )
        # Normalize through JSON roundtrip before hashing so bytes match persisted file exactly.
        norm_obj = json.loads(canon_json_bytes(record))
        norm_obj["record_sha256"] = digest_bytes(canon_json_bytes(norm_obj))
        return norm_obj


def write_result(record: dict, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = canon_json_bytes(record)
    if out_path.name.endswith(".gz"):
        payload = gzip.compress(raw_bytes, compresslevel=3, mtime=0)
    else:
        payload = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = out_path.with_name(out_path.name + ".partial")
    tmp.write_bytes(payload)
    tmp.replace(out_path)
    side = out_path.with_name(out_path.name + ".sha256")
    side.write_text(digest_bytes(payload), encoding="ascii")
    return side


def load_input_json(path: Path):
    raw_bytes = Path(path).read_bytes()
    obj = json.loads(raw_bytes)
    if not isinstance(obj, dict) or set(obj.keys()) != {"initial", "goal"}:
        raise ValueError(f"Input JSON must contain strictly keys {{'initial', 'goal'}}, got {sorted(obj)}")
    s = decode(obj["initial"])
    t = decode(obj["goal"])
    inputs_ok(s, t)
    return s, t, digest_bytes(raw_bytes)

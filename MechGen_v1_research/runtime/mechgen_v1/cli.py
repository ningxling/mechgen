"""Unified CLI entry point for MechGen v1.0 standalone runtime (`mechgen-v1`).

Subcommands:
  doctor   Check Python/PyTorch/NumPy/RDKit versions, weights SHA-256, and memory guard
  localize Generate namespace-isolated {"initial","goal"} JSON from SMILES or shared-ID JSON
  search   Run deterministic F0_v2 + adaptive_v3 search and write tamper-evident result
  verify   Zero-torch integrity, replay, and choice_v3 verification
  replay   Zero-torch standalone path certificate replay
  inspect  Zero-torch chemical inspection (intermediates, bonds, ownership, resonance,
           atom provenance/ambiguity, recommended vs alternatives)
  render   Zero-torch offline HTML/SVG visualization (input check & verified result report)
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

from . import guard
from .localize import inputs_ok, localize, smiles_to_graph
from .terminal import decode, encode


def _cmd_doctor(args) -> int:
    from .runner import DEFAULT_WEIGHTS, LOCKED_CKPT_SHA256, sha256_file

    info = dict(
        python=sys.version.split()[0],
        platform=sys.platform,
        packages={},
        weights={},
        memory_guard={},
    )
    for pkg in ("numpy", "torch", "rdkit"):
        try:
            info["packages"][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            info["packages"][pkg] = "MISSING"
    try:
        from rdkit import rdBase
        info["rdkit_runtime_version"] = rdBase.rdkitVersion
    except Exception as exc:
        info["rdkit_runtime_version"] = f"ERROR: {exc}"

    wp = Path(args.weights) if args.weights else DEFAULT_WEIGHTS
    if wp.is_file():
        wsha = sha256_file(wp)
        info["weights"] = dict(path=str(wp), sha256=wsha, ok=(wsha == LOCKED_CKPT_SHA256))
    else:
        info["weights"] = dict(path=str(wp), ok=False, error="file not found")

    guard.install()
    info["memory_guard"] = guard.status()
    ok = (
        info["packages"].get("numpy") != "MISSING"
        and info["packages"].get("torch") != "MISSING"
        and "ERROR" not in str(info.get("rdkit_runtime_version", "ERROR"))
        and bool(info["weights"].get("ok"))
    )
    info["ok"] = ok
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def _cmd_localize(args) -> int:
    assert "torch" not in sys.modules
    if args.input_json is not None:
        obj = json.loads(args.input_json.read_bytes())
        if set(obj.keys()) != {"initial", "goal"}:
            raise ValueError(f"Expected strictly keys {{'initial','goal'}}, got {sorted(obj)}")
        s, _ = localize(decode(obj["initial"]), target=False)
        t, _ = localize(decode(obj["goal"]), target=True)
    elif args.start_smiles and args.goal_smiles:
        s = smiles_to_graph(args.start_smiles, target=False)
        t = smiles_to_graph(args.goal_smiles, target=True)
    else:
        raise ValueError("Provide either --input-json OR both --start-smiles and --goal-smiles")
    inputs_ok(s, t)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"initial": encode(s), "goal": encode(t)}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("LOCALIZE_OK", args.out, f"atoms={len(s.atoms)}")
    return 0


def _cmd_search(args) -> int:
    from .runner import DEFAULT_BUDGET, DEFAULT_WEIGHTS, load_input_json, run_search, write_result

    if args.input is not None:
        s, t, in_sha = load_input_json(args.input)
    elif args.start_smiles and args.goal_smiles:
        s = smiles_to_graph(args.start_smiles, target=False)
        t = smiles_to_graph(args.goal_smiles, target=True)
        in_sha = None
    else:
        raise ValueError("Provide either --input OR both --start-smiles and --goal-smiles")

    budget = dict(DEFAULT_BUDGET)
    if args.max_depth is not None:
        budget["max_depth"] = args.max_depth
    if args.max_expansions is not None:
        budget["max_expansions"] = args.max_expansions
    if args.seconds is not None:
        budget["seconds"] = args.seconds
    if args.capacity is not None:
        budget["capacity"] = args.capacity
    if args.batches_per_node is not None:
        budget["batches_per_node"] = args.batches_per_node
    if args.extra_cap is not None:
        budget["extra_cap"] = args.extra_cap

    wp = args.weights if args.weights is not None else DEFAULT_WEIGHTS
    rec = run_search(s, t, seed=args.seed, weights_path=wp, budget=budget, threads=args.threads, input_sha256=in_sha)
    side = write_result(rec, args.out)
    rep = rec["report"]
    print(
        json.dumps(
            dict(
                out=str(args.out),
                sidecar=str(side),
                reached=bool(rep["reached"]),
                reason=rep["reason"],
                events=len(rep["events"]),
                n_paths=len(rep["paths"]),
                first_idx=rep["recommended"],
                recommended_idx=rec["choice_idx"] if rec["choice_idx"] is not None else rep["recommended"],
                wall_sec=rec["wall"],
                record_sha256=rec["record_sha256"],
            ),
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_verify(args) -> int:
    from .verify_tools import verify_result

    assert "torch" not in sys.modules
    res = verify_result(args.result, input_path=args.input)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_replay(args) -> int:
    from .verify_tools import replay_certificate

    assert "torch" not in sys.modules
    res = replay_certificate(args.result, path_index=args.path_index)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect(args) -> int:
    from .verify_tools import inspect_result

    assert "torch" not in sys.modules
    res = inspect_result(args.result, max_maps=args.max_maps)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_render(args) -> int:
    from .render import render_input_check, render_result_report

    assert "torch" not in sys.modules
    if args.result is not None:
        if args.start_smiles or args.goal_smiles:
            raise ValueError("Do not combine positional result file with --start-smiles/--goal-smiles")
        res = render_result_report(args.result, args.out, input_path=args.input, max_maps=args.max_maps)
    elif args.input is not None:
        if args.start_smiles or args.goal_smiles:
            raise ValueError("Do not combine --input with --start-smiles/--goal-smiles")
        res = render_input_check(args.out, input_path=args.input)
    elif args.start_smiles and args.goal_smiles:
        res = render_input_check(args.out, start_smiles=args.start_smiles, goal_smiles=args.goal_smiles)
    else:
        raise ValueError("Provide a result file OR --input case.json OR both --start-smiles and --goal-smiles")
    assert "torch" not in sys.modules
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mechgen-v1", description="MechGen v1.0 standalone reaction mechanism search runtime.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor")
    p_doc.add_argument("--weights", type=Path, default=None)

    p_loc = sub.add_parser("localize")
    p_loc.add_argument("--input-json", type=Path, default=None)
    p_loc.add_argument("--start-smiles", default=None)
    p_loc.add_argument("--goal-smiles", default=None)
    p_loc.add_argument("--out", type=Path, required=True)

    p_sr = sub.add_parser("search")
    p_sr.add_argument("--input", type=Path, default=None)
    p_sr.add_argument("--start-smiles", default=None)
    p_sr.add_argument("--goal-smiles", default=None)
    p_sr.add_argument("--out", type=Path, required=True)
    p_sr.add_argument("--weights", type=Path, default=None)
    p_sr.add_argument("--seed", type=int, default=71230001)
    p_sr.add_argument("--threads", type=int, default=8)
    p_sr.add_argument("--max-depth", type=int, default=None)
    p_sr.add_argument("--max-expansions", type=int, default=None)
    p_sr.add_argument("--seconds", type=float, default=None)
    p_sr.add_argument("--capacity", type=int, default=None)
    p_sr.add_argument("--batches-per-node", type=int, default=None)
    p_sr.add_argument("--extra-cap", type=int, default=None)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("result", type=Path)
    p_ver.add_argument("--input", type=Path, default=None)

    p_rp = sub.add_parser("replay")
    p_rp.add_argument("result", type=Path)
    p_rp.add_argument("--path-index", type=int, default=None)

    p_ins = sub.add_parser("inspect")
    p_ins.add_argument("result", type=Path)
    p_ins.add_argument("--max-maps", type=int, default=64)
    p_ins.add_argument("--out", type=Path, default=None)

    p_ren = sub.add_parser("render")
    p_ren.add_argument("result", type=Path, nargs="?", default=None)
    p_ren.add_argument("--input", type=Path, default=None)
    p_ren.add_argument("--start-smiles", default=None)
    p_ren.add_argument("--goal-smiles", default=None)
    p_ren.add_argument("--out", type=Path, required=True)
    p_ren.add_argument("--max-maps", type=int, default=64)

    args = ap.parse_args(argv)
    dispatch = {
        "doctor": _cmd_doctor,
        "localize": _cmd_localize,
        "search": _cmd_search,
        "verify": _cmd_verify,
        "replay": _cmd_replay,
        "inspect": _cmd_inspect,
        "render": _cmd_render,
    }
    try:
        return dispatch[args.cmd](args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Standalone isolated-directory end-to-end verification for MechGen v1.0 runtime.

Validates:
  1. Static isolation scan of runtime package (zero hardcoded workspace/legacy/holdout paths).
  2. Clean install into an isolated temporary venv outside the repository, executed with cwd=temp.
  3. Zero runtime imports resolving back to the source repository directory.
  4. CLI doctor, localize, search (success, resonance witness, alternative paths, budget exhaustion),
     incompatible input rejection, shared-ID rejection + localize repair.
  5. Zero-torch verify, replay, and inspect covering intermediates, bond changes, electron ownership,
     resonance switches/witnesses, atom provenance + ambiguity, and recommended vs alternatives.
  6. Six fail-closed tamper rejection tests.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUNTIME_ROOT = Path(__file__).resolve().parent.parent


def _static_scan(root: Path) -> dict:
    # Build forbidden tokens dynamically so this test script does not self-trigger.
    bad_patterns = [
        ("win_drive_d", re.compile(r"(?i)d:\\\\?|d:/")),
        ("legacy_cn", re.compile("".join(["机", "理", "生", "成"]))),
        ("deepseek_tok", re.compile(r"(?i)deep" + "seek")),
        ("old_pkg", re.compile(r"MechGen_" + r"7\d+")),
        ("old_phase", re.compile(r"phase[3467]/|phase[3467]\\")),
        ("holdout_tok", re.compile(r"(?i)hold" + "out")),
        ("private_json", re.compile(r"(?i)private\.json")),
        ("model_votes", re.compile(r"(?i)model_votes")),
        ("npz_ref", re.compile(r"(?i)\.npz\b")),
    ]
    targets = []
    for sub in ("mechgen_v1", "examples"):
        d = root / sub
        if d.exists():
            targets.extend(sorted(p for p in d.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".md", ".toml", ".txt")))
    for fn in ("pyproject.toml", "requirements.txt", "README.md"):
        p = root / fn
        if p.is_file():
            targets.append(p)
    hits = []
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        for label, rx in bad_patterns:
            m = rx.search(txt)
            if m:
                hits.append(dict(file=str(p.relative_to(root)), rule=label, match=m.group(0)))
    assert not hits, f"Static isolation violation(s): {hits}"
    return dict(ok=True, files_scanned=len(targets), hits=hits)


def _run(cmd: list[str], *, cwd: Path, expect_rc: int | None = 0, label: str, log_lines: list[str]) -> subprocess.CompletedProcess:
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.pop("PYTHONPATH", None)
    cp = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = round(time.monotonic() - t0, 2)
    msg = f"[{label}] rc={cp.returncode} dt={dt}s"
    print(msg, flush=True)
    log_lines.append(msg)
    if cp.stdout.strip():
        out_s = cp.stdout.strip()
        if len(out_s) > 1200:
            out_s = out_s[:1200] + " ...<truncated>"
        log_lines.append("  STDOUT: " + out_s.replace("\n", "\n  "))
    if cp.stderr.strip():
        log_lines.append("  STDERR: " + cp.stderr.strip().replace("\n", "\n  "))
    if expect_rc is not None and cp.returncode != expect_rc:
        raise AssertionError(f"{label}: expected rc={expect_rc}, got {cp.returncode}\nSTDERR: {cp.stderr}")
    return cp


def _write_tampered(src_gz: Path, dst_gz: Path, mutator=None, *, corrupt_sidecar: bool = False, flip_bytes: bool = False) -> None:
    raw = gzip.decompress(src_gz.read_bytes())
    if flip_bytes:
        b = bytearray(src_gz.read_bytes())
        b[len(b) // 2] ^= 0xFF
        dst_gz.write_bytes(bytes(b))
        side = dst_gz.with_name(dst_gz.name + ".sha256")
        side.write_text(hashlib.sha256(bytes(b)).hexdigest(), encoding="ascii")
        return
    obj = json.loads(raw)
    if mutator is not None:
        mutator(obj)
    packed = gzip.compress(
        json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8"),
        compresslevel=3, mtime=0,
    )
    dst_gz.write_bytes(packed)
    sha = hashlib.sha256(packed).hexdigest()
    if corrupt_sidecar:
        sha = ("0" if sha[0] != "0" else "1") + sha[1:]
    dst_gz.with_name(dst_gz.name + ".sha256").write_text(sha, encoding="ascii")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdkit-dir", type=Path, required=True, help="Directory containing rdkit, rdkit.libs, and dist-info")
    ap.add_argument("--log-out", type=Path, default=Path(__file__).resolve().parent / "verification.log")
    ap.add_argument("--report-out", type=Path, default=Path(__file__).resolve().parent / "verification_report.json")
    args = ap.parse_args()

    log_lines: list[str] = []
    report: dict = {}

    # 1. Static scan
    scan = _static_scan(RUNTIME_ROOT)
    report["static_scan"] = scan
    log_lines.append(f"[static_scan] ok={scan['ok']} files={scan['files_scanned']} hits={scan['hits']}")
    print(log_lines[-1], flush=True)

    with tempfile.TemporaryDirectory(prefix="mechgen_v1_iso_") as td:
        tmp = Path(td)
        venv_dir = tmp / "venv"
        pkg_copy = tmp / "pkg_src"
        work_dir = tmp / "work"
        work_dir.mkdir()

        # Copy runtime (excluding tests/ and __pycache__) into isolated temp dir
        shutil.copytree(
            RUNTIME_ROOT, pkg_copy,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests", "*.log", "verification_report.json"),
        )
        # Create isolated venv reusing system site-packages (numpy/torch) and install offline rdkit + mechgen_v1
        _run([sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)], cwd=tmp, label="venv_create", log_lines=log_lines)
        vpy = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        sp = venv_dir / ("Lib/site-packages" if sys.platform == "win32" else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")

        dep_cp = _run([str(vpy), "-B", "-c", "import numpy, torch"], cwd=tmp, expect_rc=None, label="sys_deps_check", log_lines=log_lines)
        if dep_cp.returncode != 0:
            raise RuntimeError(
                "Child venv created with --system-site-packages cannot import numpy/torch. "
                "Launch test_standalone_e2e.py from a Python interpreter whose base/system site-packages "
                "has numpy and torch installed (not from a nested venv whose base interpreter lacks torch)."
            )

        # Install RDKit into isolated venv site-packages (simulating pip install rdkit==2026.9.3)
        for item in ("rdkit", "rdkit.libs", "rdkit-2026.9.3.dist-info"):
            src_it = args.rdkit_dir / item
            if src_it.exists():
                shutil.copytree(src_it, sp / item, dirs_exist_ok=True)
        # Install mechgen-v1 into isolated venv WITHOUT editable link
        _run([str(vpy), "-B", "-m", "pip", "install", "--no-deps", "--no-build-isolation", str(pkg_copy)], cwd=tmp, label="pip_install", log_lines=log_lines)

        # Verify module origin is strictly inside isolated venv (zero reference to RUNTIME_ROOT or workspace)
        origin_cp = _run(
            [
                str(vpy), "-B", "-c",
                "import json, sys, mechgen_v1, mechgen_v1.verify_tools, rdkit; "
                "assert 'torch' not in sys.modules; "
                "print(json.dumps({'mechgen_v1': mechgen_v1.__file__, 'rdkit': rdkit.__file__}))",
            ],
            cwd=work_dir, label="origin_check", log_lines=log_lines,
        )
        origins = json.loads(origin_cp.stdout.strip().splitlines()[-1])
        assert Path(origins["mechgen_v1"]).resolve().is_relative_to(venv_dir.resolve()), origins
        assert Path(origins["rdkit"]).resolve().is_relative_to(venv_dir.resolve()), origins
        report["isolated_origins"] = origins

        # Copy examples into work_dir and weights path into venv-local location
        ex_dir = work_dir / "examples"
        shutil.copytree(pkg_copy / "examples", ex_dir)
        weights_p = pkg_copy / "weights" / "g26_ep2.0.pt"

        # 2. Doctor
        doc_cp = _run([str(vpy), "-B", "-m", "mechgen_v1", "doctor", "--weights", str(weights_p)], cwd=work_dir, label="doctor", log_lines=log_lines)
        report["doctor"] = json.loads(doc_cp.stdout)
        assert report["doctor"]["ok"] is True

        # 3. Run new development examples
        case_results = {}
        run_specs = [
            ("ex01_phenol_sn2", ["--seed", "71260001"], True, "exact"),
            ("ex02_reductive_amination", ["--seed", "71260002"], True, None),
            ("ex03_resonance_kekule", ["--seed", "71260003"], True, "resonance"),
            ("ex04_boc_deprotection", ["--seed", "71260004"], True, None),
        ]
        for cname, extra, expect_reached, expect_status in run_specs:
            inp_p = ex_dir / f"{cname}.json"
            out_p = work_dir / f"{cname}.json.gz"
            cp = _run(
                [str(vpy), "-B", "-m", "mechgen_v1", "search", "--input", str(inp_p), "--weights", str(weights_p), "--out", str(out_p), *extra],
                cwd=work_dir, label=f"search_{cname}", log_lines=log_lines,
            )
            meta = json.loads(cp.stdout.strip().splitlines()[-1])
            assert meta["reached"] == expect_reached, (cname, meta)

            # Verify (zero torch)
            vcp = _run(
                [str(vpy), "-B", "-m", "mechgen_v1", "verify", str(out_p), "--input", str(inp_p)],
                cwd=work_dir, label=f"verify_{cname}", log_lines=log_lines,
            )
            vdoc = json.loads(vcp.stdout)
            assert vdoc["ok"] is True

            # Replay (zero torch)
            rcp = _run(
                [str(vpy), "-B", "-m", "mechgen_v1", "replay", str(out_p)],
                cwd=work_dir, label=f"replay_{cname}", log_lines=log_lines,
            )
            rdoc = json.loads(rcp.stdout)
            assert rdoc["ok"] is True and rdoc["replayed"] >= 1

            # Inspect (zero torch): verify ALL 6 required chemistry inspection sections
            ins_p = work_dir / f"{cname}_inspect.json"
            _run(
                [str(vpy), "-B", "-m", "mechgen_v1", "inspect", str(out_p), "--out", str(ins_p)],
                cwd=work_dir, label=f"inspect_{cname}", log_lines=log_lines,
            )
            idoc = json.loads(ins_p.read_bytes())
            rec_idx = idoc["selection"]["recommended_idx"]
            rec_path = idoc["paths"][rec_idx]
            assert len(rec_path["intermediates"]) == rec_path["depth"] + 1
            assert len(rec_path["steps"]) == rec_path["depth"]
            assert all(st["bond_changes"] for st in rec_path["steps"])
            assert all(st["electron_ownership"] for st in rec_path["steps"])
            assert "resonance" in rec_path and "terminal_status" in rec_path["resonance"]
            assert rec_path["atom_provenance"]["primary_mapping_size"] > 0
            if expect_status is not None:
                assert rec_path["resonance"]["terminal_status"] == expect_status, (cname, rec_path["resonance"])
                if expect_status == "resonance":
                    assert len(rec_path["resonance"]["terminal_witness"]) > 0, "expected non-empty resonance witness"

            case_results[cname] = dict(
                reached=meta["reached"],
                reason=meta["reason"],
                events=meta["events"],
                n_paths=meta["n_paths"],
                first_idx=meta["first_idx"],
                recommended_idx=meta["recommended_idx"],
                reselected=idoc["selection"]["reselected"],
                wall_sec=meta["wall_sec"],
                rec_depth=rec_path["depth"],
                rec_ops=rec_path["ops_per_step"],
                terminal_status=rec_path["resonance"]["terminal_status"],
                witness_len=len(rec_path["resonance"]["terminal_witness"]),
                has_input_switch=rec_path["resonance"]["has_input_switch"],
                unique_prov_atoms=rec_path["atom_provenance"]["unique_provenance_atoms"],
                ambiguous_prov_atoms=rec_path["atom_provenance"]["ambiguous_provenance_atoms"],
                center_ambiguous=rec_path["atom_provenance"]["reaction_center_ambiguous_count"],
                alt_paths_summary=[
                    dict(idx=p["path_index"], role=p["role"], depth=p["depth"], ops=p["ops_per_step"], status=p["resonance"]["terminal_status"])
                    for p in idoc["paths"]
                ],
            )
            log_lines.append(f"  INSPECT_SUMMARY {cname}: " + json.dumps(case_results[cname], ensure_ascii=False))
            print(log_lines[-1], flush=True)

        assert any(v["n_paths"] >= 2 for v in case_results.values()), f"Expected at least one dev example with >=2 paths to inspect alternatives: {case_results}"
        report["cases"] = case_results

        # 4. Budget exhaustion test (ex04 with --max-expansions 2)
        b_out = work_dir / "ex04_budget_exhaust.json.gz"
        bcp = _run(
            [str(vpy), "-B", "-m", "mechgen_v1", "search", "--input", str(ex_dir / "ex04_boc_deprotection.json"), "--weights", str(weights_p), "--seed", "71260004", "--max-expansions", "2", "--out", str(b_out)],
            cwd=work_dir, label="search_ex04_budget_exhaust", log_lines=log_lines,
        )
        bmeta = json.loads(bcp.stdout.strip().splitlines()[-1])
        assert bmeta["reached"] is False and bmeta["reason"] == "expansions" and bmeta["events"] == 2, bmeta
        _run([str(vpy), "-B", "-m", "mechgen_v1", "verify", str(b_out), "--input", str(ex_dir / "ex04_boc_deprotection.json")], cwd=work_dir, label="verify_ex04_budget_exhaust", log_lines=log_lines)
        report["budget_exhaustion"] = bmeta

        # 5. Incompatible input & shared-ID reject + localize repair
        _run(
            [str(vpy), "-B", "-m", "mechgen_v1", "search", "--input", str(ex_dir / "ex05_incompatible_inventory.json"), "--weights", str(weights_p), "--out", str(work_dir / "bad5.json.gz")],
            cwd=work_dir, expect_rc=2, label="reject_ex05_incompatible", log_lines=log_lines,
        )
        _run(
            [str(vpy), "-B", "-m", "mechgen_v1", "search", "--input", str(ex_dir / "ex06_shared_ids.json"), "--weights", str(weights_p), "--out", str(work_dir / "bad6.json.gz")],
            cwd=work_dir, expect_rc=2, label="reject_ex06_shared_ids", log_lines=log_lines,
        )
        loc6 = work_dir / "ex06_localized.json"
        _run([str(vpy), "-B", "-m", "mechgen_v1", "localize", "--input-json", str(ex_dir / "ex06_shared_ids.json"), "--out", str(loc6)], cwd=work_dir, label="localize_ex06", log_lines=log_lines)
        out6 = work_dir / "ex06_fixed.json.gz"
        cp6 = _run([str(vpy), "-B", "-m", "mechgen_v1", "search", "--input", str(loc6), "--weights", str(weights_p), "--seed", "71260001", "--out", str(out6)], cwd=work_dir, label="search_ex06_localized", log_lines=log_lines)
        meta6 = json.loads(cp6.stdout.strip().splitlines()[-1])
        assert meta6["reached"] is True
        report["incompatible_and_localize"] = dict(ex05_rejected=True, ex06_raw_rejected=True, ex06_localized_reached=True)

        # 6. Six fail-closed tamper rejection tests (using ex03 for witness tamper + ex01 for rest)
        tamper_results = {}
        src_ex01 = work_dir / "ex01_phenol_sn2.json.gz"
        src_ex03 = work_dir / "ex03_resonance_kekule.json.gz"
        t_dir = work_dir / "tamper"
        t_dir.mkdir()

        def _mut_ops(obj):
            # Flip first op kind in step 0 while recomputing sidecar
            op = obj["report"]["paths"][0]["steps"][0]["ops"][0]
            op[2] = "CLEAVE" if op[2] == "FORM" else "FORM"
            obj["record_sha256"] = hashlib.sha256(
                json.dumps({k: v for k, v in obj.items() if k != "record_sha256"}, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()

        def _mut_witness(obj):
            # Drop resonance witness move while recomputing record_sha256 & sidecar
            obj["report"]["paths"][0]["match"]["witness"] = []
            obj["record_sha256"] = hashlib.sha256(
                json.dumps({k: v for k, v in obj.items() if k != "record_sha256"}, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()

        def _mut_choice(obj):
            obj["choice_idx"] = 99
            obj["record_sha256"] = hashlib.sha256(
                json.dumps({k: v for k, v in obj.items() if k != "record_sha256"}, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()

        tests = [
            ("tamper_sidecar", src_ex01, None, True, False, ex_dir / "ex01_phenol_sn2.json"),
            ("tamper_gzip_bytes", src_ex01, None, False, True, ex_dir / "ex01_phenol_sn2.json"),
            ("tamper_ops", src_ex01, _mut_ops, False, False, ex_dir / "ex01_phenol_sn2.json"),
            ("tamper_witness", src_ex03, _mut_witness, False, False, ex_dir / "ex03_resonance_kekule.json"),
            ("tamper_choice_idx", src_ex01, _mut_choice, False, False, ex_dir / "ex01_phenol_sn2.json"),
            ("tamper_wrong_input", src_ex01, None, False, False, ex_dir / "ex04_boc_deprotection.json"),
        ]
        for tname, src, mut, bad_sc, flip_b, check_inp in tests:
            dst = t_dir / f"{tname}.json.gz"
            if tname == "tamper_wrong_input":
                shutil.copy2(src, dst)
                shutil.copy2(src.with_name(src.name + ".sha256"), dst.with_name(dst.name + ".sha256"))
            else:
                _write_tampered(src, dst, mutator=mut, corrupt_sidecar=bad_sc, flip_bytes=flip_b)
            _run(
                [str(vpy), "-B", "-m", "mechgen_v1", "verify", str(dst), "--input", str(check_inp)],
                cwd=work_dir, expect_rc=2, label=tname, log_lines=log_lines,
            )
            tamper_results[tname] = "REJECTED_OK"
        report["tamper_tests"] = tamper_results
        report["ok"] = True

    args.log_out.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STANDALONE_E2E_ALL_OK", args.report_out, flush=True)


if __name__ == "__main__":
    main()

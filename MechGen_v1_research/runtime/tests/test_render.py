"""Zero-torch unit and CLI tests for MechGen v1.0 visualization (`mechgen_v1.render`).

Covers:
  1. Input check mode: ex01-ex04 pass, ex05 inventory mismatch red, ex06 shared IDs + localize hint,
     --start-smiles/--goal-smiles (balanced and imbalanced), hidden radical (•CH3), over-octet CH5-.
  2. Output report mode using strictly zero-torch verified `.json.gz` + `.sha256` fixtures:
     - Multi-path choice_v3 reselection (`reselected=True`, `choice_trace`), spectator molecule,
       and symmetry-orbit provenance ambiguity (`对称等效`).
     - Resonance fixture with non-empty `input_resonance_switch` AND `terminal_status == "resonance"`
       with non-empty `terminal_witness`.
     - Unreached (`reached=False`, `n_paths=0`) verified result.
     - Single-file offline HTML guarantees (zero external CDN scripts/links/fetch), VERIFIED badge,
       embedded inspect.json export, step SVG export, and `(u, v, kind, owner)` data.
  3. Fail-closed tamper rejection (bad sidecar and mutated record_sha256) refuses to emit HTML.
  4. CLI subprocess smoke tests (`python -B -m mechgen_v1 render ...`) and static isolation scan.

Run:
    cd MechGen_v1_research/runtime && python -B tests/test_render.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RUNTIME_ROOT = HERE.parent
sys.path.insert(0, str(RUNTIME_ROOT))

from mechgen_v1 import choice_v3 as cv3  # noqa: E402
from mechgen_v1 import core as C  # noqa: E402
from mechgen_v1.chem import apply_switch, key as chem_key, replay  # noqa: E402
from mechgen_v1.localize import canon_json_bytes, digest_bytes, endpoint, localize, smiles_to_graph  # noqa: E402
from mechgen_v1.render import diagnose_inputs, render_input_check, render_result_report  # noqa: E402
from mechgen_v1.routes import certify  # noqa: E402
from mechgen_v1.terminal import encode  # noqa: E402
from mechgen_v1.verify_tools import LOCKED_CKPT_SHA256, IntegrityError, verify_result  # noqa: E402

assert "torch" not in sys.modules, "test_render must remain zero-torch"

EXAMPLES = RUNTIME_ROOT / "examples"


def _assert_offline_html(html_text: str, label: str) -> None:
    assert "<!doctype html>" in html_text.lower(), f"{label}: missing doctype"
    assert "<svg" in html_text, f"{label}: missing inline SVG"
    assert not re.search(r"<script[^>]+src=", html_text, re.I), f"{label}: external script src"
    assert not re.search(r"<link[^>]+href=[\"']?https?:", html_text, re.I), f"{label}: external link href"
    assert not re.search(r"<img[^>]+src=[\"']?https?:", html_text, re.I), f"{label}: external img src"
    assert not re.search(r"url\(\s*[\"']?https?:", html_text, re.I), f"{label}: external css url"
    assert "fetch(" not in html_text, f"{label}: unexpected fetch()"


def _make_graph(atoms, bonds, *, target: bool = False) -> C.Graph:
    atom_map = {}
    for idx, item in enumerate(atoms, 1):
        key, elem, q = item[0], item[1], item[2]
        rad = item[3] if len(item) > 3 else 0
        nh = item[4] if len(item) > 4 else 0
        mid = int(key[1:]) if key.startswith("m") and key[1:].isdigit() else idx
        atom_map[key] = C.Atom(elem=elem, charge=q, radicals=rad, n_h=nh, map_id=mid, isotope=0, chiral=0)
    bond_map = {tuple(sorted((u, v))): o for u, v, o in bonds}
    g = C.Graph(atoms=atom_map, bonds=bond_map)
    out, _ = localize(g, target=target)
    return out


def _canon_op(u: str, v: str, kind: str, owner: str) -> list:
    if u > v:
        u, v = v, u
    return [u, v, kind, owner]


def _write_verified_record(
    tmp: Path,
    name: str,
    start_g: C.Graph,
    goal_g: C.Graph,
    *,
    routes_steps: list[list[dict]],
    first_idx: int | None = 0,
    child_scores: list[float] | None = None,
    reason: str = "gate_closed_v3",
) -> tuple[Path, Path]:
    inp_path = tmp / f"{name}_input.json"
    inp_raw = canon_json_bytes({"initial": encode(start_g), "goal": encode(goal_g)})
    inp_path.write_bytes(inp_raw)
    inp_sha = digest_bytes(inp_raw)

    ep = endpoint(start_g, goal_g, "F0")
    paths = []
    pools = []
    calls = []
    routes = []

    if routes_steps:
        children = []
        accepted = []
        rows = []
        id_uk = {}
        id_g = {}
        parent_gs = {0: start_g}

        for r_idx, steps in enumerate(routes_steps):
            cert = certify(ep, steps)
            cert["steps"] = [dict(st, score=0.0) for st in cert["steps"]]
            paths.append(cert)

            s0 = steps[0]
            sw0 = s0.get("switch", [])
            ops0 = s0["ops"]
            g_sw0 = apply_switch(start_g, sw0) if sw0 else start_g
            g_mid = replay(g_sw0, ops0)
            k_mid = chem_key(g_mid)
            cid = f"c{r_idx}"
            sc_val = float(child_scores[r_idx]) if child_scores is not None else float(-r_idx)
            closed_val = "goal" if len(steps) == 1 else None
            rows.append(dict(ops=ops0, score=sc_val))
            accepted.append([r_idx, sc_val, k_mid])
            children.append(dict(id=cid, anchor=k_mid, score=sc_val, closed=closed_val))
            id_uk[cid] = cv3.unmapped_state_key(g_mid, fallback_key=chem_key)
            id_g[cid] = g_mid

            if len(steps) == 1:
                routes.append([cid])
            else:
                routes.append([cid, f"{cid}_end"])

        # Add child entries for depth-2 tails in pool 0? No, keep separate pool only for tail uniqueness
        pools.append(dict(source=chem_key(start_g), accepted=accepted, children=children))
        calls.append([dict(batch=0), dict(rows=rows)])

        # Register depth-2 synthetic tail IDs in a second pool so choose_v3 has complete id_to_ukey
        for r_idx, steps in enumerate(routes_steps):
            if len(steps) > 1:
                s0 = steps[0]
                g_sw0 = apply_switch(start_g, s0.get("switch", [])) if s0.get("switch") else start_g
                g_mid = replay(g_sw0, s0["ops"])
                s1 = steps[1]
                g_sw1 = apply_switch(g_mid, s1.get("switch", [])) if s1.get("switch") else g_mid
                g_end = replay(g_sw1, s1["ops"])
                k_end = chem_key(g_end)
                tail_id = f"c{r_idx}_end"
                b_idx = len(pools)
                parent_gs[b_idx] = g_mid
                pools.append(dict(
                    source=chem_key(g_mid),
                    accepted=[[0, -0.5, k_end]],
                    children=[dict(id=tail_id, anchor=k_end, score=-0.5, closed="goal")],
                ))
                calls.append([dict(batch=b_idx), dict(rows=[dict(ops=s1["ops"], score=-0.5)])])
                id_uk[tail_id] = cv3.unmapped_state_key(g_end, fallback_key=chem_key)
                id_g[tail_id] = g_end

        c_idx, c_trace = cv3.choose_v3(routes, pools, id_uk, id_to_graph=id_g, parent_graphs=parent_gs)
        events = [{} for _ in range(len(pools))]
        rep = dict(
            reached=True,
            reason=reason,
            events=events,
            paths=paths,
            recommended=first_idx,
            trace710=dict(routes=routes, pools=pools),
        )
    else:
        c_idx, c_trace = None, []
        rep = dict(
            reached=False,
            reason="expansions",
            events=[{}, {}],
            paths=[],
            recommended=None,
            trace710=dict(routes=[], pools=[]),
        )

    record = dict(
        schema="mechgen_v1_run_v1",
        ckpt_sha256=LOCKED_CKPT_SHA256,
        model_cfg=dict(d_model=256, n_layers=6, n_heads=8, n_params=5224038, minimality=False),
        controller=dict(name="adaptive_v3", choice="choice_v3", f0_version="F0_v2", mode="free"),
        input_sha256=inp_sha,
        initial=encode(start_g),
        goal=encode(goal_g),
        seed=71260099,
        threads=1,
        budget=dict(max_depth=10, max_expansions=10 if routes_steps else 2, seconds=90.0),
        wall=0.1234,
        memory=dict(platform="test", enforced=False),
        competing=[],
        choice_idx=c_idx,
        choice_trace=c_trace,
        key_fallbacks=[],
        report=rep,
        calls=calls,
    )
    norm_obj = json.loads(canon_json_bytes(record))
    norm_obj["record_sha256"] = digest_bytes(canon_json_bytes(norm_obj))
    packed = gzip.compress(canon_json_bytes(norm_obj), compresslevel=3, mtime=0)
    res_path = tmp / f"{name}.json.gz"
    res_path.write_bytes(packed)
    res_path.with_name(res_path.name + ".sha256").write_text(digest_bytes(packed), encoding="ascii")

    # Sanity-check our fixture passes strict zero-torch verification
    ver = verify_result(res_path, input_path=inp_path)
    assert ver["ok"] is True
    return res_path, inp_path


def _find_atom(g: C.Graph, elem: str, charge: int | None = None, *, deg: int | None = None) -> str:
    for k in sorted(g.atoms):
        a = g.atoms[k]
        if a.elem != elem:
            continue
        if charge is not None and a.charge != charge:
            continue
        if deg is not None:
            d = sum(1 for (u, v) in g.bonds if u == k or v == k)
            if d != deg:
                continue
        return k
    raise AssertionError(f"Atom not found: elem={elem} charge={charge} deg={deg}")


def _build_reselect_and_sym_fixture(tmp: Path) -> tuple[Path, Path]:
    # CH3Cl + OH- + N2 (spectator) -> CH3OH + Cl- + N2
    # Route 0 (first hit, depth 2, lower score): stepwise CLEAVE(C,Cl) then FORM(C,O)
    # Route 1 (recommended, depth 1, higher score): concerted CLEAVE(C,Cl)+FORM(C,O)
    # CH3 group produces 3-fold symmetry orbit ambiguity on H atoms.
    s_g = smiles_to_graph("CCl.[OH-].N#N", target=False)
    t_g = smiles_to_graph("CO.[Cl-].N#N", target=True)
    c_id = _find_atom(s_g, "C")
    cl_id = _find_atom(s_g, "Cl")
    o_id = _find_atom(s_g, "O")
    r0 = [
        {"ops": [_canon_op(c_id, cl_id, "CLEAVE", cl_id)]},
        {"ops": [_canon_op(c_id, o_id, "FORM", o_id)]},
    ]
    r1 = [
        {"ops": [_canon_op(c_id, cl_id, "CLEAVE", cl_id), _canon_op(c_id, o_id, "FORM", o_id)]},
    ]
    return _write_verified_record(
        tmp, "reselect_sym", s_g, t_g,
        routes_steps=[r0, r1],
        first_idx=0,
        child_scores=[-3.0, -0.5],
        reason="adaptive_v3_expanded",
    )


def _build_resonance_fixture(tmp: Path) -> tuple[Path, Path]:
    # Active: acetate [O-]C(=O)C + [H+] -> OC(=O)C using an explicit 2-move input_resonance_switch
    #         that shifts C=O1 / C-O2- -> C-O1- / C=O2 before protonating O1-.
    # Passive ring: 1-chloro-2-fluorobenzene Kekule A (F-C=C-Cl) vs Kekule B (F-C-C-Cl) breaks
    #               rotational symmetry so terminal matching strictly requires a Kekule resonance witness.
    s_atoms = [
        ("m1", "C", 0), ("m2", "C", 0), ("m3", "O", 0), ("m4", "O", -1),
        ("m5", "H", 0), ("m6", "H", 0), ("m7", "H", 0), ("m8", "H", 1),
    ] + [(f"m{i}", "C", 0) for i in range(9, 15)] + [
        ("m15", "F", 0), ("m16", "Cl", 0),
        ("m17", "H", 0), ("m18", "H", 0), ("m19", "H", 0), ("m20", "H", 0),
    ]
    s_bonds = [
        ("m1", "m2", 1), ("m2", "m3", 2), ("m2", "m4", 1),
        ("m1", "m5", 1), ("m1", "m6", 1), ("m1", "m7", 1),
    ]
    for i in range(6):
        u, v = f"m{9 + i}", f"m{9 + (i + 1) % 6}"
        s_bonds.append((u, v, 2 if i % 2 == 0 else 1))
        s_bonds.append((u, f"m{15 + i}", 1))

    t_atoms = [
        ("m1001", "C", 0), ("m1002", "C", 0), ("m1003", "O", 0), ("m1004", "O", 0),
        ("m1005", "H", 0), ("m1006", "H", 0), ("m1007", "H", 0), ("m1008", "H", 0),
    ] + [(f"m{1000 + i}", "C", 0) for i in range(9, 15)] + [
        ("m1015", "F", 0), ("m1016", "Cl", 0),
        ("m1017", "H", 0), ("m1018", "H", 0), ("m1019", "H", 0), ("m1020", "H", 0),
    ]
    t_bonds = [
        ("m1001", "m1002", 1), ("m1002", "m1003", 1), ("m1002", "m1004", 2),
        ("m1001", "m1005", 1), ("m1001", "m1006", 1), ("m1001", "m1007", 1),
        ("m1003", "m1008", 1),
    ]
    for i in range(6):
        u, v = f"m{1009 + i}", f"m{1009 + (i + 1) % 6}"
        t_bonds.append((u, v, 2 if i % 2 == 1 else 1))
        t_bonds.append((u, f"m{1015 + i}", 1))

    s_g = _make_graph(s_atoms, s_bonds, target=False)
    t_g = _make_graph(t_atoms, t_bonds, target=True)

    o_dbl = _find_atom(s_g, "O", charge=0)
    o_neg = _find_atom(s_g, "O", charge=-1)
    c_carb = next(
        u if v == o_dbl else v
        for (u, v) in s_g.bonds
        if o_dbl in (u, v)
    )
    h_plus = _find_atom(s_g, "H", charge=1)

    sw = [
        _canon_op(c_carb, o_dbl, "CLEAVE", o_dbl),
        _canon_op(c_carb, o_neg, "FORM", o_neg),
    ]
    steps = [
        {"switch": sw, "ops": [_canon_op(o_dbl, h_plus, "FORM", o_dbl)]},
    ]
    res_p, inp_p = _write_verified_record(tmp, "resonance_sw", s_g, t_g, routes_steps=[steps], first_idx=0)
    # Confirm witness & switch are actually present
    obj = json.loads(gzip.decompress(res_p.read_bytes()))
    assert obj["report"]["paths"][0]["steps"][0]["switch"]
    assert obj["report"]["paths"][0]["match"]["status"] == "resonance", obj["report"]["paths"][0]["match"]
    assert len(obj["report"]["paths"][0]["match"]["witness"]) > 0
    return res_p, inp_p


def _test_input_check(tmp: Path) -> None:
    # 1. Valid examples ex01-ex04
    for name in (
        "ex01_phenol_sn2.json",
        "ex02_reductive_amination.json",
        "ex03_resonance_kekule.json",
        "ex04_boc_deprotection.json",
    ):
        out = tmp / f"{name}.check.html"
        res = render_input_check(out, input_path=EXAMPLES / name)
        assert res["ok"] is True, (name, res)
        txt = out.read_text(encoding="utf-8")
        _assert_offline_html(txt, name)
        assert "全部通过" in txt

    # 2. ex05 incompatible inventory -> red delta
    out5 = tmp / "ex05.check.html"
    res5 = render_input_check(out5, input_path=EXAMPLES / "ex05_incompatible_inventory.json")
    assert res5["ok"] is False and res5["elements_ok"] is False and res5["hydrogen_ok"] is False, res5
    txt5 = out5.read_text(encoding="utf-8")
    _assert_offline_html(txt5, "ex05")
    assert "delta-bad" in txt5 and "不守恒" in txt5

    # 3. ex06 shared IDs -> namespace conflict + localize hint
    out6 = tmp / "ex06.check.html"
    res6 = render_input_check(out6, input_path=EXAMPLES / "ex06_shared_ids.json")
    assert res6["ok"] is False and res6["namespace_ok"] is False and res6["shared_ids"] > 0, res6
    txt6 = out6.read_text(encoding="utf-8")
    _assert_offline_html(txt6, "ex06")
    assert "mechgen-v1 localize" in txt6

    # 4. SMILES mode (balanced and imbalanced)
    out_s_ok = tmp / "smi_ok.check.html"
    r_ok = render_input_check(out_s_ok, start_smiles="CCl.[OH-]", goal_smiles="CO.[Cl-]")
    assert r_ok["ok"] is True, r_ok
    _assert_offline_html(out_s_ok.read_text(encoding="utf-8"), "smi_ok")

    out_s_bad = tmp / "smi_bad.check.html"
    r_bad = render_input_check(out_s_bad, start_smiles="CCO", goal_smiles="CC=O")
    assert r_bad["ok"] is False and r_bad["hydrogen_ok"] is False, r_bad
    _assert_offline_html(out_s_bad.read_text(encoding="utf-8"), "smi_bad")

    # 5. Hidden radical (•CH3) and over-octet carbon (CH5-)
    rad_case = {
        "initial": {
            "atoms": [
                ["m1", "C", 0, 0, 0, 1, 0, 0],
                ["m2", "H", 0, 0, 0, 2, 0, 0],
                ["m3", "H", 0, 0, 0, 3, 0, 0],
                ["m4", "H", 0, 0, 0, 4, 0, 0],
            ],
            "bonds": [["m1", "m2", 1], ["m1", "m3", 1], ["m1", "m4", 1]],
            "stereo": [],
        },
        "goal": {
            "atoms": [
                ["m1001", "C", -1, 0, 0, 1001, 0, 0],
                ["m1002", "H", 0, 0, 0, 1002, 0, 0],
                ["m1003", "H", 0, 0, 0, 1003, 0, 0],
                ["m1004", "H", 0, 0, 0, 1004, 0, 0],
                ["m1005", "H", 0, 0, 0, 1005, 0, 0],
                ["m1006", "H", 0, 0, 0, 1006, 0, 0],
            ],
            "bonds": [
                ["m1001", "m1002", 1], ["m1001", "m1003", 1], ["m1001", "m1004", 1],
                ["m1001", "m1005", 1], ["m1001", "m1006", 1],
            ],
            "stereo": [],
        },
    }
    bad_json = tmp / "open_and_overoctet.json"
    bad_json.write_text(json.dumps(rad_case), encoding="utf-8")
    diag = diagnose_inputs(input_path=bad_json)
    assert diag["ok"] is False
    assert diag["gates"]["initial"]["ok"] is False and any("奇数" in x for x in diag["gates"]["initial"]["closed_shell"])
    assert diag["gates"]["goal"]["ok"] is False and any("八隅" in x for x in diag["gates"]["goal"]["closed_shell"])
    out_rad = tmp / "open_and_overoctet.check.html"
    render_input_check(out_rad, input_path=bad_json)
    txt_rad = out_rad.read_text(encoding="utf-8")
    _assert_offline_html(txt_rad, "open_and_overoctet")
    assert "NOT_CLOSED_SHELL" in txt_rad and "part problem" in txt_rad

    print("INPUT_CHECK_TESTS_OK")


def _test_result_report(tmp: Path) -> None:
    # 1. Reselection + symmetry ambiguity + spectator
    res1, inp1 = _build_reselect_and_sym_fixture(tmp)
    out1 = tmp / "reselect_sym.html"
    meta1 = render_result_report(res1, out1, input_path=inp1)
    assert meta1["verified"] is True and meta1["reselected"] is True, meta1
    assert meta1["recommended_idx"] == 1 and meta1["first_idx"] == 0, meta1
    txt1 = out1.read_text(encoding="utf-8")
    # Count only the C, O, Cl center. The methyl H and spectator N orbits
    # remain available for hover, but do not occur in the center table.
    payload = json.JSONDecoder().raw_decode(txt1.split("const DATA = ", 1)[1])[0]
    for path in payload["paths"]:
        prov = path["provenance"]
        rows = [v for v in prov["goal_to_prov"].values() if v["is_center"]]
        assert sorted(v["elem"] for v in rows) == ["C", "Cl", "O"]
        assert prov["center_unique_count"] == 3 and prov["center_ambiguous_count"] == 0
        assert any(v["ambiguous"] for v in prov["goal_to_prov"].values())
    assert "ovPath.provenance.center_unique_count" in txt1
    assert "ovPath.provenance.center_ambiguous_count" in txt1
    _assert_offline_html(txt1, "reselect_sym")
    for needle in (
        "VERIFIED (zero-torch)",
        "对称等效",
        "sym_local_score",
        "导出单步 SVG",
        "导出 inspect.json",
        "spectator",
        "electron_ownership",
        "atom-hit-layer",
    ):
        assert needle in txt1, f"Missing {needle!r} in reselect_sym.html"

    # 2. Resonance switch + terminal witness
    res2, inp2 = _build_resonance_fixture(tmp)
    out2 = tmp / "resonance_sw.html"
    meta2 = render_result_report(res2, out2, input_path=inp2)
    assert meta2["verified"] is True, meta2
    txt2 = out2.read_text(encoding="utf-8")
    _assert_offline_html(txt2, "resonance_sw")
    assert "input_resonance_switch" in txt2
    assert "terminal_witness" in txt2
    assert '"terminal_status":"resonance"' in txt2

    # 3. Unreached result (reached=False)
    s_u = smiles_to_graph("CCO", target=False)
    t_u = smiles_to_graph("COC", target=True)
    res3, inp3 = _write_verified_record(tmp, "unreached", s_u, t_u, routes_steps=[], first_idx=None)
    out3 = tmp / "unreached.html"
    meta3 = render_result_report(res3, out3, input_path=inp3)
    assert meta3["verified"] is True and meta3["reached"] is False, meta3
    txt3 = out3.read_text(encoding="utf-8")
    _assert_offline_html(txt3, "unreached")
    assert "UNREACHED" in txt3

    # 4. Fail-closed tamper rejection: corrupted sidecar & tampered record_sha256
    bad_side = tmp / "bad_side.json.gz"
    bad_side.write_bytes(res1.read_bytes())
    orig_sha = res1.with_name(res1.name + ".sha256").read_text(encoding="ascii").strip()
    bad_side.with_name(bad_side.name + ".sha256").write_text(("0" if orig_sha[0] != "0" else "1") + orig_sha[1:], encoding="ascii")
    out_bad1 = tmp / "should_not_exist_1.html"
    try:
        render_result_report(bad_side, out_bad1)
    except IntegrityError:
        pass
    else:
        raise AssertionError("Expected IntegrityError for tampered sidecar")
    assert not out_bad1.exists()

    bad_rec = tmp / "bad_rec.json.gz"
    obj = json.loads(gzip.decompress(res1.read_bytes()))
    obj["choice_idx"] = 99
    packed = gzip.compress(canon_json_bytes(obj), compresslevel=3, mtime=0)
    bad_rec.write_bytes(packed)
    bad_rec.with_name(bad_rec.name + ".sha256").write_text(digest_bytes(packed), encoding="ascii")
    out_bad2 = tmp / "should_not_exist_2.html"
    try:
        render_result_report(bad_rec, out_bad2)
    except IntegrityError:
        pass
    else:
        raise AssertionError("Expected IntegrityError for tampered record")
    assert not out_bad2.exists()

    # 5. CLI subprocess smoke tests (input check, report, tamper exit rc=2)
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    cli_in = tmp / "cli_check.html"
    cp1 = subprocess.run(
        [sys.executable, "-B", "-m", "mechgen_v1", "render", "--input", str(EXAMPLES / "ex01_phenol_sn2.json"), "--out", str(cli_in)],
        cwd=str(RUNTIME_ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
    )
    assert cp1.returncode == 0 and cli_in.is_file(), cp1.stderr
    assert json.loads(cp1.stdout)["ok"] is True

    cli_rep = tmp / "cli_report.html"
    cp2 = subprocess.run(
        [sys.executable, "-B", "-m", "mechgen_v1", "render", str(res1), "--input", str(inp1), "--out", str(cli_rep)],
        cwd=str(RUNTIME_ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
    )
    assert cp2.returncode == 0 and cli_rep.is_file(), cp2.stderr
    assert json.loads(cp2.stdout)["verified"] is True

    cli_bad = tmp / "cli_bad.html"
    cp3 = subprocess.run(
        [sys.executable, "-B", "-m", "mechgen_v1", "render", str(bad_side), "--out", str(cli_bad)],
        cwd=str(RUNTIME_ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
    )
    assert cp3.returncode == 2 and not cli_bad.exists(), (cp3.returncode, cp3.stderr)

    print("RESULT_REPORT_TESTS_OK")


def _test_static_scan() -> None:
    sys.path.insert(0, str(HERE))
    from test_standalone_e2e import _static_scan

    scan = _static_scan(RUNTIME_ROOT)
    assert scan["ok"] is True and scan["hits"] == [], scan
    print(f"STATIC_SCAN_OK files={scan['files_scanned']}")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mechgen_render_test_") as td:
        tmp = Path(td)
        _test_input_check(tmp)
        _test_result_report(tmp)
    _test_static_scan()
    assert "torch" not in sys.modules, "torch was unexpectedly imported!"
    print("RENDER_TESTS_OK")


if __name__ == "__main__":
    main()

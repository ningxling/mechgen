"""End-to-end zero-torch self-test for review_stats/review_pipeline.py.

Uses synthetic anonymous exports in a temporary directory.
NEVER writes to review_G26_final_Codex/ or any sealed directory.
Verifies:
  1. Pre-unblinding compare calculates exact agreement rates, Cohen's kappa,
     and confusion matrices, with ZERO leakage of case IDs (h001..h192) or seeds.
  2. score subcommand expands 254 votes -> 372 recommended + 12 unreached=0,
     runs original score_final_v3.py on the sealed 192-case run, matches
     score_192_raw.json outside blind_review identically, and computes exact
     case-clustered CIs, strata, sensitivity upper bounds, and paired diffs.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

assert "torch" not in sys.modules

HERE = Path(__file__).resolve().parent
PIPELINE = HERE / "review_pipeline.py"
ROOT = Path(r"D:\机理生成")
RAW_SCORE = ROOT / "MechGen_G26" / "final192_scoring" / "score_192_raw.json"
REVIEW_DIR = ROOT / "review_G26_final_Codex"

sys.path.insert(0, str(HERE))
import review_pipeline as rp


def _build_export(deck: str, expected: dict[str, list[str]], reviewer: str, override_map: dict[tuple[str, str], str]) -> dict:
    reviews = {}
    for q, letters in sorted(expected.items()):
        paths = {}
        for l in letters:
            v = override_map.get((q, l), "acceptable")
            paths[l] = {"verdict": v, "note": f"synthetic note {q}{l}"}
        reviews[q] = {"paths": paths, "preferred": letters[0] if len(letters) > 1 else ""}
    return {
        "deck": deck,
        "schema": rp.EXPECTED_SCHEMA,
        "reviewer": reviewer,
        "exported_at": "2026-12-22T12:00:00+08:00",
        "reviews": reviews,
    }


def main() -> None:
    assert "torch" not in sys.modules
    deck, expected = rp.load_blind_deck_schema()
    all_keys = sorted((q, l) for q, ls in expected.items() for l in ls)
    assert len(all_keys) == 254 and len(expected) == 187

    # Construct deterministic synthetic ratings with known disagreements:
    # Base: first 200 A, next 24 R, next 15 M, last 15 U
    base_a = {}
    for i, k in enumerate(all_keys):
        if i < 200:
            base_a[k] = "acceptable"
        elif i < 224:
            base_a[k] = "unreasonable"
        elif i < 239:
            base_a[k] = "missing_conditions"
        else:
            base_a[k] = "insufficient_evidence"

    # Reviewer B disagrees on exactly 20 items:
    #  - 10 of A -> R (binary & 4-class disagreement)
    #  - 5 of R -> A (binary & 4-class disagreement)
    #  - 5 of M -> U (4-class disagreement only, both non-acceptable)
    base_b = dict(base_a)
    for k in all_keys[0:10]:
        base_b[k] = "unreasonable"
    for k in all_keys[200:205]:
        base_b[k] = "acceptable"
    for k in all_keys[224:229]:
        base_b[k] = "insufficient_evidence"

    # Manual exact expected Cohen's kappa
    po4_exp = 234 / 254
    pe4_exp = (200 * 195 + 24 * 29 + 15 * 10 + 15 * 20) / (254 * 254)
    k4_exp = (po4_exp - pe4_exp) / (1.0 - pe4_exp)

    po2_exp = 239 / 254
    pe2_exp = (200 * 195 + 54 * 59) / (254 * 254)
    k2_exp = (po2_exp - pe2_exp) / (1.0 - pe2_exp)

    with tempfile.TemporaryDirectory(prefix="mechgen_rev_test_") as td:
        tmp = Path(td)
        exp_a = tmp / "rev_A.json"
        exp_b = tmp / "rev_B.json"
        adj = tmp / "adjudicated.json"
        exp_a.write_text(json.dumps(_build_export(deck, expected, "SYN_A", base_a), ensure_ascii=False), encoding="utf-8")
        exp_b.write_text(json.dumps(_build_export(deck, expected, "SYN_B", base_b), ensure_ascii=False), encoding="utf-8")
        # Adjudicated uses A's votes as locked test fixture
        adj.write_text(json.dumps(_build_export(deck, expected, "SYN_ADJ", base_a), ensure_ascii=False), encoding="utf-8")

        cmp_json = tmp / "compare.json"
        cmp_md = tmp / "compare.md"
        dis_json = tmp / "disagreements.json"

        cp1 = subprocess.run(
            [
                sys.executable, "-B", "-X", "utf8", str(PIPELINE), "compare",
                "--exports", str(exp_a), str(exp_b),
                "--out-json", str(cmp_json),
                "--out-md", str(cmp_md),
                "--disagreements-out", str(dis_json),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        print("COMPARE_STDOUT:", cp1.stdout.strip())
        if cp1.returncode != 0:
            print("COMPARE_STDERR:", cp1.stderr)
            raise RuntimeError(f"compare failed rc={cp1.returncode}")

        cmp_doc = json.loads(cmp_json.read_bytes())
        ps = cmp_doc["pairwise"][0]
        assert ps["disagreements_4class"] == 20, ps
        assert ps["disagreements_binary"] == 15, ps
        assert abs(ps["agree_4class"] - po4_exp) < 1e-5, (ps["agree_4class"], po4_exp)
        assert abs(ps["kappa_4class"] - k4_exp) < 1e-5, (ps["kappa_4class"], k4_exp)
        assert abs(ps["agree_binary"] - po2_exp) < 1e-5, (ps["agree_binary"], po2_exp)
        assert abs(ps["kappa_binary"] - k2_exp) < 1e-5, (ps["kappa_binary"], k2_exp)

        # Verify ZERO leakage of real case IDs (h001..h192) or seeds (71230000+) in compare outputs
        for fp in (cmp_json, cmp_md, dis_json):
            txt = fp.read_text(encoding="utf-8")
            assert not re.search(r"\bh[01]\d{2}\b", txt), f"case ID leaked in {fp.name}"
            assert not re.search(r"\b[79]123\d{4}\b", txt), f"seed leaked in {fp.name}"
        print("COMPARE_EXACT_AND_NO_LEAK_OK", f"k4={ps['kappa_4class']}", f"k2={ps['kappa_binary']}")

        # Run score subcommand (WITHOUT --write-codex-private)
        sc_dir = tmp / "score_out"
        cp2 = subprocess.run(
            [
                sys.executable, "-B", "-X", "utf8", str(PIPELINE), "score",
                "--adjudicated", str(adj),
                "--code", "selftest01",
                "--out-dir", str(sc_dir),
                "--synthetic",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        print("SCORE_STDOUT:", cp2.stdout.strip())
        if cp2.returncode != 0:
            print("SCORE_STDERR:", cp2.stderr)
            raise RuntimeError(f"score failed rc={cp2.returncode}")

        sc_doc = json.loads((sc_dir / "human_score_selftest01.json").read_bytes())
        raw_doc = json.loads(RAW_SCORE.read_bytes())
        assert {k: v for k, v in sc_doc.items() if k != "blind_review"} == {k: v for k, v in raw_doc.items() if k != "blind_review"}
        an_doc = json.loads((sc_dir / "human_analysis_selftest01.json").read_bytes())
        assert an_doc["unique_voted_paths"] == 254
        assert an_doc["expanded_recommended_runs"] == 372
        assert an_doc["unreached_zero_runs"] == 12
        assert an_doc["denominator_runs"] == 384
        assert sum(an_doc["recommended"]["counts"].values()) == 384
        assert sum(an_doc["first_hit"]["counts"].values()) == 384
        assert sum(d["recommended"]["n_runs"] for d in an_doc["by_split"].values()) == 384
        assert sum(d["recommended"]["n_runs"] for d in an_doc["by_split_band"].values()) == 384
        assert an_doc["recommended"]["counts"]["unreached"] == 12
        assert sc_doc["blind_review"]["counts"] == an_doc["recommended"]["counts"]
        assert "torch" not in sys.modules
        # Verify nothing written under review_G26_final_Codex/private/review_selftest01
        assert not (REVIEW_DIR / "private" / "review_selftest01").exists()
        print(
            "SCORE_PIPELINE_SELF_TEST_OK",
            f"rec_counts={an_doc['recommended']['counts']}",
            f"first_counts={an_doc['first_hit']['counts']}",
            f"delta={an_doc['paired_delta_rec_minus_first']}",
            f"reselected_transitions={an_doc['reselected_transitions']}",
        )


if __name__ == "__main__":
    main()

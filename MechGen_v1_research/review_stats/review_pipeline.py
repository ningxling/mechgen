"""Zero-torch blind chemistry review comparison, adjudication check, and scoring pipeline.

Subcommands:
  compare  --exports A.json B.json [...] --out-json ... --out-md ... --disagreements-out ...
           (STRICTLY pre-unblinding: NEVER reads private/key.json, private/results.json, or private.json.)
  score    --adjudicated FILE.json --code final01 --out-dir DIR [--write-codex-private]
           (Expands 254 votes -> 372 recommended + 12 unreached=0, invokes original score_final_v3.py,
            asserts exact equality vs score_192_raw.json outside blind_review, and computes CIs, strata,
            sensitivity bounds, and paired first-vs-recommended transitions.)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

assert "torch" not in sys.modules, "review_pipeline must never import torch"

ROOT = Path(r"D:\机理生成")
REVIEW_DIR = ROOT / "review_G26_final_Codex"
BLIND_CARDS = REVIEW_DIR / "blind" / "cards.html"
FINAL_RUN_DIR = ROOT / "MechGen_G26" / "final192_ep2_adaptive_v3_r1"
FINAL_SCHED = FINAL_RUN_DIR / "schedule_192.json"
FINAL_INPUTS = ROOT / "MechGen_G26" / "final192_inputs_localized" / "inputs"
RAW_SCORE = ROOT / "MechGen_G26" / "final192_scoring" / "score_192_raw.json"
SCORE_SCRIPT = ROOT / "MechGen_G26" / "final_eval" / "score_final_v3.py"
CONVERT_SCRIPT = REVIEW_DIR / "convert.py"
PRIVATE_META = Path(r"D:\机理生成for deepseek\MechGen_781_791\results\holdout\private.json")

EXPECTED_DECK = "anon_final_v1_254f6c1144dd"
EXPECTED_SCHEMA = "anon_final_v1"
VERDICTS = ("acceptable", "unreasonable", "missing_conditions", "insufficient_evidence")
VERDICT_SHORT = {
    "acceptable": "A",
    "unreasonable": "R",
    "missing_conditions": "M",
    "insufficient_evidence": "U",
}
EXPECTED_CASES = 187
EXPECTED_PATHS = 254


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_blind_deck_schema(cards_html: Path = BLIND_CARDS) -> Tuple[str, Dict[str, List[str]]]:
    """Read ONLY the public anonymous blind cards.html to get expected (Q### -> path letters)."""
    txt = cards_html.read_text(encoding="utf-8")
    m_store = re.search(r'const\s+STORE\s*=\s*"([^"]+)"\s*;', txt)
    m_data = re.search(r"const\s+DATA\s*=\s*(\{.*?\})\s*;\s*\n", txt, flags=re.S)
    if not m_store or not m_data:
        raise ValueError(f"Could not parse STORE/DATA from {cards_html}")
    deck = m_store.group(1)
    if deck != EXPECTED_DECK:
        raise ValueError(f"Unexpected deck ID: {deck} != {EXPECTED_DECK}")
    data = json.loads(m_data.group(1))
    expected = {q: sorted(info["paths"].keys()) for q, info in data["cases"].items()}
    total_paths = sum(len(v) for v in expected.values())
    if len(expected) != EXPECTED_CASES or total_paths != EXPECTED_PATHS:
        raise ValueError(f"Unexpected deck size: cases={len(expected)} paths={total_paths}")
    return deck, expected


def validate_export(path: Path, expected: Dict[str, List[str]]) -> Tuple[Dict[Tuple[str, str], dict], dict]:
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes)
    if doc.get("deck") != EXPECTED_DECK or doc.get("schema") != EXPECTED_SCHEMA:
        raise ValueError(f"{path}: invalid deck/schema ({doc.get('deck')}, {doc.get('schema')})")
    reviews = doc.get("reviews")
    if not isinstance(reviews, dict) or set(reviews.keys()) != set(expected.keys()):
        missing = sorted(set(expected.keys()) - set(reviews.keys() if isinstance(reviews, dict) else ()))
        extra = sorted(set(reviews.keys() if isinstance(reviews, dict) else ()) - set(expected.keys()))
        raise ValueError(f"{path}: case key mismatch missing={missing[:5]} extra={extra[:5]}")
    flat: Dict[Tuple[str, str], dict] = {}
    vcounts = Counter()
    for q, letters in sorted(expected.items()):
        pobj = reviews[q].get("paths")
        if not isinstance(pobj, dict) or set(pobj.keys()) != set(letters):
            raise ValueError(f"{path}: path letter mismatch on {q}")
        for l in letters:
            entry = pobj[l]
            v = entry.get("verdict")
            if v not in VERDICTS:
                raise ValueError(f"{path}: invalid verdict {v!r} on {q}{l}")
            flat[(q, l)] = dict(verdict=v, note=str(entry.get("note", "")))
            vcounts[v] += 1
    if len(flat) != EXPECTED_PATHS:
        raise ValueError(f"{path}: expected {EXPECTED_PATHS} votes, got {len(flat)}")
    meta = dict(
        path=str(path),
        sha256=digest,
        reviewer=doc.get("reviewer") or path.stem,
        exported_at=doc.get("exported_at"),
        counts=dict(vcounts),
    )
    return flat, meta


def cohen_kappa(labels_a: List[str], labels_b: List[str], classes: Tuple[str, ...]) -> Tuple[float, float]:
    """Return (agreement_rate, cohen_kappa)."""
    n = len(labels_a)
    assert n == len(labels_b) and n > 0
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    po = agree / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in classes)
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    return po, kappa


def cmd_compare(args) -> None:
    """Strictly pre-unblinding agreement & Cohen's kappa across anonymous exports."""
    assert "torch" not in sys.modules
    deck, expected = load_blind_deck_schema(args.cards_html)
    loaded = []
    for p in args.exports:
        flat, meta = validate_export(p, expected)
        if not meta["reviewer"]:
            meta["reviewer"] = p.stem
        loaded.append((flat, meta))

    keys = sorted(loaded[0][0].keys())
    pair_stats = []
    for (fa, ma), (fb, mb) in itertools.combinations(loaded, 2):
        la = [fa[k]["verdict"] for k in keys]
        lb = [fb[k]["verdict"] for k in keys]
        po4, k4 = cohen_kappa(la, lb, VERDICTS)
        ba = ["acceptable" if v == "acceptable" else "non_acceptable" for v in la]
        bb = ["acceptable" if v == "acceptable" else "non_acceptable" for v in lb]
        po2, k2 = cohen_kappa(ba, bb, ("acceptable", "non_acceptable"))
        cm = {va: {vb: 0 for vb in VERDICTS} for va in VERDICTS}
        for a, b in zip(la, lb):
            cm[a][b] += 1
        disagreements_4 = sum(1 for a, b in zip(la, lb) if a != b)
        disagreements_bin = sum(1 for a, b in zip(ba, bb) if a != b)
        pair_stats.append(dict(
            reviewer_a=ma["reviewer"],
            reviewer_b=mb["reviewer"],
            n_paths=len(keys),
            agree_4class=round(po4, 6),
            kappa_4class=round(k4, 6),
            disagreements_4class=disagreements_4,
            agree_binary=round(po2, 6),
            kappa_binary=round(k2, 6),
            disagreements_binary=disagreements_bin,
            confusion_matrix=cm,
        ))

    # Build strictly anonymous disagreement sheet for third-party adjudication.
    disagreements = []
    for q, l in keys:
        vs = [flat[(q, l)]["verdict"] for flat, _ in loaded]
        if len(set(vs)) > 1:
            disagreements.append(dict(
                anon_case=q,
                path_letter=l,
                binary_disagreement=(len({v == "acceptable" for v in vs}) > 1),
                ratings={
                    meta["reviewer"]: dict(
                        verdict=flat[(q, l)]["verdict"],
                        note=flat[(q, l)]["note"],
                    )
                    for flat, meta in loaded
                },
                adjudicated_verdict="",
                adjudicated_note="",
            ))

    result = dict(
        schema="mechgen_blind_compare_v1",
        deck=deck,
        pre_unblinding=True,
        torch_imported=False,
        n_cases=EXPECTED_CASES,
        n_paths=EXPECTED_PATHS,
        reviewers=[m for _, m in loaded],
        pairwise=pair_stats,
        total_disagreements_4class=len(disagreements),
        total_disagreements_binary=sum(d["binary_disagreement"] for d in disagreements),
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    args.disagreements_out.parent.mkdir(parents=True, exist_ok=True)
    dis_doc = dict(
        schema="mechgen_blind_disagreements_v1",
        deck=deck,
        pre_unblinding=True,
        instructions="仅供第三位未见答案的化学评审者在相同 blind/cards.html 上匿名裁决；仍无法决定请保留 insufficient_evidence。",
        items=disagreements,
    )
    args.disagreements_out.write_text(json.dumps(dis_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 匿名盲评一致性统计（解盲前）",
        "",
        f"- 卡组：`{deck}`（`{EXPECTED_CASES}` 题 / `{EXPECTED_PATHS}` 条路径）",
        f"- 解盲前校验：`pre_unblinding = true`（未读取任何密钥、题号映射或分层）",
        "",
        "## 评审者汇总",
        "",
        "| 评审代号 | SHA-256（前 12 位） | A 可接受 | R 明显不合理 | M 缺条件 | U 证据不足 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for _, m in loaded:
        c = m["counts"]
        lines.append(
            f"| `{m['reviewer']}` | `{m['sha256'][:12]}` | {c.get('acceptable',0)} | {c.get('unreasonable',0)} | {c.get('missing_conditions',0)} | {c.get('insufficient_evidence',0)} |"
        )
    lines += [
        "",
        "## 两两一致性与 Cohen κ",
        "",
        "| 评审对 | 四档一致率 | 四档 Cohen κ | 四档分歧数 | 二分类一致率 | 二分类 Cohen κ | 二分类分歧数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ps in pair_stats:
        lines.append(
            f"| `{ps['reviewer_a']}` vs `{ps['reviewer_b']}` | {ps['agree_4class']*100:.2f}% | {ps['kappa_4class']:.4f} | {ps['disagreements_4class']} | {ps['agree_binary']*100:.2f}% | {ps['kappa_binary']:.4f} | {ps['disagreements_binary']} |"
        )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert "torch" not in sys.modules
    print("COMPARE_OK", f"pairs={len(pair_stats)}", f"disagreements_4class={len(disagreements)}", flush=True)


def _cluster_ci(pair_vals: List[float], n_boot: int = 4000, seed: int = 7126192) -> dict:
    """Case-level cluster CI (each element is case mean over its 2 seeds)."""
    n = len(pair_vals)
    mean = sum(pair_vals) / n
    var = sum((x - mean) ** 2 for x in pair_vals) / max(1, n - 1)
    se = math.sqrt(var / n)
    rng = random.Random(seed)
    boots = sorted(sum(pair_vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return dict(
        n_cases=n,
        mean=round(mean, 6),
        se=round(se, 6),
        ci95_normal=[round(mean - 1.959964 * se, 6), round(mean + 1.959964 * se, 6)],
        ci95_bootstrap=[round(boots[int(0.025 * n_boot)], 6), round(boots[int(0.975 * n_boot)], 6)],
    )


def _summarize_bucket(rows: List[dict], key_field: str) -> dict:
    counts = Counter(r[key_field] for r in rows)
    by_case: Dict[str, List[int]] = {}
    for r in rows:
        by_case.setdefault(r["case"], []).append(int(r[key_field] == "acceptable"))
    case_bins = Counter(sum(vs) for vs in by_case.values())
    case_means = [sum(vs) / len(vs) for _, vs in sorted(by_case.items())]
    return dict(
        n_runs=len(rows),
        n_cases=len(by_case),
        counts=dict(counts),
        acceptable_rate=round(counts["acceptable"] / len(rows), 6),
        by_case_acceptable_count={str(k): v for k, v in sorted(case_bins.items())},
        ci95=_cluster_ci(case_means) if len(case_means) == 192 else None,
        sensitivity_upper_bounds=dict(
            A_plus_M=round((counts["acceptable"] + counts["missing_conditions"]) / len(rows), 6),
            A_plus_U=round((counts["acceptable"] + counts["insufficient_evidence"]) / len(rows), 6),
            A_plus_M_plus_U=round(
                (counts["acceptable"] + counts["missing_conditions"] + counts["insufficient_evidence"]) / len(rows), 6
            ),
        ),
    )


def cmd_score(args) -> None:
    """Expand locked adjudicated export, run original score_final_v3.py, and compute paired analysis."""
    assert "torch" not in sys.modules
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.code):
        raise ValueError(f"Invalid code: {args.code}")

    # Load convert.py cleanly without modifying review_G26_final_Codex
    if str(REVIEW_DIR) not in sys.path:
        sys.path.insert(0, str(REVIEW_DIR))
    import convert as conv  # zero torch

    adj_sha = sha256_file(args.adjudicated)
    adj_doc = json.loads(args.adjudicated.read_bytes())
    verdicts = conv.unpack(adj_doc)
    seed_keys, seed_reviews, basic_stats = conv.convert(verdicts)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sk_path = out_dir / "seed_key.json"
    sr_path = out_dir / "seed_reviews.json"
    st_path = out_dir / "convert_stats.json"
    sk_path.write_text(json.dumps(seed_keys, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sr_path.write_text(json.dumps(seed_reviews, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    st_path.write_text(
        json.dumps(dict(adjudicated_sha256=adj_sha, **basic_stats), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.write_codex_private:
        cp = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(CONVERT_SCRIPT), str(args.adjudicated), args.code],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if cp.returncode != 0:
            raise RuntimeError(f"convert.py failed: {cp.stderr}")
        use_sk = REVIEW_DIR / "private" / f"review_{args.code}" / "seed_key.json"
        use_sr = REVIEW_DIR / "private" / f"review_{args.code}" / "seed_reviews.json"
    else:
        use_sk, use_sr = sk_path, sr_path

    # Run original score_final_v3.py
    score_out = out_dir / f"human_score_{args.code}.json"
    cp = subprocess.run(
        [
            sys.executable, "-B", "-X", "utf8", str(SCORE_SCRIPT),
            "--out-dir", str(FINAL_RUN_DIR),
            "--schedule", str(FINAL_SCHED),
            "--inputs-dir", str(FINAL_INPUTS),
            "--private-meta", str(PRIVATE_META),
            "--blind-key", str(use_sk),
            "--blind-review", str(use_sr),
            "--out", str(score_out),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if cp.returncode != 0:
        raise RuntimeError(f"score_final_v3.py failed: {cp.stdout}\n{cp.stderr}")

    # Strict equality check vs original score_192_raw.json outside blind_review
    raw_doc = json.loads(RAW_SCORE.read_bytes())
    new_doc = json.loads(score_out.read_bytes())
    raw_no_br = {k: v for k, v in raw_doc.items() if k != "blind_review"}
    new_no_br = {k: v for k, v in new_doc.items() if k != "blind_review"}
    if raw_no_br != new_no_br:
        diffs = [k for k in set(raw_no_br) | set(new_no_br) if raw_no_br.get(k) != new_no_br.get(k)]
        raise AssertionError(f"Score mismatch vs score_192_raw.json outside blind_review: {diffs}")

    # First-hit vs Recommended paired analysis using private/key.json & private/results.json
    key_map = json.loads((REVIEW_DIR / "private" / "key.json").read_bytes())
    res_rows = json.loads((REVIEW_DIR / "private" / "results.json").read_bytes())
    paired_rows = []
    for r in res_rows:
        cid, sd = r["case"], r["seed"]
        if not r["hit"]:
            v_first = "unreached"
            v_rec = "unreached"
        else:
            entry = key_map[cid]
            qtag = entry[0][1:]
            seed_info = next(x for x in entry[1] if x["seed"] == sd)
            v_first = verdicts[qtag + seed_info["old_letter"]]
            v_rec = verdicts[qtag + seed_info["new_letter"]]
        paired_rows.append(dict(
            case=cid,
            seed=sd,
            split=r["split"],
            band=r["band"],
            hit=r["hit"],
            changed=r["changed"],
            first_verdict=v_first,
            rec_verdict=v_rec,
        ))

    assert len(paired_rows) == 384
    assert sum(1 for r in paired_rows if not r["hit"]) == 12
    # Cross-check rec counts vs score_final_v3 blind_review counts
    br_counts = new_doc["blind_review"]["counts"]
    check_rec = dict(Counter(r["rec_verdict"] for r in paired_rows))
    assert check_rec == br_counts, f"{check_rec} != {br_counts}"

    by_case_delta: Dict[str, List[float]] = {}
    for r in paired_rows:
        d = int(r["rec_verdict"] == "acceptable") - int(r["first_verdict"] == "acceptable")
        by_case_delta.setdefault(r["case"], []).append(float(d))
    delta_vals = [sum(vs) / len(vs) for _, vs in sorted(by_case_delta.items())]

    by_split = {}
    for sp in sorted({r["split"] for r in paired_rows}):
        sub = [r for r in paired_rows if r["split"] == sp]
        by_split[sp] = dict(first=_summarize_bucket(sub, "first_verdict"), recommended=_summarize_bucket(sub, "rec_verdict"))

    by_split_band = {}
    for sb in sorted({f"{r['split']}|{r['band']}" for r in paired_rows}):
        sub = [r for r in paired_rows if f"{r['split']}|{r['band']}" == sb]
        by_split_band[sb] = dict(first=_summarize_bucket(sub, "first_verdict"), recommended=_summarize_bucket(sub, "rec_verdict"))

    transitions_reselected = Counter(
        f"{VERDICT_SHORT.get(r['first_verdict'], '-')}->{VERDICT_SHORT.get(r['rec_verdict'], '-')}"
        for r in paired_rows if r["changed"]
    )
    analysis = dict(
        schema="mechgen_human_analysis_v1",
        code=args.code,
        is_synthetic_self_test=bool(args.synthetic),
        adjudicated_sha256=adj_sha,
        matches_raw_score_outside_blind_review=True,
        torch_imported=False,
        denominator_runs=384,
        unique_voted_paths=len(verdicts),
        expanded_recommended_runs=len(seed_keys["cases"]),
        unreached_zero_runs=12,
        first_hit=_summarize_bucket(paired_rows, "first_verdict"),
        recommended=_summarize_bucket(paired_rows, "rec_verdict"),
        paired_delta_rec_minus_first=_cluster_ci(delta_vals),
        reselected_transitions=dict(transitions_reselected.most_common()),
        by_split=by_split,
        by_split_band=by_split_band,
        score_final_v3_output=str(score_out),
    )
    an_path = out_dir / f"human_analysis_{args.code}.json"
    an_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rec_s = analysis["recommended"]
    fir_s = analysis["first_hit"]
    md_lines = [
        f"# 盲评计分汇总（`{args.code}`{' · 合成自检非人工' if args.synthetic else ''}）",
        "",
        f"- 裁决文件 SHA-256：`{adj_sha}`",
        f"- 与 `score_192_raw.json` 除 `blind_review` 外逐字一致：`true`",
        f"- 主指标（推荐可接受 / 384，两种子均权）：**`{rec_s['counts'].get('acceptable',0)} / 384`（`{rec_s['acceptable_rate']*100:.2f}%`）**",
        f"- 题级聚类 95% CI：正态 `{rec_s['ci95']['ci95_normal']}` / bootstrap `{rec_s['ci95']['ci95_bootstrap']}`",
        f"- 首达对照：`{fir_s['counts'].get('acceptable',0)} / 384`（`{fir_s['acceptable_rate']*100:.2f}%`），推荐−首达配对差：`{analysis['paired_delta_rec_minus_first']['mean']*100:+.2f}%`（bootstrap 95% CI `{analysis['paired_delta_rec_minus_first']['ci95_bootstrap']}`）",
        "",
        "## 四档与未到达计数",
        "",
        "| 视角 | A 可接受 | R 明显不合理 | M 缺条件 | U 证据不足 | 未到达（计零） | 敏感性上界 A+M / A+U / A+M+U |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        f"| 首达 | {fir_s['counts'].get('acceptable',0)} | {fir_s['counts'].get('unreasonable',0)} | {fir_s['counts'].get('missing_conditions',0)} | {fir_s['counts'].get('insufficient_evidence',0)} | {fir_s['counts'].get('unreached',0)} | {fir_s['sensitivity_upper_bounds']['A_plus_M']*100:.2f}% / {fir_s['sensitivity_upper_bounds']['A_plus_U']*100:.2f}% / {fir_s['sensitivity_upper_bounds']['A_plus_M_plus_U']*100:.2f}% |",
        f"| 推荐 | {rec_s['counts'].get('acceptable',0)} | {rec_s['counts'].get('unreasonable',0)} | {rec_s['counts'].get('missing_conditions',0)} | {rec_s['counts'].get('insufficient_evidence',0)} | {rec_s['counts'].get('unreached',0)} | {rec_s['sensitivity_upper_bounds']['A_plus_M']*100:.2f}% / {rec_s['sensitivity_upper_bounds']['A_plus_U']*100:.2f}% / {rec_s['sensitivity_upper_bounds']['A_plus_M_plus_U']*100:.2f}% |",
        "",
        "> 敏感性上界仅供边界参考，不能替代主指标。",
        "",
        "## 分层统计（`split`）",
        "",
        "| 分层 | 运行数 | 首达 A | 推荐 A | 推荐 A 率 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for sp, d in sorted(by_split.items()):
        md_lines.append(
            f"| `{sp}` | {d['recommended']['n_runs']} | {d['first']['counts'].get('acceptable',0)} | {d['recommended']['counts'].get('acceptable',0)} | {d['recommended']['acceptable_rate']*100:.2f}% |"
        )
    (out_dir / f"human_summary_{args.code}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    assert "torch" not in sys.modules
    print("SCORE_PIPELINE_OK", score_out, f"rec_A={rec_s['counts'].get('acceptable',0)}/384", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--exports", type=Path, nargs="+", required=True)
    p_cmp.add_argument("--cards-html", type=Path, default=BLIND_CARDS)
    p_cmp.add_argument("--out-json", type=Path, required=True)
    p_cmp.add_argument("--out-md", type=Path, required=True)
    p_cmp.add_argument("--disagreements-out", type=Path, required=True)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--adjudicated", type=Path, required=True)
    p_sc.add_argument("--code", required=True)
    p_sc.add_argument("--out-dir", type=Path, required=True)
    p_sc.add_argument("--write-codex-private", action="store_true")
    p_sc.add_argument("--synthetic", action="store_true")

    args = ap.parse_args()
    if args.cmd == "compare":
        cmd_compare(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()

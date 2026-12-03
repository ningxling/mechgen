# -*- coding: utf-8 -*-
"""流式 P3 缓存验收：manifest/分片计数、样本身份、gold 隔离、候选与特征对齐。"""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3.precompute import read_cache

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
root = Path(a.cache)
man_path = root / "precompute_manifest.json"
man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else None
n = 0; gold_hit = 0; cands_n = 0; step0_n = 0; step0_hit = 0
seen = set(); duplicates = 0; errors = []
for rec in read_cache(root):
    key = (rec["chain_id"], int(rec["step"]), rec.get("kind", "original"))
    if key in seen:
        duplicates += 1
    seen.add(key); n += 1
    inp = rec.get("inputs", {})
    if "gold_delta" in inp or "gold_next" in inp:
        errors.append((key, "gold_leaked_into_inputs"))
    cands = rec.get("candidates", []); feats = rec.get("cand_feats")
    ncur = len(inp["cores"][0]["keys"])
    if feats is None:
        errors.append((key, "missing_cand_feats"))
    else:
        lens = {len(feats.get(k, [])) for k in ("edit_idx", "stat", "valid")}
        if lens != {len(cands)}:
            errors.append((key, "cand_feats_length_mismatch"))
        if any(not bool(v) for v in feats.get("valid", [])):
            errors.append((key, "invalid_candidate_in_clean_pool"))
    tg = rec.get("targets")
    if tg is None or tg.get("pair_matrix", [[]]).shape != (ncur, ncur):
        errors.append((key, "target_shape_mismatch"))
    ok = False
    for _delta, valid, sig in cands:
        if not valid or sig is None:
            errors.append((key, "invalid_or_missing_candidate_next_state"))
        if valid and sig == rec.get("gold_next_sig"):
            ok = True
    gold_hit += int(ok); cands_n += len(cands)
    if int(rec["step"]) == 0:
        step0_n += 1; step0_hit += int(ok)
    if len(errors) >= 20:
        break
result = {"cache": str(root), "records": n, "manifest_steps": None if man is None else man.get("steps"),
          "duplicates": duplicates, "errors": errors,
          "gold_candidate_recall": round(gold_hit / max(n, 1), 4),
          "step0_candidate_recall": round(step0_hit / max(step0_n, 1), 4),
          "avg_candidates": round(cands_n / max(n, 1), 1),
          "vocab_hash": None if man is None else man.get("vocab_hash")}
if man is not None and man.get("steps") != n:
    errors.append(("manifest", f"steps {man.get('steps')} != records {n}"))
result["passed"] = not errors and duplicates == 0 and man is not None
Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
if not result["passed"]:
    raise SystemExit(1)

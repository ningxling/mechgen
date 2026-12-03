#!/usr/bin/env bash
set -euo pipefail
cd /workspace/proj
export PYTHONPATH=/workspace/pylibs:/workspace/proj
export PYTHONDONTWRITEBYTECODE=1
OUT="${1:-data/p3_full128_b256}"
VAL="${2:-data/p3_cache_val_ep28_b128p128}"
TEST="${3:-data/p3_cache_test_ep28_b128p128}"
/usr/bin/python3 tools/select_p3_best.py --out "$OUT"
/usr/bin/python3 tools/eval_p3_cached.py --ckpt "$OUT/best_checkpoint.pt" \
  --vocab-weights vocab_weights.pkl --cache "$VAL" --device cuda --limit 0 --out "$OUT/eval_val_best.json"
/usr/bin/python3 tools/eval_p3_cached.py --ckpt "$OUT/best_checkpoint.pt" \
  --vocab-weights vocab_weights.pkl --cache "$TEST" --device cuda --limit 0 --out "$OUT/eval_test_best.json"
echo "=== FINAL_EVAL_DONE $OUT ==="

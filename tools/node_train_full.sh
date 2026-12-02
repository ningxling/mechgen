#!/usr/bin/env bash
# P3 128 全量基线训练：预载 RAM + batch256 + 每 epoch checkpoint + 自动 latest resume。
set -uo pipefail
cd /workspace/proj
export PYTHONPATH=/workspace/pylibs:/workspace/proj
export PATH=/usr/local/corex/bin:$PATH
CACHE="${1:-data/p3_cache_full_ep29_b128p128}"
OUT="${2:-data/p3_full128_b256}"
EP="${3:-5}"
echo "=== FULL_TRAIN cache=$CACHE out=$OUT epochs=$EP $(date) ==="
RESUME=""
LAST=$(ls -1 ${OUT}/ckpt_ep*.pt 2>/dev/null | sort -V | tail -1 || true)
if [ -n "$LAST" ]; then RESUME="--resume $LAST"; echo "续训自 $LAST"; fi
/usr/bin/python3 -X utf8 -m mechgen.p3.train_batched \
  --cache "$CACHE" --out "$OUT" \
  --d-model 128 --n-layers 4 --batch-size 256 --epochs "$EP" --lr 1e-3 \
  --lr-schedule cosine --device cuda --vocab-weights vocab_weights.pkl --preload \
  $RESUME
echo "=== FULL_TRAIN_DONE $(date) ==="

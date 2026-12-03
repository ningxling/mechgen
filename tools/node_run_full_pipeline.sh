#!/usr/bin/env bash
# 仅在训练正常退出后执行 hit@5 选模和全量 val/test 评估。
set -euo pipefail
cd /workspace/proj
OUT="${1:-data/p3_full128_b256}"
echo "PIPELINE_TRAIN_START $(date)"
bash /workspace/proj/tools/node_train_full.sh "data/p3_cache_full_ep28_b128p128" "$OUT" 3 \
  "data/p3_cache_val_ep28_b128p128" "data/p3_trial128_best/ckpt_ep28.pt"
echo "PIPELINE_EVAL_START $(date)"
bash /workspace/proj/tools/node_final_evaluate.sh "$OUT" \
  "data/p3_cache_val_ep28_b128p128" "data/p3_cache_test_ep28_b128p128"
echo "PIPELINE_DONE $(date)"

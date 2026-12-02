#!/usr/bin/env bash
# P3 GPU 一键启动（租卡后跑）。分阶段：smoke / precompute / train / all。
# 用法:
#   bash tools/gpu_run.sh smoke                 # 仅验兼容（最先跑，几分钟）
#   bash tools/gpu_run.sh precompute            # 预计算 train+val 缓存（B-lite GPU beam）
#   bash tools/gpu_run.sh train 128 30          # 训 128/4 基线 30 epoch
#   bash tools/gpu_run.sh all 128 30            # smoke→precompute→train 串联
# 环境变量:
#   DATA=data/flower_minimized_v1  REF_CKPT=data/p3_small_fixed/ckpt_ep7.pt
#   DEVICE=cuda  WORKERS=8  BATCH=64  LR=1e-3  OUT=data/p3_gpu
set -euo pipefail
cd "$(dirname "$0")/.."   # 会话根

STAGE="${1:-all}"
DM="${2:-128}"
EPOCHS="${3:-30}"
NL=$(( DM >= 512 ? 8 : (DM >= 256 ? 6 : 4) ))
HD=$(( DM >= 256 ? 8 : 4 ))
DATA="${DATA:-data/flower_minimized_v1}"
REF_CKPT="${REF_CKPT:-data/p3_small_fixed/ckpt_ep7.pt}"
DEVICE="${DEVICE:-cuda}"
WORKERS="${WORKERS:-8}"
BATCH="${BATCH:-64}"
LR="${LR:-1e-3}"
OUT="${OUT:-data/p3_gpu}_${DM}"
PY="${PY:-python}"
LOGDIR="${LOGDIR:-.tmp/gpu_run}"
mkdir -p "$LOGDIR"

echo "==== 配置: stage=$STAGE d_model=$DM n_layers=$NL heads=$HD device=$DEVICE workers=$WORKERS batch=$BATCH ===="
$PY -c "import torch; print('torch', torch.__version__, 'cuda_avail', torch.cuda.is_available()); print('GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

do_smoke() {
  echo "==== [1/3] GPU 兼容 smoke ===="
  $PY -X utf8 probes/gpu_smoke.py --device "$DEVICE" --d-model "$DM" --n-layers "$NL" 2>&1 | tee "$LOGDIR/smoke.log"
}

do_precompute() {
  echo "==== [2/3] 候选预计算（B-lite GPU beam，RDKit 只跑一次）===="
  if [ ! -f "$REF_CKPT" ]; then echo "缺参考模型 $REF_CKPT（先传或先训一个）"; exit 1; fi
  $PY -X utf8 -m mechgen.p3.precompute --ckpt "$REF_CKPT" --beam gpu --device "$DEVICE" \
      --split train --workers "$WORKERS" --out "${OUT}_cache_train" 2>&1 | tee "$LOGDIR/precompute_train.log"
  $PY -X utf8 -m mechgen.p3.precompute --ckpt "$REF_CKPT" --beam gpu --device "$DEVICE" \
      --split val --sample-chains 3000 --seed 42 --workers "$WORKERS" --out "${OUT}_cache_val" 2>&1 | tee "$LOGDIR/precompute_val.log"
}

do_train() {
  echo "==== [3/3] P3 批训练（cosine lr + val 监控 + 检查点续训）===="
  RESUME=""
  LAST=$(ls -1 "${OUT}"/ckpt_ep*.pt 2>/dev/null | sort -V | tail -1 || true)
  if [ -n "$LAST" ]; then RESUME="--resume $LAST"; echo "续训自 $LAST"; fi
  $PY -X utf8 -m mechgen.p3.train_batched --cache "${OUT}_cache_train" --data "$DATA" --out "$OUT" \
      --d-model "$DM" --n-layers "$NL" --batch-size "$BATCH" --epochs "$EPOCHS" --lr "$LR" \
      --lr-schedule cosine --device "$DEVICE" --val-cache "${OUT}_cache_val" --val-every 1 \
      $RESUME 2>&1 | tee "$LOGDIR/train.log"
  echo "==== 评估 test ===="
  LAST=$(ls -1 "${OUT}"/ckpt_ep*.pt 2>/dev/null | sort -V | tail -1 || true)
  $PY -X utf8 -m mechgen.p3.evaluate --ckpt "$LAST" --split test --limit-chains 200 2>&1 | tee "$LOGDIR/eval_test.log"
}

case "$STAGE" in
  smoke) do_smoke ;;
  precompute) do_precompute ;;
  train) do_train ;;
  all) do_smoke; do_precompute; do_train ;;
  *) echo "未知阶段: $STAGE (smoke|precompute|train|all)"; exit 1 ;;
esac
echo "==== 完成 stage=$STAGE，日志在 $LOGDIR ===="
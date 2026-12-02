#!/usr/bin/env bash
# 节点 GPU 训练（tmux 跑，断线不丢）。rdkit 装到 pylibs，代码在 proj。
set -uo pipefail
cd /workspace/proj
export PYTHONPATH=/workspace/pylibs:/workspace/proj
export PATH=/usr/local/corex/bin:$PATH
DM="${1:-128}"
NL="${2:-4}"
EP="${3:-30}"
BS="${4:-64}"
OUT="data/p3_gpu_${DM}_b${BS}"
echo "=== 训练 d_model=$DM n_layers=$NL epochs=$EP device=cuda ==="
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
RESUME=""
LAST=$(ls -1 ${OUT}/ckpt_ep*.pt 2>/dev/null | sort -V | tail -1 || true)
if [ -n "$LAST" ]; then RESUME="--resume $LAST"; echo "续训自 $LAST"; fi
python3 -X utf8 -m mechgen.p3.train_batched \
  --cache data/p3_cache_gz_t2 --out "$OUT" \
  --d-model "$DM" --n-layers "$NL" --batch-size "$BS" --epochs "$EP" --lr 1e-3 \
  --lr-schedule cosine --device cuda --vocab-weights vocab_weights.pkl --preload \
  $RESUME
echo "=== TRAIN_DONE ==="
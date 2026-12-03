#!/usr/bin/env bash
# 节点全量候选预计算：RDKit + zstandard 在 pylibs，模型与代码在 proj。
set -uo pipefail
cd /workspace/proj
export PYTHONPATH=/workspace/pylibs:/workspace/pylibs/lib64/python3.11/site-packages:/workspace/proj
export LD_LIBRARY_PATH=/workspace/pylibs/lib:/workspace/pylibs/lib64
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/workspace/pip_tmp2
CKPT="${1:-data/p3_gpu_128_b256/ckpt_ep28.pt}"
WORKERS="${2:-32}"
OUT="${3:-data/p3_cache_full_ep28_b128p128}"
SPLIT="${4:-train}"
SEED="${5:-0}"
SAMPLE="${6:-0}"
echo "=== PRECOMPUTE split=$SPLIT sample=$SAMPLE ckpt=$CKPT workers=$WORKERS out=$OUT $(date) ==="
/usr/bin/python3 -c "import rdkit,zstandard; print('DEPS_OK',rdkit.__version__,zstandard.__version__)" || exit 2
/usr/bin/python3 -X utf8 -m mechgen.p3.precompute \
  --ckpt "$CKPT" --beam gpu --device cpu --split "$SPLIT" \
  --sample-chains "$SAMPLE" --seed "$SEED" --workers "$WORKERS" \
  --beam-width 128 --max-pool 128 --top-edits 96 --n-center 16 --top-pairs 120 \
  --out "$OUT"
echo "=== PRECOMPUTE_DONE $(date) ==="

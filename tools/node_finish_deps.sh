#!/usr/bin/env bash
set -euo pipefail
JOBS=4 bash /workspace/node_rdkit_make_v2.sh
bash /workspace/node_zstandard_v4.sh
export PYTHONPATH=/workspace/pylibs:/workspace/pylibs/lib64/python3.11/site-packages:/workspace/proj
export LD_LIBRARY_PATH=/workspace/pylibs/lib:/workspace/pylibs/lib64
/usr/bin/python3 -c "import rdkit,zstandard; print('ALL_DEPS_OK',rdkit.__version__,zstandard.__version__)"
/usr/bin/python3 /workspace/check_rdkit_encoding_ref.py \
  --reference /workspace/rdkit_encoding_ref.pkl \
  --vocab-weights /workspace/proj/vocab_weights.pkl | tee /workspace/rdkit_encoding_node.log
echo NODE_DEPS_AND_ENCODING_DONE

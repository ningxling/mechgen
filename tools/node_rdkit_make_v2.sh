#!/usr/bin/env bash
set -uo pipefail
ulimit -s unlimited 2>/dev/null || true
BD=/tmp/rdkit_build2/b
if [ ! -f "$BD/Makefile" ]; then
  echo 'RDKit configure 尚未成功，拒绝 make'
  exit 2
fi
cd "$BD"
echo "[make] $(date)"
JOBS="${JOBS:-4}"
make -j"$JOBS" > /workspace/rdkit_make_v2.log 2>&1
rc=$?
echo "make_exit=$rc"
tail -25 /workspace/rdkit_make_v2.log
if [ $rc -ne 0 ]; then echo RDKIT_MAKE_FAILED; exit $rc; fi
echo "[install] $(date)"
make install > /workspace/rdkit_install_v2.log 2>&1
rc=$?
echo "install_exit=$rc"
tail -15 /workspace/rdkit_install_v2.log
if [ $rc -ne 0 ]; then echo RDKIT_INSTALL_FAILED; exit $rc; fi
PYTHONPATH=/workspace/pylibs /usr/bin/python3 -c "import rdkit; from rdkit import Chem; print('RDKIT_IMPORT_OK', rdkit.__version__, Chem.MolToSmiles(Chem.MolFromSmiles('CCO')))"
echo RDKIT_BUILD_V2_DONE

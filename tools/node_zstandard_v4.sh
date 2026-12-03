#!/usr/bin/env bash
set -uo pipefail
if PYTHONPATH=/workspace/pylibs /usr/bin/python3 -c "import zstandard" 2>/dev/null; then
  PYTHONPATH=/workspace/pylibs /usr/bin/python3 -c "import zstandard; print('ZSTD_IMPORT_OK', zstandard.__version__)"
  exit 0
fi
mkdir -p /workspace/pip_zstd4 /workspace/pylibs
TMPDIR=/workspace/pip_zstd4 /usr/bin/python3 -m pip install \
  --no-cache-dir --no-build-isolation --target /workspace/pylibs \
  --no-binary :all: 'zstandard==0.23.0' > /workspace/zstandard_install_v4.log 2>&1
rc=$?
echo install_exit=$rc
tail -20 /workspace/zstandard_install_v4.log
if [ $rc -eq 0 ]; then
  PYTHONPATH=/workspace/pylibs /usr/bin/python3 -c "import zstandard; print('ZSTD_IMPORT_OK', zstandard.__version__)"
fi
echo ZSTD_V4_DONE

#!/usr/bin/env bash
set -uo pipefail
cd /workspace/build_rdkit
PY=/usr/bin/python3
TAG=Release_2024_09_1
URL="https://github.com/rdkit/rdkit/archive/refs/tags/${TAG}.tar.gz"
if [ ! -d "rdkit-${TAG}" ]; then
  echo "[2/4] 代理下载 rdkit..."
  ok=0
  for px in "https://ghfast.top/" "https://gh-proxy.com/" "https://mirror.ghproxy.com/" "https://ghproxy.net/" ""; do
    echo "试代理: ${px:-direct}"
    if curl -sSL -m 180 -o rdkit.tar.gz "${px}${URL}"; then
      sz=$(stat -c %s rdkit.tar.gz 2>/dev/null || echo 0)
      if [ "$sz" -gt 20000000 ]; then echo "下载成功 ${sz} 字节 via ${px:-direct}"; ok=1; break; fi
    fi
  done
  if [ "$ok" -ne 1 ]; then echo "RDKIT_DOWNLOAD_FAILED"; exit 1; fi
  tar xzf rdkit.tar.gz
fi
echo "[3/4] cmake..."
mkdir -p rdkit_build && cd rdkit_build
cmake ../rdkit-${TAG} \
  -DRDK_BUILD_PYTHON_WRAPPERS=ON -DRDK_BUILD_INCHI_SUPPORT=OFF -DRDK_BUILD_AVALON_SUPPORT=OFF \
  -DRDK_BUILD_FREETYPE_SUPPORT=OFF -DRDK_BUILD_CAIRO_SUPPORT=OFF -DRDK_BUILD_CPP_TESTS=OFF \
  -DRDK_INSTALL_INTREE=OFF -DRDK_USE_BOOST_SERIALIZATION=OFF \
  -DEIGEN3_INCLUDE_DIR=/workspace/build_rdkit/eigen-3.4.0 \
  -DPYTHON_EXECUTABLE=$PY -DPYTHON_INCLUDE_DIR=/usr/include/python3.11 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/workspace/pylibs > cmake.log 2>&1
tail -6 cmake.log
echo "[4/4] make -j32..."
make -j32 > make.log 2>&1
tail -8 make.log
make install > install.log 2>&1
tail -4 install.log
echo "=== 验证 ==="
PYTHONPATH=/workspace/pylibs $PY -c "import rdkit; from rdkit import Chem; print('rdkit', rdkit.__version__, 'OK', Chem.MolToSmiles(Chem.MolFromSmiles('CCO')))"
echo "=== RDKIT_BUILD_DONE ==="
#!/usr/bin/env bash
# loongarch64 源码构建 rdkit（节点无预编译轮子）。在 tmux 里跑：tmux new -A -s build
set -euo pipefail
cd /workspace
mkdir -p build_rdkit && cd build_rdkit
PY=/usr/bin/python3
export PYTHONPATH=/workspace/pylibs
# 1. eigen（header-only）
if [ ! -d eigen-3.4.0 ]; then
  echo "[1/4] 下载 eigen..."
  curl -sSL -m 120 -o eigen.tar.gz https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz \
    || curl -sSL -m 120 -o eigen.tar.gz https://github.com/eigen-mirror/eigen/archive/refs/tags/3.4.0.tar.gz
  tar xzf eigen.tar.gz
fi
# 2. rdkit 源码
if [ ! -d rdkit-Release_2024_09_1 ]; then
  echo "[2/4] 下载 rdkit..."
  curl -sSL -m 300 -o rdkit.tar.gz https://github.com/rdkit/rdkit/archive/refs/tags/Release_2024_09_1.tar.gz
  tar xzf rdkit.tar.gz
fi
# 3. cmake 配置
echo "[3/4] cmake 配置..."
mkdir -p rdkit_build && cd rdkit_build
cmake ../rdkit-Release_2024_09_1 \
  -DRDK_BUILD_PYTHON_WRAPPERS=ON \
  -DRDK_BUILD_INCHI_SUPPORT=OFF \
  -DRDK_BUILD_AVALON_SUPPORT=OFF \
  -DRDK_BUILD_FREETYPE_SUPPORT=OFF \
  -DRDK_BUILD_CAIRO_SUPPORT=OFF \
  -DRDK_BUILD_CPP_TESTS=OFF \
  -DRDK_INSTALL_INTREE=OFF \
  -DRDK_USE_BOOST_SERIALIZATION=OFF \
  -DEIGEN3_INCLUDE_DIR=/workspace/build_rdkit/eigen-3.4.0 \
  -DPYTHON_EXECUTABLE=$PY \
  -DPYTHON_INCLUDE_DIR=/usr/include/python3.11 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/workspace/pylibs 2>&1 | tail -25
# 4. 编译安装
echo "[4/4] 编译（-j32）..."
make -j32 2>&1 | tail -30
make install 2>&1 | tail -10
echo "=== 验证 ==="
PYTHONPATH=/workspace/pylibs $PY -c "import rdkit; from rdkit import Chem; print('rdkit', rdkit.__version__, 'OK', Chem.MolToSmiles(Chem.MolFromSmiles('CCO')))"
echo "=== RDKIT_BUILD_DONE ==="
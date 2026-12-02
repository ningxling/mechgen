#!/usr/bin/env bash
set -uo pipefail
# 在 /tmp(tmpfs RAM盘) 构建，避开 /workspace NFS 小文件慢；最终 install 到 pylibs
BD=/tmp/rdkit_build
mkdir -p $BD && cd $BD
PY=/usr/bin/python3
TAG=Release_2024_09_1
echo "[1] 拷贝源码包到 tmpfs..."
cp /workspace/build_rdkit/rdkit.tar.gz $BD/ 2>/dev/null
cp /workspace/build_rdkit/eigen.tar.gz $BD/ 2>/dev/null
echo "[2] tmpfs 解压..."
tar xzf rdkit.tar.gz
tar xzf eigen.tar.gz
echo "[3] cmake..."
mkdir -p b && cd b
cmake ../rdkit-${TAG} \
  -DRDK_BUILD_PYTHON_WRAPPERS=ON -DRDK_BUILD_INCHI_SUPPORT=OFF -DRDK_BUILD_AVALON_SUPPORT=OFF \
  -DRDK_BUILD_FREETYPE_SUPPORT=OFF -DRDK_BUILD_CAIRO_SUPPORT=OFF -DRDK_BUILD_CPP_TESTS=OFF \
  -DRDK_INSTALL_INTREE=OFF -DRDK_USE_BOOST_SERIALIZATION=OFF \
  -DEIGEN3_INCLUDE_DIR=$BD/eigen-3.4.0 \
  -DPYTHON_EXECUTABLE=$PY -DPYTHON_INCLUDE_DIR=/usr/include/python3.11 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/workspace/pylibs > cmake.log 2>&1
echo "cmake exit $?"; tail -5 cmake.log
echo "[4] make -j48..."
make -j48 > make.log 2>&1
echo "make exit $?"; tail -6 make.log
make install > install.log 2>&1
echo "install exit $?"; tail -3 install.log
echo "=== 验证 ==="
PYTHONPATH=/workspace/pylibs $PY -c "import rdkit; from rdkit import Chem; print('rdkit', rdkit.__version__, 'OK', Chem.MolToSmiles(Chem.MolFromSmiles('CCO')))"
echo "=== RDKIT_BUILD_DONE ==="
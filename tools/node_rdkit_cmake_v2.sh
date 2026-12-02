#!/usr/bin/env bash
set -uo pipefail
ulimit -s unlimited 2>/dev/null || true
BD=/tmp/rdkit_build2
TAG=Release_2024_09_1
rm -rf "$BD"
mkdir -p "$BD"
cd "$BD"
echo '[1] extract on tmpfs'
tar xzf /workspace/build_rdkit/rdkit.tar.gz
tar xzf /workspace/build_rdkit/eigen.tar.gz
echo '[2] configure with static try-compile (tmp is noexec)'
# Catch2 的 FetchContent 仍走 GitHub；仅在本次进程内重写到代理，不改全局 git 配置
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=url.https://ghfast.top/https://github.com/.insteadOf
export GIT_CONFIG_VALUE_0=https://github.com/
mkdir -p b
cd b
/usr/local/bin/cmake ../rdkit-${TAG} \
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DBoost_DIR=/workspace/boost_cmake \
  -DRDK_OPTIMIZE_POPCNT=OFF \
  -DRDK_BUILD_PYTHON_WRAPPERS=ON -DRDK_BUILD_INCHI_SUPPORT=OFF -DRDK_BUILD_AVALON_SUPPORT=OFF \
  -DRDK_BUILD_FREETYPE_SUPPORT=OFF -DRDK_BUILD_CAIRO_SUPPORT=OFF -DRDK_BUILD_CPP_TESTS=OFF \
  -DRDK_INSTALL_INTREE=OFF -DRDK_USE_BOOST_SERIALIZATION=OFF \
  -DEIGEN3_INCLUDE_DIR=$BD/eigen-3.4.0 \
  -DPYTHON_EXECUTABLE=/usr/bin/python3 -DPYTHON_INCLUDE_DIR=/usr/include/python3.11 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/workspace/pylibs \
  > /workspace/rdkit_cmake_v2.log 2>&1
rc=$?
echo "cmake_exit=$rc"
tail -35 /workspace/rdkit_cmake_v2.log
if [ $rc -eq 0 ]; then
  cp -f /workspace/rdkit_cmake_v2.log /workspace/rdkit_cmake_v2.success.log
  echo RDKIT_CMAKE_OK
else
  echo RDKIT_CMAKE_FAILED
fi
echo RDKIT_CMAKE_V2_DONE

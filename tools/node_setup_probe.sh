#!/usr/bin/env bash
echo "=== ZSTD 安装错误详情 ==="
pip install --target /workspace/pylibs zstandard -i https://mirrors.aliyun.com/pypi/simple 2>&1 | grep -iE "error|fail|gcc|python.h|no module|constraint" | head -15
echo "=== ZSTD 纯python尝试 ==="
PYTHONPATH=/workspace/pylibs python3 -c "import zstandard; print('zstd OK', zstandard.__version__)" 2>&1 | tail -2
echo "=== RDKIT 构建状态 ==="
tail -8 /workspace/build_rdkit2.log
echo "--- cmake.log ---"
tail -8 /workspace/build_rdkit/rdkit_build/cmake.log 2>/dev/null || echo "cmake.log 未生成"
echo "--- make.log ---"
tail -5 /workspace/build_rdkit/rdkit_build/make.log 2>/dev/null || echo "make.log 未生成"
echo "--- tmux ---"
tmux ls 2>/dev/null
echo "=== 编译器 ==="
which gcc g++ cc 2>/dev/null
ls /usr/include/python3.11/Python.h 2>/dev/null && echo "Python.h OK"
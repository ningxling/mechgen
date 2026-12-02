#!/usr/bin/env bash
echo "=== rdkit 源码解压? ==="
ls -d /workspace/build_rdkit/rdkit-Release_2024_09_1 2>/dev/null && echo "源码已解压" || echo "源码未解压"
ls /workspace/build_rdkit/rdkit-Release_2024_09_1/Code 2>/dev/null | head -3
echo "=== 构建进程 ==="
ps aux 2>/dev/null | grep -E "cmake|make|cc1plus|tar|node_rdkit" | grep -v grep | head -8
echo "=== build_rdkit2.log 全文 ==="
cat /workspace/build_rdkit2.log
echo "=== rdkit_build 目录 ==="
ls -la /workspace/build_rdkit/rdkit_build/ 2>/dev/null | head -8
echo "=== 测试已有.so能否加载(cffi映射问题?) ==="
PYTHONPATH=/workspace/pylibs python3 -c "import numpy; print('numpy.so OK', numpy.__version__)" 2>&1 | tail -2
echo "=== libzstd系统库 ==="
ls /usr/lib64/libzstd* /usr/lib/loongarch64-linux-gnu/libzstd* 2>/dev/null | head
#!/usr/bin/env bash
set -uo pipefail
ulimit -s unlimited 2>/dev/null || true
echo '--- cmake dependency ---'
ldd /usr/local/bin/cmake 2>/dev/null | head -25 || true
rm -rf /tmp/cmprobe
mkdir -p /tmp/cmprobe
cat > /tmp/cmprobe/CMakeLists.txt <<'EOF'
cmake_minimum_required(VERSION 3.16)
project(cmprobe LANGUAGES C CXX)
add_executable(cmprobe main.cpp)
EOF
cat > /tmp/cmprobe/main.cpp <<'EOF'
#include <iostream>
int main(){ std::cout << "compiler_ok\n"; return 0; }
EOF
cd /tmp/cmprobe
mkdir -p b && cd b
echo '--- minimal configure ---'
/usr/local/bin/cmake .. > cmake.out 2>&1
rc=$?
echo "cmake exit=$rc"
tail -25 cmake.out
if [ $rc -eq 0 ]; then
  make -j2 && ./cmprobe
fi
echo CMAKE_PROBE_DONE

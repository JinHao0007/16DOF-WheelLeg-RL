#!/usr/bin/env bash
# C++ 版自测的构建脚本（Linux / Jetson / WSL）
# 用法：
#   ./build.sh              # 用 cmake（有就优先）
#   ./build.sh --no-cmake   # 强制用 g++ 直接编
# 产物：build/can_selftest
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

if [ "${1:-}" != "--no-cmake" ] && command -v cmake >/dev/null 2>&1; then
  echo "[1/2] cmake 配置与编译..."
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build build -j
  BIN=build/can_selftest
else
  echo "[1/2] 直接用 g++ 编译..."
  BIN=build/can_selftest
  g++ -std=c++17 -O2 -Wall -Wextra -Iinclude \
      src/rs03_frame.cpp src/socketcan_transport.cpp src/dm_serial_transport.cpp \
      src/loopback_transport.cpp src/counting_transport.cpp src/selftest.cpp \
      -o "$BIN" -lpthread
fi

echo
echo "[2/2] 运行自测..."
echo
"$BIN" "$@"

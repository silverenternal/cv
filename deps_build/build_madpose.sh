#!/usr/bin/env bash
# build_madpose.sh — 在 user-space 安装 Ceres+OpenCV 之上, 编译装 MADPose。
# Run from anywhere. Idempotent.
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

MADPOSE_DIR="${MADPOSE_DIR:-$REPO_DIR/MADPose}"
DEPS_ROOT="${DEPS_ROOT:-$REPO_DIR/deps_local}"
VENV_DIR="${VENV_DIR:-$REPO_DIR/madpose_venv}"
NPROC="$(nproc)"

if [ ! -d "$MADPOSE_DIR" ]; then
    echo "ERROR: $MADPOSE_DIR not found — git clone https://github.com/MarkYu98/madpose.git first"
    exit 1
fi

# 强制 CMake 用本地 Ceres + OpenCV
export CMAKE_PREFIX_PATH="$DEPS_ROOT:${CMAKE_PREFIX_PATH:-}"
export Ceres_DIR="$DEPS_ROOT/lib/cmake/Ceres"
export OpenCV_DIR="$DEPS_ROOT/lib/cmake/opencv4"
export LD_LIBRARY_PATH="$DEPS_ROOT/lib:${LD_LIBRARY_PATH:-}"

cd "$MADPOSE_DIR"
echo "=== MADPose build env ==="
echo "  CMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH"
echo "  Ceres_DIR=$Ceres_DIR"
echo "  OpenCV_DIR=$OpenCV_DIR"
echo "  LD_LIBRARY_PATH=$LD_LIBRARY_PATH"

# build_extension 子目录
rm -rf build/
mkdir -p build && cd build
cmake "$MADPOSE_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$DEPS_ROOT" \
    -DCMAKE_PREFIX_PATH="$DEPS_ROOT" \
    -DFETCH_POSELIB=ON \
    -DPYTHON_EXECUTABLE="$(which python3)" \
    2>&1 | tail -3

echo "Building MADPose with $NPROC cores..."
cmake --build . -j"$NPROC" 2>&1 | tail -3

echo "=== MADPose .so location ==="
find "$MADPOSE_DIR" -name "madpose*.so" 2>/dev/null | head -3

# 装到 venv
"$VENV_DIR/bin/pip" install "$MADPOSE_DIR" 2>&1 | tail -3

echo "DONE: madpose installed in $VENV_DIR"

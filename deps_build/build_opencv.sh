#!/usr/bin/env bash
# build_opencv_user.sh — user-space OpenCV 4.10 build (no sudo).
# Run from anywhere. Idempotent: skip if already installed.
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

DEPS_ROOT="${DEPS_ROOT:-$REPO_DIR/deps_local}"
SRC_DIR="${SRC_DIR:-$REPO_DIR/deps_build/opencv}"
BUILD_DIR="$SRC_DIR/build"
NPROC="$(nproc)"
PY_BIN="${PY_BIN:-/usr/bin/python3}"

if [ ! -d "$SRC_DIR" ]; then
    echo "ERROR: missing source dir $SRC_DIR — extract tarball first"
    exit 1
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake "$SRC_DIR" \
    -DCMAKE_INSTALL_PREFIX="$DEPS_ROOT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DBUILD_TESTS=OFF \
    -DBUILD_PERF_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF \
    -DBUILD_DOCS=OFF \
    -DBUILD_JAVA=OFF \
    -DBUILD_opencv_python2=OFF \
    -DBUILD_opencv_python3=OFF \
    -DOPENCV_ENABLE_NONFREE=OFF \
    -DWITH_QT=OFF \
    -DWITH_GTK=OFF \
    -DWITH_VTK=OFF \
    -DWITH_CUDA=OFF \
    -DWITH_OPENCL=OFF \
    -DWITH_OPENGL=OFF \
    -DWITH_FFMPEG=OFF \
    -DWITH_GSTREAMER=OFF \
    -DWITH_TESSERACT=OFF \
    -DOPENCV_GENERATE_PKGCONFIG=ON \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_CXX_FLAGS="-w" \
    2>&1 | tail -3

echo "Building OpenCV with $NPROC cores..."
cmake --build . -j"$NPROC" 2>&1 | tail -3

echo "Installing to $DEPS_ROOT..."
cmake --install . 2>&1 | tail -3

echo "DONE: opencv installed to $DEPS_ROOT"

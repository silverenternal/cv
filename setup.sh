#!/usr/bin/env bash
# Install the CPU calibration environment, or explicitly request optional packages.
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${STEREO_VENV:-$REPO_DIR/.venv-stereo}"
VPY="$VENV_DIR/bin/python"
mode=${1:---calib}
usage() {
    echo "Usage: bash setup.sh [--calib | --verify | --torch-cpu | --torch | --fsdeps | all]"
    echo "Default: install CPU calibration packages. --verify checks the existing environment."
    echo "--torch-cpu installs CPU LAS2-S dependencies. --torch installs ROCm wheels."
    echo "--fsdeps installs optional FoundationStereo packages."
}
die() { echo "$*" >&2; exit 1; }

case "$mode" in
    -h|--help) usage; exit 0 ;;
    --calib|--verify|--torch-cpu|--torch|--fsdeps|all) ;;
    *) usage >&2; exit 2 ;;
esac

# Check distribution metadata and CPU Python APIs. Do not source custom venv hooks.
verify() {
    [[ -x "$VPY" ]] || die "Missing $VPY. Install with bash setup.sh --calib."
    OPENCV_OPENCL_RUNTIME=disabled "$VPY" - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

print(f"Python {sys.version.split()[0]} at {sys.executable}")
try:
    print(f"PyTorch distribution {version('torch')}")
except PackageNotFoundError:
    print("PyTorch is optional for calibration.")
import cv2
if cv2.__version__ != "4.10.0":
    raise SystemExit(f"Expected OpenCV contrib 4.10.0, loaded {cv2.__version__}. Check for conflicting OpenCV wheels.")
cv2.aruco.calibrateCameraCharuco
cv2.ximgproc.createDisparityWLSFilter
cv2.StereoSGBM_create
print(f"OpenCV {cv2.__version__}: ChArUco, ximgproc and SGBM available")
PY
}
if [[ $mode == --verify ]]; then verify; exit; fi

UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" ]]; then UV_BIN="$HOME/.local/bin/uv"; fi
[[ -x "$UV_BIN" ]] || die "Install uv first."
if [[ ! -x "$VPY" ]]; then
    PY_BIN="${PY_BIN:-$(command -v python3.12 || true)}"
    [[ -x "$PY_BIN" ]] || die "Install Python 3.12 or set PY_BIN."
    "$UV_BIN" venv "$VENV_DIR" --python "$PY_BIN"
fi
install=("$UV_BIN" pip install --python "$VPY")
if [[ $mode == --calib || $mode == all ]]; then
    "${install[@]}" -r "$REPO_DIR/requirements/calibration.txt"
    verify
fi
if [[ $mode == --torch || $mode == all ]]; then
    "${install[@]}" 'torch==2.10.0+rocm7.0' 'torchvision==0.25.0+rocm7.0' \
        'torchaudio==2.10.0+rocm7.0' --index-url https://download.pytorch.org/whl/rocm7.0
fi
if [[ $mode == --torch-cpu ]]; then
    "${install[@]}" 'torch==2.10.0+cpu' 'torchvision==0.25.0+cpu' --index-url https://download.pytorch.org/whl/cpu
    "${install[@]}" 'timm==1.0.30' huggingface-hub
fi
if [[ $mode == --fsdeps || $mode == all ]]; then
    "${install[@]}" scikit-image omegaconf imgaug Ninja timm albumentations scipy joblib \
        scikit-learn ruamel.yaml trimesh pyyaml imageio open3d transformations einops \
        gdown onnx onnxruntime huggingface-hub
fi

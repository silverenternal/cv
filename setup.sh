#!/usr/bin/env bash
# setup.sh — single-shot bootstrap for the shared cv env.
# Idempotent: re-run safely. Run from anywhere; venv lives in the project directory.
#
# What it does:
#   1. Verifies Python 3.12 + uv are available.
#   2. Creates the shared venv if missing.
#   3. Installs OpenCV 4.10 contrib + stereo-calib deps.
#   4. Installs PyTorch ROCm 7.0 stack (torch / torchvision / torchaudio).
#   5. Installs the rest of FoundationStereo's deps (skipping flash-attn / xformers
#      — the codebase actually uses F.scaled_dot_product_attention, not the libs).
#   6. Runs a sanity check (cv2 APIs + torch GPU visibility).
#
# Usage:
#   bash setup.sh           # full install
#   bash setup.sh --verify  # only run the sanity check (no installs)

# ---------- config ----------
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$REPO_DIR/.venv"
PY_BIN="${PY_BIN:-$(command -v python3.12 || true)}"
PYTHON_MIN="3.12"

OPENCV_VER="4.10.0.84"
TORCH_VER="2.10.0+rocm7.0"
TORCHVISION_VER="0.25.0+rocm7.0"
TORCHAUDIO_VER="2.10.0+rocm7.0"
TORCH_INDEX="https://download.pytorch.org/whl/rocm7.0"

CALIB_DEPS=(
  "opencv-contrib-python==${OPENCV_VER}"
  matplotlib loguru tqdm dataclasses-json numpy
)

FOUNDATION_DEPS=(
  scikit-image omegaconf imgaug Ninja timm albumentations
  scipy joblib scikit-learn ruamel.yaml trimesh pyyaml imageio open3d
  transformations einops gdown onnx onnxruntime huggingface-hub pycuda
)

# ---------- pretty ----------
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
log()  { echo -e "${GREEN}==>${NC} $*"; }
warn() { echo -e "${YELLOW}!!${NC}  $*"; }
die()  { echo -e "${RED}xx${NC}  $*" >&2; exit 1; }

# ---------- uv discovery ----------
UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" && -x "$HOME/.local/bin/uv" ]]; then
  UV_BIN="$HOME/.local/bin/uv"
fi
[[ -x "$UV_BIN" ]] || die "uv not found. Install: https://docs.astral.sh/uv/getting-started/installation/"

# ---------- python discovery ----------
[[ -x "$PY_BIN" ]] || die "Python 3.12 not found at $PY_BIN"
PY_VER="$("$PY_BIN" -c 'import sys;print("%d.%d"%sys.version_info[:2])')"
[[ "$PY_VER" == "$PYTHON_MIN" ]] || warn "Python is $PY_VER (expected $PYTHON_MIN). Proceeding anyway."

# ---------- venv ----------
if [[ ! -d "$VENV_DIR" ]]; then
  log "Creating venv at $VENV_DIR"
  "$UV_BIN" venv "$VENV_DIR" --python "$PY_BIN"
else
  log "Venv exists at $VENV_DIR (skipping create)"
fi

VPY="$VENV_DIR/bin/python"
VUV=("$UV_BIN" pip install --python "$VPY")

# ---------- install steps ----------
install_calib_deps() {
  log "Installing OpenCV contrib $OPENCV_VER + stereo-calib deps"
  "${VUV[@]}" "${CALIB_DEPS[@]}" || die "OpenCV install failed"
}

install_torch_rocm() {
  log "Installing PyTorch ROCm 7.0 stack — this is the slow part (~1.5 GB)"
  log "  torch $TORCH_VER / torchvision $TORCHVISION_VER / torchaudio $TORCHAUDIO_VER"
  "${VUV[@]}" \
    "torch==${TORCH_VER}" \
    "torchvision==${TORCHVISION_VER}" \
    "torchaudio==${TORCHAUDIO_VER}" \
    --index-url "$TORCH_INDEX" \
    || die "PyTorch ROCm install failed"
}

install_foundation_deps() {
  log "Installing FoundationStereo deps (skipping flash-attn/xformers — not used)"
  "${VUV[@]}" "${FOUNDATION_DEPS[@]}" || warn "Some FoundationStereo deps failed (non-fatal — calibration still works)"
}

verify() {
  log "Sanity check (sourcing activate so HIP_VISIBLE_DEVICES applies)"
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  "$VPY" - <<'PY'
import os, sys, time
print(f"python  : {sys.version.split()[0]} @ {sys.executable}")

try:
    import cv2
    print(f"cv2     : {cv2.__version__}  "
          f"charuco_calib={hasattr(cv2.aruco, 'calibrateCameraCharuco')}  "
          f"stereoCal={hasattr(cv2, 'stereoCalibrate')}  "
          f"SGBM={hasattr(cv2, 'StereoSGBM_create')}")
except Exception as e:
    print(f"cv2     : FAILED ({e})")

try:
    import torch
    print(f"torch   : {torch.__version__}  (HIP {torch.version.hip})")
    print(f"  visible : {torch.cuda.device_count()} device(s)")
    print(f"  HIP_VISIBLE_DEVICES = {os.environ.get('HIP_VISIBLE_DEVICES', '<unset>')}")
    if not torch.cuda.is_available():
        print("  device : NOT VISIBLE — try: rocm-smi --setperf high")
    else:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            mem = p.total_memory / 2**30
            # 7800 XT = 16 GB, 780M iGPU shares system RAM (>> 16 GB).
            # PyTorch names both 'AMD Radeon Graphics' — disambiguate by memory.
            label = "RX 7800 XT" if 14 < mem < 18 else f"iGPU-ish ({mem:.1f} GB)"
            print(f"  cuda:{i} : {p.name!r}  {mem:.1f} GB  [{label}]")
        # Real load test — FP32 matmul timing
        A = torch.randn(4096, 4096, device='cuda:0')
        B = torch.randn(4096, 4096, device='cuda:0')
        for _ in range(3): C = A @ B
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20): C = A @ B
        torch.cuda.synchronize()
        dt = time.time() - t0
        tflops = (20 * 4096**3 * 2) / dt / 1e12
        print(f"  perf  : 20x FP32 4096^3 matmul = {dt*1000:.1f} ms  ({tflops:.2f} TFLOP/s)")
except Exception as e:
    print(f"torch   : FAILED ({e})")
PY
}

# ---------- main ----------
case "${1:-all}" in
  --verify)
    verify
    ;;
  --calib)  install_calib_deps; verify ;;
  --torch)  install_torch_rocm; verify ;;
  --fsdeps) install_foundation_deps; verify ;;
  all|"")
    install_calib_deps
    install_torch_rocm
    install_foundation_deps
    verify
    log "Done. Activate with: source $VENV_DIR/bin/activate"
    ;;
  -h|--help)
    sed -n '2,12p' "$0"
    ;;
  *) die "Unknown arg: $1 (try --verify, --calib, --torch, --fsdeps)";;
esac

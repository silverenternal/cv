#!/usr/bin/env bash
# finish_migraphx.sh — wire MIGraphX EP into onnxruntime after pacman -S migraphx is done.
# Idempotent; safe to re-run.
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV="$REPO_DIR/.venv"
VPY="$VENV/bin/python"
CAPI="$VENV/lib/python3.12/site-packages/onnxruntime/capi"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
log()  { echo -e "${GREEN}==>${NC} $*"; }
warn() { echo -e "${YELLOW}!!${NC}  $*"; }
die()  { echo -e "${RED}xx${NC}  $*" >&2; exit 1; }

# 1. Sanity check — migraphx should be on disk after `sudo pacman -S migraphx`
log "Check system MIGraphX install"
if ! ls /opt/rocm/lib/libmigraphx_c.so* &>/dev/null; then
    die "libmigraphx_c.so not found in /opt/rocm/lib/. Did 'sudo pacman -S migraphx' finish?"
fi
ls /opt/rocm/lib/libmigraphx*.so* | head -10

# 2. Remove the temporary AMD 7.14 wheel artifacts we copied earlier
log "Clean stale AMD 7.14 libs from venv capi dir"
rm -f "$CAPI"/libmigraphx*.so*  || true
rm -rf "$VENV/migraphx_libs"   || true

# 3. Uninstall the current 1.23.2 wheel (API mismatch), install the ROCm-7.2.4-aligned build
log "Install onnxruntime-migraphx wheel aligned with ROCm 7.2.4 (Looong01 v1.23.2 build)"
echo ""
echo "  This wheel bundles libonnxruntime_providers_migraphx.so compiled against"
echo "  ROCm 7.2.4 / ORT 1.22.x — the old 'GetProvider' EP API."
echo ""

# v1.23.2 — first MIGraphX-only build for ROCm 7.2.4, manylinux_2_34 (matches Arch glibc).
# README: "Support ROCm 7.2.4 ... Remove ROCm EP because of 1.23.0 update." Uses old
# 'GetProvider' EP API which the v1.22.x libonnxruntime shipped with — ABI stable.
WHEEL_URL="https://github.com/Looong01/onnxruntime-rocm-build/releases/download/v1.23.2/onnxruntime_migraphx-1.23.2-cp312-cp312-manylinux_2_34_x86_64.whl"
wheel_dir="$(mktemp -d)"
WHEEL_TMP="$wheel_dir/${WHEEL_URL##*/}"
trap 'rm -rf -- "$wheel_dir"' EXIT
log "Downloading $WHEEL_URL"
if ! curl -fL --max-time 120 -o "$WHEEL_TMP" "$WHEEL_URL"; then
    die "Wheel download failed. Check connectivity to github.com"
fi

# Uninstall any existing onnxruntime-migraphx (might not exist if previous attempt was clean)
uv pip uninstall --python "$VPY" onnxruntime-migraphx 2>/dev/null || true
uv pip install --python "$VPY" --force-reinstall "$WHEEL_TMP"

# 4. Bake LD_LIBRARY_PATH into the venv activate so future sessions find the system libs
log "Patch venv activate to set LD_LIBRARY_PATH for MIGraphX"
ACTIVATE="$VENV/bin/activate"
if ! grep -qF "# --- MIGraphX EP support" "$ACTIVATE"; then
    cat >> "$ACTIVATE" <<'EOF'

# --- MIGraphX EP support: prepend ROCm lib dirs so libmigraphx_c.so / libamdhip64.so resolve
export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
EOF
    log "patched activate"
else
    log "activate already patched — skipping"
fi

# 5. Smoke test — load ort, register MIGraphX EP, list providers
log "Smoke test"
HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="/opt/rocm/lib:$CAPI:${LD_LIBRARY_PATH:-}" \
"$VPY" <<'PY'
import sys, os
print(f"[finish-migraphx] ort={__import__('onnxruntime').__version__}")
import onnxruntime as ort
print(f"  before register: {ort.get_available_providers()}")
ep = os.path.join(os.path.dirname(ort.__file__), 'capi', 'libonnxruntime_providers_migraphx.so')
try:
    ort.register_execution_provider_library('MIGraphXExecutionProvider', ep)
    print(f"  registered MIGraphXExecutionProvider")
except Exception as e:
    print(f"  register FAILED: {e}")
    sys.exit(1)
provs = ort.get_available_providers()
print(f"  after register:  {provs}")
if 'MIGraphXExecutionProvider' not in provs:
    print(f"  ❌ MIGraphXExecutionProvider still not in providers — something is wrong")
    sys.exit(2)
print(f"  ✅ MIGraphXExecutionProvider is registered")
PY

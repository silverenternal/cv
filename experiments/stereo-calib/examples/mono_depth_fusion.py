"""
mono_depth_fusion.py — Depth Anything V2 (mono) + SGBM (stereo) 融合 demo。

- Mono depth 是相对深度 (inverse depth),用 SGBM 已知 metric 深度对它做最小二乘缩放
- 融合策略: SGBM 有效像素优先, 无效像素用 mono depth 填补
- 显示四宫格: 左图 | SGBM depth | Mono depth | Fused depth

用法:
    python -m examples.mono_depth_fusion \\
        --onnx models/depth_anything_v2_small.onnx \\
        --input-size 384

键位:
    q / ESC : 退出
    c       : 切换色表
    s       : 保存当前帧 (results/fusion_snapshots/fusion_*.png)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_calib.camera import DEFAULT_DEVICE, video_capture
from stereo_calib.utils.load_calibration import load_stereo_calibration


HALF_W, HALF_H = 1280, 720
DEFAULT_W, DEFAULT_H = 2560, 720
INPUT_SIZE = (384, 384)  # 384 比 518 快 1.7x,质量几乎不变 (CPU 7 FPS vs 4 FPS)

COLORMAPS = [
    ("INFERNO", cv2.COLORMAP_INFERNO),
    ("JET",     cv2.COLORMAP_JET),
    ("TURBO",   cv2.COLORMAP_TURBO),
    ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
]


# ============================================================
# 模型加载
# ============================================================
def load_mono_model(path: str):
    """加载 Depth Anything V2 ONNX。优先 onnxruntime(cv2.dnn 不支持动态 shape)。"""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    return ("onnxruntime", sess, inp_name)


def run_mono(backend, model, inp_name, img_bgr, input_size=INPUT_SIZE):
    """跑一次 mono 推理,返回相对深度 (H, W) float32)。值越大=越近(inverse depth)。

    Depth Anything V2 标准化:
      - resize 到 input_size (默认 384x384)
      - 像素 / 255
      - (x - mean) / std (ImageNet mean/std)
      - HWC -> CHW, 加 batch 维
    """
    h, w = img_bgr.shape[:2]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = cv2.resize(img_bgr, input_size).astype(np.float32) / 255.0
    x = (x - mean) / std
    x = x.transpose(2, 0, 1)[None].astype(np.float32)  # NCHW
    out = model.run(None, {inp_name: x})[0]
    # 输出 shape = (1, H, W);兼容 (1, 1, H, W)
    depth = out[0]
    if depth.ndim == 3:
        depth = depth[0]
    depth = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return depth


def scale_mono_to_metric(mono_rel, sgbm_mm, valid_mask, lo_pct=10, hi_pct=90):
    """用 SGBM 已知深度对 mono depth 做 percentile-based 缩放,返回 metric (mm)。

    mono 是 inverse depth (近=大值),sgbm 是 metric (mm)。
    用 percentile 拟合: sgbm_p_lo..hi 对 mono_p_lo..hi → 解 a, b 使 mono_metric ≈ a*mono + b。
    返回 mono_metric (mm), 同尺寸。
    """
    mono_v = mono_rel[valid_mask]
    sgbm_v = sgbm_mm[valid_mask]
    if mono_v.size < 100 or sgbm_v.size < 100:
        return None
    lo_m, hi_m = np.percentile(mono_v, [lo_pct, hi_pct])
    lo_s, hi_s = np.percentile(sgbm_v, [lo_pct, hi_pct])
    if hi_m - lo_m < 1e-6:
        return None
    a = (hi_s - lo_s) / (hi_m - lo_m)
    b = lo_s - a * lo_m
    return a * mono_rel + b


# ============================================================
# 可视化
# ============================================================
def colorize(z_mm, z_min=200, z_max=5000, cmap=cv2.COLORMAP_INFERNO):
    """深度(mm) → BGR 伪彩。无效值 (>10m 或 <=0) 涂黑。"""
    z = z_mm.copy()
    invalid = ~np.isfinite(z) | (z <= 0) | (z > 10000)
    z = np.clip(z, z_min, z_max)
    z_norm = (z - z_min) / (z_max - z_min + 1e-6)
    color = cv2.applyColorMap((z_norm * 255).astype(np.uint8), cmap)
    color[invalid] = 0
    return color


# ============================================================
# 摄像头 + SGBM
# ============================================================
def open_camera(device, width=DEFAULT_W, height=DEFAULT_H, fps=30):
    cap = video_capture(device)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开 {device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(5):
        cap.read()
    actual = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        cap.get(cv2.CAP_PROP_FPS),
    )
    print(f"[INFO] {device} -> {actual[0]}x{actual[1]} @ {actual[2]:.1f} fps")
    return cap


def build_sgbm(num_disp=64, block_size=5):
    if num_disp % 16 != 0:
        num_disp = (num_disp // 16) * 16
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block_size,
        P1=8 * 3 * block_size ** 2, P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1, preFilterCap=63, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


# ============================================================
# 主循环
# ============================================================
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--onnx", default="models/depth_anything_v2_small.onnx")
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--calib", default="calib_output/stereo.yaml",
                    help="stereo 标定 yaml (用 SGBM 给 mono 做 metric 校准)")
    ap.add_argument("--scale", type=float, default=0.5,
                    help="显示缩放 (0.5 = 半屏)")
    ap.add_argument("--input-size", type=int, default=384,
                    help="mono model input square size (must be multiple of 14)")
    ap.add_argument("--num-disp", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=5)
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        print(f"[ERROR] ONNX 不存在: {onnx_path}")
        print("  wget -O models/depth_anything_v2_small.onnx \\")
        print("    https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx")
        return 1

    calib = load_stereo_calibration(args.calib)
    focal, baseline = calib.focal_px, calib.baseline_mm
    print(f"[INFO] 标定 baseline={baseline:.1f}mm focal={focal:.1f}px RMS={calib.rms_stereo:.3f}px")

    print(f"[INFO] 加载 mono 模型 {onnx_path} ({onnx_path.stat().st_size/1e6:.1f} MB) ...")
    backend, model, inp_name = load_mono_model(str(onnx_path))
    print(f"[INFO] 后端 = {backend}")

    input_size = (args.input_size, args.input_size)
    if input_size[0] % 14 != 0:
        input_size = (input_size[0] - input_size[0] % 14,) * 2
        print(f"[INFO] input_size 调整到 14 倍数: {input_size}")

    cap = open_camera(args.device)
    sgbm = build_sgbm(args.num_disp, args.block_size)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    cmap_idx = 0
    fps_t = time.time(); fps_n = 0; fps_disp = 0.0

    print("\n=== 控制键 ===")
    print("  q/ESC 退出 | c 切换色表 | s 保存")
    print()

    save_dir = Path("results/fusion_snapshots")
    save_dir.mkdir(parents=True, exist_ok=True)
    snap_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            left  = frame[:, :HALF_W]
            right = frame[:, HALF_W:]

            gray_l = clahe.apply(cv2.cvtColor(left,  cv2.COLOR_BGR2GRAY))
            gray_r = clahe.apply(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))

            # ---------- SGBM ----------
            t0 = time.time()
            disp = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
            with np.errstate(divide='ignore', invalid='ignore'):
                z_sgbm = np.where(disp > 0, focal * baseline / np.maximum(disp, 1e-3), np.nan)
            sgbm_dt = (time.time() - t0) * 1000
            sgbm_valid = (disp > 0) & np.isfinite(z_sgbm) & (z_sgbm < 10000)

            # ---------- Mono ----------
            t0 = time.time()
            mono_rel = run_mono(backend, model, inp_name, left, input_size)
            mono_dt = (time.time() - t0) * 1000
            # 用 SGBM 已知深度对 mono 做绝对尺度校准
            z_mono = scale_mono_to_metric(mono_rel, z_sgbm, sgbm_valid)

            # ---------- Fused ----------
            z_fused = z_sgbm.copy()
            mono_cov = 0.0
            if z_mono is not None:
                fill_mask = (~sgbm_valid) & np.isfinite(z_mono) & (z_mono > 0) & (z_mono < 10000)
                z_fused[fill_mask] = z_mono[fill_mask]
                fill_pixels = (~sgbm_valid).sum()
                mono_cov = 100.0 * fill_mask.sum() / max(fill_pixels, 1)

            # ---------- 可视化 ----------
            vis_l = left.copy()
            cv2.putText(vis_l, "LEFT", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            color_sgbm = colorize(z_sgbm, cmap=COLORMAPS[cmap_idx][1])
            cv2.putText(color_sgbm, "SGBM", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            color_mono = colorize(z_mono if z_mono is not None else np.zeros_like(z_sgbm),
                                  cmap=COLORMAPS[cmap_idx][1])
            cv2.putText(color_mono, "MONO", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            color_fused = colorize(z_fused, cmap=COLORMAPS[cmap_idx][1])
            cv2.putText(color_fused, "FUSED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            canvas = np.hstack([vis_l, color_sgbm, color_mono, color_fused])

            # ---------- HUD ----------
            fps_n += 1
            now = time.time()
            if now - fps_t >= 1.0:
                fps_disp = fps_n / (now - fps_t)
                fps_n = 0; fps_t = now

            sgbm_v = z_sgbm[sgbm_valid]
            mono_v = z_mono[np.isfinite(z_mono) & (z_mono > 0) & (z_mono < 10000)] if z_mono is not None else np.array([])
            med_sgbm = float(np.median(sgbm_v)) / 1000 if sgbm_v.size else 0.0
            med_mono = float(np.median(mono_v)) / 1000 if mono_v.size else 0.0
            sgbm_pct = 100.0 * sgbm_valid.sum() / disp.size

            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 75), (0, 0, 0), -1)
            hud = [
                f"FPS: {fps_disp:.1f}  |  SGBM valid: {sgbm_pct:.0f}%  |  mono fill: {mono_cov:.0f}%  |  sgbm={sgbm_dt:.0f}ms  mono={mono_dt:.0f}ms",
                f"Z median:  SGBM={med_sgbm:.2f}m  Mono={med_mono:.2f}m  |  cmap: {COLORMAPS[cmap_idx][0]}",
                "keys: [c]cmap  [s]save  [q]quit",
            ]
            for i, line in enumerate(hud):
                cv2.putText(canvas, line, (10, 22 + i * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

            h, w = canvas.shape[:2]
            canvas = cv2.resize(canvas, (int(w * args.scale), int(h * args.scale)))
            cv2.imshow("Mono Fusion: LEFT | SGBM | MONO | FUSED", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                cmap_idx = (cmap_idx + 1) % len(COLORMAPS)
            elif key == ord("s"):
                p = save_dir / f"fusion_{snap_idx:04d}.png"
                cv2.imwrite(str(p), canvas)
                print(f"[SAVE] {p}")
                snap_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

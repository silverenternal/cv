"""
pure_depth.py — 纯算法(无神经网络)的双目深度增强

问题: 当前 OpenCV SGBM 在低纹理/重复纹理区失效 → 黑色空洞
解法: Census transform + SGBM + FastGlobalSmoother + 空洞填补

对比输出四宫格:
  L (RGB) | SGBM (灰度) | Census-SGBM | Fused (Census + 后处理)

用法:
    python -m examples.pure_depth \\
        --calib calib_output/stereo.yaml

键位:
    q/ESC  退出
    c      切换色表
    w      切换 FGS 后处理
    i      切换 inpaint 空洞填补
    +/-    numDisparities
    空格/s 保存当前帧到 results/pure_depth_snapshots/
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


DEFAULT_W, DEFAULT_H = 2560, 720
HALF_W, HALF_H = 1280, 720

COLORMAPS = [
    ("INFERNO", cv2.COLORMAP_INFERNO),
    ("JET",     cv2.COLORMAP_JET),
    ("TURBO",   cv2.COLORMAP_TURBO),
    ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
]


def open_camera(device, w=DEFAULT_W, h=DEFAULT_H, fps=30):
    cap = video_capture(device)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(5):
        cap.read()
    print(f"[INFO] {device} -> {w}x{h} @ {fps} fps")
    return cap


def census_transform_3x3(gray: np.ndarray) -> np.ndarray:
    """3x3 Census transform,8 个邻居,bit-string 打包成 uint8。

    bit i = 1 if neighbor[i] > center pixel。
    返回 uint8 图像 (h, w),值范围 0-255。

    在低纹理区有稳定区分度(相对亮度排序而不是绝对值),对光照变化鲁棒。
    """
    pad = 1
    p = np.pad(gray, pad, mode='edge').astype(np.int16)
    h, w = gray.shape
    # 8 个邻居位置 (顺序不重要,只要双方一致即可)
    offsets = [
        (-1, -1), (-1, 0), (-1, +1),
        (0,  -1),          (0,  +1),
        (+1, -1), (+1, 0), (+1, +1),
    ]
    out = np.zeros((h, w), dtype=np.uint8)
    for i, (dy, dx) in enumerate(offsets):
        shifted = p[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
        bit = (shifted > p[pad:-pad, pad:-pad]).astype(np.uint8)
        out |= (bit << i)
    return out


def build_sgbm(num_disp=64, block_size=5):
    if num_disp % 16 != 0:
        num_disp = (num_disp // 16) * 16
    p1 = 8 * 3 * block_size ** 2
    p2 = 32 * 3 * block_size ** 2
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block_size,
        P1=p1, P2=p2,
        disp12MaxDiff=1, preFilterCap=63,
        uniquenessRatio=8,            # 略降容忍度,多保留一些匹配
        speckleWindowSize=100, speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def fast_global_smoother(disp: np.ndarray, left_rgb: np.ndarray, lmbda=8000.0, sigma_color=25.0, num_iter=3):
    """FastGlobalSmootherFilter: Min 2014 TIP,O(1) 边缘保持平滑。

    跟 WLS 比:FGS 基于 domain transform filter,边缘保持性更好,无 halo。
    输入 disp 单位是 px(float32),输出经过平滑的同尺度视差。
    """
    # guide 需要 uint8, 1 或 3 通道
    if left_rgb.dtype != np.uint8:
        left_rgb = np.clip(left_rgb, 0, 255).astype(np.uint8)
    if left_rgb.ndim == 2:
        left_rgb = cv2.cvtColor(left_rgb, cv2.COLOR_GRAY2BGR)
    fgs = cv2.ximgproc.createFastGlobalSmootherFilter(
        guide=left_rgb, lambda_=lmbda, sigma_color=sigma_color, num_iter=num_iter
    )
    return fgs.filter(disp)


def weighted_median_disp(disp: np.ndarray, left_rgb: np.ndarray, radius=3, sigma=25.0):
    """weightedMedianFilter (cv2.ximgproc): 用 RGB 引导做加权中值,填小空洞 + 边缘保持。

    输入输出都是 float32 视差图。
    """
    if left_rgb.dtype != np.uint8:
        left_rgb = np.clip(left_rgb, 0, 255).astype(np.uint8)
    if left_rgb.ndim == 2:
        left_rgb = cv2.cvtColor(left_rgb, cv2.COLOR_GRAY2BGR)
    # weightedMedianFilter(joint, src, r) → dst
    # joint 是 guide,src 是要过滤的图
    # 注意: src 必须是 float32 或 uint8
    return cv2.ximgproc.weightedMedianFilter(left_rgb, disp, r=radius, sigma=sigma)


def fill_holes_inpaint(disp: np.ndarray, mask_invalid: np.ndarray) -> np.ndarray:
    """用 cv2.inpaint (Telea / Navier-Stokes) 填补视差空洞。

    disp 单位是 float32,但 cv2.inpaint 要 uint8 mask + uint8 输入。
    把无效区域 mask 出来,只对"在 mask 内"的像素做 inpaint,值仍是 float32。
    """
    # 把 disp 归一化到 uint8
    d_valid = disp[mask_invalid == 0]
    if d_valid.size < 10:
        return disp
    p_lo, p_hi = np.percentile(d_valid, [1, 99])
    d_norm = np.clip((disp - p_lo) / (p_hi - p_lo + 1e-6), 0, 1)
    d_u8 = (d_norm * 255).astype(np.uint8)
    mask_u8 = (mask_invalid * 255).astype(np.uint8)
    # cv2.inpaint 需要 1-像素半径邻域内有效才能填补
    inpainted = cv2.inpaint(d_u8, mask_u8, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    # 反归一化回 float32
    return inpainted.astype(np.float32) / 255.0 * (p_hi - p_lo) + p_lo


def colorize(z_mm: np.ndarray, z_min=200, z_max=5000, cmap_id=cv2.COLORMAP_INFERNO):
    """深度(mm) → BGR 伪彩。无效值 (>10m) 涂黑。"""
    z = z_mm.copy()
    invalid = ~np.isfinite(z) | (z <= 0) | (z > 10000)
    z = np.clip(z, z_min, z_max)
    z_norm = (z - z_min) / (z_max - z_min + 1e-6)
    color = cv2.applyColorMap((z_norm * 255).astype(np.uint8), cmap_id)
    color[invalid] = 0
    return color


def compute_z_mm(disp: np.ndarray, focal_px: float, baseline_mm: float) -> np.ndarray:
    """disp (px) → Z (mm)。"""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(disp > 0, focal_px * baseline_mm / np.maximum(disp, 1e-3), np.nan)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--calib", default="calib_output/stereo.yaml")
    ap.add_argument("--scale", type=float, default=0.4,
                    help="显示缩放 (4 宫格总宽 5120)")
    ap.add_argument("--num-disp", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=5)
    ap.add_argument("--no-fgs", action="store_true", help="关闭 FGS 后处理")
    ap.add_argument("--no-inpaint", action="store_true", help="关闭空洞填补")
    args = ap.parse_args()

    calib = load_stereo_calibration(args.calib)
    focal, baseline = calib.focal_px, calib.baseline_mm
    print(f"[INFO] 标定 baseline={baseline:.1f}mm focal={focal:.1f}px RMS={calib.rms_stereo:.3f}px")

    cap = open_camera(args.device)
    sgbm = build_sgbm(args.num_disp, args.block_size)

    use_fgs = not args.no_fgs
    use_inpaint = not args.no_inpaint
    cmap_idx = 0

    print("\n=== 控制键 ===")
    print("  q/ESC 退出")
    print("  c     切换色表")
    print("  w     切换 FGS 后处理")
    print("  i     切换 inpaint 填补")
    print("  +/-   numDisp")
    print()

    fps_t = time.time(); fps_n = 0; fps_disp = 0.0
    num_disp = args.num_disp

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            left  = frame[:, :HALF_W]
            right = frame[:, HALF_W:]
            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

            # ---------- 1) 灰度 SGBM (基线) ----------
            t0 = time.time()
            disp_gray = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
            t_sgbm_gray = (time.time() - t0) * 1000

            # ---------- 2) Census transform + SGBM ----------
            t0 = time.time()
            census_l = census_transform_3x3(gray_l)
            census_r = census_transform_3x3(gray_r)
            disp_census = sgbm.compute(census_l, census_r).astype(np.float32) / 16.0
            t_census = (time.time() - t0) * 1000

            # ---------- 3) 后处理: FGS + weightedMedian + inpaint ----------
            t0 = time.time()
            disp_fused = disp_census.copy()
            if use_fgs:
                disp_fused = fast_global_smoother(disp_fused, left)
            if use_inpaint:
                invalid_mask = (disp_fused <= 0) | ~np.isfinite(disp_fused)
                # 先用 weighted median 填小洞
                disp_filled = weighted_median_disp(disp_fused.copy(), left, radius=3, sigma=25)
                # 再用 inpaint 填大洞
                disp_filled = fill_holes_inpaint(disp_filled, invalid_mask)
                disp_fused = disp_filled
            t_post = (time.time() - t0) * 1000

            # ---------- 深度 mm ----------
            z_gray = compute_z_mm(disp_gray, focal, baseline)
            z_census = compute_z_mm(disp_census, focal, baseline)
            z_fused = compute_z_mm(disp_fused, focal, baseline)

            # ---------- 可视化 ----------
            cmap_name, cmap_id = COLORMAPS[cmap_idx]
            vis_l = left.copy()
            cv2.putText(vis_l, "LEFT", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            color_gray = colorize(z_gray, cmap_id=cmap_id)
            cv2.putText(color_gray, "SGBM", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            color_census = colorize(z_census, cmap_id=cmap_id)
            cv2.putText(color_census, "CENSUS-SGBM", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            color_fused = colorize(z_fused, cmap_id=cmap_id)
            cv2.putText(color_fused, f"FUSED {'+FGS' if use_fgs else ''} {'+INP' if use_inpaint else ''}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            canvas = np.hstack([vis_l, color_gray, color_census, color_fused])

            # ---------- HUD ----------
            fps_n += 1
            now = time.time()
            if now - fps_t >= 1.0:
                fps_disp = fps_n / (now - fps_t)
                fps_n = 0; fps_t = now

            valid_g = (disp_gray > 0).sum() / disp_gray.size * 100
            valid_c = (disp_census > 0).sum() / disp_census.size * 100
            valid_f = (disp_fused > 0).sum() / disp_fused.size * 100

            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 95), (0, 0, 0), -1)
            hud = [
                f"FPS: {fps_disp:.1f}  |  SGBM={t_sgbm_gray:.0f}ms  Census={t_census:.0f}ms  Post={t_post:.0f}ms  |  cmap: {cmap_name}",
                f"valid: SGBM={valid_g:.0f}%  Census={valid_c:.0f}%  Fused={valid_f:.0f}%  |  FGS={use_fgs}  Inpaint={use_inpaint}",
                f"keys: [c]cmap  [w]fgs  [i]inpaint  [+/-]disp  [q]quit",
            ]
            for i, line in enumerate(hud):
                cv2.putText(canvas, line, (10, 22 + i * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

            # 缩放
            h, w = canvas.shape[:2]
            canvas = cv2.resize(canvas, (int(w * args.scale), int(h * args.scale)))
            cv2.imshow("Pure Depth: L | SGBM | Census-SGBM | Fused", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                cmap_idx = (cmap_idx + 1) % len(COLORMAPS)
            elif key == ord("w"):
                use_fgs = not use_fgs
                print(f"[TOGGLE] FGS = {use_fgs}")
            elif key == ord("i"):
                use_inpaint = not use_inpaint
                print(f"[TOGGLE] inpaint = {use_inpaint}")
            elif key in (ord("+"), ord("=")):
                num_disp = min(num_disp + 16, 256)
                sgbm = build_sgbm(num_disp, args.block_size)
            elif key == ord("-"):
                num_disp = max(num_disp - 16, 16)
                sgbm = build_sgbm(num_disp, args.block_size)
            elif key == ord(" ") or key == ord("s"):
                save_dir = Path("results/pure_depth_snapshots")
                save_dir.mkdir(parents=True, exist_ok=True)
                fname = f"pure_depth_{int(time.time()*1000):013d}.png"
                p = save_dir / fname
                cv2.imwrite(str(p), canvas)
                print(f"[SAVE] {p} ({canvas.shape[1]}x{canvas.shape[0]})")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())

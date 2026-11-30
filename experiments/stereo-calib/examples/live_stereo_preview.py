"""
live_stereo_preview.py — 一体双目摄像头实时三宫格预览
  ┌──────────┬──────────┬──────────┐
  │   左相机  │   右相机  │  深度图  │
  │  (实时)  │  (实时)  │ (伪彩)  │
  └──────────┴──────────┴──────────┘

输入:calib_output/stereo.yaml (Q 矩阵 + 内参)
设备:/dev/video0 一体双目 (2560x720 MJPG),水平切两半 1280x720
输出:实时 OpenCV 窗口,显示左/右/伪彩深度 + 角点/标尺 + 帧率

用法:
    python -m examples.live_stereo_preview \\
        --calib calib_output/stereo.yaml

键位:
    q / ESC: 退出
    c      : 切换深度色表 (INFERNO / JET / TURBO / VIRIDIS)
    w      : 切换 WLS 滤波 (开关)
    m      : 切换 CLAHE 预处理
    +/-    : 调 numDisparities (匹配范围)
    </     : 调 blockSize
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_calib.camera import DEFAULT_DEVICE, video_capture
from stereo_calib.utils.load_calibration import load_stereo_calibration
from examples.mono_depth_fusion import (
    load_mono_model, run_mono, scale_mono_to_metric, INPUT_SIZE,
)


# ============== 参数 ==============
DEFAULT_CALIB = "calib_output/stereo.yaml"
DEFAULT_W, DEFAULT_H = 2560, 720   # 摄像头原始分辨率 (左右拼图)
HALF_W = DEFAULT_W // 2             # 1280 - 每半宽度
HALF_H = DEFAULT_H                   # 720


def open_camera(device: str, width: int, height: int, fps: int = 30) -> cv2.VideoCapture:
    cap = video_capture(device)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开 {device}")
    # 大分辨率必须走 MJPG 才能拿到 30fps (YUYV 会被锁到 5fps)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(5):  # warmup
        cap.read()
    actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
              cap.get(cv2.CAP_PROP_FPS))
    print(f"[INFO] {device} -> {actual[0]}x{actual[1]} @ {actual[2]:.1f} fps [{cap.getBackendName()}]")
    return cap


def build_sgbm(num_disp: int = 64, block_size: int = 5) -> cv2.StereoSGBM:
    """标准 SGBM。num_disp 必须是 16 的倍数。"""
    if num_disp % 16 != 0:
        num_disp = (num_disp // 16) * 16
    p1 = 8 * 3 * block_size ** 2
    p2 = 32 * 3 * block_size ** 2
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=p1,
        P2=p2,
        disp12MaxDiff=1,
        preFilterCap=63,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,   # 比 SGBM 快,精度略低,实时足够
    )


def build_wls_filter(sgbm: cv2.StereoSGBM) -> cv2.DisparityWLSFilter:
    """WLS 滤波:边缘平滑的视差图(看 binocular 参考的算法)。"""
    wls = cv2.ximgproc.createDisparityWLSFilter(matcher_left=sgbm)
    wls.setLambda(8000.0)
    wls.setSigmaColor(1.5)
    return wls


def colorize_depth(z_mm: np.ndarray, z_min_mm: float = 200, z_max_mm: float = 5000) -> np.ndarray:
    """深度(mm) → BGR 伪彩。无效值 (>10m) 涂黑。"""
    z = z_mm.copy()
    invalid = (z > 10000) | np.isnan(z) | (z <= 0)
    z = np.clip(z, z_min_mm, z_max_mm)
    z_norm = (z - z_min_mm) / (z_max_mm - z_min_mm + 1e-6)
    z_uint8 = (z_norm * 255).astype(np.uint8)
    color = cv2.applyColorMap(z_uint8, cv2.COLORMAP_INFERNO)
    color[invalid] = 0
    return color


def compute_depth_mm(disp: np.ndarray, focal_px: float, baseline_mm: float) -> np.ndarray:
    """Z = f * B / d   (单位 mm)。disp 单位是像素。"""
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (focal_px * baseline_mm) / np.where(disp > 0, disp, np.nan)
    return z


def put_hud(img, lines, org=(10, 30), color=(0, 255, 255), scale=0.55, thick=1):
    """简单多行 HUD。"""
    for i, line in enumerate(lines):
        cv2.putText(img, line, (org[0], org[1] + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--calib", default=DEFAULT_CALIB, help="立体标定 YAML/JSON")
    ap.add_argument("--device", default=DEFAULT_DEVICE, help="摄像头设备路径")
    ap.add_argument("--scale", type=float, default=0.4,
                    help="显示缩放 (0.4 = 默认,3×1280*0.4=1536×288;1.0 = 全屏 3840×720)")
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--no-wls", action="store_true")
    ap.add_argument("--mono-onnx", default="models/depth_anything_v2_small.onnx",
                    help="Depth Anything V2 ONNX 路径;不存在时 mono 不可用")
    ap.add_argument("--mono-input-size", type=int, default=INPUT_SIZE[0])
    args = ap.parse_args()

    # 加载标定
    calib = load_stereo_calibration(args.calib)
    Q = calib.Q
    focal_px = calib.focal_px
    baseline_mm = calib.baseline_mm
    print(f"[INFO] 标定: baseline={baseline_mm:.1f}mm  focal={focal_px:.1f}px  "
          f"RMS={calib.rms_stereo:.3f}px  image_size={calib.image_size}")
    # Q 矩阵给出 f*Tx = -1/Q[3,2], 反推 Tx (m)
    Tx_m = -1.0 / Q[3, 2]
    print(f"[INFO] Q 推 Tx = {Tx_m*1000:.1f} mm  (与 calib.baseline_mm 一致性检查)")

    cap = open_camera(args.device, DEFAULT_W, DEFAULT_H)

    use_clahe = not args.no_clahe
    use_wls = not args.no_wls
    num_disp = 64
    block_size = 5
    sgbm = build_sgbm(num_disp, block_size)
    sgbm_right = cv2.ximgproc.createRightMatcher(sgbm) if use_wls else None
    wls = build_wls_filter(sgbm) if use_wls else None

    COLORMAPS = [
        ("INFERNO", cv2.COLORMAP_INFERNO),
        ("JET",     cv2.COLORMAP_JET),
        ("TURBO",   cv2.COLORMAP_TURBO),
        ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
    ]
    cmap_idx = 0

    print("\n=== 控制键 ===")
    print("  q/ESC  退出")
    print("  c      切换色表")
    print("  w      切换 WLS 滤波")
    print("  m      切换 CLAHE")
    print("  d      切换 mono prior (Depth Anything V2)")
    print("  +/-    numDisparities (匹配范围)")
    print("  </>    blockSize (匹配块大小)")
    print()

    # CLAHE 实例
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # Mono prior (Depth Anything V2)
    mono_backend = mono_model = mono_inp = None
    mono_path = Path(args.mono_onnx)
    mono_input_size = (args.mono_input_size, args.mono_input_size)
    if mono_input_size[0] % 14 != 0:
        mono_input_size = (mono_input_size[0] - mono_input_size[0] % 14,) * 2
    if mono_path.exists():
        try:
            mono_backend, mono_model, mono_inp = load_mono_model(str(mono_path))
            print(f"[INFO] Mono model loaded: {mono_path.name} ({mono_path.stat().st_size/1e6:.1f} MB, backend={mono_backend})")
        except Exception as e:
            print(f"[WARN] Mono 模型加载失败: {e}")
    else:
        print(f"[WARN] Mono ONNX 不存在: {mono_path}  (按 d 切换不会生效)")
    use_mono = False  # 默认关,按 d 切换
    mono_t_avg = 0.0
    mono_n = 0

    # FPS 统计
    fps_t = time.time()
    fps_n = 0
    fps_display = 0.0

    try:
        while True:
            ok, frame_full = cap.read()
            if not ok:
                print("[WARN] 读帧失败")
                time.sleep(0.05)
                continue

            # 切两半
            left = frame_full[:, :HALF_W]
            right = frame_full[:, HALF_W:]

            # 预处理 (CLAHE 增强对比度,提升 SGBM 在低纹理区匹配)
            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            if use_clahe:
                gray_l = clahe.apply(gray_l)
                gray_r = clahe.apply(gray_r)

            # SGBM 匹配
            if use_wls:
                disp_l = sgbm.compute(gray_l, gray_r)
                disp_r = sgbm_right.compute(gray_r, gray_l)
                disp = wls.filter(disp_l, left, disparity_map_right=disp_r) / 16.0
            else:
                disp = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0

            # 深度 (mm)
            z_mm = compute_depth_mm(disp, focal_px, baseline_mm)
            valid_d = disp > 0
            mono_cov_pct = 0.0

            # Mono prior fusion (toggle)
            if use_mono and mono_model is not None:
                _t0 = time.time()
                mono_rel = run_mono(mono_backend, mono_model, mono_inp, left, mono_input_size)
                _dt = time.time() - _t0
                mono_t_avg = (mono_t_avg * mono_n + _dt) / (mono_n + 1)
                mono_n += 1
                z_mono = scale_mono_to_metric(mono_rel, z_mm, valid_d)
                if z_mono is not None:
                    hole = ~valid_d & np.isfinite(z_mono) & (z_mono > 0) & (z_mono < 10000)
                    mono_cov_pct = 100.0 * hole.sum() / max((~valid_d).sum(), 1)
                    z_mm[hole] = z_mono[hole]
                    valid_d = valid_d | hole  # fused 现在这些像素也有效

            # 伪彩
            cmap_name, cmap_id = COLORMAPS[cmap_idx]
            z_vis = np.clip(z_mm, 200, 5000)
            z_norm = (z_vis - 200) / (5000 - 200)
            z_norm[~np.isfinite(z_norm)] = 0
            z_uint8 = (np.clip(z_norm, 0, 1) * 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(z_uint8, cmap_id)
            depth_color[(z_mm > 10000) | (z_mm <= 0)] = 0

            # 给左/右/深度加文字标识
            left_hud = left.copy()
            right_hud = right.copy()
            cv2.putText(left_hud,  "LEFT",  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(right_hud, "RIGHT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(depth_color, f"DEPTH ({cmap_name})" + (f" +mono" if use_mono else ""), (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            # 拼三宫格 (左/右/深度)
            canvas = np.hstack([left_hud, right_hud, depth_color])

            # 顶部 HUD 全局信息
            fps_n += 1
            now = time.time()
            if now - fps_t >= 1.0:
                fps_display = fps_n / (now - fps_t)
                fps_n = 0
                fps_t = now

            valid_d = disp[disp > 0]
            valid_pct = 100 * valid_d.size / disp.size
            z_valid = z_mm[(z_mm > 0) & (z_mm < 10000)]
            z_med = float(np.median(z_valid)) if z_valid.size else 0.0
            z_min = float(z_valid.min()) if z_valid.size else 0.0
            z_max = float(z_valid.max()) if z_valid.size else 0.0

            mono_line = (f"  mono=ON  filled={mono_cov_pct:.0f}%  mono~{1.0/mono_t_avg:.1f}fps"
                         if use_mono and mono_model is not None else
                         (f"  mono=ON (no model)" if use_mono else "  mono=OFF"))

            hud_lines = [
                f"FPS: {fps_display:.1f}  |  baseline={baseline_mm:.1f}mm  focal={focal_px:.1f}px  "
                f"RMS={calib.rms_stereo:.2f}px",
                f"valid disp: {valid_pct:.0f}%  |  Z range: {z_min/1000:.2f}-{z_max/1000:.2f}m  "
                f"median={z_med/1000:.2f}m" + mono_line,
                f"num_disp={num_disp}  block={block_size}  CLAHE={use_clahe}  WLS={use_wls}  cmap={cmap_name}",
                f"keys: [c]map  [w]wls  [m]clahe  [d]mono  [+/-]disp  [</>]block  [q]quit",
            ]
            # 把 HUD 画在 depth_color 顶上一条黑色条带上 (不影响左/右)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 95), (0, 0, 0), -1)
            for i, line in enumerate(hud_lines):
                cv2.putText(canvas, line, (10, 22 + i * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

            # 缩放 (按命令行 scale;如果屏幕不够大,再额外自动 fit)
            h, w = canvas.shape[:2]
            target_w = int(w * args.scale)
            target_h = int(h * args.scale)
            # 自动 fit 到屏幕 (留 80px 边距)
            screen_w, screen_h = 1920, 1080  # 保守默认
            try:
                import subprocess
                out = subprocess.check_output(["xdotool", "getactivewindow", "getwindowgeometry", "--shell"],
                                               stderr=subprocess.DEVNULL).decode()
                m = re.search(r"WIDTH=(\d+)", out)
                if m: screen_w = int(m.group(1))
                m = re.search(r"HEIGHT=(\d+)", out)
                if m: screen_h = int(m.group(1))
            except Exception:
                pass
            # 如果按 scale 后还比屏幕大,再等比缩小
            if target_w > screen_w - 80 or target_h > screen_h - 100:
                fit = min((screen_w - 80) / target_w, (screen_h - 100) / target_h, 1.0)
                target_w = int(target_w * fit)
                target_h = int(target_h * fit)
            canvas = cv2.resize(canvas, (target_w, target_h))

            cv2.imshow("Stereo Live: LEFT | RIGHT | DEPTH", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                cmap_idx = (cmap_idx + 1) % len(COLORMAPS)
                print(f"[TOGGLE] colormap -> {COLORMAPS[cmap_idx][0]}")
            elif key == ord("w"):
                use_wls = not use_wls
                if use_wls and wls is None:
                    wls = build_wls_filter(sgbm)
                    sgbm_right = cv2.ximgproc.createRightMatcher(sgbm)
                print(f"[TOGGLE] WLS = {use_wls}")
            elif key == ord("m"):
                use_clahe = not use_clahe
                print(f"[TOGGLE] CLAHE = {use_clahe}")
            elif key == ord("d"):
                if mono_model is None:
                    print("[WARN] Mono 模型未加载,无法启用")
                else:
                    use_mono = not use_mono
                    print(f"[TOGGLE] mono prior = {use_mono}")
            elif key in (ord("+"), ord("=")):
                num_disp = min(num_disp + 16, 256)
                sgbm = build_sgbm(num_disp, block_size)
                if use_wls:
                    sgbm_right = cv2.ximgproc.createRightMatcher(sgbm)
                    wls = build_wls_filter(sgbm)
                print(f"[ADJ] num_disp = {num_disp}")
            elif key == ord("-"):
                num_disp = max(num_disp - 16, 16)
                sgbm = build_sgbm(num_disp, block_size)
                if use_wls:
                    sgbm_right = cv2.ximgproc.createRightMatcher(sgbm)
                    wls = build_wls_filter(sgbm)
                print(f"[ADJ] num_disp = {num_disp}")
            elif key == ord("<") or key == ord(","):
                block_size = max(block_size - 1, 3)
                sgbm = build_sgbm(num_disp, block_size)
                if use_wls:
                    sgbm_right = cv2.ximgproc.createRightMatcher(sgbm)
                    wls = build_wls_filter(sgbm)
                print(f"[ADJ] block_size = {block_size}")
            elif key == ord(">") or key == ord("."):
                block_size = min(block_size + 1, 11)
                sgbm = build_sgbm(num_disp, block_size)
                if use_wls:
                    sgbm_right = cv2.ximgproc.createRightMatcher(sgbm)
                    wls = build_wls_filter(sgbm)
                print(f"[ADJ] block_size = {block_size}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[DONE]")


if __name__ == "__main__":
    sys.exit(main())

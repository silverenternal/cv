"""
capture_stereo.py — 一体双目摄像头标定板采集程序(修复版)

用法:
    python -m examples.capture_stereo \\
        --device /dev/video0 \\
        --out ./dataset

按 S: 保存当前帧(只在左右都检测到 >= 12 个 ChArUco 角点时保存)
按 q/ESC: 退出
按 a: 切换自动保存模式(角点 >= 12 时每隔 2 秒自动存一帧)

修复: 之前版本 '画面检测 40+ 但保存 0' 的 bug
- CharucoDetector 用全局 detector 实例(不是每帧重建)
- detectBoard 返回 (charuco_corners, charuco_ids),corners 数量 = ids 数量
- 保存时严格用返回的 charuco_corners,不用 ids 数量做判断
- 加了帧间 cooldown 防重复拍同一帧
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
from stereo_calib.charuco import CharucoBoard, CharucoBoardData
from stereo_calib.charuco import CharucoConfig as C


DEFAULT_W, DEFAULT_H = 2560, 720  # 一体双目原始
HALF_W, HALF_H = 1280, 720
MIN_CORNERS = 12  # 左右都至少有 N 个 ChArUco 角点才允许保存
AUTO_COOLDOWN_SEC = 2.0  # 自动保存模式下的帧间最小间隔


def open_camera(device: str, width: int, height: int, fps: int = 30) -> cv2.VideoCapture:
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


def detect_charuco(detector: cv2.aruco.CharucoDetector, gray: np.ndarray):
    """
    调 CharucoDetector.detectBoard。
    修复 bug: 之前用 interpolateCornersCharuco 返回 retval=corners总数,但保存时用错变量名导致 0。
    返回 (charuco_corners, charuco_ids),两者必须同长度。
    cv2 4.10 CharucoDetector.detectBoard 返回 4 个值 (charucoCorners, charucoIds, markerCorners, markerIds)
    """
    charuco_corners, charuco_ids, _marker_corners, _marker_ids = detector.detectBoard(gray)
    if charuco_corners is None or charuco_ids is None:
        return np.empty((0, 1, 2), dtype=np.float32), np.empty((0, 1), dtype=np.int32)
    return charuco_corners, charuco_ids


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--out", default="dataset",
                    help="输出根目录,会在其下建 left/ right/ 子目录")
    ap.add_argument("--width", type=int, default=DEFAULT_W)
    ap.add_argument("--height", type=int, default=DEFAULT_H)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--min-corners", type=int, default=MIN_CORNERS,
                    help="左右最少 ChArUco 角点才允许保存")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    left_dir = out_dir / "left"
    right_dir = out_dir / "right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    # 构建 ChArUco board (跟 calibration 共享同一份配置)
    board = CharucoBoard(charuco_data=CharucoBoardData(
        aruco_dict=C.ARUCO_DICT,
        squares_vertically=C.SQUARES_VERTICALLY,
        squares_horizontally=C.SQUARES_HORIZONTALLY,
        square_length=C.SQUARE_LENGTH,
        marker_length=C.MARKER_LENGTH,
    ))
    charuco_det = cv2.aruco.CharucoDetector(board.board)
    aruco_det = cv2.aruco.ArucoDetector(board.aruco_dict, cv2.aruco.DetectorParameters())

    cap = open_camera(args.device, args.width, args.height, args.fps)

    print(f"\n[INFO] 输出: {out_dir}")
    print(f"[INFO] ChArUco 板: {C.SQUARES_HORIZONTALLY}x{C.SQUARES_VERTICALLY}  "
          f"square={C.SQUARE_LENGTH}m  marker={C.MARKER_LENGTH}m  dict=4X4_250")
    print(f"[INFO] 至少需要 {args.min_corners} 角点才允许保存")
    print("\n=== 控制 ===")
    print("  s     手动保存当前帧 (角点够才存)")
    print("  a     切换自动保存模式 (角点够时每 2 秒存一帧)")
    print("  q/ESC 退出")
    print()

    auto_mode = False
    last_save_ts = 0.0
    saved_count = 0

    try:
        while True:
            ok, frame_full = cap.read()
            if not ok:
                print("[WARN] 读帧失败")
                time.sleep(0.05)
                continue

            if frame_full.shape[:2] != (args.height, args.width) or args.width % 2:
                raise ValueError(f"Expected side-by-side {args.width}x{args.height}, got {frame_full.shape[:2][::-1]}")
            left, right = np.hsplit(frame_full, 2)
            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

            # CharucoDetector 对每张图单独检测
            cc_l, ci_l = detect_charuco(charuco_det, gray_l)
            cc_r, ci_r = detect_charuco(charuco_det, gray_r)
            n_l = 0 if ci_l is None else len(ci_l)
            n_r = 0 if ci_r is None else len(ci_r)

            # 画 ChArUco 角点到预览上 (跟 calibration 一致)
            vis_l = left.copy()
            vis_r = right.copy()
            if n_l > 0:
                cv2.aruco.drawDetectedCornersCharuco(vis_l, cc_l, ci_l, (0, 255, 0))
            if n_r > 0:
                cv2.aruco.drawDetectedCornersCharuco(vis_r, cc_r, ci_r, (0, 255, 0))

            # HUD
            color_l = (0, 255, 0) if n_l >= args.min_corners else (0, 0, 255)
            color_r = (0, 255, 0) if n_r >= args.min_corners else (0, 0, 255)
            cv2.putText(vis_l, f"L corners: {n_l}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_l, 2)
            cv2.putText(vis_r, f"R corners: {n_r}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_r, 2)
            cv2.putText(vis_l, f"Auto: {'ON' if auto_mode else 'off'}  Saved: {saved_count}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

            # 缩放后并排
            canvas = np.hstack([vis_l, vis_r])
            canvas = cv2.resize(canvas, (canvas.shape[1] // 2, canvas.shape[0] // 2))
            cv2.imshow("Stereo ChArUco Capture (S=saved, Q=quit)", canvas)

            key = cv2.waitKey(1) & 0xFF
            do_save = False
            if key in (ord('q'), 27):
                break
            elif key == ord('s'):
                do_save = True
            elif key == ord('a'):
                auto_mode = not auto_mode
                print(f"[TOGGLE] auto-save = {auto_mode}")

            if auto_mode and (n_l >= args.min_corners and n_r >= args.min_corners):
                if time.time() - last_save_ts >= AUTO_COOLDOWN_SEC:
                    do_save = True

            if do_save and (n_l >= args.min_corners and n_r >= args.min_corners):
                ts = int(time.time() * 1000)
                name = f"frame_{ts:013d}.png"
                cv2.imwrite(str(left_dir / name), left)
                cv2.imwrite(str(right_dir / name), right)
                saved_count += 1
                last_save_ts = time.time()
                print(f"[SAVE] {name}  L={n_l}  R={n_r}  total={saved_count}")
            elif do_save:
                print(f"[SKIP] 角点不足 L={n_l} R={n_r} (need >= {args.min_corners})")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[DONE] 共保存 {saved_count} 对图 -> {out_dir}")


if __name__ == "__main__":
    sys.exit(main())

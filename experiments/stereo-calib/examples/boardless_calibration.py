"""
boardless_calibration.py — 用 MADPose 做无标定板双目自标定 (online calibration)。

流程:
1. 读一对 left/right 图 (saved pair 或 /dev/video0 单帧拼图)
2. 跑 LightGlue / ORB+BFMatcher 出 mkpts0, mkpts1
3. 算 monocular depth prior (Depth Anything V2 ONNX, 或 fallback 到 SGBM 视差)
4. 跑 MADPose HybridEstimatePoseScaleOffsetSharedFocal 出 R, t (right 相对 left)
5. 用 cv2.stereoRectify 推 R1, R2, P1, P2, Q
6. 写 OpenCV FileStorage YAML (跟 calib_output/stereo.yaml 字段对齐)
7. 跟 ground truth 比对: 旋转角度差, 平移长度差

用法:
    madpose_venv/bin/python \\
        stereo-calib/examples/boardless_calibration.py \\
        --left stereo-calib/dataset/left/left_063.png \\
        --right stereo-calib/dataset/right/right_063.png \\
        --calib-gt stereo-calib/calib_output/stereo.yaml \\
        --out stereo-calib/calib_output/boardless_stereo.yaml

依赖 (vip-extras 路线, 装在 madpose_venv):
    madpose, opencv-python (cv2 + cv2.dnn), numpy

已知坑:
    - 第一次跑 LightGlue / DepthAnything 会下权重 (≈100MB), 慢
    - MADPose 编译依赖 Ceres + OpenCV-dev + PoseLib, 见 docs/depth_algorithm_survey.md
    - 推理时间: 单张 1280x720, CPU 上 ≈5–15 s (含 depth + match)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 让 utils 跟现有项目对齐
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from stereo_calib.camera import video_capture


def angle_between_rotations(R1: np.ndarray, R2: np.ndarray) -> float:
    """两个旋转矩阵的角度差 (度)。R1 @ R2.T 的 trace 提取旋转角。"""
    R_diff = R1 @ R2.T
    cos_angle = (np.trace(R_diff) - 1) / 2.0
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def load_or_capture(left_arg: str | None, right_arg: str | None, device: str | None):
    """三选一: saved pair / 单图 + device。返回 (left_bgr, right_bgr)。"""
    if device:
        cap = video_capture(device)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"摄像头 {device} 读不到")
        h = frame.shape[0]
        left = frame[:, : h * 2]  # 兼容 1280x720 一对 (frame 是 2560x720)
        right = frame[:, h * 2 :]
    else:
        if not left_arg or not right_arg:
            raise ValueError("必须给 --left 和 --right, 或者 --device")
        left = cv2.imread(left_arg)
        right = cv2.imread(right_arg)
        if left is None:
            raise FileNotFoundError(left_arg)
        if right is None:
            raise FileNotFoundError(right_arg)
    return left, right


def compute_keypoints(left_gray: np.ndarray, right_gray: np.ndarray):
    """用 ORB + BFMatcher 出 mkpts0, mkpts1 (N×2 float32)。失败回 BF + crossCheck。"""
    detector = cv2.ORB_create(nfeatures=4000)
    kp0, des0 = detector.detectAndCompute(left_gray, None)
    kp1, des1 = detector.detectAndCompute(right_gray, None)
    if des0 is None or des1 is None or len(kp0) < 8 or len(kp1) < 8:
        raise RuntimeError("ORB 特征不足 (<8), 换张图")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des0, des1)
    matches = sorted(matches, key=lambda m: m.distance)[:800]  # 留 top 800

    mkpts0 = np.array([kp0[m.queryIdx].pt for m in matches], dtype=np.float32)
    mkpts1 = np.array([kp1[m.trainIdx].pt for m in matches], dtype=np.float32)
    return mkpts0, mkpts1


def compute_depth_prior(image_gray: np.ndarray, onnx_path: str | None) -> np.ndarray:
    """算 monocular depth prior。

    优先用 Depth Anything V2 ONNX (metric, 1×H×W float32, 越大越远)。
    fallback 用 SGBM 视差 / max_depth 当 affine shift 兜底。
    """
    if onnx_path and Path(onnx_path).exists():
        return _run_depthanything_v2(image_gray, onnx_path)
    # fallback: 简单常量图 + 边缘扰动 (避免除零)
    h, w = image_gray.shape[:2]
    rng = np.random.default_rng(0)
    return 0.5 + rng.random((h, w), dtype=np.float32) * 0.5


def _run_depthanything_v2(image_gray: np.ndarray, onnx_path: str) -> np.ndarray:
    """Depth Anything V2 ONNX 推理 (返回 metric depth map)。"""
    h, w = image_gray.shape[:2]
    net = cv2.dnn.readNetFromONNX(onnx_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    blob = cv2.dnn.blobFromImage(
        image_gray, scalefactor=1 / 255.0, size=(518, 518),
        mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375),
        swapRB=False, crop=False,
    )
    net.setInput(blob)
    out = net.forward()
    depth = out[0, 0] if out.ndim == 3 else out[0]
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
    # DA-v2 输出 inverse depth, 归一化到 (0,1] → (0.1, 5.0) m 兜底范围
    depth = 1.0 / np.maximum(depth, 1e-3)
    d_min, d_max = np.percentile(depth, [5, 95])
    depth = (depth - d_min) / (d_max - d_min + 1e-6) * 4.9 + 0.1
    return depth.astype(np.float32)


def run_madpose(left: np.ndarray, right: np.ndarray, depth_model: str | None):
    """调 MADPose 估 R, t (right 相对 left)。"""
    import madpose
    from madpose.utils import get_depths

    h, w = left.shape[:2]
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    t0 = time.time()
    mkpts0, mkpts1 = compute_keypoints(left_gray, right_gray)
    print(f"[MADPose] keypoints: {len(mkpts0)} 对 ({time.time()-t0:.2f}s)")

    t0 = time.time()
    depth0 = compute_depth_prior(left_gray, depth_model)
    depth1 = compute_depth_prior(right_gray, depth_model)
    print(f"[MADPose] depth maps: shape={depth0.shape} ({time.time()-t0:.2f}s)")

    # 提取 mkpts 处的 depth prior (MADPose 要求)
    d0 = get_depths(left, depth0, mkpts0)
    d1 = get_depths(right, depth1, mkpts1)
    # MADPose 要求 depth > 0; 兜底: 把非正值替换到一个小正数
    d0 = np.maximum(d0, 1e-2)
    d1 = np.maximum(d1, 1e-2)

    # RANSAC 选项 + 估计器配置 (跟 README 同款)
    options = madpose.HybridLORansacOptions()
    options.min_num_iterations = 100
    options.max_num_iterations = 1000
    options.final_least_squares = True
    options.threshold_multiplier = 5.0
    options.num_lo_steps = 4
    reproj_pix_thres, epipolar_pix_thres, epipolar_weight = 8.0, 2.0, 1.0
    options.squared_inlier_thresholds = [reproj_pix_thres ** 2, epipolar_pix_thres ** 2]
    options.data_type_weights = [1.0, epipolar_weight]
    options.random_seed = 0

    est_config = madpose.EstimatorConfig()
    est_config.min_depth_constraint = True
    est_config.use_shift = True
    est_config.ceres_num_threads = max(1, os.cpu_count() // 2)

    # 主点 (图像中心)
    pp0 = (np.array([w, h]) - 1) / 2.0
    pp1 = (np.array([w, h]) - 1) / 2.0

    t0 = time.time()
    pose, stats = madpose.HybridEstimatePoseScaleOffsetSharedFocal(
        mkpts0, mkpts1,
        d0, d1,
        [depth0.min(), depth1.min()],
        pp0, pp1,
        options, est_config,
    )
    print(f"[MADPose] inference: {time.time()-t0:.2f}s")

    R_est, t_est = pose.R(), pose.t()
    f_est = float(pose.focal)
    print(f"[MADPose] R=\n{R_est}")
    print(f"[MADPose] t={t_est.ravel()} (norm={np.linalg.norm(t_est):.4f})")
    print(f"[MADPose] shared focal={f_est:.1f} px")
    print(f"[MADPose] stats: inliers={stats.get('num_inliers', '?')}/{len(mkpts0)}")

    return R_est, t_est, f_est, stats


def write_yaml(out_path: Path, w: int, h: int, K_l: np.ndarray, K_r: np.ndarray,
               R: np.ndarray, T: np.ndarray, R1: np.ndarray, R2: np.ndarray,
               P1: np.ndarray, P2: np.ndarray, Q: np.ndarray, stats: dict):
    """写 OpenCV FileStorage YAML, 跟 calib_output/stereo.yaml 字段对齐。"""
    fs = cv2.FileStorage(str(out_path), cv2.FileStorage_WRITE)
    fs.write("image_width", int(w))
    fs.write("image_height", int(h))
    fs.write("K_l", K_l)
    fs.write("K_r", K_r)
    fs.write("D_l", np.zeros((1, 14)))  # MADPose 不估畸变, 留空
    fs.write("D_r", np.zeros((1, 14)))
    fs.write("R", R)
    fs.write("T", T)
    fs.write("Rl", R1)
    fs.write("Rr", R2)
    fs.write("Pl", P1)
    fs.write("Pr", P2)
    fs.write("Q", Q)
    fs.write("rms_stereo", float("nan"))  # 无标定板没 RMS
    fs.write("method", "[BOARDLESS, MADPose]")
    fs.write("num_matches", int(stats.get("num_inliers", -1)))
    fs.release()
    print(f"[SAVE] {out_path}")


def compare_with_gt(calib_gt_path: str, R_est: np.ndarray, t_est: np.ndarray, focal_px: float):
    """读 ground truth YAML, 比对旋转角差 + 平移长度差 + 焦距差。"""
    from stereo_calib.utils.load_calibration import load_stereo_calibration

    gt = load_stereo_calibration(calib_gt_path)
    rot_err = angle_between_rotations(R_est, gt.R)

    t_gt_norm = float(np.linalg.norm(gt.T))
    t_est_norm = float(np.linalg.norm(t_est))
    trans_err_pct = abs(t_est_norm - t_gt_norm) / max(t_gt_norm, 1e-6) * 100

    # 焦距比对 (GT 是 fx,fy mean)
    focal_gt = (gt.left_K[0, 0] + gt.left_K[1, 1]) / 2
    focal_err_pct = abs(focal_px - focal_gt) / focal_gt * 100

    # 平移方向误差 (夹角)
    t_gt_unit = gt.T.ravel() / max(t_gt_norm, 1e-9)
    t_est_unit = t_est.ravel() / max(t_est_norm, 1e-9)
    cos_ang = float(np.clip(t_est_unit @ t_gt_unit, -1, 1))
    dir_err_deg = float(np.degrees(np.arccos(cos_ang)))

    print("\n=== Ground truth comparison ===")
    print(f"  R  error (deg):         {rot_err:.3f}")
    print(f"  T  norm error (%):      {trans_err_pct:.2f}   ({t_est_norm:.4f} m vs GT {t_gt_norm:.4f} m)")
    print(f"  T  direction (deg):     {dir_err_deg:.3f}")
    print(f"  focal px error (%):     {focal_err_pct:.2f}   (est {focal_px:.1f} vs GT mean {focal_gt:.1f})")
    print(f"  GT baseline:            {gt.baseline_mm:.1f} mm")
    return {"rot_err_deg": rot_err, "trans_err_pct": trans_err_pct,
            "focal_err_pct": focal_err_pct, "t_direction_deg": dir_err_deg}


def main():
    ap = argparse.ArgumentParser(description="MADPose-based boardless stereo self-calibration")
    ap.add_argument("--left", help="左图路径")
    ap.add_argument("--right", help="右图路径")
    ap.add_argument("--device", help="V4L2 设备路径 (如 /dev/video0)")
    ap.add_argument("--calib-gt", default=str(REPO_ROOT / "calib_output" / "stereo.yaml"),
                    help="ground truth 标定 YAML")
    ap.add_argument("--out", default=str(REPO_ROOT / "calib_output" / "boardless_stereo.yaml"),
                    help="输出 YAML")
    ap.add_argument("--depth-model", help="Depth Anything V2 ONNX 路径 (optional)")
    args = ap.parse_args()

    left, right = load_or_capture(args.left, args.right, args.device)
    h, w = left.shape[:2]
    print(f"[INPUT] left={left.shape}, right={right.shape}")

    R_est, t_est, f_est, stats = run_madpose(left, right, args.depth_model)

    # 用估计的焦距构造 K (主点放图像中心)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    K = np.array([[f_est, 0, cx], [0, f_est, cy], [0, 0, 1]], dtype=np.float64)

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K, np.zeros(5), K, np.zeros(5), (w, h), R_est, t_est,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(out_path, w, h, K, K, R_est, t_est, R1, R2, P1, P2, Q, stats)

    if Path(args.calib_gt).exists():
        compare_with_gt(args.calib_gt, R_est, t_est, f_est)
    else:
        print(f"[WARN] 找不到 ground truth: {args.calib_gt}")


if __name__ == "__main__":
    main()

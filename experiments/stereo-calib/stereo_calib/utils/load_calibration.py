"""
load_calibration.py — 把 results/calibration_results.json 包成 dataclass,
所有下游应用 (depth_visualization, 测距, AR 投影, 避障) 都从它拿数据,
不再二次标定。

用法:
    from stereo_calib.utils.load_calibration import load_stereo_calibration

    calib = load_stereo_calibration("results/calibration_results.json")

    # 校正图
    map1, map2 = cv2.initUndistortRectifyMap(
        calib.left_K, calib.left_dist, calib.R1, calib.P1, calib.image_size, cv2.CV_16SC2
    )
    rect_l = cv2.remap(left_img, map1, map2, cv2.INTER_LINEAR)

    # 深度/点云
    pts_3d = cv2.reprojectImageTo3D(disp, calib.Q)

    # 三角化 (给定左图 (u,v) + 右图 (u',v') 对应点 → 3D)
    X = cv2.triangulatePoints(calib.P1, calib.P2,
                              np.array([[u, v]], dtype=float).T,
                              np.array([[u2, v2]], dtype=float).T)

    # 基线 (mm)
    print(f"baseline = {calib.baseline_mm:.1f} mm")
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass
class StereoCalibration:
    """立体标定全量参数,所有下游应用都从这里取。"""
    # 左相机
    left_K: np.ndarray          # 3x3 内参
    left_dist: np.ndarray       # 1xN 畸变 (N=4/5/8/14)
    left_R: np.ndarray          # (备用) 单目标定时的旋转向量
    left_t: np.ndarray          # (备用)

    # 右相机
    right_K: np.ndarray
    right_dist: np.ndarray
    right_R: np.ndarray
    right_t: np.ndarray

    # 双目几何
    R: np.ndarray               # 3x3 右相机相对左相机的旋转
    T: np.ndarray               # 3x1 平移向量 (Tx = -baseline)
    E: np.ndarray               # 本质矩阵
    F: np.ndarray               # 基础矩阵

    # 立体校正 (用于 cv2.remap / cv2.initUndistortRectifyMap)
    R1: np.ndarray              # 3x3
    R2: np.ndarray              # 3x3
    P1: np.ndarray              # 3x4 投影矩阵
    P2: np.ndarray              # 3x4 投影矩阵

    # 视差→深度
    Q: np.ndarray               # 4x4

    # 图像尺寸 (W, H)
    image_size: Tuple[int, int]

    # 标定质量
    rms_stereo: float           # 立体标定 RMS (px), 越小越好 (< 0.4 通常合格)

    # 推导属性: 基线 (mm) 和焦距 (px)
    @property
    def baseline_mm(self) -> float:
        """基线 = ||T|| 的 x 分量绝对值 (mm)。EL 双目典型 60-120mm。"""
        # Q 矩阵约定: Q[3,2] = -1/Tx,所以 Tx = -1/Q[3,2]
        return abs(1.0 / self.Q[3, 2]) * 1000.0

    @property
    def focal_px(self) -> float:
        """校正后焦距 (像素),从 P1[0,0] 取。"""
        return float(self.P1[0, 0])


def load_stereo_calibration(path: str | Path) -> StereoCalibration:
    """统一加载立体标定。自动识别格式:

    1. **OpenCV YAML** (calib_output/stereo.yaml)  — 字段: K_l / D_l / K_r / D_r / R / T
       / Rl / Rr / Pl / Pr / Q / rms_stereo / image_width / image_height

    2. **项目 JSON** (results/calibration_results.json) — 字段名: left_camera_matrix / ...
       (calibration pipeline 输出)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到标定文件: {path}")

    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        return _load_from_opencv_yaml(path)
    elif suffix == ".json":
        return _load_from_project_json(path)
    else:
        # 试 YAML 再试 JSON
        try:
            return _load_from_opencv_yaml(path)
        except Exception:
            return _load_from_project_json(path)


def _load_from_opencv_yaml(path: Path) -> StereoCalibration:
    """读 calib_output/stereo.yaml 风格 (OpenCV FileStorage YAML)。
    用 cv2.FileStorage 保持跟 OpenCV 完全一致。
    """
    import cv2
    fs = cv2.FileStorage(str(path), cv2.FileStorage_READ)
    if not fs.isOpened():
        raise RuntimeError(f"无法打开 {path}")

    def M(name):
        node = fs.getNode(name)
        if node.empty():
            raise KeyError(f"YAML 缺字段: {name}")
        return node.mat()

    img_w = int(fs.getNode("image_width").real())
    img_h = int(fs.getNode("image_height").real())

    rms_node = fs.getNode("rms_stereo")
    rms = float(rms_node.real()) if not rms_node.empty() else float("nan")

    calib = StereoCalibration(
        left_K=M("K_l"),
        left_dist=M("D_l").reshape(1, -1),
        left_R=np.eye(3),     # YAML 通常不存单目标定的 rvec/tvec
        left_t=np.zeros((3, 1)),
        right_K=M("K_r"),
        right_dist=M("D_r").reshape(1, -1),
        right_R=np.eye(3),
        right_t=np.zeros((3, 1)),

        R=M("R"),
        T=M("T"),
        E=np.eye(3),          # YAML 没存 E/F,需要时单独算
        F=np.eye(3),

        R1=M("Rl"),
        R2=M("Rr"),
        P1=M("Pl"),
        P2=M("Pr"),

        Q=M("Q"),

        image_size=(img_w, img_h),
        rms_stereo=rms,
    )
    fs.release()
    return calib


def _load_from_project_json(path: Path) -> StereoCalibration:
    """读 results/calibration_results.json (calibration pipeline 输出)。"""
    with open(path) as f:
        d = json.load(f)

    lc = d["left_camera_calibration_data"]
    rc = d["right_camera_calibration_data"]

    return StereoCalibration(
        left_K=np.array(lc["camera_matrix"], dtype=np.float64),
        left_dist=np.array(lc["dist_coeffs"], dtype=np.float64).reshape(1, -1),
        left_R=np.array(lc["rotation_vectors"], dtype=np.float64),
        left_t=np.array(lc["translation_vectors"], dtype=np.float64),

        right_K=np.array(rc["camera_matrix"], dtype=np.float64),
        right_dist=np.array(rc["dist_coeffs"], dtype=np.float64).reshape(1, -1),
        right_R=np.array(rc["rotation_vectors"], dtype=np.float64),
        right_t=np.array(rc["translation_vectors"], dtype=np.float64),

        R=np.array(d["rot"], dtype=np.float64),
        T=np.array(d["trans"], dtype=np.float64),
        E=np.array(d["essential_matrix"], dtype=np.float64),
        F=np.array(d["fundamental_matrix"], dtype=np.float64),

        R1=np.array(d["left_camera_rectification_transform"], dtype=np.float64),
        R2=np.array(d["right_camera_rectification_transform"], dtype=np.float64),
        P1=np.array(d["projection_matrix_left"], dtype=np.float64),
        P2=np.array(d["projection_matrix_right"], dtype=np.float64),

        Q=np.array(d["perspective_transformation_matrix_Q"], dtype=np.float64),

        image_size=(int(lc["image_width"]), int(lc["image_height"])),
        rms_stereo=float(d["rms_stereo_reprojection_error"]),
    )


if __name__ == "__main__":
    # 自检: 两个格式都试
    for path in ["results/calibration_results.json", "calib_output/stereo.yaml"]:
        try:
            calib = load_stereo_calibration(path)
            print(f"\n=== {path} ===")
            print(f"图像尺寸: {calib.image_size}")
            print(f"基线: {calib.baseline_mm:.1f} mm")
            print(f"焦距: {calib.focal_px:.1f} px")
            print(f"RMS 立体标定误差: {calib.rms_stereo:.4f} px")
        except FileNotFoundError as e:
            print(f"\n跳过 {path}: {e}")
"""
depth_visualization.py — 用已有的 calibration 结果做深度可视化。

输入:
  results/calibration_results.json   (含 Q 矩阵)
  results/stereo_rectified/NN.png     (rectified 左图)
  results/disparity_map/NN.png        (16-bit PNG disparity)

输出 (默认全开,可用 --mode 关掉):
  1. matplotlib 彩色深度图 (depth_colored.png)
  2. matplotlib 3D scatter (depth_3d.png)
  3. Open3D 交互式点云窗口 (--open3d 显式开)
  4. ply 文件 (--save-ply cloud.ply,可在 MeshLab / CloudCompare 看)

用法:
    python -m examples.depth_visualization \\
        --calib results/calibration_results.json \\
        --pair-id 06 \\
        --mode all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# 复用统一加载器 (避免重复造轮子)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_calib.utils.load_calibration import load_stereo_calibration


def load_calibration(path: Path):
    """从 JSON 加载立体标定。返回 StereoCalibration dataclass,所有字段已就绪。"""
    return load_stereo_calibration(path)


def load_pair(calib_path: Path, results_root: Path, pair_id: str):
    """读 rectified 左图 + 对应 disparity map。
    项目存的 disparity 是**左相机单目 disparity**(width 与左半相同),
    而 stereo_rectified 是左右拼图 (width = 2×)。所以这里需要把 rect 切左半。
    """
    name = f"{pair_id}.png"
    rect_full = cv2.imread(str(results_root / "stereo_rectified" / name), cv2.IMREAD_COLOR)
    if rect_full is None:
        raise FileNotFoundError(f"找不到 rectified 图: {results_root}/stereo_rectified/{name}")
    h, w_full = rect_full.shape[:2]

    # disparity: 可能是 uint8 (直接像素 disparity) 或 uint16 (OpenCV 标准 16× 缩放)
    disp_raw = cv2.imread(str(results_root / "disparity_map" / name), cv2.IMREAD_UNCHANGED)
    if disp_raw is None:
        raise FileNotFoundError(f"找不到 disparity: {results_root}/disparity_map/{name}")
    if disp_raw.dtype == np.uint16:
        disp = disp_raw.astype(np.float32) / 16.0
        print(f"[INFO] disparity 是 uint16 (×16 缩放), 还原后 range = [{disp[disp>0].min():.1f}, {disp.max():.1f}] px")
    elif disp_raw.dtype == np.uint8:
        disp = disp_raw.astype(np.float32)
        print(f"[INFO] disparity 是 uint8 (直接像素), range = [{disp[disp>0].min():.1f}, {disp.max():.1f}] px")
    else:
        disp = disp_raw.astype(np.float32)
        print(f"[INFO] disparity 是 {disp_raw.dtype}, range = [{disp[disp>0].min():.1f}, {disp.max():.1f}] px")

    # disparity 宽度 == 左半宽度。rectified 是拼图,宽度 = 2×。 切左半。
    if w_full == disp.shape[1] * 2:
        rect_left = rect_full[:, :disp.shape[1]]
    elif w_full == disp.shape[1]:
        rect_left = rect_full
    else:
        rect_left = rect_full[:, :disp.shape[1]]
        print(f"[WARN] rectified ({w_full}) 和 disparity ({disp.shape[1]}) 宽度不匹配, 强切 rect")
    return rect_left, disp


def compute_points_3d(disp: np.ndarray, Q: np.ndarray, mask: np.ndarray | None = None):
    """用 Q 矩阵把 disparity → 3D (X,Y,Z)。"""
    points_3d = cv2.reprojectImageTo3D(disp, Q)
    if mask is not None:
        points_3d = points_3d[mask]
    return points_3d


def colorize_depth(z: np.ndarray, z_min: float | None = None, z_max: float | None = None) -> np.ndarray:
    """深度 → 伪彩 (近=红,远=蓝)。无效值 (>1e4) 当成无穷远涂黑。"""
    z_vis = z.copy()
    invalid = (z_vis > 1e4) | np.isnan(z_vis) | (z_vis <= 0)
    if z_min is None:
        z_min = float(np.percentile(z_vis[~invalid], 2)) if (~invalid).any() else 0.1
    if z_max is None:
        z_max = float(np.percentile(z_vis[~invalid], 98)) if (~invalid).any() else 10.0
    if z_max - z_min < 1e-6:
        z_max = z_min + 1.0
    z_norm = np.clip((z_vis - z_min) / (z_max - z_min), 0, 1)
    z_uint8 = (z_norm * 255).astype(np.uint8)
    color = cv2.applyColorMap(z_uint8, cv2.COLORMAP_JET)
    color[invalid] = 0  # 无效区域涂黑
    return color, z_min, z_max


def save_ply(path: Path, points: np.ndarray, colors_bgr: np.ndarray):
    """保存为 PLY (ASCII), 用 MeshLab / CloudCompare 可视化。"""
    colors_rgb = colors_bgr[:, ::-1]  # BGR -> RGB
    n = len(points)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with open(path, "w") as f:
        f.write(header)
        for (x, y, z), (r, g, b) in zip(points, colors_rgb):
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}\n")


def plot_with_matplotlib(points_3d: np.ndarray, color_bgr: np.ndarray, rect_bgr: np.ndarray,
                         calib: dict, pair_id: str, save_dir: Path):
    """matplotlib: 1) 彩色深度图 2) 3D scatter (downsampled)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    # 取 Z (3D 数组 shape=(h,w,3),Z 是[:, :, 2])
    Z = points_3d[:, :, 2]
    invalid = (Z > 1e4) | np.isnan(Z) | (Z <= 0)

    # 1) 彩色深度图 (用 rect 图叠 alpha 给一张更好看的)
    h, w = rect_bgr.shape[:2]
    Z_grid = Z.reshape(h, w)
    color_depth, z_min, z_max = colorize_depth(Z_grid)
    # 叠到 rectified 左图上做半透明叠加
    overlay = cv2.addWeighted(rect_bgr, 0.4, color_depth, 0.6, 0)

    fig1, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].imshow(cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Rectified Left (pair {pair_id})")
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(color_depth, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Colorized Depth  [{z_min:.2f} - {z_max:.2f} m]")
    axes[1].axis("off")
    axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Depth Overlay (40% RGB + 60% Depth)")
    axes[2].axis("off")
    fig1.suptitle(
        f"Stereo Depth Visualization  |  RMS = {calib.rms_stereo:.4f} px  |  baseline = {calib.baseline_mm:.1f} mm  |  focal = {calib.focal_px:.1f} px",
        fontsize=14,
    )
    fig1.tight_layout()
    out1 = save_dir / f"depth_colored_{pair_id}.png"
    fig1.savefig(out1, dpi=110, bbox_inches="tight")
    plt.close(fig1)
    print(f"[SAVE] {out1}")

    # 2) 3D scatter (降采样到 ~30k 点)
    invalid_flat = invalid.reshape(-1)
    pts = points_3d.reshape(-1, 3)[~invalid_flat]
    cols = color_bgr[~invalid_flat]
    if len(pts) > 30000:
        idx = np.random.choice(len(pts), 30000, replace=False)
        pts = pts[idx]
        cols = cols[idx]

    fig2 = plt.figure(figsize=(10, 8))
    ax = fig2.add_subplot(111, projection="3d")
    # 翻转 Y/Z 让"前方"朝 +X (相机坐标约定: X 右, Y 下, Z 前)
    xs, ys, zs = pts[:, 0], -pts[:, 1], -pts[:, 2]
    cols_rgb = cols[:, ::-1] / 255.0
    ax.scatter(xs, ys, zs, c=cols_rgb, s=1, marker=".")
    ax.set_xlabel("X (m, right)")
    ax.set_ylabel("Y (m, down)")
    ax.set_zlabel("Z (m, forward)")
    ax.set_title(f"3D Point Cloud (pair {pair_id}, {len(pts)} pts subsampled)")
    ax.view_init(elev=-20, azim=-60)
    fig2.tight_layout()
    out2 = save_dir / f"depth_3d_{pair_id}.png"
    fig2.savefig(out2, dpi=110, bbox_inches="tight")
    plt.close(fig2)
    print(f"[SAVE] {out2}")


def plot_with_open3d(points_3d: np.ndarray, color_bgr: np.ndarray, invalid_mask: np.ndarray):
    """Open3D 交互式点云窗口。"""
    import open3d as o3d

    pts = points_3d[~invalid_mask]
    cols = color_bgr[~invalid_mask][:, ::-1] / 255.0  # BGR -> RGB float

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)

    # 计算法向 (用于更好看的渲染)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

    print(f"[OPEN3D] 显示点云 ({len(pts)} pts).  按 q 退出 / 鼠标拖动旋转 / 滚轮缩放")
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Stereo Point Cloud (colored, Q matrix)",
        width=1280,
        height=720,
        point_show_normal=False,
    )


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--calib", default="results/calibration_results.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--pair-id", default="06",
                    help="要可视化的对 ID (对应 results/{stereo_rectified,disparity_map}/<ID>.png)")
    ap.add_argument("--mode", choices=["mpl", "open3d", "ply", "all"], default="all",
                    help="mpl=matplotlib 出图; open3d=交互点云; ply=存 PLY 文件; all=全部")
    ap.add_argument("--save-dir", default="results/depth_visualization")
    ap.add_argument("--max-points", type=int, default=300_000,
                    help="点云最大点数,超过会降采样")
    args = ap.parse_args()

    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    results_root = Path(args.results).resolve()

    print(f"[INFO] 加载标定: {args.calib}")
    calib = load_calibration(Path(args.calib).resolve())
    Q = calib.Q
    print(f"[INFO] Q 矩阵:\n{Q}")
    print(f"[INFO] baseline = {calib.baseline_mm:.1f} mm, focal = {calib.focal_px:.1f} px")
    print(f"[INFO] RMS 立体标定误差 = {calib.rms_stereo:.4f} px (越小越好, < 0.4 合格)")
    print(f"[INFO] 图像尺寸 = {calib.image_size}")

    print(f"[INFO] 读 pair {args.pair_id}")
    rect_bgr, disp = load_pair(Path(args.calib).resolve(), results_root, args.pair_id)
    h, w = rect_bgr.shape[:2]
    print(f"[INFO] rectified size = {w}x{h}, disp range = [{disp[disp>0].min():.1f}, {disp.max():.1f}] px")

    # Q 用 double 才能精度高 (cv2.reprojectImageTo3D 要求)
    points_3d = cv2.reprojectImageTo3D(disp.astype(np.float32), Q)
    flat = points_3d.reshape(-1, 3)
    flat_bgr = np.repeat(rect_bgr.reshape(-1, 3), 1, axis=0)

    # mask 无效点
    Z = flat[:, 2]
    invalid = (Z > 1e4) | np.isnan(Z) | (Z <= 0) | (disp.reshape(-1) <= 0)
    valid_n = (~invalid).sum()
    print(f"[INFO] 有效 3D 点: {valid_n} / {len(flat)} ({100*valid_n/len(flat):.1f}%)")

    # 降采样 (保留的子集)
    if valid_n > args.max_points:
        valid_idx = np.where(~invalid)[0]
        sel = np.random.choice(valid_idx, args.max_points, replace=False)
        keep_mask = np.zeros(len(flat), dtype=bool)
        keep_mask[sel] = True
    else:
        keep_mask = ~invalid

    if "open3d" in args.mode or args.mode == "all":
        try:
            plot_with_open3d(flat[keep_mask], flat_bgr[keep_mask], np.zeros(keep_mask.sum(), dtype=bool))
        except Exception as e:
            print(f"[WARN] open3d 渲染失败: {e}")

    if "mpl" in args.mode or args.mode == "all":
        # plot_with_matplotlib 期望 grid (h,w,3) + 颜色 grid (h,w,3)
        flat_color = rect_bgr.reshape(-1, 3)
        plot_with_matplotlib(points_3d, flat_color, rect_bgr, calib, args.pair_id, save_dir)

    if "ply" in args.mode or args.mode == "all":
        ply_path = save_dir / f"cloud_{args.pair_id}.ply"
        save_ply(ply_path, flat[keep_mask], flat_bgr[keep_mask])
        print(f"[SAVE] {ply_path}  (用 MeshLab / CloudCompare 打开)")


if __name__ == "__main__":
    sys.exit(main())

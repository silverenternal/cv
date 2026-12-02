"""Visualize rectified metric depth from a calibration run.

Read raw_depth_map/<pair>.tiff (floating point metres) and the rectified left
image. The default mpl mode writes depth_colored_<pair>.png and depth_3d_<pair>.png.
Select ply to export a point cloud, or open3d to open an interactive window.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import cv2
import numpy as np

# 复用统一加载器 (避免重复造轮子)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_calib.utils.load_calibration import load_stereo_calibration


def load_metric_pair(results_root: Path, pair_id: str, image_size):
    """Load the raw metric TIFF and its aligned left BGR image."""
    depth_path = results_root / "raw_depth_map" / f"{pair_id}.tiff"
    color_path = results_root / "stereo_rectified" / f"{pair_id}.png"
    if not depth_path.is_file():
        raise FileNotFoundError(f"Missing metric depth TIFF: {depth_path}")
    if not color_path.is_file():
        raise FileNotFoundError(f"Missing rectified image: {color_path}")
    # OpenCV 4.10 on Windows can read Unicode paths through Python's file API.
    depth = cv2.imdecode(np.fromfile(depth_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    color = cv2.imdecode(np.fromfile(color_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if depth is None or color is None:
        raise ValueError(f"Could not decode metric depth or rectified image for pair {pair_id}.")
    width, height = image_size
    if depth.shape != (height, width) or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError("Depth TIFF must be single-channel floating point metres at calibration resolution.")
    if color.shape[:2] not in ((height, width), (height, 2 * width)):
        raise ValueError("Rectified image dimensions do not match the depth TIFF.")
    return color[:, :width], depth


def backproject_depth(depth, projection):
    """Return the rectified left camera's XYZ grid in metres, with invalid pixels NaN."""
    if projection.shape != (3, 4) or not np.isfinite(projection).all():
        raise ValueError("Invalid rectified left projection matrix P1.")
    fx, fy = projection[0, 0], projection[1, 1]
    if fx <= 0 or fy <= 0:
        raise ValueError("P1 focal lengths must be positive.")
    # OpenCV uses 10000 for missing disparity. The calibration writer maps this to zero.
    z = np.where(np.isfinite(depth) & (depth > 0) & (depth < 10000), depth, np.nan)
    h, w = z.shape
    row, col = np.ogrid[:h, :w]
    xyz = np.empty((h, w, 3), dtype=z.dtype)
    xyz[:, :, 0] = (col - projection[0, 2]) / fx * z
    xyz[:, :, 1] = (row - projection[1, 2]) / fy * z
    xyz[:, :, 2] = z
    return xyz


def colorize_depth(z: np.ndarray, z_min: float | None = None, z_max: float | None = None) -> tuple[np.ndarray, float, float]:
    """采用 JET 色图，近处蓝色、远处红色、无效区域黑色。"""
    z_vis = z.copy()
    invalid = (z_vis >= 1e4) | ~np.isfinite(z_vis) | (z_vis <= 0)
    if z_min is None:
        z_min = float(np.percentile(z_vis[~invalid], 2)) if (~invalid).any() else 0.1
    if z_max is None:
        z_max = float(np.percentile(z_vis[~invalid], 98)) if (~invalid).any() else 10.0
    if z_max - z_min < 1e-6:
        z_max = z_min + 1.0
    z_vis[invalid] = z_min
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
        "comment coordinates in metres\n"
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


def plot_with_matplotlib(points_3d: np.ndarray, rect_bgr: np.ndarray, keep: np.ndarray,
                         calib, pair_id: str, save_dir: Path):
    """matplotlib: 1) 彩色深度图 2) 3D scatter (downsampled)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color_depth, z_min, z_max = colorize_depth(points_3d[:, :, 2])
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
    if keep.size > 30_000:
        keep = np.random.default_rng(0).choice(keep, 30_000, replace=False)
    pts = points_3d.reshape(-1, 3)[keep]
    cols = rect_bgr.reshape(-1, 3)[keep]

    fig2 = plt.figure(figsize=(10, 8))
    ax = fig2.add_subplot(111, projection="3d")
    xs, ys, zs = pts.T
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


def plot_with_open3d(pts: np.ndarray, color_bgr: np.ndarray):
    """Open3D 交互式点云窗口。"""
    import open3d as o3d

    cols = color_bgr[:, ::-1] / 255.0  # BGR -> RGB float

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)

    # 计算法向 (用于更好看的渲染)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

    print(f"[OPEN3D] {len(pts)} points. Drag to rotate, scroll to zoom, press q to exit.")
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Stereo Point Cloud (metres)",
        width=1280,
        height=720,
        point_show_normal=False,
    )


def main():
    # Preserve exports when a redirected Windows console cannot encode the output path.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--calib", type=Path, help="标定文件（默认使用结果目录中的 calibration_results.json）")
    ap.add_argument("--results", default="results")
    ap.add_argument("--pair-id", default="06",
                    help="要可视化的对 ID (对应 raw_depth_map/<ID>.tiff 和 stereo_rectified/<ID>.png)")
    ap.add_argument("--mode", choices=["mpl", "open3d", "ply", "all"], default="mpl",
                    help="mpl=matplotlib 出图; open3d=交互点云; ply=存 PLY 文件; all=全部")
    ap.add_argument("--save-dir", type=Path, help="输出目录（默认在结果目录下创建 depth_visualization）")
    ap.add_argument("--max-points", type=int, default=300_000,
                    help="点云最大点数,超过会降采样")
    args = ap.parse_args()

    results_root = Path(args.results).resolve()
    save_dir = args.save_dir or results_root / "depth_visualization"

    try:
        if args.max_points < 1:
            raise ValueError("--max-points must be positive.")
        calib = load_stereo_calibration(args.calib or results_root / "calibration_results.json")
        rect_bgr, depth = load_metric_pair(results_root, args.pair_id, calib.image_size)
        points_3d = backproject_depth(depth, calib.P1)
        flat = points_3d.reshape(-1, 3)
        flat_bgr = rect_bgr.reshape(-1, 3)
        keep = np.flatnonzero(np.isfinite(flat[:, 2]))
        if not keep.size:
            raise ValueError("No valid metric depth for this pair.")
    except (FileNotFoundError, ValueError) as exc:
        ap.error(str(exc))
    print(f"[INFO] pair {args.pair_id}: {keep.size} / {len(flat)} valid points (metres)")
    if keep.size > args.max_points:
        keep = np.random.default_rng(0).choice(keep, args.max_points, replace=False)

    if args.mode in ("open3d", "all"):
        try:
            plot_with_open3d(flat[keep], flat_bgr[keep])
        except Exception as e:
            print(f"[WARN] Open3D rendering failed: {e}")

    if args.mode in ("mpl", "ply", "all"):
        save_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("mpl", "all"):
        plot_with_matplotlib(points_3d, rect_bgr, keep, calib, args.pair_id, save_dir)

    if args.mode in ("ply", "all"):
        ply_path = save_dir / f"cloud_{args.pair_id}.ply"
        save_ply(ply_path, flat[keep], flat_bgr[keep])
        print(f"[SAVE] {ply_path}")


if __name__ == "__main__":
    sys.exit(main())

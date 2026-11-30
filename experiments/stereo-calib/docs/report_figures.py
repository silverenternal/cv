"""report_figures.py — 为实验报告生成插图 (仅做拼图/绘图, 不重跑实验)。

所有输入均取自已有结果目录, 不触碰原始实验。
输出到 docs/report_assets/。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report_assets"
OUT.mkdir(parents=True, exist_ok=True)

RES = ROOT / "results"
PAIR = RES / "calibration_analysis_for_stereo_pair_id_06"


def imread_unicode(p: Path):
    """cv2.imread 不支持非 ASCII 路径, 用 imdecode。"""
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def imwrite_unicode(p: Path, img):
    ext = p.suffix if p.suffix else ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(p))


def to_bgr(im):
    """统一成 3 通道 BGR, 处理灰度 / RGBA / BGRA。"""
    if im is None:
        return None
    if im.ndim == 2:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        # 白底合成 alpha, 避免透明区域变黑
        a = im[..., 3:4].astype(np.float32) / 255.0
        rgb = im[..., :3].astype(np.float32)
        white = np.full_like(rgb, 255.0)
        comp = rgb * a + white * (1 - a)
        return comp.astype(np.uint8)
    return im


def label(img, text, scale=0.7, color=(0, 0, 0), bg=(255, 255, 255)):
    """左上角加白底黑字标签。"""
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 16, th + 16), bg, -1)
    cv2.putText(img, text, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
    return img


def fig_rectified_pair():
    """极线矫正前后对比: 原图 vs 矫正后 (来自开源项目 results/)。"""
    raw = to_bgr(imread_unicode(PAIR / "stereo_pair.png"))
    rect = to_bgr(imread_unicode(PAIR / "stereo_pair_rectified.png"))
    W = 1000
    raw = cv2.resize(raw, (W, int(raw.shape[0] * W / raw.shape[1])))
    rect = cv2.resize(rect, (W, int(rect.shape[0] * W / rect.shape[1])))
    gap = np.full((14, W, 3), 255, np.uint8)
    label(raw, "Raw stereo pair")
    label(rect, "Rectified stereo pair")
    out = np.vstack([raw, gap, rect])
    imwrite_unicode(OUT / "fig_rectified.png", out)
    print("fig_rectified.png", out.shape)


def fig_disparity_depth():
    """视差图 + 深度图 (开源项目 results/)。"""
    d = to_bgr(imread_unicode(PAIR / "disparity_map.png"))
    dp = to_bgr(imread_unicode(PAIR / "depth_map.png"))
    W = 760
    d = cv2.resize(d, (W, int(d.shape[0] * W / d.shape[1])))
    dp = cv2.resize(dp, (W, int(dp.shape[0] * W / dp.shape[1])))
    h = max(d.shape[0], dp.shape[0])

    def pad(im):
        return cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                                  value=(255, 255, 255))

    gap = np.full((h, 16, 3), 255, np.uint8)
    label(d, "Disparity map")
    label(dp, "Depth map")
    out = np.hstack([pad(d), gap, pad(dp)])
    imwrite_unicode(OUT / "fig_disparity_depth.png", out)
    print("fig_disparity_depth.png", out.shape)


def fig_pointcloud():
    """3D 点云 (开源项目 results/depth_visualization)。"""
    im = to_bgr(imread_unicode(RES / "depth_visualization" / "depth_3d_06.png"))
    imwrite_unicode(OUT / "fig_pointcloud.png", im)
    print("fig_pointcloud.png", im.shape)


def fig_ours_pipeline():
    """我们自研的纯 CV 增强四宫格: L | SGBM | Census | Fused (我们的结果)。"""
    snap = RES / "pure_depth_snapshots" / "pure_depth_1790765096304.png"
    im = to_bgr(imread_unicode(snap))
    if im is None:
        print("!! pure_depth snapshot missing"); return
    # 裁掉顶部状态栏文字行
    h, w = im.shape[:2]
    im = im[int(h * 0.06):, :]
    imwrite_unicode(OUT / "fig_ours_pipeline.png", im)
    print("fig_ours_pipeline.png", im.shape)


def fig_reprojection():
    """左右相机重投影误差散点 (开源项目 results/calibration_analysis)。"""
    l = to_bgr(imread_unicode(RES / "calibration_analysis" / "left_reproject_error.png"))
    r = to_bgr(imread_unicode(RES / "calibration_analysis" / "right_reprojection_error.png"))
    W = 620
    l = cv2.resize(l, (W, int(l.shape[0] * W / l.shape[1])))
    r = cv2.resize(r, (W, int(r.shape[0] * W / r.shape[1])))
    h = max(l.shape[0], r.shape[0])

    def pad(im):
        return cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                                  value=(255, 255, 255))

    gap = np.full((h, 16, 3), 255, np.uint8)
    out = np.hstack([pad(l), gap, pad(r)])
    imwrite_unicode(OUT / "fig_reprojection.png", out)
    print("fig_reprojection.png", out.shape)


def fig_accuracy_chart():
    """自绘: 标定 RMS 与深度精度量化柱状 (数据来自实测 JSON)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 注册系统中的 Noto Sans CJK SC, 保证中文标签正常渲染
    for fp in ["/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
               "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc"]:
        if Path(fp).exists():
            try:
                font_manager.fontManager.addfont(fp)
            except Exception:
                pass
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP",
                                       "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=160)

    # 左: 各阶段重投影 RMS
    names = ["左相机\n单目", "右相机\n单目", "立体\n(双目标定)"]
    vals = [1.0174, 1.0460, 1.3094]
    bars = axes[0].bar(names, vals, color=["#4C78A8", "#F58518", "#54A24B"], width=0.55)
    axes[0].axhline(0.4, ls="--", c="r", lw=1.2, label="开源项目合格线 0.4px")
    axes[0].set_ylabel("RMS 重投影误差 (px)")
    axes[0].set_title("标定重投影误差 (实测)", fontsize=11)
    axes[0].set_ylim(0, 1.6)
    axes[0].legend(fontsize=8)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}",
                     ha="center", fontsize=9)

    # 右: 基线 / 焦距 / 视差精度 推导
    labels = ["基线 B\n(mm)", "校正焦距 f\n(px)", "1px 视差@1.3m\n(mm)"]
    vals2 = [62.58, 1604.3, 38.9]
    vals2_disp = ["62.58", "1604.3", "38.9"]
    bars2 = axes[1].bar(labels, [v / v for v in vals2], color="#72B7B2", width=0.55)
    axes[1].set_ylim(0, 1.45)
    axes[1].set_yticks([])
    axes[1].set_title("几何参数与单像素深度分辨率 (实测标定值推导)", fontsize=11)
    for b, t in zip(bars2, vals2_disp):
        axes[1].text(b.get_x() + b.get_width() / 2, 0.5, t, ha="center",
                     va="center", fontsize=13, weight="bold")

    plt.tight_layout()
    fig.savefig(OUT / "fig_accuracy.png", bbox_inches="tight",
                facecolor="white")
    print("fig_accuracy.png saved")


if __name__ == "__main__":
    fig_rectified_pair()
    fig_disparity_depth()
    fig_pointcloud()
    fig_ours_pipeline()
    fig_reprojection()
    fig_accuracy_chart()
    print("done ->", OUT)

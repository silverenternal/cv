"""report_figures_v2.py — 实验报告插图生成 (v2, 修正版)。

修正三个已确认的问题:

  1. **点云图错误**
     旧版把 `results/disparity_map/*.png`(0-255 归一化的**可视化图**, 不是真实视差)
     直接喂给 `cv2.reprojectImageTo3D`, 且 Q 的主点(cx=189, cy=242)与图像尺寸
     (1280x720)不匹配, 导致点云完全错乱。
     正确做法: 在**矫正后的左右图**上重跑 SGBM(输出 16× 定点), `/16.0` 得到真实
     像素视差, 再用 `results/calibration_results.json` 里的 Q 反投影。

  2. **图片归属错误**
     旧版用了开源项目仓库里自带的图(如 `left_063.png` 系列、480x640 的
     `calibration_analysis_for_stereo_pair_id_06/`), 那些不是我们标定时拍的。
     本项目的 `results/stereo_rectified/NN.png` 编号与 `dataset/left` 排序索引
     **存在错位**, 原因有两点:
       (a) `StereoCalibration.recalibrate_cameras()` 会把 `left_images_path`
           按 `best_calib_images_indices`(掩膜内按误差升序的前 75%)重排;
       (b) 部分帧因 ChArUco 角点检测失败被跳过。
     因此这里用 **ORB + RANSAC 单应矩阵内点数**对所有 46 张 rectified 图做内容级
     匹配, 得到权威映射 `RECT_TO_DATASET`(见下), 并据此保证 raw/rectified 是同一帧。

  3. **深度学习结果未体现**
     新增 `fig_dl_fusion()`, 用 `results/fusion_smoke_frame0.png`
     (Depth Anything V2 单目深度 + SGBM 立体视差 + Census 变换的融合四宫格)。

输出到 docs/report_assets/。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report_assets"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"

# ─────────────────────────────────────────────────────────────────────────────
# 权威映射: results/stereo_rectified/NN.png  ←→  dataset/left 排序索引
# 由 ORB(nfeatures=2000) + 比值检验(0.75) + RANSAC 单应矩阵内点数确定。
# 原始日志: 每对至少 179 个内点, 多数在 400~660, 排他性强, 可放心使用。
# ─────────────────────────────────────────────────────────────────────────────
RECT_TO_DATASET = {
    0: 0,   1: 1,   2: 2,   3: 3,   4: 4,   5: 5,   6: 6,   7: 7,   8: 10,  9: 11,
    10: 12, 11: 13, 12: 14, 13: 15, 14: 18, 15: 17, 16: 23, 17: 25, 18: 27, 19: 28,
    20: 30, 21: 32, 22: 35, 23: 36, 24: 37, 25: 38, 26: 39, 27: 40, 28: 41, 29: 42,
    30: 43, 31: 44, 32: 45, 33: 46, 34: 47, 35: 48, 36: 49, 37: 50, 38: 51, 39: 52,
    40: 53, 41: 54, 42: 56, 43: 58, 44: 59, 45: 60,
}

# 我们用于正文示意的帧: 均为**我们自己采集**的 frame_* 图像, 纹理丰富且标定板完整。
#  rect42 (dataset idx 56, frame_1790766586223.png) — 内点 552, 全场最佳
#  rect31 (dataset idx 44, frame_1790766561088.png) — 内点 433
#  rect26 (dataset idx 39, frame_1790766550758.png) — 内点 442
PAIR_MAIN = 42      # 主示意图(矫正对比 / 视差 / 深度 / 点云)
PAIR_ALT = 31       # 备用


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def imwrite_u(p, img):
    ok, buf = cv2.imencode(p.suffix or ".png", img)
    if ok:
        buf.tofile(str(p))


def to_bgr(im):
    if im is None:
        return None
    if im.ndim == 2:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        a = im[..., 3:4].astype(np.float32) / 255.0
        rgb = im[..., :3].astype(np.float32)
        return (rgb * a + 255.0 * (1 - a)).astype(np.uint8)
    return im


def label(img, text, scale=0.75):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 16, th + 16), (255, 255, 255), -1)
    cv2.putText(img, text, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 2)
    return img


def stack_pair(imgs, width, gap=16, bg=255):
    out = []
    for im in imgs:
        h = int(im.shape[0] * width / im.shape[1])
        out.append(cv2.resize(im, (width, h)))
    H = max(i.shape[0] for i in out)
    out = [cv2.copyMakeBorder(i, 0, H - i.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                              value=(bg, bg, bg)) for i in out]
    sep = np.full((H, gap, 3), bg, np.uint8)
    res = out[0]
    for i in out[1:]:
        res = np.hstack([res, sep, i])
    return res


def _dataset_frames():
    """按项目标定代码的排序规则取 dataset 左右图 (数值后缀升序)。"""
    import glob
    key = lambda x: int(x.split("_")[-1].split(".")[0])
    lp = sorted(glob.glob(str(ROOT / "dataset" / "left" / "*.png")), key=key)
    rp = sorted(glob.glob(str(ROOT / "dataset" / "right" / "*.png")), key=key)
    return lp, rp


def _sgbm_disparity(rect_l, rect_r):
    """直接复用项目自身的视差算法 (SGBM(HH) + WLS 滤波), 保证与跑出来的结果一致。

    见 stereo_calib/utils/stereo_utils.py::compute_disparity。
    注意:
      - 输入必须是**单通道灰度图** (mode=STEREO_SGBM_MODE_HH 的要求);
      - SGBM 的 HH 模式输出 16× 定点值, WLS 滤波不改变该标度,
        因此必须 /16.0 才能得到真实像素视差;
      - 0 表示无效视差。
    返回 float32 真实视差 (像素)。
    """
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from stereo_calib.utils.stereo_utils import compute_disparity
    l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY) if rect_l.ndim == 3 else rect_l
    r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY) if rect_r.ndim == 3 else rect_r
    disp = compute_disparity(l, r, min_disparity=8, num_disparity=16 * 7)
    return (disp.astype(np.float32) / 16.0)


def _load_pair(rect_idx):
    """取同一帧的: 原始左/右图 + 矫正拼图。"""
    ds_idx = RECT_TO_DATASET[rect_idx]
    lp, rp = _dataset_frames()
    L = to_bgr(imread_u(lp[ds_idx]))
    R = to_bgr(imread_u(rp[ds_idx]))
    rect = to_bgr(imread_u(RES / "stereo_rectified" / f"{rect_idx:02d}.png"))
    return L, R, rect, ds_idx


def _rectify_unrectified(L, R):
    """用我们标定的 R1/R2/P1/P2 自己矫正原始左右图, 用于对照。"""
    calib = json.load(open(RES / "calibration_results.json"))
    lc = calib["left_camera_calibration_data"]
    rc = calib["right_camera_calibration_data"]
    R1 = np.array(calib["left_camera_rectification_transform"])
    R2 = np.array(calib["right_camera_rectification_transform"])
    P1 = np.array(calib["projection_matrix_left"])
    P2 = np.array(calib["projection_matrix_right"])
    h, w = L.shape[:2]
    m1x, m1y = cv2.initUndistortRectifyMap(
        np.array(lc["camera_matrix"]), np.array(lc["dist_coeffs"]),
        R1, P1, (w, h), cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(
        np.array(rc["camera_matrix"]), np.array(rc["dist_coeffs"]),
        R2, P2, (w, h), cv2.CV_32FC1)
    return cv2.remap(L, m1x, m1y, cv2.INTER_LINEAR), \
        cv2.remap(R, m2x, m2y, cv2.INTER_LINEAR)


# ─────────────────── 1. 我们采集的矫正前后对比 (同一帧) ───────────────────
def fig_rectified_ours(rect_idx=PAIR_MAIN):
    """上: 原始左右图; 下: 矫正后左右图 —— 保证是**同一次拍摄**。"""
    L, R, rect, ds_idx = _load_pair(rect_idx)
    raw = np.hstack([L, R])

    # 画极线, 直观展示"行对齐"
    rect_l, rect_r = rect[:, :rect.shape[1] // 2], rect[:, rect.shape[1] // 2:]
    rect_l = rect_l.copy()
    for y in range(0, rect_l.shape[0], 90):
        cv2.line(rect_l, (0, y), (rect_l.shape[1], y), (0, 0, 255), 1)
    rect_vis = np.hstack([rect_l, rect_r])

    W = 1000
    raw = cv2.resize(raw, (W, int(raw.shape[0] * W / raw.shape[1])))
    rect_vis = cv2.resize(rect_vis, (W, int(rect_vis.shape[0] * W / rect_vis.shape[1])))
    label(raw, f"Raw stereo pair (ours)  left | right")
    label(rect_vis, "Rectified (epipolar lines)  left | right")
    gap = np.full((14, W, 3), 255, np.uint8)
    out = np.vstack([raw, gap, rect_vis])
    imwrite_u(OUT / "fig_rectified.png", out)
    print(f"fig_rectified.png {out.shape}  (rect #{rect_idx}, dataset idx {ds_idx})")


# ─────────────────── 2. 我们自己的视差/深度 ───────────────────
def fig_disparity_depth_ours(rect_idx=PAIR_MAIN):
    rect = to_bgr(imread_u(RES / "stereo_rectified" / f"{rect_idx:02d}.png"))
    lw = rect.shape[1] // 2
    rect_l, rect_r = rect[:, :lw], rect[:, lw:]

    calib = json.load(open(RES / "calibration_results.json"))
    Q = np.array(calib["perspective_transformation_matrix_Q"])

    disp = _sgbm_disparity(rect_l, rect_r)
    disp_f = np.nan_to_num(disp, nan=0.0)
    pts = cv2.reprojectImageTo3D(disp_f, Q)
    z = pts[..., 2]
    # 注意: Q[3,2] = 1/B, B 以米为单位(ChArUco square_length=0.025 m),
    # 所以 reprojectImageTo3D 输出的单位是**米**, 不是毫米。
    # WLS 输出中 0 表示无效视差; 再按合理深度范围裁剪。
    valid = (disp_f > 1.0) & np.isfinite(z) & (z > 0.3) & (z < 8)

    # 视差伪彩
    d = np.where(valid, disp_f, 0)
    dmax = float(np.percentile(d[valid], 99)) if valid.any() else 1
    dn = np.clip(d / max(dmax, 1e-6), 0, 1)
    disp_vis = cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    disp_vis[~valid] = 0
    label(disp_vis, "Disparity (px, ours)")

    # 深度伪彩
    zv = np.where(valid, z, 0)
    zmax = float(np.percentile(z[valid], 98)) if valid.any() else 1
    zn = np.clip(zv / max(zmax, 1e-6), 0, 1)
    depth_vis = cv2.applyColorMap((zn * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    depth_vis[~valid] = 0
    label(depth_vis, "Depth Z (m, ours)")

    out = stack_pair([disp_vis, depth_vis], 760)
    imwrite_u(OUT / "fig_disparity_depth.png", out)
    med = float(np.median(z[valid])) if valid.any() else float("nan")
    print(f"fig_disparity_depth.png {out.shape} | valid {valid.mean()*100:.1f}% "
          f"| median Z = {med:.2f} m")

# ─────────────────── 3. 正确的 3D 点云 (我们的数据) ───────────────────
def fig_pointcloud_ours(rect_idx=PAIR_MAIN):
    rect = to_bgr(imread_u(RES / "stereo_rectified" / f"{rect_idx:02d}.png"))
    lw = rect.shape[1] // 2
    rect_l, rect_r = rect[:, :lw], rect[:, lw:]
    calib = json.load(open(RES / "calibration_results.json"))
    Q = np.array(calib["perspective_transformation_matrix_Q"])

    disp = _sgbm_disparity(rect_l, rect_r)
    disp_f = np.nan_to_num(disp, nan=0.0)
    pts = cv2.reprojectImageTo3D(disp_f, Q)
    z = pts[..., 2]
    valid = (disp_f > 1.0) & np.isfinite(z) & (z > 0.3) & (z < 8)

    P = pts[valid]
    C = rect_l[valid]                       # BGR, 保留真实颜色

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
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

    N = len(P)
    sel = np.random.default_rng(0).choice(N, size=min(N, 120000), replace=False)
    Ps, Cs = P[sel], C[sel][:, ::-1] / 255.0     # RGB
    zc = Ps[:, 2]                                # 米

    fig = plt.figure(figsize=(12, 4.4), dpi=170)

    ax = fig.add_subplot(121, projection="3d")
    sc = ax.scatter(Ps[:, 0], Ps[:, 2], -Ps[:, 1], c=zc, cmap="turbo",
                    s=0.5, marker=".",
                    vmin=np.percentile(zc, 2), vmax=np.percentile(zc, 98))
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m, 前)"); ax.set_zlabel("Y (m, 下)")
    ax.set_title("点云 3D 视角 (按深度着色)", fontsize=10)
    ax.view_init(elev=16, azim=-62)
    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.08, label="Z (m)")

    ax2 = fig.add_subplot(122)
    ax2.scatter(Ps[:, 0], -Ps[:, 1], c=Cs, s=0.5, marker=".")
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m, 上)")
    ax2.set_title("点云正视 (真实颜色)", fontsize=10)
    ax2.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    fig.savefig(OUT / "fig_pointcloud.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"fig_pointcloud.png | N = {N} | median Z = {np.median(z[valid]):.2f} m")


# ─────────────────── 4. 深度学习融合结果 ───────────────────
def fig_dl_fusion():
    """Depth Anything V2 (mono) + SGBM (stereo) + Census 融合四宫格。"""
    im = to_bgr(imread_u(RES / "fusion_smoke_frame0.png"))
    if im is None:
        print("!! fusion_smoke_frame0.png missing"); return
    imwrite_u(OUT / "fig_dl_fusion.png", im)
    print("fig_dl_fusion.png", im.shape)


# ─────────────────── 5. 精度 / 重投影 (我们的标定) ───────────────────
def fig_accuracy_chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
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

    calib = json.load(open(RES / "calibration_results.json"))
    lr = calib["left_camera_calibration_data"]["rms_reprojection_error"]
    rr = calib["right_camera_calibration_data"]["rms_reprojection_error"]
    sr = calib["rms_stereo_reprojection_error"]
    T = np.array(calib["trans"])
    B = float(np.linalg.norm(T)) * 1000.0      # 米 -> 毫米
    fx = float(calib["projection_matrix_left"][0][0])
    # 深度灵敏度 dZ = Z^2 / (f * B) * d(disparity)  —— 统一换算到毫米
    # Z = 1.3 m = 1300 mm, d = 1 px, f 单位 px, B 单位 mm
    dz_1px = (1300.0 ** 2) / (fx * B) * 1.0    # mm @ Z=1.3m, 1 px 视差
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=160)
    names = ["左相机\n单目", "右相机\n单目", "立体\n(双目标定)"]
    vals = [lr, rr, sr]
    bars = axes[0].bar(names, vals, color=["#4C78A8", "#F58518", "#54A24B"], width=0.55)
    axes[0].axhline(0.4, ls="--", c="r", lw=1.2, label="开源项目合格线 0.4px")
    axes[0].set_ylabel("RMS 重投影误差 (px)")
    axes[0].set_title("标定重投影误差 (实测)", fontsize=11)
    axes[0].set_ylim(0, max(vals) * 1.25)
    axes[0].legend(fontsize=8)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                     ha="center", fontsize=9)

    labels = ["基线 B\n(mm)", "校正焦距 f\n(px)", "1px 视差@1.3m\n(mm)"]
    vals2 = [f"{B:.2f}", f"{fx:.1f}", f"{dz_1px:.1f}"]
    bars2 = axes[1].bar(labels, [1, 1, 1], color="#72B7B2", width=0.55)
    axes[1].set_ylim(0, 1.45); axes[1].set_yticks([])
    axes[1].set_title("几何参数与深度分辨率 (由实测标定值推导)", fontsize=11)
    for b, t in zip(bars2, vals2):
        axes[1].text(b.get_x() + b.get_width() / 2, 0.5, t, ha="center",
                     va="center", fontsize=13, weight="bold")
    plt.tight_layout()
    fig.savefig(OUT / "fig_accuracy.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"fig_accuracy.png saved | B={B:.2f}mm f={fx:.1f}px "
          f"dZ@1.3m/1px={dz_1px:.2f}mm")


def fig_reprojection():
    l = to_bgr(imread_u(RES / "calibration_analysis" / "left_reproject_error.png"))
    r = to_bgr(imread_u(RES / "calibration_analysis" / "right_reprojection_error.png"))
    W = 620
    l = cv2.resize(l, (W, int(l.shape[0] * W / l.shape[1])))
    r = cv2.resize(r, (W, int(r.shape[0] * W / r.shape[1])))
    h = max(l.shape[0], r.shape[0])

    def pad(im):
        return cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0,
                                  cv2.BORDER_CONSTANT, value=(255, 255, 255))

    gap = np.full((h, 16, 3), 255, np.uint8)
    out = np.hstack([pad(l), gap, pad(r)])
    imwrite_u(OUT / "fig_reprojection.png", out)
    print("fig_reprojection.png", out.shape)


# ─────────────────── 6. 我们自研纯 CV 增强四宫格 ───────────────────
def fig_ours_pipeline():
    snaps = sorted((RES / "pure_depth_snapshots").glob("*.png"))
    if not snaps:
        print("!! pure_depth snapshot missing"); return
    im = to_bgr(imread_u(snaps[-1]))
    h = im.shape[0]
    im = im[int(h * 0.06):, :]
    imwrite_u(OUT / "fig_ours_pipeline.png", im)
    print("fig_ours_pipeline.png", im.shape, "from", snaps[-1].name)


if __name__ == "__main__":
    np.random.seed(0)
    fig_rectified_ours()
    fig_disparity_depth_ours()
    fig_pointcloud_ours()
    fig_dl_fusion()
    fig_ours_pipeline()
    fig_reprojection()
    fig_accuracy_chart()
    print("done ->", OUT)

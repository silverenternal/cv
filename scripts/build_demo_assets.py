"""Package recorded stereo results for the offline viewer. No model runtime is used."""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/stereo-calib/stereo_calib/utils"))
from depth_surface import depth_surface, write_mesh_ply

PAIR = "42"
FRAME = "frame_1790766586223.png"
# The same crop in both eyes and stages preserves cross-eye pixel differences.
X, Y, WIDTH, HEIGHT = 0, 194, 760, 394


def read_image(path, mode=cv2.IMREAD_COLOR):
    im = cv2.imdecode(np.fromfile(path, np.uint8), mode)
    if im is None:
        raise ValueError(f"Could not decode {path}")
    return im


def save_image(assets, name, bgr):
    path = assets / name
    ok, encoded = cv2.imencode(path.suffix, bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise ValueError(f"Could not encode {name}")
    encoded.tofile(path)
    return f"assets/{name}"


def calibration_and_cloud(project, calib, assets):
    board = cv2.aruco.CharucoBoard((11, 8), .025, .0185, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250))
    detector = cv2.aruco.CharucoDetector(board)
    raw_urls, rect_urls, raw_points, rect_points = [], [], [], []
    crop = np.s_[Y:Y+HEIGHT, X:X+WIDTH]
    for eye in ("left", "right"):
        raw = read_image(project / "dataset" / eye / FRAME)
        camera = calib[f"{eye}_camera_calibration_data"]
        K, D = np.array(camera["camera_matrix"]), np.array(camera["dist_coeffs"])
        R = np.array(calib[f"{eye}_camera_rectification_transform"])
        P = np.array(calib[f"projection_matrix_{eye}"])
        maps = cv2.initUndistortRectifyMap(K, D, R, P, raw.shape[:2][::-1], cv2.CV_32FC1)
        rect = cv2.remap(raw, *maps, cv2.INTER_LINEAR)
        raw_urls.append(save_image(assets, f"board-{eye}.jpg", raw[crop]))
        rect_urls.append(save_image(assets, f"rectified-{eye}.jpg", rect[crop]))
        for im, dest in ((raw, raw_points), (rect, rect_points)):
            pts, ids, _, _ = detector.detectBoard(im)
            dest.append({int(i): xy - [X, Y] for i, xy in zip(ids.ravel(), pts[:, 0])})
        if eye == "left":
            left_color = rect[crop]
    shared = sorted(set.intersection(*(set(d) for d in (*raw_points, *rect_points))))
    ids = [i for i in shared if all(np.all((d[i] >= 0) & (d[i] < [WIDTH, HEIGHT]))
                                     for d in (*raw_points, *rect_points))]
    # Keep well-spaced points legible on a phone.
    ids = ids[::max(1, len(ids) // 8)]
    if len(ids) < 4:
        raise ValueError("Too few shared ChArUco corners.")
    def pairs(eyes):
        return [np.concatenate([d[i] for d in eyes]).round(2).tolist() for i in ids]
    calibration = dict(raw=raw_urls, rectified=rect_urls, size=[WIDTH, HEIGHT],
                       before=pairs(raw_points), after=pairs(rect_points), ids=ids,
                       rms=calib["rms_stereo_reprojection_error"], pairId=PAIR,
                       baselineMm=float(np.linalg.norm(calib["trans"]) * 1000),
                       source="实验报告图 5-1 的同步帧 #42。左右目采用相同窗口裁切，角点由两幅图分别检测，坐标单位为原图像素。")
    depth = read_image(project / "results/raw_depth_map" / f"{PAIR}.tiff", cv2.IMREAD_UNCHANGED)[crop]
    projection = np.array(calib["projection_matrix_left"])
    projection[:2, 2] -= [X, Y]
    xyz, rgb, faces = depth_surface(depth, left_color, projection, step=12, max_depth_m=3, max_edge_m=.12)
    write_mesh_ply(assets / "board-surface.ply", xyz, rgb, faces)
    cloud = dict(points=[[*pos, *col] for pos, col in zip(xyz.round(5).tolist(), rgb.tolist())],
                 faces=faces.tolist(), meshUrl="assets/board-surface.ply", pairId=PAIR,
                 source="同一帧 #42 的 SGBM 深度 TIFF。只取 3 m 内有效样本，按 12 px 采样；网格仅连接三条边均不超过 0.12 m 的相邻样本。")
    return calibration, cloud


def inference_archive(project, assets):
    folder = project / "results/live_measurement/20261128_211032_burst"
    result = folder / "tilted_plane"
    metadata = json.loads((result / "measurement.json").read_text())
    if metadata["model"] != "Lite Any Stereo V2-S / ROCm":
        raise ValueError("Unexpected model in capture metadata.")
    with np.load(result / "stereo_arrays.npz", allow_pickle=False) as archive:
        disparity = archive["disparity"][0]
        p1, p2 = archive["p1"], archive["p2"]
        maps = cv2.initUndistortRectifyMap(archive["K"][0], archive["D"][0], archive["r1"], p1,
                                          disparity.shape[::-1], cv2.CV_32FC1)
    left = cv2.remap(read_image(folder / "00_left.png"), *maps, cv2.INTER_LINEAR)
    # Crop to the keyboard, preserving disparity in pixels of the archived output.
    crop = np.s_[150:402, 18:594]
    left, disparity = left[crop], disparity[crop]
    principal_offset = float(p1[0, 2] - p2[0, 2])
    focal_baseline = -1000 * float(p2[0, 3])
    corrected_disp = disparity.astype(np.float64) - principal_offset
    depth = np.full(disparity.shape, np.nan, dtype=float)
    np.divide(focal_baseline, corrected_disp, out=depth, where=corrected_disp > 0)
    h, w = depth.shape
    images = dict(left=save_image(assets, "keyboard-left.jpg", left))
    ranges, grid = {}, dict(width=64, height=36)
    for name, values in (("disparity", disparity), ("depth", depth)):
        valid = np.isfinite(values) & (values > 0)
        lo, hi = np.percentile(values[valid], [2, 98])
        norm = np.zeros_like(values, dtype=np.uint8)
        norm[valid] = (np.clip((values[valid] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        color[~valid] = 0
        images[name] = save_image(assets, f"las2-{name}.jpg", color)
        uu = ((np.arange(grid["width"]) + .5) * w / grid["width"]).astype(int)
        vv = ((np.arange(grid["height"]) + .5) * h / grid["height"]).astype(int)
        sampled = values[np.ix_(vv, uu)].ravel()
        grid[name] = [round(float(x), 2) if np.isfinite(x) and x > 0 else None for x in sampled]
        ranges[name + "Range"] = [float(lo), float(hi)]
    return dict(images=images, grid=grid, size=[w, h], model="LAS2-S",
                focalBaselinePxMm=focal_baseline, principalOffsetPx=principal_offset, **ranges,
                source="21:10 键盘组第 00 帧：960 × 540 px 的 LAS2-S 归档视差，展示键盘周围局部。深度由同帧校正投影矩阵换算，颜色按 2–98 百分位截断。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stereo-root", type=Path, default=ROOT / "stereo-calib")
    parser.add_argument("--measurement-run", type=Path, required=True, help="output of scripts/measurement.py --demo")
    parser.add_argument("--board-run", type=Path, required=True, help="measurement run for samples/board/observations.json")
    parser.add_argument("--dest", type=Path, default=ROOT / "docs/demo")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assets = args.dest / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    calib = json.loads((ROOT / "samples/keyboard/calibration_results.json").read_text())
    calibration, cloud = calibration_and_cloud(args.stereo_root, calib, assets)
    archive = json.loads((ROOT / "samples/keyboard/measurement.json").read_text())
    with zipfile.ZipFile(ROOT / "docs/双目相机测量苹果键盘长宽-实验报告.docx") as doc:
        with Image.open(io.BytesIO(doc.read("word/media/image3.png"))) as im:
            im.thumbnail((1400, 600))
            im.convert("RGB").save(assets / "keyboard-contours.jpg", quality=86)
    report = json.loads((args.measurement_run / "report.json").read_text())
    if report["source"] != "synthetic_known_rectangle":
        raise ValueError("The validation overlay must come from the known-dimension synthetic fixture.")
    first = next(f for f in report["frames"] if f["accepted"])
    combined = read_image(args.measurement_run / first["overlay"])
    # Crop each eye around its fitted target so the ROI, four corners and fit remain legible.
    crops = []
    for panel, box in zip(np.hsplit(combined, 2), first["roi_xyxy"]):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        crops.append(panel[max(0, y1-18):y2+18, max(0, x1-18):x2+18])
    height = min(im.shape[0] for im in crops)
    joined = np.hstack([cv2.resize(im, (round(im.shape[1]*height/im.shape[0]), height)) for im in crops])
    overlay = save_image(assets, "synthetic-contours.jpg", joined)
    summary = report["summary"]
    validation = dict(overlay=overlay, truth=[report["ground_truth_mm"][k] for k in ("length", "width")],
                      estimate=[summary["length_mm"], summary["width_mm"]],
                      accepted=summary["accepted"], total=len(report["frames"]))
    board_report = json.loads((args.board_run / "report.json").read_text(encoding="utf-8"))
    for key, path in [("manifest", "samples/board/observations.json"),
                      ("calibration", "samples/keyboard/calibration_results.json")]:
        if board_report[key + "_sha256"] != hashlib.sha256((ROOT / path).read_bytes()).hexdigest():
            raise ValueError(f"The board validation report does not match {path}")
    board_manifest = json.loads((ROOT / "samples/board/observations.json").read_text(encoding="utf-8"))
    board = dict(truth=board_manifest["reference_dimensions_mm"], frames=[
        dict(id=f["id"], accepted=f["accepted"], length=f.get("length_mm"), width=f.get("width_mm"),
             rms=f.get("joint_reprojection_rms_px"), reason=f.get("reason")) for f in board_report["frames"]
    ])
    measurement = dict(overlay="assets/keyboard-contours.jpg", archive=archive, validation=validation,
                       board=board,
                       source="键盘测量报告图 3：九对立放照片的中位图；黄点为边缘采样，绿色为各目拟合直线，蓝色为同一三维矩形的投影。")
    data = dict(calibration=calibration, cloud=cloud, inference=inference_archive(args.stereo_root, assets), measurement=measurement)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (args.dest / "data.js").write_text("window.STEREO_DEMO=" + payload + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()

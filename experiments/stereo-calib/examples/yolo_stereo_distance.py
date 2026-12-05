"""
yolo_stereo_distance.py — YOLO 检测 + 双目测距。

  ┌──────────┬──────────┐
  │   左图    │  深度图  │
  │ (YOLO框) │ (伪彩)  │
  └──────────┴──────────┘

流程:
    双目帧 (2560x720 MJPG) -> 切两半
        -> SGBM 视差 -> 深度 (mm)
        -> YOLO 检测 (ultralytics / ONNX)
        -> 框内深度中位数 -> 距离 (m)
        -> 画框 + class + 距离标签

用法:
    # ultralytics 模式
    python -m examples.yolo_stereo_distance

    # ONNX 模式 (无 ultralytics 依赖)
    python -m examples.yolo_stereo_distance --mode onnx \\
        --yolo models/yolov8n.onnx

键位:
    q / ESC: 退出
    c      : 切换深度色表
    +/-    : 调 numDisparities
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


DEFAULT_CALIB = "calib_output/stereo.yaml"
DEFAULT_W, DEFAULT_H = 2560, 720
HALF_W = DEFAULT_W // 2
HALF_H = DEFAULT_H


def load_coco_names(path: str = "models/coco.names") -> list[str]:
    """从 .names 文件加载 COCO 类别。文件不存在则用内置 80 类兜底。"""
    p = Path(path)
    if p.exists():
        with p.open() as f:
            return [l.strip() for l in f if l.strip()]
    # 兜底 (与 ultralytics COCO 一致)
    return [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
        'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
        'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
        'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
        'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
        'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
        'hair drier', 'toothbrush',
    ]


# ============== 检测器 ==============
def detect_ultralytics(model, img: np.ndarray, conf: float = 0.4) -> list[tuple]:
    """ultralytics YOLO 接口。返回 [(x1,y1,x2,y2,name,cnf), ...]"""
    res = model(img, device="cpu", conf=conf, verbose=False)[0]
    boxes = []
    xyxy = res.boxes.xyxy.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy().astype(int)
    cnf = res.boxes.conf.cpu().numpy()
    for box, c, p in zip(xyxy, cls, cnf):
        x1, y1, x2, y2 = box.astype(int)
        boxes.append((x1, y1, x2, y2, int(c), float(p)))
    return boxes


def detect_onnx(net, img: np.ndarray, input_size=(640, 640),
                conf: float = 0.4, nms: float = 0.5, *, category: int | None = None) -> list[tuple]:
    """Letterbox to the exported (width, height), then decode a COCO YOLOv8 head."""
    h, w = img.shape[:2]
    scale = min(input_size[0] / w, input_size[1] / h)
    width, height = round(w * scale), round(h * scale)
    x_pad, y_pad = (input_size[0] - width) // 2, (input_size[1] - height) // 2
    resized = img if (width, height) == (w, h) else cv2.resize(img, (width, height))
    padded = resized
    if (width, height) != input_size:
        padded = np.full((input_size[1], input_size[0], 3), 114, dtype=np.uint8)
        padded[y_pad:y_pad + height, x_pad:x_pad + width] = resized
    blob = cv2.dnn.blobFromImage(padded, 1/255.0, input_size, swapRB=True, crop=False)
    net.setInput(blob)
    output = net.forward()
    if output.ndim != 3 or output.shape[:2] != (1, 84):
        raise ValueError("Expected a COCO YOLOv8 detector exported without NMS (shape 1 × 84 × anchors)")
    out = output[0].T
    if category is not None:
        out = out[out[:, 4 + category] > conf]
    scores = out[:, 4:]
    cls_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(len(scores)), cls_ids]
    mask = confs > conf if category is None else cls_ids == category
    out = out[mask]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    boxes_xywh = out[:, :4]
    boxes_xyxy = np.column_stack([
        boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2,
        boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2,
        boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2,
        boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2,
    ])
    if len(boxes_xyxy) == 0:
        return []
    boxes_xywh[:, :2] = boxes_xyxy[:, :2]
    indices = cv2.dnn.NMSBoxesBatched(boxes_xywh.tolist(), confs.tolist(), cls_ids.tolist(), conf, nms)
    if len(indices) == 0:
        return []
    indices = indices.flatten()

    # 缩放回原图
    boxes = []
    for i in indices:
        x1, y1, x2, y2 = boxes_xyxy[i]
        x1, x2 = np.clip((np.array([x1, x2]) - x_pad) * w / width, 0, w).astype(int)
        y1, y2 = np.clip((np.array([y1, y2]) - y_pad) * h / height, 0, h).astype(int)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2, int(cls_ids[i]), float(confs[i])))
    return boxes


# ============== 深度提取 ==============
def box_depth(z_mm: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float | None:
    """框内深度中位数 (mm)。过滤掉 [0.2m, 8m] 外的离群值。"""
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = max(x1 + 1, min(z_mm.shape[1], x2))
    y2 = max(y1 + 1, min(z_mm.shape[0], y2))
    region = z_mm[y1:y2, x1:x2]
    valid = (region > 200) & (region < 8000) & np.isfinite(region)
    if valid.sum() < 10:
        return None
    return float(np.median(region[valid]))


# ============== 视觉辅助 ==============
def colorize_depth(z_mm: np.ndarray, cmap_id: int,
                   z_min_mm: float = 200, z_max_mm: float = 5000) -> np.ndarray:
    """深度 (mm) -> BGR 伪彩。无效区域涂黑。"""
    z = z_mm.copy()
    invalid = (z > 10000) | (z <= 0) | ~np.isfinite(z)
    z = np.clip(z, z_min_mm, z_max_mm)
    z_norm = (z - z_min_mm) / (z_max_mm - z_min_mm + 1e-6)
    z_uint8 = (z_norm * 255).astype(np.uint8)
    color = cv2.applyColorMap(z_uint8, cmap_id)
    color[invalid] = 0
    return color


def draw_box(vis: np.ndarray, x1: int, y1: int, x2: int, y2: int,
             name: str, cnf: float, dist_m: float | None) -> None:
    """画检测框 + 顶部 label (class conf dist)。"""
    color = (0, 255, 0)
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
    d_str = f'{dist_m:.2f}m' if dist_m else '?m'
    label = f'{name} {cnf:.2f}  {d_str}'
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(vis, (x1, y1 - th - baseline - 4),
                  (x1 + tw + 4, y1), color, -1)
    cv2.putText(vis, label, (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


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
    actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
              int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
              cap.get(cv2.CAP_PROP_FPS))
    print(f"[INFO] {device} -> {actual[0]}x{actual[1]} @ {actual[2]:.1f} fps [{cap.getBackendName()}]")
    return cap


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--yolo", default="yolov8n.pt",
                    help="ultralytics 模型名/路径 或 ONNX 路径")
    ap.add_argument("--mode", choices=["ultralytics", "onnx"], default="ultralytics")
    ap.add_argument("--names", default="models/coco.names")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--names-only", action="store_true",
                    help="ONNX 模式附加: 手动指定类别文件名")
    args = ap.parse_args()

    coco_names = load_coco_names(args.names)
    print(f"[INFO] 加载 {len(coco_names)} 个类别")

    # 标定
    calib = load_stereo_calibration(args.calib)
    focal_px = calib.focal_px
    baseline_mm = calib.baseline_mm
    print(f"[INFO] 标定: baseline={baseline_mm:.1f}mm  focal={focal_px:.1f}px  "
          f"RMS={calib.rms_stereo:.3f}px")

    # YOLO 加载
    t_load = time.time()
    if args.mode == "ultralytics":
        from ultralytics import YOLO
        model = YOLO(args.yolo)
        detect_fn = lambda img: detect_ultralytics(model, img, conf=args.conf)
    else:
        net = cv2.dnn.readNetFromONNX(args.yolo)
        # CPU 默认, 如要 CUDA 取消下行注释
        # net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        # net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        detect_fn = lambda img: detect_onnx(net, img, conf=args.conf)
    print(f"[INFO] YOLO 加载耗时: {time.time() - t_load:.2f}s  (mode={args.mode}, model={args.yolo})")

    # 摄像头
    cap = open_camera(args.device, DEFAULT_W, DEFAULT_H)

    # SGBM
    num_disp = 64
    block_size = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 3 * block_size ** 2,
        P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1,
        preFilterCap=63,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    COLORMAPS = [
        ("INFERNO", cv2.COLORMAP_INFERNO),
        ("JET", cv2.COLORMAP_JET),
        ("TURBO", cv2.COLORMAP_TURBO),
        ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
    ]
    cmap_idx = 0

    print("\n=== 控制键 ===")
    print("  q/ESC  退出")
    print("  c      切换色表")
    print("  +/-    numDisparities")
    print()

    fps_t = time.time()
    fps_n = 0
    fps_disp = 0.0
    timing = {"detect": 0.0, "sgbm": 0.0}

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            left = frame[:, :HALF_W]
            right = frame[:, HALF_W:]
            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

            # SGBM
            t0 = time.time()
            disp = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
            with np.errstate(divide='ignore', invalid='ignore'):
                z_mm = np.where(disp > 0,
                                focal_px * baseline_mm / np.maximum(disp, 1e-3),
                                np.nan)
            timing["sgbm"] = 0.9 * timing["sgbm"] + 0.1 * (time.time() - t0)

            # 检测
            t0 = time.time()
            raw_boxes = detect_fn(left)
            timing["detect"] = 0.9 * timing["detect"] + 0.1 * (time.time() - t0)

            # 画框 + 距离
            vis = left.copy()
            for (x1, y1, x2, y2, cls_id, cnf) in raw_boxes:
                name = coco_names[cls_id] if 0 <= cls_id < len(coco_names) else str(cls_id)
                d_mm = box_depth(z_mm, x1, y1, x2, y2)
                d_m = d_mm / 1000.0 if d_mm else None
                draw_box(vis, x1, y1, x2, y2, name, cnf, d_m)

            # 深度图伪彩
            depth_color = colorize_depth(z_mm, COLORMAPS[cmap_idx][1])

            # 二宫格
            canvas = np.hstack([vis, depth_color])
            canvas = cv2.resize(canvas, (canvas.shape[1] // 2, canvas.shape[0] // 2))

            # HUD
            fps_n += 1
            now = time.time()
            if now - fps_t >= 1.0:
                fps_disp = fps_n / (now - fps_t)
                fps_n = 0
                fps_t = now
            hud = [
                f"FPS {fps_disp:.1f}  Boxes: {len(raw_boxes)}  Mode: {args.mode}",
                f"detect {timing['detect']*1000:.0f}ms  sgbm {timing['sgbm']*1000:.0f}ms  "
                f"num_disp={num_disp}",
                f"baseline={baseline_mm:.1f}mm  focal={focal_px:.1f}px  cmap={COLORMAPS[cmap_idx][0]}",
                "[q]uit  [c]map  [+/-]disp",
            ]
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 90), (0, 0, 0), -1)
            for i, line in enumerate(hud):
                cv2.putText(canvas, line, (10, 20 + i * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("YOLO + Stereo Distance", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                cmap_idx = (cmap_idx + 1) % len(COLORMAPS)
                print(f"[TOGGLE] cmap -> {COLORMAPS[cmap_idx][0]}")
            elif key in (ord("+"), ord("=")):
                num_disp = min(num_disp + 16, 256)
                sgbm = cv2.StereoSGBM_create(
                    minDisparity=0, numDisparities=num_disp, blockSize=block_size,
                    P1=8*3*block_size**2, P2=32*3*block_size**2,
                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
                )
                print(f"[ADJ] num_disp = {num_disp}")
            elif key == ord("-"):
                num_disp = max(num_disp - 16, 16)
                sgbm = cv2.StereoSGBM_create(
                    minDisparity=0, numDisparities=num_disp, blockSize=block_size,
                    P1=8*3*block_size**2, P2=32*3*block_size**2,
                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
                )
                print(f"[ADJ] num_disp = {num_disp}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[DONE]")


if __name__ == "__main__":
    main()

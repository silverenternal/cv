"""
yolo_smoke_test.py — 最小 YOLO smoke test。

用途: 验证 ultralytics + yolov8n.pt 能完成目标检测并打印 class/conf。

策略:
    1. 优先读 stereo-calib/dataset/left/left_p1_3.png
       (项目里没图就走 fallback)
    2. fallback: cv2 合成一张 640x640 的"伪街道"图(灰底 + 几何块 + 文字)
    3. ultralytics.YOLO('yolov8n.pt') 加载模型 (首次会下载 ~6MB)
    4. 推理, 在每个检测框上打印 class + confidence

运行:
    python -m examples.yolo_smoke_test
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_IMG = PROJECT_ROOT / "dataset" / "left" / "left_p1_3.png"
MODEL_NAME = "yolov8n.pt"


def make_synthetic_image() -> np.ndarray:
    """合成一张 640x640 的伪场景图 (没有真实图片时用)。"""
    img = np.full((640, 640, 3), 200, dtype=np.uint8)
    # 地面 (灰色梯形)
    pts = np.array([[0, 640], [640, 640], [480, 320], [160, 320]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (90, 90, 90))
    # 几个深色矩形 (伪装成物体)
    cv2.rectangle(img, (220, 360), (320, 500), (40, 40, 40), -1)
    cv2.rectangle(img, (380, 380), (460, 490), (60, 60, 60), -1)
    # 天空 (浅蓝色横条)
    cv2.rectangle(img, (0, 0), (640, 280), (200, 220, 240), -1)
    cv2.putText(
        img,
        "synthetic test image",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2,
    )
    return img


def load_test_image() -> tuple[np.ndarray, str]:
    """读测试图, 没有就合成一张。返回 (img, source_tag)。"""
    if TEST_IMG.exists():
        img = cv2.imread(str(TEST_IMG))
        if img is not None:
            return img, f"real:{TEST_IMG.relative_to(PROJECT_ROOT)}"
        print(f"[warn] {TEST_IMG} 读不出来, fallback 到合成图")
    else:
        print(f"[warn] {TEST_IMG} 不存在, fallback 到合成图")
    return make_synthetic_image(), "synthetic"


def main() -> int:
    print(f"[info] python: {sys.executable}")
    print(f"[info] cwd:    {os.getcwd()}")

    img, source = load_test_image()
    print(f"[info] image:  {source}, shape={img.shape}")

    # 1. ultralytics (主路径)
    print("[info] 尝试加载 ultralytics.YOLO('yolov8n.pt') ...")
    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO(MODEL_NAME)  # 首次会下载
        results = model(img, device="cpu", verbose=False)
        print(f"[ok]   ultralytics 加载完成, 推理成功, 检测到 {len(results[0].boxes)} 个目标")

        if len(results[0].boxes) == 0:
            print("[info] 未检测到目标 (合成图正常), smoke test 仍通过")
            return 0

        names = model.names
        for i, box in enumerate(results[0].boxes):
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            xyxy = [int(v) for v in box.xyxy[0].tolist()]
            print(
                f"  [{i}] class={names[cls_id]:<15s} "
                f"conf={conf:.3f}  bbox={xyxy}"
            )
        return 0

    except ImportError as e:
        print(f"[fail] ultralytics 不可用: {e}")
        return 1
    except Exception as e:
        print(f"[fail] ultralytics 推理失败: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

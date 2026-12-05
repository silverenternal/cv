"""Associate YOLO boxes across a calibrated stereo pair and over time."""
from dataclasses import dataclass

import cv2
import numpy as np


class YoloDetector:
    def __init__(self, path, names_path, target):
        from examples.yolo_stereo_distance import detect_onnx, load_coco_names

        if not path.is_file():
            raise FileNotFoundError(f"YOLO 权重缺失：{path}。保存 yolov8n.onnx 后重启工作台。")
        names = load_coco_names(names_path)
        if target not in names:
            raise ValueError(f"YOLOv8n COCO 没有类别 {target!r}。")
        self.detect_onnx = detect_onnx
        self.category = names.index(target)
        self.target = target
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(path, dtype=np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, image):
        detections = [Detection(tuple(map(int, box)), float(score))
                      for *box, category, score in self.detect_onnx(self.net, image, conf=.5)
                      if category == self.category and box[2] - box[0] >= 8 and box[3] - box[1] >= 8]
        return sorted(detections, key=lambda d: d.confidence, reverse=True)[:12]


@dataclass(frozen=True)
class Detection:
    box: tuple
    confidence: float


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / area if area > 0 else 0.


class StereoTrack:
    """Maintain one unambiguous measurement target with a shared ID for both eyes."""

    def __init__(self):
        self.next_id = 1
        self.reset()

    def reset(self):
        self.id = self.last_seen = self.previous = None

    @staticmethod
    def box_geometry(detections, camera, rotation, projection):
        if not detections:
            return []
        boxes = np.array([d.box for d in detections], dtype=float)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        corrected = cv2.undistortPoints(centers, camera.K, camera.D, R=rotation, P=projection).reshape(-1, 2)
        heights = boxes[:, 3] - boxes[:, 1]
        return list(zip(corrected, heights))

    def candidates(self, observations, rig, rectification):
        left, right = observations
        r1, r2, p1, p2 = rectification
        g1 = self.box_geometry(left, rig.left, r1, p1)
        g2 = self.box_geometry(right, rig.right, r2, p2)
        valid = []
        for i, (center_l, height_l) in enumerate(g1):
            for j, (center_r, height_r) in enumerate(g2):
                disparity = center_l[0] - center_r[0] - (p1[0, 2] - p2[0, 2])
                dy = abs(center_l[1] - center_r[1])
                gate = max(4., .15 * min(height_l, height_r))
                ratio = min(height_l, height_r) / max(height_l, height_r)
                if disparity <= 0 or dy > gate or ratio < .6:
                    continue
                distance = -p2[0, 3] / disparity
                if not .12 <= distance <= 6.:
                    continue
                score = .5 * (left[i].confidence + right[j].confidence) - .45 * dy / gate - .25 * (1 - ratio)
                valid.append((score, i, j))
        return valid

    def update(self, observations, rig, rectification, now):
        # Expire a lost association before considering a new object.
        if self.last_seen is not None and now - self.last_seen > 1.0:
            self.reset()
        if rig is None:
            return None, "waiting_calibration"
        if not all(observations):
            return None, "lost" if self.id is not None else "waiting_target"
        candidates = self.candidates(observations, rig, rectification)
        if self.previous is not None:
            matched = []
            for score, i, j in candidates:
                overlaps = [box_iou(old, eye[index].box)
                            for old, eye, index in zip(self.previous, observations, (i, j))]
                if min(overlaps) >= .18:
                    matched.append((score + sum(overlaps), i, j))
            candidates = matched
        candidates.sort(reverse=True)
        if not candidates:
            return None, "lost" if self.id is not None else "unpaired"
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .10:
            return None, "ambiguous"
        _, i, j = candidates[0]
        self.previous = (observations[0][i].box, observations[1][j].box)
        self.last_seen = now
        if self.id is None:
            self.id = self.next_id
            self.next_id += 1
        return (i, j), "tracking"

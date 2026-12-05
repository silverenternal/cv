"""Associate YOLO boxes across a calibrated stereo pair and over time."""
from dataclasses import dataclass

import cv2
import numpy as np

DETECTOR_CONFIDENCE = .50
WEAK_CONFIDENCE = .32


class YoloDetector:
    def __init__(self, path, names_path, target, *, input_size=(640, 640)):
        from examples.yolo_stereo_distance import detect_onnx, load_coco_names

        if not path.is_file():
            raise FileNotFoundError(f"YOLO 权重缺失：{path}。保存 yolov8n.onnx 后重启工作台。")
        names = load_coco_names(names_path)
        if target not in names:
            raise ValueError(f"YOLOv8n COCO 没有类别 {target!r}。")
        self.detect_onnx = detect_onnx
        self.category = names.index(target)
        self.target = target
        self.input_size = input_size
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(path, dtype=np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, image):
        try:
            boxes = self.detect_onnx(self.net, image, input_size=self.input_size,
                                     conf=WEAK_CONFIDENCE, category=self.category)
        except cv2.error as exc:
            width, height = self.input_size
            raise ValueError(f"YOLO 无法处理 {width}×{height} 输入。请检查 ONNX 导出尺寸与 --yolo-input。{exc}") from exc
        detections = [Detection(tuple(map(int, box)), float(score))
                      for *box, _, score in boxes
                      if box[2] - box[0] >= 8 and box[3] - box[1] >= 8]
        return sorted(detections, key=lambda d: d.confidence, reverse=True)[:12]


@dataclass(frozen=True)
class Detection:
    box: tuple
    confidence: float


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / area if area > 0 else 0.


def box_texture(image, detection):
    x1, y1, x2, y2 = detection.box
    dx, dy = round((x2 - x1) * .10), round((y2 - y1) * .10)
    roi = image[y1 + dy:y2 - dy, x1 + dx:x2 - dx]
    if not roi.size:
        return None
    gray = cv2.cvtColor(cv2.resize(roi, (24, 16), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    texture = gray.astype(np.float32)
    return texture if texture.std() >= 7 else None


def texture_similarity(left, right):
    if left is None or right is None:
        return None
    template = left[2:-2, 3:-3]
    if template.std() < 7:
        return None
    # The small search tolerates raw-box rounding and a few pixels of viewpoint shift.
    correlation = cv2.matchTemplate(right, template, cv2.TM_CCOEFF_NORMED)
    return float(np.clip(correlation.max(), -1, 1))


class StereoFlow:
    """Refresh stereo ROIs between YOLO frames with checked sparse optical flow."""

    def __init__(self, detect_every):
        self.detect_every = detect_every
        self.clear()

    def clear(self):
        self.previous = None
        self.boxes = None
        self.width = self.height = 0
        self.since_detection = 0
        self.detected_at = self.updated_at = None

    @staticmethod
    def gray(eye):
        h, w = eye.shape[:2]
        if w > 640:
            eye = cv2.resize(eye, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def move_box(previous, current, box):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        width, height = x2 - x1, y2 - y1
        if min(width, height) < 18:
            return None
        inset = max(2, round(.04 * min(width, height)))
        roi = previous[y1+inset:y2-inset, x1+inset:x2-inset]
        points = cv2.goodFeaturesToTrack(roi, maxCorners=36, qualityLevel=.015, minDistance=5)
        if points is None or len(points) < 10:
            return None
        max_motion = .38 * np.hypot(width, height)
        # Retain the accepted motion range plus the 21-pixel LK window's
        # support at pyramid level 2. A shared origin keeps the motion in pixels.
        margin = int(np.ceil(max_motion)) + 44
        left = max(0, (x1 - margin) // 4 * 4)
        top = max(0, (y1 - margin) // 4 * 4)
        region = np.s_[top:y2 + margin, left:x2 + margin]
        previous_patch, current_patch = previous[region], current[region]
        points += (x1 + inset - left, y1 + inset - top)
        params = dict(winSize=(21, 21), maxLevel=2)
        moved, forward, _ = cv2.calcOpticalFlowPyrLK(previous_patch, current_patch, points, None, **params)
        if moved is None:
            return None
        forward_ok = (forward.ravel() == 1) & np.isfinite(moved.reshape(-1, 2)).all(axis=1)
        required = max(10, .55 * len(points))
        if forward_ok.sum() < required:
            return None
        origins, targets = points[forward_ok], moved[forward_ok]
        restored, backward, _ = cv2.calcOpticalFlowPyrLK(current_patch, previous_patch, targets, None, **params)
        if restored is None:
            return None
        good = (backward.ravel() == 1) & (np.linalg.norm((restored - origins).reshape(-1, 2), axis=1) < 1.)
        if good.sum() < required:
            return None
        origins, targets = origins[good].reshape(-1, 2), targets[good].reshape(-1, 2)
        transform, inliers = cv2.estimateAffinePartial2D(origins, targets, method=cv2.RANSAC,
                                                       ransacReprojThreshold=1.5, maxIters=100)
        if transform is None:
            return None
        support = inliers.ravel().astype(bool)
        if support.sum() < max(8, .7 * len(origins)):
            return None
        spread = np.ptp(origins[support], axis=0)
        if np.any(spread < [.18 * width, .18 * height]):
            return None
        scale = np.linalg.norm(transform[:, 0])
        if not .82 <= scale <= 1.22:
            return None
        origin = np.array([left, top])
        vertices = np.array([[x1, y1], [x1, y2], [x2, y1], [x2, y2]]) - origin
        updated = vertices @ transform[:, :2].T + transform[:, 2]
        # An axis-aligned envelope is constrained by the last observed box to
        # avoid repeatedly enlarging it when a rectangular target rotates.
        centre = updated.mean(axis=0)
        if np.linalg.norm(centre - vertices.mean(axis=0)) > max_motion:
            return None
        centre += origin
        lo = centre - scale * np.array([width, height]) / 2
        hi = centre + scale * np.array([width, height]) / 2
        if (lo < 1).any() or (hi > np.array(current.shape[::-1]) - 1).any():
            return None
        return np.r_[lo, hi]

    def predict(self, eyes, now):
        if (self.previous is None or self.since_detection >= self.detect_every - 1
                or now - self.detected_at > .85 or now - self.updated_at > .55):
            return None
        if any(image.shape[:2] != (self.height, self.width) for image in eyes):
            return None
        gray = [self.gray(eye) for eye in eyes]
        observations = []
        for previous, current, detection in zip(self.previous, gray, self.boxes):
            scale = np.tile(np.array(previous.shape[::-1]) / [self.width, self.height], 2)
            moved = self.move_box(previous, current, detection.box * scale)
            if moved is None:
                return None
            box = tuple(np.rint(moved / scale).astype(int).tolist())
            observations.append([Detection(box, detection.confidence)])
        return observations, gray

    def remember(self, eyes, boxes, now, gray=None):
        self.height, self.width = eyes[0].shape[:2]
        self.boxes, self.updated_at = boxes, now
        self.previous = gray if gray is not None else [self.gray(eye) for eye in eyes]
        if gray is None:
            self.detected_at = now
            self.since_detection = 0
        else:
            self.since_detection += 1


class StereoTrack:
    """Maintain one unambiguous measurement target with a shared ID for both eyes."""

    def __init__(self):
        self.next_id = 1
        self.reset()

    def reset(self):
        self.id = self.last_seen = self.previous = None
        self.disparity = None
        self.strong_seen = self.strong_disparity = None
        self.appearance = None
        self.anchor = None

    @staticmethod
    def box_geometry(detections, camera, rotation, projection):
        if not detections:
            return []
        boxes = np.array([d.box for d in detections], dtype=float)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        corrected = cv2.undistortPoints(centers, camera.K, camera.D, R=rotation, P=projection).reshape(-1, 2)
        return list(zip(corrected, boxes[:, 2:] - boxes[:, :2]))

    def candidates(self, observations, rig, rectification):
        left, right = observations
        r1, r2, p1, p2 = rectification
        g1 = self.box_geometry(left, rig.left, r1, p1)
        g2 = self.box_geometry(right, rig.right, r2, p2)
        valid = []
        for i, (center_l, size_l) in enumerate(g1):
            for j, (center_r, size_r) in enumerate(g2):
                disparity = center_l[0] - center_r[0] - (p1[0, 2] - p2[0, 2])
                dy = abs(center_l[1] - center_r[1])
                gate = max(4., .15 * min(size_l[1], size_r[1]))
                width_ratio, height_ratio = np.minimum(size_l, size_r) / np.maximum(size_l, size_r)
                if disparity <= 0 or dy > gate or height_ratio < .6:
                    continue
                distance = -p2[0, 3] / disparity
                if not .12 <= distance <= 6.:
                    continue
                # At working distance, reject a box that spans only a small
                # part of the other eye's target, even on the same epipolar row.
                if distance >= .35 and width_ratio < .55:
                    continue
                score = .5 * (left[i].confidence + right[j].confidence) - .45 * dy / gate
                score -= .25 * (1 - height_ratio) + .15 * (1 - width_ratio)
                valid.append((score, i, j, disparity))
        return valid

    def update(self, observations, rig, rectification, now, *, images=None, detector_frame=True):
        # Expire a lost association before considering a new object.
        if self.last_seen is not None and now - self.last_seen > 1.0:
            self.reset()
        self.appearance = None
        if rig is None:
            return None, "waiting_calibration"
        if not all(observations):
            return None, "lost" if self.id is not None else "waiting_target"
        candidates = self.candidates(observations, rig, rectification)
        strong = [[item.confidence >= DETECTOR_CONFIDENCE for item in eye] for eye in observations]
        has_strong = [any(eye) for eye in strong]
        weak = not all(has_strong)
        if weak:
            # Let a strong other eye corroborate a brief weak response from an
            # existing target. Only strong two-eye detections renew the anchor.
            if (not detector_frame or not any(has_strong) or self.strong_seen is None
                    or now - self.strong_seen > 1.0 or self.anchor is None or images is None):
                return None, "lost" if self.id is not None else "waiting_target"
            candidates = [item for item in candidates if (
                max(observations[0][item[1]].confidence, observations[1][item[2]].confidence) >= .60
                and min(observations[0][item[1]].confidence, observations[1][item[2]].confidence) >= WEAK_CONFIDENCE
                and abs(item[3] - self.strong_disparity) <= max(3., .15 * self.strong_disparity))]
        else:
            candidates = [item for item in candidates if strong[0][item[1]] and strong[1][item[2]]]
        if not detector_frame and self.disparity is not None:
            limit = max(3., .22 * self.disparity)
            candidates = [item for item in candidates if abs(item[3] - self.disparity) <= limit]
        scores = {}
        textures = None
        if images is not None and candidates:
            left, right = [[box_texture(image, box) for box in eye] for image, eye in zip(images, observations)]
            textures = (left, right)
            verified = []
            for score, i, j, disparity in candidates:
                texture = texture_similarity(left[i], right[j])
                if texture is not None and texture < .12:
                    continue
                if weak and (texture is None or texture < .50):
                    continue
                scores[i, j] = texture
                verified.append((score + .55 * (texture or 0.), i, j, disparity))
            if not verified:
                return None, "appearance_mismatch"
            candidates = verified
        if self.previous is not None:
            matched = []
            identity_mismatch = False
            for score, i, j, disparity in candidates:
                overlaps = [box_iou(old, eye[index].box)
                            for old, eye, index in zip(self.previous, observations, (i, j))]
                if min(overlaps) >= (.45 if weak else .18):
                    if self.anchor is not None and textures is not None:
                        similarity = [texture_similarity(old, eye[index])
                                      for old, eye, index in zip(self.anchor, textures, (i, j))]
                        if weak and any(value is None or value < .45 for value in similarity):
                            identity_mismatch = True
                            continue
                        # Wait for a new track rather than assigning the current ID
                        # to a different object occupying nearly the same boxes.
                        if all(value is not None and value < .16 for value in similarity):
                            identity_mismatch = True
                            continue
                    matched.append((score + sum(overlaps), i, j, disparity))
            if not matched and identity_mismatch:
                return None, "identity_mismatch"
            candidates = matched
        candidates.sort(reverse=True)
        if not candidates:
            return None, "lost" if self.id is not None else "unpaired"
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .10:
            return None, "ambiguous"
        _, i, j, self.disparity = candidates[0]
        self.appearance = scores.get((i, j))
        if detector_frame and not weak:
            self.strong_seen = self.strong_disparity = None
            new_anchor = (textures[0][i], textures[1][j]) if textures is not None else None
            if new_anchor is not None and all(texture is not None for texture in new_anchor):
                self.anchor = new_anchor
                self.strong_seen, self.strong_disparity = now, self.disparity
        self.previous = (observations[0][i].box, observations[1][j].box)
        self.last_seen = now
        if self.id is None:
            self.id = self.next_id
            self.next_id += 1
        return (i, j), "tracking"

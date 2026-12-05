"""Collect diverse stereo board observations and validate calibration on held-out views."""
import cv2
import numpy as np

MIN_PAIRS = 16
MAX_PAIRS = 24


def make_board(square_mm=None):
    from stereo_calib.charuco import CharucoConfig as config

    square = config.SQUARE_LENGTH if square_mm is None else square_mm / 1000
    return cv2.aruco.CharucoBoard((config.SQUARES_HORIZONTALLY, config.SQUARES_VERTICALLY),
                                 square, square * config.MARKER_LENGTH / config.SQUARE_LENGTH,
                                 cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT))


def calibration_camera(k, d, size):
    return dict(camera_matrix=k.tolist(), dist_coeffs=d.tolist(), image_width=size[0], image_height=size[1])


def solve_board(views, size, board, *, joint=False):
    points = board.getChessboardCorners()
    obj, left, right = zip(*[(points[list(ids)], np.float32(l), np.float32(r)) for ids, l, r in views])
    flags = cv2.CALIB_USE_LU if joint else 0
    _, k1, d1, r1, t1 = cv2.calibrateCamera(obj, left, size, None, None, flags=flags)
    _, k2, d2, r2, t2 = cv2.calibrateCamera(obj, right, size, None, None, flags=flags)
    if joint:
        rms, k1, d1, k2, d2, rot, t, e, f, *_ = cv2.stereoCalibrateExtended(
            obj, left, right, k1, d1, k2, d2, size, None, None,
            flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS)
        poses = []
        for image_points, k, d in ((left, k1, d1), (right, k2, d2)):
            vectors = [cv2.solvePnP(o, uv, k, d, flags=cv2.SOLVEPNP_ITERATIVE) for o, uv in zip(obj, image_points)]
            if not all(v[0] for v in vectors):
                raise ValueError("无法稳定估计部分样本的板面姿态。")
            poses.append(tuple(zip(*(v[1:] for v in vectors))))
        (r1, t1), (r2, t2) = poses
    else:
        rms, _, _, _, _, rot, t, e, f = cv2.stereoCalibrate(
            obj, left, right, k1, d1, k2, d2, size, flags=cv2.CALIB_FIX_INTRINSIC)
    if not np.isfinite(rms) or rms > 3 or not .001 < np.linalg.norm(t) < 2:
        raise ValueError("标定求解失败，请采集更清晰且角度不同的同步图。")
    cameras = []
    for k, d, rvecs, tvecs in [(k1, d1, r1, t1), (k2, d2, r2, t2)]:
        camera = calibration_camera(k, d, size)
        camera.update(rotation_vectors=[v.tolist() for v in rvecs], translation_vectors=[v.tolist() for v in tvecs])
        cameras.append(camera)
    return dict(left_camera_calibration_data=cameras[0], right_camera_calibration_data=cameras[1],
                rot=rot.tolist(), trans=t.tolist(), rms_stereo_reprojection_error=float(rms),
                essential_matrix=e.tolist(), fundamental_matrix=f.tolist())


def validation_errors(data, views, board, size):
    k1, d1, k2, d2 = [
        np.asarray(data[f"{eye}_camera_calibration_data"][key], dtype=float)
        for eye in ("left", "right") for key in ("camera_matrix", "dist_coeffs")
    ]
    rotation, translation = np.asarray(data["rot"]), np.asarray(data["trans"]).reshape(3, 1)
    r1, r2, p1, p2, *_ = cv2.stereoRectify(k1, d1, k2, d2, size, rotation, translation,
                                           flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    points = board.getChessboardCorners()
    transfers, vertical = [], []
    for ids, left, right in views:
        obj = points[list(ids)]
        left = np.ascontiguousarray(left, dtype=float)
        right = np.ascontiguousarray(right, dtype=float)
        pair_errors = []
        for pixels, observed, k, d, other_k, other_d, rot, shift in (
            (left, right, k1, d1, k2, d2, rotation, translation),
            (right, left, k2, d2, k1, d1, rotation.T, -rotation.T @ translation),
        ):
            ok, board_rotation, board_translation = cv2.solvePnP(obj, pixels, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                raise ValueError("留出帧无法估计板面姿态。")
            transfer_rotation = cv2.Rodrigues(rot @ cv2.Rodrigues(board_rotation)[0])[0]
            projection = cv2.projectPoints(
                obj, transfer_rotation, rot @ board_translation + shift, other_k, other_d)[0].reshape(-1, 2)
            pair_errors.extend(np.linalg.norm(projection - observed, axis=1))
        transfers.append(np.asarray(pair_errors))
        rect_left = cv2.undistortPoints(left, k1, d1, R=r1, P=p1).reshape(-1, 2)
        rect_right = cv2.undistortPoints(right, k2, d2, R=r2, P=p2).reshape(-1, 2)
        vertical.append(np.abs(rect_left[:, 1] - rect_right[:, 1]))
    return transfers, np.concatenate(vertical)


class CalibrationQualityError(ValueError):
    def __init__(self, quality):
        self.quality = quality
        super().__init__("留出验证未通过。请移动标定板到画面两侧和上下区域，并改变距离和倾角。")


def solve_validated(views, size, square_mm):
    if not MIN_PAIRS <= len(views) <= MAX_PAIRS:
        raise ValueError("自动标定需要 16 到 24 对不同的同步图。")
    board = make_board(square_mm)
    # Keep the same views out of every fit when an automatic run adds views and retries.
    held = {3, 8, 12}
    training = [view for i, view in enumerate(views) if i not in held]
    validation = [view for i, view in enumerate(views) if i in held]
    fit = solve_board(training, size, board, joint=True)
    errors, _ = validation_errors(fit, training, board, size)
    rms = np.array([np.sqrt(np.mean(e**2)) for e in errors])
    middle = np.median(rms)
    limit = max(1.3, middle + 3.5 * 1.4826 * np.median(np.abs(rms - middle)))
    kept = [view for view, error in zip(training, rms) if error <= limit]
    excluded = len(training) - len(kept)
    if excluded and len(kept) >= 10:
        fit = solve_board(kept, size, board, joint=True)
    else:
        kept, excluded = training, 0
    for eye in ("left", "right"):
        k = np.asarray(fit[f"{eye}_camera_calibration_data"]["camera_matrix"])
        width, height = size
        if (np.any(np.diag(k)[:2] < .2 * width) or np.any(np.diag(k)[:2] > 4 * width)
                or not (.15 * width < k[0, 2] < .85 * width and .15 * height < k[1, 2] < .85 * height)):
            raise ValueError("拟合的内参不合理，请扩大位置和倾角的变化范围。")
    transfer, vertical = validation_errors(fit, validation, board, size)
    quality = dict(square_length_mm=square_mm, training_pairs=len(kept),
                   validation_pairs=len(validation), excluded_pairs=excluded,
                   heldout_transfer_rms_px=float(np.sqrt(np.mean(np.concatenate(transfer)**2))),
                   heldout_vertical_p95_px=float(np.percentile(vertical, 95)))
    if (not np.isfinite(list(quality.values())).all() or quality["heldout_transfer_rms_px"] > 1.5
            or quality["heldout_vertical_p95_px"] > 1.5):
        raise CalibrationQualityError(quality)
    return dict(fit, live_quality=quality)


class AutoCalibration:
    def __init__(self, default_mm):
        self.square_mm = default_mm
        self.phase, self.hint, self.quality = "idle", "", None
        self.views = []
        self.coverage = [0., 0., 1.]
        self.attempt = MIN_PAIRS

    def start(self, square_mm, now):
        self.__init__(square_mm)
        self.phase, self.hint = "collecting", "让整块标定板进入两目，缓慢改变位置、距离和倾角。"
        self.deadline = now + 120

    def cancel(self, hint="已取消。"):
        self.phase, self.hint = "idle", hint

    def snapshot(self):
        return dict(phase=self.phase, hint=self.hint, collected=len(self.views), required=self.attempt,
                    maximum=MAX_PAIRS, coverage=self.coverage, squareMm=self.square_mm, quality=self.quality)

    def expire(self, now):
        if self.phase == "collecting" and now > self.deadline:
            self.phase, self.hint = "failed", "采集超时。重新开始后多改变位置、距离和倾角。"
            return True
        return False

    def observe(self, detected, eyes, now):
        if self.expire(now) or self.phase != "collecting":
            return False
        width, height = eyes[0].shape[1::-1]
        ids = sorted(detected[0].keys() & detected[1].keys())
        if len(ids) < 18:
            self.hint = "两目需要同时看见至少 18 个同名角点。"
            return False
        corners = [np.array([eye[k] for k in ids], dtype=float) for eye in detected]
        scale = [width, height]
        for image, points in zip(eyes, corners):
            lo = np.floor(points.min(axis=0)).astype(int)
            hi = np.ceil(points.max(axis=0)).astype(int)
            if (np.any(lo < 5) or np.any(hi >= np.array(scale) - 5)
                    or np.prod(hi - lo) < .045 * width * height):
                self.hint = "让标定板离开画面边缘并占更大面积。"
                return False
            x1, y1 = lo
            x2, y2 = hi
            gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(gray, cv2.CV_32F).var() < 80:
                self.hint = "等待图像清晰，再移动标定板。"
                return False
        if self.views and self.size != (width, height):
            self.phase, self.hint = "failed", "画面分辨率已改变，请重新开始。"
            return False
        self.size = width, height
        current = dict(zip(ids, corners[0] / scale))
        for old_ids, old_left, _ in self.views:
            shared = set(old_ids) & current.keys()
            if len(shared) >= 12:
                distance = [np.linalg.norm(current[k] - old_left[i] / scale)
                            for i, k in enumerate(old_ids) if k in shared]
                if np.mean(distance) < .020:
                    self.hint = "移动或倾斜标定板，避免重复姿态。"
                    return False
        self.views.append((ids, *corners))
        boxes = np.array([np.ptp(left, axis=0) / scale for _, left, _ in self.views])
        centres = np.array([left.mean(axis=0) / scale for _, left, _ in self.views])
        area = np.prod(boxes, axis=1)
        spread = np.ptp(centres, axis=0)
        ratio = float(area.max() / area.min())
        self.coverage = [float(spread[0]), float(spread[1]), ratio]
        diverse = min(spread) >= .065 and max(spread) >= .095 and ratio >= 1.35
        if len(self.views) >= self.attempt and diverse:
            self.phase, self.hint = "solving", "正在计算双目参数并验证留出的图像。"
            return True
        if len(self.views) >= MAX_PAIRS:
            self.phase, self.hint = "failed", "样本位置或距离变化不足。请换更大的移动范围后重试。"
        else:
            self.hint = "样本已采集。请移动到其他位置，并改变距离和倾角。"
        return False

    def rejected(self, hint, quality=None):
        if quality is not None:
            self.quality = quality
        remaining = MAX_PAIRS - len(self.views)
        self.phase = "collecting" if remaining else "failed"
        self.attempt = min(MAX_PAIRS, len(self.views) + 3)
        self.hint = hint

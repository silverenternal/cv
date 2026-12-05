"""Process synchronized stereo frames for the local workbench."""
import base64
import json
import math
import os
import sys
from collections import deque
from pathlib import Path
from threading import Lock
from time import perf_counter

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np

from auto_calibration import make_board, solve_board
from measurement import RejectedFit, fit_views, load_view, measurement_overlay, read_json
from measurement_geometry import StereoRig, dimension_observation, refine_dimensions
from neural_measurement import StereoObservation, stereo_window
from stereo_tracking import DETECTOR_CONFIDENCE, WEAK_CONFIDENCE, StereoFlow, StereoTrack, YoloDetector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stereo-calib"))
from stereo_calib.charuco import CharucoConfig as BoardConfig
from stereo_calib.utils.depth_surface import depth_surface

BOARD_IDS = (11, 18, 58, 51)


def load_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


class PreviewImage:
    """Encode a published image only when a reader requests its panel."""

    def __init__(self, image, max_width=None):
        self.image, self.max_width = image, max_width
        self.encoded = self.data = None
        self.lock = Lock()

    def jpeg(self):
        with self.lock:
            if self.data is None:
                height, width = self.image.shape[:2]
                image = self.image
                if self.max_width is not None and width > self.max_width:
                    size = self.max_width, max(1, round(self.max_width * height / width))
                    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 77])
                if not ok:
                    raise ValueError("JPEG encoding failed")
                self.data = data.tobytes()
                self.image = None
            return self.data

    def encode(self):
        data = self.jpeg()
        with self.lock:
            if self.encoded is None:
                self.encoded = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        return self.encoded


def encode_preview(value):
    if isinstance(value, PreviewImage):
        return value.encode()
    raise TypeError(f"Unexpected live response type: {type(value).__name__}")


class Simulation:
    """Render a moving ChArUco board into two independently projected views."""
    size = (640, 400)
    label = "即时生成的模拟双目画面"

    def __init__(self, board):
        cols, rows = board.getChessboardSize()
        square = board.getSquareLength()
        self.texture = board.generateImage((cols * 100, rows * 100))
        self.outline = np.array([[0, 0, 0], [cols * square, 0, 0],
                                 [cols * square, rows * square, 0], [0, rows * square, 0]])
        h, w = self.texture.shape
        self.uv = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        self.k = np.array([[750., 0., 320.], [0., 754., 200.], [0., 0., 1.]])
        camera = dict(camera_matrix=self.k.tolist(), dist_coeffs=[0.] * 5,
                      image_width=self.size[0], image_height=self.size[1])
        self.r = np.array([.007, -.012, .014])
        self.t = np.array([-.064, .001, .0005])
        self.calibration = dict(left_camera_calibration_data=camera, right_camera_calibration_data=camera,
                                rot=cv2.Rodrigues(self.r)[0].tolist(), trans=self.t.tolist())

    def read(self, sequence):
        t = sequence * .23
        rotation = cv2.Rodrigues(np.array([.26 * math.sin(t), .22 * math.cos(1.7*t),
                                         .18 * math.sin(1.3*t)]))[0]
        centre = self.outline.mean(axis=0)
        xyz = (self.outline - centre) @ rotation.T + [
            .03 + .045 * math.sin(.8*t), .032 * math.cos(1.2*t), .83 + .13 * math.sin(.6*t)]
        eyes = []
        for r, shift in [(np.zeros(3), np.zeros(3)), (self.r, self.t)]:
            uv = cv2.projectPoints(xyz, r, shift, self.k, None)[0].reshape(-1, 2).astype(np.float32)
            im = cv2.warpPerspective(self.texture, cv2.getPerspectiveTransform(self.uv, uv), self.size,
                                     borderValue=154)
            eyes.append(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
        return f"sim-{sequence}", eyes, None


class ImagePairs:
    label = "本地同步图像对循环输入"

    def __init__(self, folder, manifest):
        self.base = folder
        if manifest:
            data = read_json(manifest)
            if data.get("coordinate_space") != "raw_pixels":
                raise ValueError("The manifest must use coordinate_space=raw_pixels")
            self.base = manifest.parent
            self.frames = data["frames"]
            self.target = data.get("target_class", "keyboard")
        else:
            self.target = "keyboard"
            left, right = (folder / side for side in ("left", "right"))
            self.frames = [
                dict(id=p.stem, left={"image": p}, right={"image": right / p.name})
                for p in sorted(left.iterdir())
                if p.suffix.lower() in (".png", ".jpg", ".jpeg") and (right / p.name).is_file()
            ]
            self.base = Path()
        if not self.frames:
            raise ValueError("No synchronized image pairs found")

    def read(self, sequence):
        frame = self.frames[(sequence - 1) % len(self.frames)]
        eyes = [load_image(self.base / frame[eye]["image"]) for eye in ("left", "right")]
        measured = any({"detections", "corners_px"} & frame[eye].keys() for eye in ("left", "right"))
        return frame["id"], eyes, frame if measured else None


def map_visual(values):
    valid = np.isfinite(values) & (values > 0)
    lo, hi = np.percentile(values[valid], [2, 98]) if valid.any() else (0., 1.)
    scaled = np.zeros(values.shape, np.uint8)
    scaled[valid] = (np.clip((values[valid] - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    return PreviewImage(color), [float(lo), float(hi)]


def make_depth_view(left, disp, depth, model, latency_ms):
    height, width = disp.shape
    gw, gh = 48, 28
    x = ((np.arange(gw) + .5) * width / gw).astype(int)
    y = ((np.arange(gh) + .5) * height / gh).astype(int)
    grid = dict(width=gw, height=gh)
    ranges, images = {}, {"left": PreviewImage(left)}
    for name, array in (("disparity", disp), ("depth", depth)):
        images[name], ranges[name + "Range"] = map_visual(array)
        grid[name] = [round(float(v), 3) if np.isfinite(v) and v > 0 else None
                      for v in array[np.ix_(y, x)].ravel()]
    return dict(size=[width, height], model=model, images=images, grid=grid,
                source=f"当前帧 · {latency_ms:.0f} ms · 色阶按当前帧第 2–98 百分位", **ranges)


class MeasurementSession:
    def __init__(self):
        self.clear()

    def clear(self):
        self.frames = deque(maxlen=20)
        self.observations = {}
        self.precise = None

    def measure(self, sequence, frame_id, eyes, rig, specs, target, base, missing_reason, *,
                draw_overlay=True, collect=True, min_confidence=.5):
        views, result, reason = None, None, None
        if specs is None or rig is None:
            reason = missing_reason
        else:
            view_name = None
            try:
                views = []
                for view_name, spec, cam, eye in zip(("左目", "右目"), specs, (rig.left, rig.right), eyes):
                    views.append(load_view(spec, cam, base, target, min_confidence, image=eye, realtime=True))
                view_name = None
                left, right = [v.corners for v in views]
                result, right = fit_views(rig, views, 2.)
            except RejectedFit as exc:
                result, right, reason = exc.result, exc.right, str(exc)
            except (ValueError, OSError, KeyError, TypeError, cv2.error) as exc:
                reason = f"{view_name} · {exc}" if view_name else str(exc)
        accepted = result is not None and reason is None
        entry = dict(seq=sequence, accepted=accepted, reason=reason,
                     rms=result["joint_reprojection_rms_px"] if result else None,
                     sigma=result["random_uncertainty_mm"] if accepted else None,
                     edgeSamples=result.get("edge_samples", 0) if accepted else 0,
                     length=result["length_mm"] if accepted else None,
                     width=result["width_mm"] if accepted else None)
        if collect:
            self.frames.append(entry)
        if collect and accepted and frame_id not in self.observations:
            self.observations[frame_id] = dimension_observation(result, left, right)
            if len(self.observations) > 8:
                self.observations.pop(next(iter(self.observations)))
            try:
                self.precise = refine_dimensions(rig, list(self.observations.values()))
            except np.linalg.LinAlgError:
                self.precise = None
        overlay = None
        readout = dict(**entry, frames=list(self.frames), precise=self.precise, preciseCount=len(self.observations))
        if draw_overlay:
            overlay = (measurement_overlay(views, (left, right), result, accepted) if result else np.hstack(eyes))
        else:
            readout["outline"] = (dict(observed=[left.tolist(), right.tolist()],
                                       projected=result["projected_corners_px"], accepted=accepted) if result else None)
        observation = StereoObservation(left, right, result) if accepted and not collect else None
        return readout, overlay, observation


class TrackedMeasurement:
    STATES = {
        "waiting_calibration": "已检测目标，等待与当前分辨率匹配的双目标定。",
        "waiting_target": "等待左右目同时检测到待测目标。",
        "unpaired": "左右目检测框未通过极线或深度范围检查。",
        "ambiguous": "存在多个相近候选，移动或隔离待测物后继续。",
        "appearance_mismatch": "两目候选的纹理不一致，暂不输出尺寸。",
        "identity_mismatch": "当前框内外观与上次 YOLO 检测不同，等待重新确认目标。",
        "lost": "当前目标暂时丢失，等待重新匹配。",
    }

    def __init__(self, weights, target, detect_every=3, *, neural=False, yolo_input=(640, 640)):
        self.weights, self.target = weights, target
        self.detector = self.scope = None
        self.track = StereoTrack()
        self.flow = StereoFlow(detect_every)
        self.session = MeasurementSession()
        self.neural = neural
        self.yolo_input = yolo_input
        self.verified_since = None

    def target_roi(self, detection, image):
        x1, y1, x2, y2 = detection.box
        height, width = image.shape[:2]
        margin = round(np.clip(.04 * min(x2 - x1, y2 - y1), 4, 18))
        return dict(detections=[dict(name=self.target, confidence=detection.confidence,
                                     xyxy=[max(0, x1 - margin), max(0, y1 - margin),
                                           min(width, x2 + margin), min(height, y2 + margin)])])

    def __call__(self, sequence, frame_id, revision, epoch, timestamp, eyes, rig, rectification, calibration=None):
        start = perf_counter()
        scope = (revision, epoch)
        if scope != self.scope:
            self.track.reset()
            self.flow.clear()
            self.session.clear()
            self.verified_since = None
            self.scope = scope
        if self.detector is None:
            self.detector = YoloDetector(self.weights, ROOT / "stereo-calib/models/coco.names", self.target,
                                         input_size=self.yolo_input)
        previous_id = self.track.id
        proposal = self.flow.predict(eyes, timestamp) if rig else None
        gray, pair, detection_source = None, None, "yolo"
        if proposal:
            observations, gray = proposal
            pair, state = self.track.update(observations, rig, rectification, timestamp, images=eyes,
                                            detector_frame=False)
            if pair is not None:
                detection_source = "flow"
        if pair is None:
            gray = None
            observations = [self.detector.detect(eye) for eye in eyes]
            pair, state = self.track.update(observations, rig, rectification, timestamp, images=eyes)
        if previous_id != self.track.id:
            self.session.clear()
        specs = None
        if pair is not None:
            chosen = [eye[index] for eye, index in zip(observations, pair)]
            specs = [self.target_roi(d, eye) for d, eye in zip(chosen, eyes)]
            if any(d.confidence < DETECTOR_CONFIDENCE for d in chosen):
                detection_source = "yolo_stereo"
        readout, _, observation = self.session.measure(
            sequence, frame_id, eyes, rig, specs, self.target, Path(), self.STATES.get(state),
            draw_overlay=False, collect=not self.neural,
            min_confidence=WEAK_CONFIDENCE if detection_source == "yolo_stereo" else DETECTOR_CONFIDENCE)
        if not readout["accepted"]:
            self.verified_since = None
        elif self.verified_since is None or previous_id != self.track.id:
            self.verified_since = sequence
        if (readout["accepted"] and detection_source != "yolo_stereo" and self.flow.detect_every > 1
                and all(sum(d.confidence >= DETECTOR_CONFIDENCE for d in eye) == 1 for eye in observations)):
            self.flow.remember(eyes, chosen, timestamp, gray=gray)
        else:
            self.flow.clear()
        if pair is None:
            # Previous dimensions remain in the chart while the live result goes blank.
            readout["precise"] = None
        boxes = [[dict(xyxy=d.box, confidence=d.confidence, tracked=pair is not None and pair[side] == index)
                  for index, d in enumerate(eye) if d.confidence >= DETECTOR_CONFIDENCE
                  or (pair is not None and pair[side] == index)] for side, eye in enumerate(observations)]
        height, width = eyes[0].shape[:2]
        tracking = dict(size=[width, height], images=[PreviewImage(eye, max_width=960) for eye in eyes],
                        boxes=boxes, id=self.track.id, label=self.target, state=state, source=detection_source,
                        appearance=self.track.appearance, verifiedSince=self.verified_since,
                        outline=readout.pop("outline"), detectorSize=list(self.yolo_input))
        result = dict(sequence=sequence, id=frame_id, revision=revision,
                      measurement=dict(**readout, tracking=tracking, reference=None, method="YOLOv8n 双目追踪",
                                       timeMs=round((perf_counter() - start) * 1000)))
        if self.neural:
            result["measurement"].update(length=None, width=None, sigma=None)
            if observation is not None and detection_source != "yolo_stereo":
                observation = observation.capture_scene(eyes)
            result["_fusion"] = observation
        return result, None


class StereoPipeline:
    def __init__(self, temp, calibration=None, las2=None, target="keyboard",
                 *, las2_width=480, cpu_threads=2, measurement_mode="board"):
        self.temp = temp
        self.board = make_board()
        marker_params = cv2.aruco.DetectorParameters()
        marker_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.CharucoDetector(self.board, detectorParams=marker_params)
        self.data = self.rig = self.maps = self.matcher = self.las2 = None
        self.las2_path, self.target = las2, target
        self.measurement_mode = measurement_mode
        self.las2_width, self.cpu_threads = las2_width, cpu_threads
        self.model_revision = None
        self.on_las2_forward = None
        self.measurements, self.views = MeasurementSession(), []
        self.revision = 0
        if calibration:
            self.configure(calibration)

    def configure(self, data):
        rig = StereoRig(data)
        if rig.left.size != rig.right.size:
            raise ValueError("Both calibration views must have the same size")
        r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
            rig.left.K, rig.left.D, rig.right.K, rig.right.D, rig.left.size,
            rig.R, rig.T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        if p2[0, 3] >= 0 or abs(p2[1, 3]) > abs(p2[0, 3]):
            raise ValueError("Expected horizontal stereo with positive left disparity; check the eye order")
        maps = [cv2.initUndistortRectifyMap(cam.K, cam.D, rot, proj, cam.size, cv2.CV_16SC2)
                for cam, rot, proj in ((rig.left, r1, p1), (rig.right, r2, p2))]
        calibration = dict(data, left_camera_rectification_transform=r1.tolist(),
                           right_camera_rectification_transform=r2.tolist(), projection_matrix_left=p1.tolist(),
                           projection_matrix_right=p2.tolist(), perspective_transformation_matrix_Q=q.tolist())
        self.rig, self.data, self.maps, self.p1, self.p2 = rig, calibration, maps, p1, p2
        self.reset_measurement()
        self.revision += 1

    def reset_measurement(self):
        self.measurements.clear()

    def corners(self, eyes):
        result = []
        for image in eyes:
            xy, ids, _, _ = self.detector.detectBoard(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            result.append(dict(zip(ids.ravel().tolist(), xy.reshape(-1, 2))) if ids is not None else {})
        return result

    def capture(self, detected, size):
        ids = sorted(detected[0].keys() & detected[1].keys())
        if len(ids) < 12:
            raise ValueError("Need 12 or more common ChArUco corners in the current frame")
        if self.views and size != self.capture_size:
            raise ValueError("Image size changed; clear calibration samples first")
        if any(ids == old_ids and np.mean(np.linalg.norm(
            np.asarray([detected[0][i] for i in ids]) - old_left, axis=1)) < 4
               for old_ids, old_left, _ in self.views):
            raise ValueError("Move or tilt the board before capturing another sample")
        if len(self.views) >= 24:
            raise ValueError("24 samples already collected; solve or clear the samples")
        self.capture_size = size
        self.views.append((ids, *[[eye[i] for i in ids] for eye in detected]))

    def solve(self):
        if len(self.views) < 8:
            raise ValueError("Capture at least eight stereo views at varied poses")
        self.configure(solve_board(self.views, self.capture_size, self.board))
        return self.data

    def classical(self, eyes):
        size = (min(640, eyes[0].shape[1]), 0)
        scale = size[0] / eyes[0].shape[1]
        size = (size[0], round(eyes[0].shape[0] * scale))
        if size[0] < 64 or size[1] < 32:
            raise ValueError("Depth requires at least 64 × 32 pixels per eye")
        if self.matcher is None or self.match_size != size:
            num_disp = max(16, min(192, (size[0] // 4 // 16) * 16))
            self.matcher = cv2.StereoSGBM_create(numDisparities=num_disp, blockSize=5, P1=200, P2=800,
                                                  uniquenessRatio=10, speckleWindowSize=60, speckleRange=2,
                                                  disp12MaxDiff=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
            self.match_size = size
        left, right = (cv2.resize(eye, size, interpolation=cv2.INTER_AREA) for eye in eyes)
        gray = [cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY) for eye in (left, right)]
        disp = self.matcher.compute(*gray).astype(np.float32) / 16
        p1, p2 = self.p1.copy(), self.p2.copy()
        resize = [[scale], [size[1] / eyes[0].shape[0]]]
        p1[:2] *= resize
        p2[:2] *= resize
        return left, disp, p1, p2, None

    def model_depth(self, eyes, calibration, revision, *, target=None):
        if self.las2 is None or self.model_revision != revision:
            if not self.las2_path.is_file():
                raise ValueError("缺少 LAS2-S 权重。Windows 运行 setup.ps1 -Inference CPU，"
                                 "或通过 --las2 指定 LAS2_S.pth。")
            import torch
            from examples.run_lite_stereo_rocm import StereoDepth
            torch.set_num_threads(self.cpu_threads)
            path = self.temp / "active-calibration.json"
            path.write_text(json.dumps(calibration), encoding="utf-8")
            height, width = eyes[0].shape[:2]
            scale = min(1., self.las2_width / width)
            if min(round(width * scale), round(height * scale)) < 64:
                raise ValueError("LAS2-S requires both input dimensions to be at least 64 pixels")
            self.las2 = StereoDepth(path, self.las2_path, scale, 192, device="cpu", warmup=False)
            self.las2.before_forward = self.on_las2_forward
            self.model_revision = revision
        engine = self.las2
        p1, p2 = engine.P1.copy(), engine.P2.copy()
        p1[:2] *= engine.scale
        p2[:2] *= engine.scale
        window = None
        if target is not None:
            rig, observation = target
            window = stereo_window(observation, rig, (engine.out_w, engine.out_h),
                                   (engine.R1, engine.R2), (p1, p2))
        if window is not None:
            left, disp, forward_seconds = engine.infer_region(*eyes, window)
            x, y, _, _ = window
            for projection in (p1, p2):
                projection[:2, 2] -= (x, y)
        else:
            left, disp, _, forward_seconds = engine.infer(*eyes)
        return left, disp, p1, p2, forward_seconds * 1000, window

    def measure(self, seq, eyes, detected, frame, base, frame_id):
        reference, reason = None, None
        if self.measurement_mode == "manifest":
            specs = [frame[key] for key in ("left", "right")] if frame else None
            method = "清单标注"
            reason = "当前帧的清单没有提供两目角点或检测框。"
        else:
            method = "标定板四角"
            square = (self.data.get("live_quality") or {}).get("square_length_mm", BoardConfig.SQUARE_LENGTH * 1000)
            reference = [round(cells * square, 3) for cells in (7, 4)]
            specs = None
            if all(all(k in eye for k in BOARD_IDS) for eye in detected):
                specs = [{"corners_px": [eye[k] for k in BOARD_IDS]} for eye in detected]
            reason = "两目均需看见板面角点 11、18、58、51。"
        readout, overlay, _ = self.measurements.measure(
            seq, frame_id, eyes, self.rig, specs, self.target, base, reason)
        return dict(**readout, overlay=PreviewImage(overlay, max_width=1920), reference=reference, method=method)

    def calibration_matches(self, eyes):
        if eyes[0].shape != eyes[1].shape:
            raise ValueError("Left and right images must have identical dimensions")
        return self.rig is not None and self.rig.left.size == eyes[0].shape[1::-1]

    def rectify(self, eyes):
        return [cv2.remap(image, *mapping, cv2.INTER_LINEAR) for image, mapping in zip(eyes, self.maps)]

    def calibration_view(self, eyes, detected, rectified):
        height, width = eyes[0].shape[:2]
        after = None
        ids = sorted(detected[0].keys() & detected[1].keys())

        def pairs(corners):
            return [np.concatenate([corners[0][i], corners[1][i]]).round(2).tolist() for i in ids]

        if rectified is not None:
            after = []
            if ids:
                cameras = (self.rig.left, self.rig.right)
                keys = ("left_camera_rectification_transform", "right_camera_rectification_transform")
                res = [cv2.undistortPoints(np.asarray([points[i] for i in ids]), cam.K, cam.D,
                                           R=np.asarray(self.data[key]), P=proj).reshape(-1, 2)
                       for points, cam, key, proj in zip(detected, cameras, keys, (self.p1, self.p2))]
                after = np.hstack(res).astype(float).round(2).tolist()
        return dict(size=[width, height], ids=ids, raw=[PreviewImage(im, max_width=960) for im in eyes], before=pairs(detected),
                    rectified=[PreviewImage(im, max_width=960) for im in rectified] if rectified else None, after=after,
                    baselineMm=float(np.linalg.norm(self.rig.T) * 1000) if rectified else None,
                    rms=self.data.get("rms_stereo_reprojection_error") if rectified else None,
                    source=f"当前帧 · {len(ids)} 个公共角点 · 已采集 {len(self.views)} 对")

    def depth_and_cloud(self, rectified, sequence, *, neural_input=None, include_depth_view=True,
                        include_cloud=True, on_depth=None, target=None):
        start = perf_counter()
        if neural_input:
            left, disp, p1, p2, forward_ms, window = self.model_depth(*neural_input, target=target)
        else:
            left, disp, p1, p2, forward_ms = self.classical(rectified)
            window = None
        delta = disp - (p1[0, 2] - p2[0, 2])
        depth = np.full_like(disp, np.nan)
        np.divide(-1000 * p2[0, 3], delta, out=depth, where=np.isfinite(delta) & (disp > 0) & (delta > 0))
        if on_depth is not None:
            on_depth(depth, p1, window)
        label = "LAS2-S · CPU 推理" if neural_input else "SGBM · CPU 几何匹配"
        inference = make_depth_view(left, disp, depth, label, (perf_counter() - start) * 1000) if include_depth_view else None
        if inference is not None and forward_ms is not None:
            inference["source"] += f" · 模型前向 {forward_ms:.0f} ms · PyTorch {self.cpu_threads} 线程"
        if not include_cloud:
            return inference, None, None
        step = max(3, math.ceil(left.shape[1] / 50))
        xyz, rgb, faces = depth_surface(depth / 1000, left, p1, step=step, max_depth_m=4, max_edge_m=.12)
        points = [[*pos, *col] for pos, col in zip(xyz.round(5).tolist(), rgb.tolist())]
        mesh_id = f"las2-{sequence}" if neural_input else str(sequence)
        cloud = dict(points=points, faces=faces.tolist(), meshUrl=f"/api/mesh/{mesh_id}.ply" if len(faces) else None,
                     source=f"帧 #{sequence} · {label} · 每 {step} px 采样 · 0–4 m")
        return inference, cloud, (xyz, rgb, faces)

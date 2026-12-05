"""Run the stereo workbench on localhost with a bounded, latest-frame stream."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import tempfile
from threading import Condition, Event, Lock, Thread
from time import monotonic, perf_counter
from urllib.parse import parse_qs, urlsplit

from live_pipeline import (ROOT, ImagePairs, Simulation, StereoPipeline, TrackedMeasurement,
                           cv2, encode_preview, make_board, np, read_json)
from auto_calibration import AutoCalibration, CalibrationQualityError, solve_validated
from neural_measurement import NeuralMeasurement
from stereo_calib.camera import DEFAULT_DEVICE, video_capture

DOCS = ROOT / "docs"
API_ERRORS = (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError, cv2.error)
PREVIEW_VIEWS = ("calibration", "cloud")
LAS2_INTERVAL_SECONDS = 5.


class LiveCamera:
    label = "相机 · 同步拼接双目"

    def __init__(self, device, width, height):
        self.cap = video_capture(device)
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError(f"Cannot open stereo camera {device}")
        self.shape = (height, width * 2)
        self.stop = Event()
        self.latest = None
        self.error = None
        self.last_read = None
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.shape[1])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.shape[0])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.thread = Thread(target=self.capture, daemon=True)
        self.thread.start()

    def capture(self):
        sequence = 0
        while not self.stop.is_set():
            ok, image = self.cap.read()
            if not ok:
                self.error = "No frame from stereo camera"
                self.stop.wait(.05)
                continue
            if image.shape[:2] != self.shape:
                self.error = f"Expected side-by-side {self.shape[::-1]}, got {image.shape[:2][::-1]}"
                self.stop.wait(.1)
                continue
            sequence += 1
            self.latest = (sequence, image)
            self.error = None

    def read(self, _sequence):
        if self.error:
            raise ValueError(self.error)
        snapshot = self.latest
        if snapshot is None or snapshot[0] == self.last_read:
            return None
        sequence, image = snapshot
        self.last_read = sequence
        return f"camera-{sequence}", np.hsplit(image, 2), None

    def close(self):
        self.stop.set()
        self.thread.join(2)
        if not self.thread.is_alive():
            self.cap.release()


class LatestTask:
    """A background processor with one pending job and versioned results."""

    def __init__(self, lock, stopped, process, on_publish=None, *, minimum_interval=0.):
        self.ready = Condition(lock)
        self.stopped, self.process = stopped, process
        self.on_publish = on_publish
        self.minimum_interval, self.next_start = minimum_interval, 0.
        self.job = self.frame = self.error = None
        self.meshes = deque(maxlen=2)
        self.version = self.generation = 0
        self.thread = Thread(target=self.run, daemon=True)

    def offer(self, *args):
        """Replace pending work. The caller holds the workbench lock."""
        self.job = (self.generation, args)
        self.ready.notify()

    def invalidate(self, *, clear=False):
        """Reject pending and in-flight results while the workbench lock is held."""
        self.generation += 1
        self.job = None
        if clear:
            self.frame = self.error = None
            self.meshes.clear()
            self.version += 1

    def snapshot(self, since):
        with self.ready:
            if self.version == since:
                return None
            return dict(version=self.version, frame=self.frame, error=self.error)

    def mark_started(self):
        with self.ready:
            self.next_start = monotonic() + self.minimum_interval

    def run(self):
        while not self.stopped.is_set():
            with self.ready:
                self.ready.wait_for(lambda: self.stopped.is_set() or self.job is not None)
                if self.stopped.is_set():
                    return
                now = monotonic()
                delay = self.next_start - now
                if delay > 0:
                    self.ready.wait(delay)
                    continue
                generation, args = self.job
                self.job = None
                self.next_start = now + self.minimum_interval
            mesh = frame = error = None
            try:
                frame, mesh = self.process(*args)
            except API_ERRORS as exc:
                error = str(exc)
            with self.ready:
                if generation != self.generation or self.stopped.is_set():
                    continue
                if mesh is not None and len(mesh[2]):
                    self.meshes.append((frame["sequence"], mesh))
                if frame is not None and self.on_publish is not None:
                    self.on_publish(frame, args)
                self.frame, self.error = frame, error
                self.version += 1
            if error:
                self.stopped.wait(1)


class Workbench:
    def __init__(self, source, pipeline, output, hz, tracker=None):
        self.source, self.pipeline, self.output = source, pipeline, output
        self.interval = 1 / hz
        self.lock, self.stop = Lock(), Event()
        self.commands, self.samples, self.meshes = deque(), deque(maxlen=12), deque(maxlen=3)
        self.tracking_previews = deque(maxlen=4)
        self.version, self.sequence = 0, 0
        self.frame, self.message, self.paused = None, "", False
        self.neural_measurement = NeuralMeasurement() if pipeline.measurement_mode == "neural" else None
        self.preview_until = {}
        self.latest_pair = None
        self.model_preview_until = 0.
        self.latest_tracked_depth = None
        self.paused_preview_requested = False
        self.full_depth_scope = None
        self.clear_depth_reference()
        self.model = (LatestTask(self.lock, self.stop, self.predict_depth, self.publish_depth,
                                 minimum_interval=LAS2_INTERVAL_SECONDS) if pipeline.las2_path else None)
        if self.model:
            pipeline.on_las2_forward = self.model.mark_started
        self.tracker = LatestTask(self.lock, self.stop, tracker, self.publish_tracking) if tracker else None
        self.tasks = [task for task in (self.model, self.tracker) if task is not None]
        quality = (pipeline.data or {}).get("live_quality")
        square_mm = quality["square_length_mm"] if quality else round(pipeline.board.getSquareLength() * 1000, 4)
        self.auto = AutoCalibration(square_mm)
        self.auto.quality = quality
        self.auto_status = self.auto.snapshot()
        self.calibration_task = LatestTask(self.lock, self.stop, self.solve_auto)
        self.calibration_version = 0
        self.workers = [*self.tasks, self.calibration_task]
        self.measurement_epoch = 0
        self.actions = ("pause", "resume", "capture", "clear", "solve", "reset_measurement", "auto_start", "auto_cancel")
        self.thread = Thread(target=self.run, daemon=True)

    def start(self):
        for task in self.workers:
            task.thread.start()
        self.thread.start()

    def close(self):
        self.stop.set()
        for task in self.workers:
            with task.ready:
                task.ready.notify()
        self.thread.join(2)
        for task in self.workers:
            task.thread.join(2)

    def snapshot(self, since, view=None):
        with self.lock:
            if self.neural_measurement and (view is None or view in PREVIEW_VIEWS):
                for product in PREVIEW_VIEWS if view is None else (view,):
                    self.preview_until[product] = monotonic() + 1.
            if self.version == since:
                return None
            frame = self.frame
            if frame is not None and view is not None:
                frame = dict(frame, stages={key: data for key, data in frame["stages"].items() if key == view},
                             errors={key: error for key, error in frame["errors"].items() if key == view})
            return dict(version=self.version, frame=frame, message=self.message, paused=self.paused,
                        source=self.source.label, sampleCount=len(self.pipeline.views), modelEnabled=self.model is not None,
                        trackingEnabled=self.tracker is not None, autoCalibration=self.auto_status,
                        neuralMeasurement=self.neural_measurement is not None,
                        hasCalibration="rms_stereo_reprojection_error" in (self.pipeline.data or {}))

    def model_snapshot(self, since, view=None):
        if self.model and self.neural_measurement and view in (None, "cloud", "inference"):
            with self.lock:
                now = monotonic()
                if self.paused and self.latest_tracked_depth and not self.paused_preview_requested:
                    latest = self.model.frame
                    if (latest is None or latest.get("inference") is None
                            or latest["sequence"] < self.latest_tracked_depth[0]):
                        self.model.offer(*self.latest_tracked_depth, True)
                    self.paused_preview_requested = True
                elif self.latest_tracked_depth and self.model.job and not self.model.job[1][-1]:
                    self.model.offer(*self.latest_tracked_depth, True)
                self.model_preview_until = now + 2.
        packet = self.model.snapshot(since) if self.model else None
        if packet is not None and packet["frame"] is not None and view is not None:
            frame = packet["frame"]
            packet["frame"] = {k: frame[k] for k in ("sequence", "id", "revision", "timeMs", view) if k in frame}
        return packet

    def publish_tracking(self, frame, args):
        # LatestTask calls this before publishing the frame under the same lock.
        images = frame["measurement"]["tracking"].get("images")
        if images:
            self.tracking_previews.append((frame["sequence"], images))
        if self.neural_measurement is not None:
            self.offer_tracked_depth(frame, args)

    def tracking_snapshot(self, since, view=None):
        packet = self.tracker.snapshot(since) if self.tracker else None
        if packet and packet["frame"] and view == "preview":
            frame = packet["frame"]
            measure = frame["measurement"]
            images = [f"/api/tracking/{frame['sequence']}/{side}.jpg" for side in ("left", "right")]
            packet["frame"] = dict(frame, measurement=dict(measure, tracking=dict(measure["tracking"], images=images)))
        return packet

    def tracking_image(self, sequence, side):
        with self.lock:
            images = next((pair for seq, pair in self.tracking_previews if seq == sequence), None)
        return images[side].jpeg() if images is not None else None

    def enqueue(self, request):
        name = request.get("action")
        payload = request.get("squareMm") if name == "auto_start" else request.get("sequence")
        if name not in self.actions or (name == "capture" and type(payload) is not int):
            raise ValueError("Invalid command")
        if name == "auto_start" and (type(payload) not in (int, float) or not 5 <= payload <= 100):
            raise ValueError("棋盘格边长须在 5–100 mm。")
        with self.lock:
            if len(self.commands) >= 8:
                raise ValueError("Too many queued commands")
            self.commands.append((name, payload))

    def use_calibration(self, data):
        with self.lock:
            self.latest_tracked_depth = None
            self.clear_depth_reference()
            self.latest_pair = None
            self.frame = None
            self.meshes.clear()
            self.tracking_previews.clear()
            for task in self.tasks:
                task.invalidate(clear=True)
        if self.output:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                             dir=self.output.parent) as stream:
                staging = Path(stream.name)
            try:
                staging.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")
                staging.replace(self.output)
            finally:
                staging.unlink(missing_ok=True)

    @staticmethod
    def solve_auto(views, size, square_mm):
        try:
            return {"data": solve_validated(views, size, square_mm)}, None
        except CalibrationQualityError as exc:
            return {"failure": str(exc), "quality": exc.quality}, None

    def finish_auto(self):
        packet = self.calibration_task.snapshot(self.calibration_version)
        if packet is None:
            return
        self.calibration_version = packet["version"]
        if self.auto.phase != "solving":
            return
        result = packet["frame"]
        if packet["error"]:
            self.auto.rejected(packet["error"])
        elif result.get("failure"):
            self.auto.rejected(result["failure"], result["quality"])
        else:
            try:
                self.pipeline.configure(result["data"])
            except API_ERRORS as exc:
                self.auto.rejected(str(exc))
            else:
                self.auto.phase, self.auto.hint = "applied", "留出帧验证通过，新标定已应用到深度与测量。"
                self.auto.quality = result["data"]["live_quality"]
                try:
                    self.use_calibration(self.pipeline.data)
                except OSError as exc:
                    self.auto.hint += f" 保存失败：{exc}。仍可从页面下载。"
        with self.lock:
            self.auto_status = self.auto.snapshot()
            self.version += 1

    def apply_commands(self):
        with self.lock:
            pending = list(self.commands)
            self.commands.clear()
        for name, payload in pending:
            try:
                if name in ("pause", "resume"):
                    with self.lock:
                        self.paused = name == "pause"
                        self.paused_preview_requested = False
                        for task in self.tasks:
                            task.invalidate()
                    msg = ""
                elif name == "capture":
                    sample = next((s for seq, *s in self.samples if seq == payload), None)
                    if sample is None and self.frame and self.frame["sequence"] == payload and self.latest_pair:
                        eyes, detected = self.latest_pair
                        sample = (detected if detected is not None else self.pipeline.corners(eyes), eyes[0].shape[1::-1])
                    if sample is None:
                        raise ValueError("Frame has expired; capture the current frame")
                    self.pipeline.capture(*sample)
                    msg = f"已采集 {len(self.pipeline.views)} 对"
                elif name == "clear":
                    self.pipeline.views.clear()
                    msg = "已清空待标定样本"
                elif name in ("auto_start", "auto_cancel"):
                    with self.lock:
                        self.calibration_task.invalidate(clear=True)
                        self.calibration_version = self.calibration_task.version
                    if name == "auto_start":
                        self.auto.start(payload, perf_counter())
                    else:
                        self.auto.cancel()
                    msg = ""
                elif name == "reset_measurement":
                    self.pipeline.reset_measurement()
                    self.measurement_epoch += 1
                    with self.lock:
                        if self.tracker:
                            self.tracker.invalidate(clear=True)
                            self.tracking_previews.clear()
                        if self.model and self.neural_measurement:
                            self.latest_tracked_depth = None
                            self.clear_depth_reference()
                            self.model.invalidate(clear=True)
                        if self.frame:
                            stages = dict(self.frame["stages"])
                            stages.pop("measurement", None)
                            self.frame = dict(self.frame, stages=stages)
                    msg = "已开始新一组尺寸测量"
                else:
                    data = self.pipeline.solve()
                    with self.lock:
                        self.calibration_task.invalidate(clear=True)
                        self.calibration_version = self.calibration_task.version
                    self.auto.cancel("")
                    self.use_calibration(data)
                    msg = f"已应用新标定 · RMS {data['rms_stereo_reprojection_error']:.3f} px"
            except API_ERRORS as exc:
                msg = str(exc)
            with self.lock:
                self.message = msg
                self.auto_status = self.auto.snapshot()
                self.version += 1

    def run(self):
        while not self.stop.is_set():
            tick = monotonic()
            self.apply_commands()
            self.finish_auto()
            if self.auto.expire(perf_counter()):
                with self.lock:
                    self.auto_status = self.auto.snapshot()
                    self.version += 1
            if not self.paused:
                try:
                    pair = self.source.read(self.sequence + 1)
                    if pair is not None:
                        self.process(*pair)
                except API_ERRORS as exc:
                    with self.lock:
                        if str(exc) != self.message:
                            self.message = str(exc)
                            self.frame = None
                            self.latest_pair = None
                            self.latest_tracked_depth = None
                            self.tracking_previews.clear()
                            self.clear_depth_reference()
                            for task in self.tasks:
                                task.invalidate(clear=True)
                            self.version += 1
            if self.neural_measurement:
                self.refresh_previews()
            self.stop.wait(max(.015, self.interval - (monotonic() - tick)))

    def clear_depth_reference(self):
        self.depth_reference = None
        self.depth_reused = False
        self.depth_after = 0

    def matching_depth_reference(self, job):
        _, _, revision, _, _, (epoch, target_id, verified_since, _, observation) = job
        if observation is None or observation.scene is None or self.depth_reference is None:
            return None
        scope, reference_seq, reference = self.depth_reference
        latest = observation.scene
        if scope == (revision, epoch, verified_since, target_id) and latest.matches(reference):
            return reference_seq
        return None

    def publish_depth(self, frame, args):
        # Called under the workbench lock only for results still in this generation.
        if self.neural_measurement is None:
            return
        fused = frame["fused"]
        _, _, revision, _, _, (epoch, target_id, verified_since, _, observation), *_ = args
        if (observation is not None and observation.scene is not None and fused and fused["accepted"]
                and fused["seq"] >= self.depth_after):
            self.depth_reference = ((revision, epoch, verified_since, target_id), fused["seq"], observation.scene)
        else:
            self.depth_reference = None
            self.depth_reused = False

    def offer_tracked_depth(self, frame, args):
        sequence, frame_id, revision, epoch, _, eyes, rig, _, calibration = args
        observation = frame.pop("_fusion", None)
        track = frame["measurement"]["tracking"]
        if self.model is None:
            return
        if rig is None:
            if self.latest_tracked_depth is not None:
                self.latest_tracked_depth = None
                self.clear_depth_reference()
                self.model.invalidate(clear=True)
            return
        previous_observation = self.latest_tracked_depth[-1][-1] if self.latest_tracked_depth else None
        job = (sequence, frame_id, revision, calibration, eyes,
               (epoch, track["id"], track["verifiedSince"], rig, observation))
        self.latest_tracked_depth = job
        preview = monotonic() < self.model_preview_until
        matching = self.matching_depth_reference(job)
        if matching is not None:
            self.depth_reused = True
            track["depthReference"] = matching
        if observation is None:
            self.clear_depth_reference()
        elif self.depth_reused and matching is None:
            self.depth_after = sequence
            self.depth_reference = None
            self.depth_reused = False
        track["depthAfter"] = self.depth_after
        if observation is not None or preview:
            self.model.offer(*job, preview)
        elif previous_observation is not None:
            self.model.invalidate(clear=True)

    def can_retry_depth(self, scope, sequence):
        with self.lock:
            if self.paused or self.stop.is_set() or self.latest_tracked_depth is None or sequence < self.depth_after:
                return False
            _, _, revision, _, _, fusion = self.latest_tracked_depth
            epoch, target_id, verified_since, _, observation = fusion
            return observation is not None and scope == (revision, epoch, verified_since, target_id)

    def predict_depth(self, sequence, frame_id, revision, calibration, eyes, fusion=None, preview=True):
        start = perf_counter()
        fused = None
        options = {}
        cropped = False
        full_retry = False
        depth = cloud = mesh = None
        if fusion is not None:
            epoch, target_id, verified_since, rig, observation = fusion
            scope = (revision, epoch, verified_since, target_id)
            if not preview and observation is not None and self.neural_measurement.geometry_conflicts(scope, observation):
                fused = self.neural_measurement.reject_size_jump(sequence, scope)
            rotation = np.asarray(calibration["left_camera_rectification_transform"])
            full_retry = observation is not None and scope == self.full_depth_scope and fused is None
            if full_retry:
                self.full_depth_scope = None
            target = (rig, observation) if observation is not None and not preview and not full_retry else None

            def on_depth(depth, projection, window):
                nonlocal fused, cropped
                cropped = window is not None
                fused = self.neural_measurement.evaluate(
                    sequence, frame_id, scope, rig, observation, depth, projection, rotation)
                fused["modelWindow"] = list(window[2:]) if cropped else None

            options = dict(on_depth=on_depth, include_depth_view=preview, include_cloud=preview, target=target)
        if fused is None:
            depth, cloud, mesh = self.pipeline.depth_and_cloud(
                None, sequence, neural_input=(eyes, calibration, revision), **options)
        if cropped and not fused["accepted"] and not fused.get("sizeJump") and self.can_retry_depth(scope, sequence):
            self.full_depth_scope = scope
            fused["fullFramePending"] = True
        if fused is not None:
            fused["verifiedSince"] = verified_since
            if full_retry:
                fused["fullFrameRetry"] = True
        return dict(sequence=sequence, id=frame_id, revision=revision, fused=fused,
                    timeMs=round((perf_counter() - start) * 1000), inference=depth, cloud=cloud), mesh

    def render_previews(self, views, eyes, detected, calibrated, seq):
        pipeline = self.pipeline
        stages, errors, mesh = {}, {}, None
        rectified = pipeline.rectify(eyes) if calibrated and views else None
        if "calibration" in views:
            stages["calibration"] = pipeline.calibration_view(eyes, detected, rectified)
        if "cloud" in views and calibrated:
            try:
                depth, stages["cloud"], mesh = pipeline.depth_and_cloud(
                    rectified, seq, include_depth_view=self.model is None)
                if depth is not None:
                    stages["inference"] = depth
            except API_ERRORS as exc:
                errors.update(inference=str(exc), cloud=str(exc))
        return stages, errors, mesh

    def active_previews(self):
        if self.neural_measurement is None:
            return set(PREVIEW_VIEWS)
        with self.lock:
            now = monotonic()
            return {view for view, until in self.preview_until.items() if until > now}

    def refresh_previews(self):
        # A tab can be requested after the camera stopped providing new pairs
        # or while playback is paused. Render that panel on the same frozen pair.
        frame = self.frame
        if frame is None or self.latest_pair is None:
            return
        missing = self.active_previews() - frame["stages"].keys() - frame["errors"].keys()
        if not missing:
            return
        eyes, detected = self.latest_pair
        seq = frame["sequence"]
        try:
            if "calibration" in missing and detected is None:
                detected = self.pipeline.corners(eyes)
                self.latest_pair = (eyes, detected)
                self.samples.append((seq, detected, eyes[0].shape[1::-1]))
            stages, errors, mesh = self.render_previews(missing, eyes, detected, frame["calibrated"], seq)
        except API_ERRORS as exc:
            stages, errors, mesh = {}, dict.fromkeys(missing, str(exc)), None
        with self.lock:
            if mesh is not None and len(mesh[2]):
                self.meshes.append((seq, mesh))
            self.frame = dict(frame, stages={**frame["stages"], **stages}, errors={**frame["errors"], **errors})
            self.version += 1

    def process(self, frame_id, eyes, spec):
        start = perf_counter()
        self.sequence += 1
        seq = self.sequence
        pipeline = self.pipeline
        calibrated = pipeline.calibration_matches(eyes)
        views = self.active_previews()
        detected = None
        if "calibration" in views or self.auto.phase == "collecting":
            detected = pipeline.corners(eyes)
            self.samples.append((seq, detected, eyes[0].shape[1::-1]))
        submit_auto = detected is not None and self.auto.observe(detected, eyes, start)
        stages, errors, mesh = self.render_previews(views, eyes, detected, calibrated, seq)
        if calibrated:
            if self.tracker is None:
                try:
                    stages["measurement"] = pipeline.measure(seq, eyes, detected, spec, getattr(self.source, "base", Path()), frame_id)
                except API_ERRORS as exc:
                    errors["measurement"] = str(exc)
        else:
            errors = dict.fromkeys(("inference", "measurement", "cloud"),
                                   "需要与当前输入分辨率匹配的双目标定。")
        next_frame = dict(sequence=seq, id=frame_id, revision=pipeline.revision, calibrated=calibrated,
                          timeMs=round((perf_counter() - start) * 1000), stages=stages, errors=errors)
        with self.lock:
            self.latest_pair = (eyes, detected)
            if mesh is not None and len(mesh[2]):
                self.meshes.append((seq, mesh))
            self.frame = next_frame
            self.auto_status = self.auto.snapshot()
            self.version += 1
            if submit_auto:
                self.calibration_task.offer(tuple(self.auto.views), self.auto.size, self.auto.square_mm)
            if self.model and calibrated and self.neural_measurement is None:
                self.model.offer(seq, frame_id, pipeline.revision, pipeline.data, eyes)
            if self.tracker:
                rig = pipeline.rig if calibrated else None
                params = None
                if rig:
                    data = pipeline.data
                    params = (np.asarray(data["left_camera_rectification_transform"]),
                              np.asarray(data["right_camera_rectification_transform"]), pipeline.p1, pipeline.p2)
                self.tracker.offer(seq, frame_id, pipeline.revision, self.measurement_epoch,
                                   start, eyes, rig, params, pipeline.data)

    def mesh(self, sequence, neural=False):
        if neural and self.model is None:
            return None
        with self.lock:
            cache = self.model.meshes if neural else self.meshes
            mesh = next((m for seq, m in cache if seq == sequence), None)
        if mesh is None:
            return None
        xyz, rgb, faces = mesh
        # ASCII PLY for the browser's bounded sample. Copy-free while processing later frames.
        stream = BytesIO()
        header = (f"ply\nformat ascii 1.0\ncomment metres\nelement vertex {len(xyz)}\n"
                  "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                  f"property uchar green\nproperty uchar blue\nelement face {len(faces)}\n"
                  "property list uchar int vertex_indices\nend_header\n")
        stream.write(header.encode("ascii"))
        np.savetxt(stream, np.column_stack((xyz, rgb)), fmt="%.5f %.5f %.5f %d %d %d")
        np.savetxt(stream, np.column_stack((np.full(len(faces), 3), faces)), fmt="%d")
        return stream.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if code not in (200, 202, 204, 302):
            super().log_request(code, size)

    def send(self, data, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, payload, status=200):
        self.send(json.dumps(payload, ensure_ascii=False, allow_nan=False, default=encode_preview).encode("utf-8"),
                  "application/json; charset=utf-8", status)

    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        url = urlsplit(self.path)
        path = url.path
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/demo/index.html?live=1")
            self.end_headers()
        elif path == "/favicon.ico":
            self.send(b"", "image/x-icon", 204)
        elif path in ("/api/frame", "/api/model", "/api/tracking"):
            try:
                since = int(parse_qs(url.query).get("since", [-1])[0])
            except ValueError:
                self.send_error(400)
                return
            worker = self.server.workbench
            if path == "/api/frame":
                view = parse_qs(url.query).get("view", [None])[0]
                if view not in (None, "status", "calibration", "cloud", "inference", "measurement"):
                    self.send_error(400, "Unknown view")
                    return
                snapshot = worker.snapshot(since, view)
            elif path == "/api/model":
                view = parse_qs(url.query).get("view", [None])[0]
                if view not in (None, "cloud", "inference", "fused"):
                    self.send_error(400, "Unknown model view")
                    return
                snapshot = worker.model_snapshot(since, view)
            else:
                view = parse_qs(url.query).get("view", [None])[0]
                if view not in (None, "preview"):
                    self.send_error(400, "Unknown tracking view")
                    return
                snapshot = worker.tracking_snapshot(since, view)
            if snapshot is None:
                self.send(b"", "application/json", 204)
            else:
                self.json(snapshot)
        elif path.startswith("/api/tracking/"):
            sequence, _, side = path.removeprefix("/api/tracking/").partition("/")
            sides = {"left.jpg": 0, "right.jpg": 1}
            data = None
            if sequence.isascii() and sequence.isdecimal() and len(sequence) <= 18 and side in sides:
                try:
                    data = self.server.workbench.tracking_image(int(sequence), sides[side])
                except API_ERRORS:
                    self.send_error(500, "Unable to encode preview")
                    return
            if data is None:
                self.send_error(404, "This preview expired")
            else:
                self.send(data, "image/jpeg")
        elif path.startswith("/api/mesh/") and path.endswith(".ply"):
            stem = Path(path).stem
            seq = stem.removeprefix("las2-")
            mesh = self.server.workbench.mesh(int(seq), neural=seq != stem) if seq.isascii() and seq.isdecimal() else None
            if mesh:
                self.send(mesh, "application/octet-stream")
            else:
                self.send_error(404, "This mesh expired; download the current frame")
        elif path == "/api/calibration":
            data = self.server.workbench.pipeline.data
            if data and "rms_stereo_reprojection_error" in data:
                self.json(data)
            else:
                self.send_error(404)
        else:
            from urllib.parse import unquote
            rel = unquote(path).lstrip("/")
            file = (DOCS / rel).resolve()
            if rel == "README.md" or rel == "samples/board/observations.json":
                file = ROOT / rel
            elif not file.is_relative_to(DOCS):
                self.send_error(404)
                return
            if file.is_file():
                mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                self.send(file.read_bytes(), mime)
            else:
                self.send_error(404)

    def do_POST(self):
        if self.path != "/api/control":
            self.send_error(404)
            return
        expected = f"http://127.0.0.1:{self.server.server_port}"
        if self.headers.get("Origin", expected) != expected or self.headers.get("Host") != expected[7:]:
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 1024:
                raise ValueError("Expected a short JSON command")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            self.server.workbench.enqueue(data)
            self.json({"queued": True}, 202)
        except (ValueError, UnicodeError) as exc:
            self.json({"error": str(exc)}, 400)


def parse_yolo_input(value):
    try:
        width, height = (int(side) for side in value.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT, for example 640x384") from exc
    if any(not 64 <= side <= 2048 or side % 32 for side in (width, height)):
        raise argparse.ArgumentTypeError("YOLO input dimensions must be multiples of 32 between 64 and 2048")
    return width, height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pairs", type=Path, help="directory with synchronized left/ and right/ images")
    mode.add_argument("--manifest", type=Path, help="stereo measurement manifest with paired raw images")
    mode.add_argument("--camera", nargs="?", const=DEFAULT_DEVICE, help="Windows index or Linux /dev/videoN")
    parser.add_argument("--calib", type=Path)
    parser.add_argument("--save-calib", type=Path, help="write a successful interactive calibration to a new JSON path")
    parser.add_argument("--las2", type=Path, help="explicitly enable real LAS2-S inference on CPU with this checkpoint")
    parser.add_argument("--las2-width", type=int, default=480,
                        help="maximum LAS2-S input width, preserving aspect ratio (default: 480)")
    parser.add_argument("--cpu-threads", type=int, default=2, help="PyTorch intra-op threads for LAS2-S (default: 2)")
    parser.add_argument("--yolo", type=Path, help="replace the default stereo-calib/models/yolov8n.onnx weights")
    parser.add_argument("--yolo-input", type=parse_yolo_input, default=(640, 640), metavar="WIDTHxHEIGHT",
                        help="static YOLO ONNX input size (default: 640x640)")
    parser.add_argument("--detect-every", type=int, choices=range(1, 7), default=3, metavar="1–6",
                        help="maximum pairs between YOLO detections during stable tracking (default: 3)")
    parser.add_argument("--measurement", choices=("neural", "yolo", "board", "manifest"), default="neural",
                        help="measurement source (default: CPU LAS2-S + YOLOv8n + stereo edges)")
    parser.add_argument("--target", help="YOLO object class (default: keyboard)")
    parser.add_argument("--width", default=1280, type=int, help="camera width per eye")
    parser.add_argument("--height", default=720, type=int, help="camera height per eye")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--hz", default=3., type=float, help="upper bound on processed pairs per second")
    args = parser.parse_args()
    if not 0 < args.hz <= 10 or not 0 <= args.port <= 65535 or not 0 < args.width <= 4096 or not 0 < args.height <= 4096:
        parser.error("Invalid port, capture resolution or processing rate (valid 0 < hz <= 10)")
    if not 256 <= args.las2_width <= 1280 or not 1 <= args.cpu_threads <= 16:
        parser.error("--las2-width must be 256–1280 and --cpu-threads must be 1–16")
    if args.save_calib and (args.save_calib.exists() or not args.save_calib.parent.is_dir()):
        parser.error("--save-calib requires a new file in an existing directory")
    for weights, suffix in ((args.las2, ".pth"), (args.yolo, ".onnx")):
        if weights and (weights.suffix.lower() != suffix or not weights.is_file()):
            parser.error(f"Missing local model checkpoint: {weights}")
    measurement = args.measurement
    if measurement == "manifest" and not args.manifest:
        parser.error("--measurement manifest requires --manifest")
    if args.yolo and measurement not in ("neural", "yolo"):
        parser.error("--yolo requires --measurement neural or yolo")
    weights = args.yolo or ROOT / "stereo-calib/models/yolov8n.onnx"
    las2 = args.las2
    if las2 is None and measurement == "neural":
        las2 = ROOT / "LiteAnyStereo/checkpoints/LAS2_S.pth"
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        source = None
        try:
            if args.camera is not None:
                source = LiveCamera(args.camera, args.width, args.height)
            elif args.pairs or args.manifest:
                source = ImagePairs(args.pairs, args.manifest)
            else:
                source = Simulation(make_board())
            data = read_json(args.calib) if args.calib else getattr(source, "calibration", None)
            target = args.target or getattr(source, "target", "keyboard")
            pipeline = StereoPipeline(Path(temp), data, las2, target, las2_width=args.las2_width,
                                      cpu_threads=args.cpu_threads, measurement_mode=measurement)
            tracking = (TrackedMeasurement(weights, target, args.detect_every,
                                           neural=measurement == "neural", yolo_input=args.yolo_input)
                        if measurement in ("neural", "yolo") else None)
            worker = server.workbench = Workbench(source, pipeline, args.save_calib, args.hz, tracking)
            worker.start()
            print(f"Stereo workbench: http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever(poll_interval=.25)
            except KeyboardInterrupt:
                pass
            finally:
                worker.close()
        except API_ERRORS as exc:
            parser.exit(2, f"live: {exc}\n")
        finally:
            if isinstance(source, LiveCamera):
                source.close()


if __name__ == "__main__":
    main()

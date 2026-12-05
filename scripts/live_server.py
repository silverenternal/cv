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

from live_pipeline import ROOT, ImagePairs, Simulation, StereoPipeline, cv2, make_board, np, read_json
from stereo_calib.camera import DEFAULT_DEVICE, video_capture

DOCS = ROOT / "docs"
API_ERRORS = (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError, cv2.error)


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


class Workbench:
    def __init__(self, source, pipeline, output, hz):
        self.source, self.pipeline, self.output = source, pipeline, output
        self.interval = 1 / hz
        self.lock, self.stop = Lock(), Event()
        self.model_ready = Condition(self.lock)
        self.commands, self.samples, self.meshes = deque(), deque(maxlen=12), deque(maxlen=3)
        self.model_meshes = deque(maxlen=2)
        self.version, self.sequence = 0, 0
        self.frame, self.message, self.paused = None, "", False
        self.model_job = self.model_frame = self.model_error = None
        self.model_version = self.model_generation = 0
        self.model_thread = Thread(target=self.run_model, daemon=True) if pipeline.las2_path else None
        self.actions = ("pause", "resume", "capture", "clear", "solve", "reset_measurement")
        self.thread = Thread(target=self.run, daemon=True)

    def start(self):
        if self.model_thread:
            self.model_thread.start()
        self.thread.start()

    def close(self):
        self.stop.set()
        with self.model_ready:
            self.model_ready.notify()
        self.thread.join(2)
        if self.model_thread:
            self.model_thread.join(2)

    def snapshot(self, since):
        with self.lock:
            if self.version == since:
                return None
            return dict(version=self.version, frame=self.frame, message=self.message, paused=self.paused,
                        source=self.source.label, sampleCount=len(self.pipeline.views), modelEnabled=self.model_thread is not None,
                        hasCalibration="rms_stereo_reprojection_error" in (self.pipeline.data or {}))

    def model_snapshot(self, since):
        with self.lock:
            if self.model_version == since:
                return None
            return dict(version=self.model_version, frame=self.model_frame, error=self.model_error)

    def enqueue(self, request):
        name, sequence = request.get("action"), request.get("sequence")
        if name not in self.actions or (name == "capture" and type(sequence) is not int):
            raise ValueError("Invalid command")
        with self.lock:
            if len(self.commands) >= 8:
                raise ValueError("Too many queued commands")
            self.commands.append((name, sequence))

    def apply_commands(self):
        with self.lock:
            pending = list(self.commands)
            self.commands.clear()
        for name, sequence in pending:
            try:
                if name in ("pause", "resume"):
                    with self.lock:
                        self.paused = name == "pause"
                        self.model_generation += 1
                        self.model_job = None
                    msg = ""
                elif name == "capture":
                    sample = next((s for seq, *s in self.samples if seq == sequence), None)
                    if sample is None:
                        raise ValueError("Frame has expired; capture the current frame")
                    self.pipeline.capture(*sample)
                    msg = f"已采集 {len(self.pipeline.views)} 对"
                elif name == "clear":
                    self.pipeline.views.clear()
                    msg = "已清空待标定样本"
                elif name == "reset_measurement":
                    self.pipeline.reset_measurement()
                    with self.lock:
                        if self.frame:
                            stages = dict(self.frame["stages"])
                            stages.pop("measurement", None)
                            self.frame = dict(self.frame, stages=stages)
                    msg = "已开始新一组尺寸测量"
                else:
                    data = self.pipeline.solve()
                    with self.lock:
                        self.frame = None
                        self.meshes.clear()
                        self.model_job = self.model_frame = self.model_error = None
                        self.model_meshes.clear()
                        self.model_generation += 1
                        self.model_version += 1
                    calibration = json.dumps(data, allow_nan=False, indent=2)
                    if self.output:
                        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                                         dir=self.output.parent) as stream:
                            staging = Path(stream.name)
                            stream.write(calibration)
                        try:
                            staging.replace(self.output)
                        finally:
                            staging.unlink(missing_ok=True)
                    msg = f"已应用新标定 · RMS {data['rms_stereo_reprojection_error']:.3f} px"
            except API_ERRORS as exc:
                msg = str(exc)
            with self.lock:
                self.message = msg
                self.version += 1

    def run(self):
        while not self.stop.is_set():
            tick = monotonic()
            self.apply_commands()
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
                            self.version += 1
            self.stop.wait(max(.015, self.interval - (monotonic() - tick)))

    def run_model(self):
        while not self.stop.is_set():
            with self.model_ready:
                self.model_ready.wait_for(lambda: self.stop.is_set() or self.model_job is not None)
                if self.stop.is_set():
                    return
                generation, sequence, frame_id, revision, calibration, eyes = self.model_job
                self.model_job = None
            mesh = result = error = None
            start = perf_counter()
            try:
                depth, cloud, mesh = self.pipeline.depth_and_cloud(
                    None, sequence, neural_input=(eyes, calibration, revision))
                result = dict(sequence=sequence, id=frame_id, revision=revision,
                              timeMs=round((perf_counter() - start) * 1000), inference=depth, cloud=cloud)
            except API_ERRORS as exc:
                error = str(exc)
            with self.lock:
                if generation != self.model_generation or self.paused or self.stop.is_set():
                    continue
                if mesh is not None and len(mesh[2]):
                    self.model_meshes.append((sequence, mesh))
                self.model_frame, self.model_error = result, error
                self.model_version += 1
            if error:
                self.stop.wait(1)

    def process(self, frame_id, eyes, spec):
        start = perf_counter()
        self.sequence += 1
        seq = self.sequence
        pipeline = self.pipeline
        detected = pipeline.corners(eyes)
        self.samples.append((seq, detected, eyes[0].shape[1::-1]))
        calibration, rectified = pipeline.calibration_view(eyes, detected)
        stages = {"calibration": calibration}
        errors = {}
        mesh = None
        if rectified is not None:
            try:
                depth, stages["cloud"], mesh = pipeline.depth_and_cloud(
                    rectified, seq, include_depth_view=self.model_thread is None)
                if depth is not None:
                    stages["inference"] = depth
            except API_ERRORS as exc:
                errors.update(inference=str(exc), cloud=str(exc))
            try:
                stages["measurement"] = pipeline.measure(seq, eyes, detected, spec, getattr(self.source, "base", Path()), frame_id)
            except API_ERRORS as exc:
                errors["measurement"] = str(exc)
        else:
            errors = dict.fromkeys(("inference", "measurement", "cloud"),
                                   "需要与当前输入分辨率匹配的双目标定。")
        next_frame = dict(sequence=seq, id=frame_id, revision=pipeline.revision,
                          timeMs=round((perf_counter() - start) * 1000), stages=stages, errors=errors)
        with self.lock:
            if mesh is not None and len(mesh[2]):
                self.meshes.append((seq, mesh))
            self.frame = next_frame
            self.version += 1
            if self.model_thread and rectified is not None:
                self.model_job = (self.model_generation, seq, frame_id, pipeline.revision, pipeline.data, eyes)
                self.model_ready.notify()

    def mesh(self, sequence, neural=False):
        with self.lock:
            cache = self.model_meshes if neural else self.meshes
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
        self.send(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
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
        elif path in ("/api/frame", "/api/model"):
            try:
                since = int(parse_qs(url.query).get("since", [-1])[0])
            except ValueError:
                self.send_error(400)
                return
            worker = self.server.workbench
            snapshot = worker.snapshot(since) if path == "/api/frame" else worker.model_snapshot(since)
            if snapshot is None:
                self.send(b"", "application/json", 204)
            else:
                self.json(snapshot)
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
    parser.add_argument("--yolo", type=Path, help="explicitly enable CPU YOLO with local YOLOv8 COCO ONNX weights")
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
            pipeline = StereoPipeline(Path(temp), data, args.las2, args.yolo, target,
                                      las2_width=args.las2_width, cpu_threads=args.cpu_threads)
            worker = server.workbench = Workbench(source, pipeline, args.save_calib, args.hz)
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

"""Exercise the real local API without a camera, model, or accelerator."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from live_pipeline import PreviewImage, Simulation, StereoPipeline, encode_preview, cv2
from live_server import LAS2_INTERVAL_SECONDS, LatestTask, Workbench, parse_yolo_input
from stereo_tracking import YoloDetector
from examples.yolo_stereo_distance import detect_onnx
from stereo_calib.utils.load_calibration import load_stereo_calibration


class LiveWorkbenchTests(unittest.TestCase):
    def test_model_interval_survives_invalidation_and_is_measured_from_forward_start(self):
        stopped, first_forward, second_forward = Event(), Event(), Event()
        starts = []

        def process(sequence):
            if sequence == 1:
                time.sleep(.06)  # Simulate loading the engine before its first forward.
            task.mark_started()
            starts.append((sequence, time.monotonic()))
            (first_forward if sequence == 1 else second_forward).set()
            return None, None

        task = LatestTask(Lock(), stopped, process, minimum_interval=.16)
        task.thread.start()
        try:
            with task.ready:
                task.offer(1)
            self.assertTrue(first_forward.wait(3))
            with task.ready:
                task.invalidate(clear=True)
                task.offer(2)
                task.offer(3)
            self.assertTrue(second_forward.wait(3))
            self.assertEqual([seq for seq, _ in starts], [1, 3])
            self.assertGreaterEqual(starts[1][1] - starts[0][1], .15)
        finally:
            stopped.set()
            with task.ready:
                task.ready.notify_all()
            task.thread.join(2)

    def test_preview_encodes_once_and_only_when_selected(self):
        image = np.zeros((160, 240, 3), dtype=np.uint8)
        preview = PreviewImage(image, max_width=120)
        with patch.object(cv2, "imencode", wraps=cv2.imencode) as encode:
            self.assertEqual(encode.call_count, 0)
            data = preview.jpeg()
            self.assertTrue(data.startswith(b"\xff\xd8"))
            self.assertIsNone(preview.encoded)
            self.assertTrue(json.dumps({"image": preview}, default=encode_preview).startswith('{"image": "data:image/jpeg;'))
            self.assertEqual(encode.call_count, 1)
            json.dumps(preview, default=encode_preview)
            self.assertEqual(encode.call_count, 1)
            self.assertEqual(encode.call_args.args[1].shape[:2], (80, 120))

    def test_tracking_preview_urls_are_lazy_versioned_and_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Simulation(StereoPipeline(Path(temp)).board)
            pipeline = StereoPipeline(Path(temp), source.calibration, measurement_mode="yolo")
            worker = Workbench(source, pipeline, None, 5, lambda *_: (None, None))
            with worker.lock:
                for seq in range(1, 6):
                    eyes = [PreviewImage(np.full((24, 32, 3), 30 * seq + tone, np.uint8)) for tone in (0, 20)]
                    frame = dict(sequence=seq, measurement={"tracking": {"images": eyes}})
                    worker.publish_tracking(frame, ())
                    worker.tracker.frame = frame
                    worker.tracker.version = seq
            with patch.object(cv2, "imencode", wraps=cv2.imencode) as encode:
                packet = worker.tracking_snapshot(-1, "preview")
                self.assertEqual(packet["frame"]["measurement"]["tracking"]["images"],
                                 ["/api/tracking/5/left.jpg", "/api/tracking/5/right.jpg"])
                json.dumps(packet)
                self.assertEqual(encode.call_count, 0)
                self.assertIsNone(worker.tracking_image(1, 0))
                right = worker.tracking_image(5, 1)
                decoded = cv2.imdecode(np.frombuffer(right, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(decoded[0, 0, 0], 170)
                self.assertIsNone(eyes[1].encoded)
                self.assertIs(worker.tracking_image(5, 1), right)
                self.assertEqual(encode.call_count, 1)
                self.assertIsNone(worker.tracking_snapshot(5, "preview"))
            worker.use_calibration(pipeline.data)
            self.assertIsNone(worker.tracking_image(5, 1))

    @contextmanager
    def launch(self, *options):
        env = dict(os.environ, OPENCV_OPENCL_RUNTIME="disabled", PYTHONUTF8="1")
        child = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts/live_server.py"), "--port", "0", "--hz", "4",
             "--measurement", "board", *options],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        try:
            line = child.stdout.readline()
            self.assertIn("http://127.0.0.1:", line)
            yield line.split()[-1].rstrip("/")
        finally:
            child.terminate()
            child.communicate(timeout=10)

    def test_frames_publish_four_products_and_pause_holds_sequence(self):
        with self.launch() as url:
            def get(path):
                with urlopen(url + path, timeout=4) as response:
                    return json.load(response)
            def command(name, sequence=None):
                content = json.dumps(dict(action=name, sequence=sequence)).encode()
                with urlopen(Request(url + "/api/control", content, {"Content-Type": "application/json"}),
                             timeout=4) as response:
                    self.assertEqual(response.status, 202)
            def wait(predicate):
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    packet = get("/api/frame")
                    if predicate(packet):
                        return packet
                    time.sleep(.05)
                self.fail("Timed out waiting for workbench state")

            first = wait(lambda p: p["frame"] is not None)["frame"]
            second = wait(lambda p: p["frame"]["sequence"] > first["sequence"] and
                          p["frame"]["stages"]["measurement"]["accepted"])["frame"]
            visible = get("/api/frame?view=measurement")
            self.assertEqual(list(visible["frame"]["stages"]), ["measurement"])
            status = get("/api/frame?view=status")
            self.assertTrue(status["frame"]["calibrated"])
            self.assertEqual(status["frame"]["stages"], {})
            self.assertLess(len(json.dumps(status)), len(json.dumps(visible)) / 5)
            self.assertEqual(set(second["stages"]), {"calibration", "cloud", "inference", "measurement"})
            cal, cloud, depth, measure = [second["stages"][s] for s in ("calibration", "cloud", "inference", "measurement")]
            self.assertGreater(len(cal["ids"]), 12)
            self.assertNotEqual(first["stages"]["calibration"]["raw"][0], cal["raw"][0])
            self.assertIn("SGBM", depth["model"])
            self.assertGreater(len(cloud["faces"]), 50)
            self.assertEqual(measure["seq"], second["sequence"])
            self.assertTrue(measure["accepted"], measure["reason"])
            self.assertAlmostEqual(measure["length"], 175, delta=3)
            with urlopen(url + cloud["meshUrl"], timeout=4) as response:
                self.assertTrue(response.read().startswith(b"ply\n"))
            command("capture", second["sequence"])
            wait(lambda p: p["sampleCount"] == 1)
            command("pause")
            paused = wait(lambda p: p["paused"])
            time.sleep(.4)
            self.assertEqual(get("/api/frame")["frame"]["sequence"], paused["frame"]["sequence"])
            with urlopen(url + f"/api/frame?since={paused['version']}", timeout=4) as response:
                self.assertEqual(response.status, 204)
            command("resume")
            wait(lambda p: p["frame"]["sequence"] > paused["frame"]["sequence"])

    def test_solve_from_captured_observations_exports_project_json(self):
        with tempfile.TemporaryDirectory() as temp:
            pipeline = StereoPipeline(Path(temp))
            sim = Simulation(pipeline.board)
            for seq in range(1, 32, 3):
                _, images, _ = sim.read(seq)
                pipeline.capture(pipeline.corners(images), sim.size)
            data = pipeline.solve()
            path = Path(temp) / "calibration.json"
            path.write_text(json.dumps(data))
            calibration = load_stereo_calibration(path)
            self.assertAlmostEqual(calibration.baseline_mm, 64, delta=4)
            self.assertLess(calibration.rms_stereo, .7)
            self.assertEqual(pipeline.revision, 1)

    def test_yolo_postprocessor_undoes_letterboxing_and_filters_duplicates(self):
        class SavedOutput:
            def setInput(self, blob):
                self.shape = blob.shape

            def forward(self):
                output = np.zeros((1, 84, 3), dtype=np.float32)
                output[0, :4, :] = np.array([[320, 320, 320], [320, 320, 320],
                                             [320, 320, 320], [160, 160, 160]])
                output[0, 4 + 66, :2] = [.9, .8]
                output[0, 4 + 64, 2] = .7
                output[0, 4 + 66, 2] = .65
                return output

        net = SavedOutput()
        boxes = detect_onnx(net, np.zeros((360, 1280, 3), dtype=np.uint8))
        self.assertEqual(net.shape, (1, 3, 640, 640))
        self.assertEqual([b[:5] for b in boxes], [(320, 20, 960, 340, 66), (320, 20, 960, 340, 64)])
        image = np.zeros((360, 1280, 3), dtype=np.uint8)
        self.assertEqual(detect_onnx(net, image, category=66), [boxes[0]])
        self.assertEqual(detect_onnx(net, image, category=64), [boxes[1]])
        self.assertEqual(detect_onnx(net, image, category=67), [])

    def test_rectangular_yolo_uses_less_padding_and_matches_square_box_coordinates(self):
        class DetectorHead:
            setPreferableBackend = Mock()
            setPreferableTarget = Mock()

            def setInput(self, blob):
                self.blob = blob

            def forward(self):
                output = np.zeros((1, 84, 1), dtype=np.float32)
                output[0, :4, 0] = [320, self.blob.shape[2] / 2, 320, 160]
                output[0, 4 + 66, 0] = .9
                return output

        with tempfile.TemporaryDirectory() as temp:
            weights = Path(temp) / "unused.onnx"
            weights.touch()
            names = ROOT / "stereo-calib/models/coco.names"
            fake = DetectorHead()
            frame = np.full((720, 1280, 3), 65, dtype=np.uint8)
            square = detect_onnx(fake, frame, category=66)
            original = fake.blob
            with patch.object(cv2.dnn, "readNetFromONNX", return_value=fake):
                detector = YoloDetector(weights, names, "keyboard", input_size=(640, 384))
                rectangle = detector.detect(frame)
            self.assertEqual(fake.blob.shape, (1, 3, 384, 640))
            np.testing.assert_array_equal(fake.blob[:, :, 12:372], original[:, :, 140:500])
            self.assertEqual(rectangle[0].box, (320, 200, 960, 520))
            self.assertEqual(rectangle[0].box, square[0][:4])
            fake.setPreferableTarget.assert_called_once_with(cv2.dnn.DNN_TARGET_CPU)

    def test_yolo_input_requires_an_aligned_supported_pair(self):
        self.assertEqual(parse_yolo_input("640X384"), (640, 384))
        for value in ("640", "640x370", "32x32", "640x4096", "64x64x64"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                parse_yolo_input(value)

    def test_live_las2_budget_uses_cpu_and_keeps_metric_scale(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Simulation(StereoPipeline(Path(temp)).board)
            checkpoint = Path(temp) / "placeholder.pth"
            checkpoint.touch()
            pipeline = StereoPipeline(Path(temp), source.calibration, las2=checkpoint,
                                      las2_width=320, cpu_threads=4)
            pipeline.on_las2_forward = Mock()
            _, eyes, _ = source.read(1)
            projection = pipeline.p1.copy()
            right_projection = pipeline.p2.copy()
            disparity = np.full((200, 320), -500 * right_projection[0, 3] / 800, dtype=np.float32)
            engine = Mock(P1=projection, P2=right_projection, scale=.5)
            engine.infer.return_value = (eyes[0][::2, ::2], disparity, None, .12)
            factory = Mock(return_value=engine)
            torch = SimpleNamespace(set_num_threads=Mock())
            runner = SimpleNamespace(StereoDepth=factory)
            with patch.dict(sys.modules, {"torch": torch, "examples.run_lite_stereo_rocm": runner}):
                depth, _, _ = pipeline.depth_and_cloud(None, 1, neural_input=(eyes, pipeline.data, pipeline.revision))
                pipeline.depth_and_cloud(None, 2, neural_input=(eyes, pipeline.data, pipeline.revision))
            factory.assert_called_once_with(Path(temp) / "active-calibration.json", checkpoint,
                                            .5, 192, device="cpu", warmup=False)
            torch.set_num_threads.assert_called_once_with(4)
            self.assertIs(engine.before_forward, pipeline.on_las2_forward)
            self.assertEqual(depth["size"], [320, 200])
            np.testing.assert_allclose(depth["grid"]["depth"], 800, atol=.01)
            self.assertIn("120 ms", depth["source"])
            self.assertIn("4 线程", depth["source"])

    def test_neural_measurement_only_runs_geometry_for_requested_preview_or_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            pipeline = StereoPipeline(Path(temp), las2=Path(temp) / "unused.pth", measurement_mode="neural")
            source = Simulation(pipeline.board)
            pipeline.configure(source.calibration)
            worker = Workbench(source, pipeline, None, 8, lambda *_: (None, None))
            with (patch.object(pipeline, "corners", wraps=pipeline.corners) as corners,
                  patch.object(pipeline, "rectify", wraps=pipeline.rectify) as rectify,
                  patch.object(pipeline, "classical", wraps=pipeline.classical) as sgbm):
                worker.snapshot(-1, "status")
                worker.process(*source.read(1))
                self.assertTrue(worker.frame["calibrated"])
                self.assertEqual(worker.frame["stages"], {})
                self.assertEqual((corners.call_count, rectify.call_count, sgbm.call_count), (0, 0, 0))
                self.assertIsNotNone(worker.tracker.job)
                worker.paused = True
                worker.snapshot(-1, "cloud")
                worker.refresh_previews()
                worker.refresh_previews()
                self.assertEqual(worker.frame["sequence"], 1)
                self.assertTrue(worker.frame["stages"]["cloud"]["faces"])
                self.assertEqual((corners.call_count, rectify.call_count, sgbm.call_count), (0, 1, 1))
                worker.snapshot(-1, "calibration")
                worker.refresh_previews()
                self.assertEqual(worker.frame["sequence"], 1)
                self.assertGreater(len(worker.frame["stages"]["calibration"]["ids"]), 12)
                self.assertEqual((corners.call_count, rectify.call_count, sgbm.call_count), (1, 2, 1))
                worker.paused = False
                worker.preview_until.clear()
                worker.auto.start(24.3, time.perf_counter())
                worker.process(*source.read(2))
                self.assertEqual(worker.frame["stages"], {})
                self.assertEqual((corners.call_count, rectify.call_count, sgbm.call_count), (2, 2, 1))
                self.assertGreater(len(worker.auto.views), 0)

    def test_geometry_advances_while_model_is_busy_and_queue_keeps_latest(self):
        begin, release = Event(), Event()
        with tempfile.TemporaryDirectory() as temp:
            pipeline = StereoPipeline(Path(temp), las2=Path(temp) / "not-used.pth")
            source = Simulation(pipeline.board)
            pipeline.configure(source.calibration)
            original = pipeline.depth_and_cloud
            jobs = []
            starts = []

            def depth(rectified, sequence, *, neural_input=None, include_depth_view=True):
                if neural_input is None:
                    return original(rectified, sequence, include_depth_view=include_depth_view)
                jobs.append(sequence)
                starts.append(time.monotonic())
                if len(jobs) == 1:
                    begin.set()
                    release.wait(10)
                return {"from": sequence}, {"from": sequence}, None

            def wait(predicate):
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    if predicate():
                        return
                    time.sleep(.015)
                self.fail("Timed out waiting for worker")

            worker = Workbench(source, pipeline, None, 8)
            with patch.object(pipeline, "depth_and_cloud", side_effect=depth):
                worker.start()
                try:
                    self.assertTrue(begin.wait(5))
                    wait(lambda: worker.frame["sequence"] >= jobs[0] + 3)
                    self.assertIsNone(worker.model_snapshot(-1)["frame"])
                    self.assertIn("measurement", worker.frame["stages"])
                    self.assertIn("SGBM", worker.frame["stages"]["cloud"]["source"])
                    release.set()
                    wait(lambda: len(jobs) > 1 and worker.model_snapshot(-1)["frame"] is not None)
                    self.assertGreaterEqual(jobs[1], jobs[0] + 3)
                    self.assertGreaterEqual(starts[1] - starts[0], LAS2_INTERVAL_SECONDS - .02)
                    self.assertLessEqual(worker.model_snapshot(-1)["frame"]["sequence"], worker.frame["sequence"])
                finally:
                    release.set()
                    worker.close()

    def test_api_auto_calibrates_and_exports_the_measured_board_scale(self):
        with self.launch("--hz", "10") as url:
            content = json.dumps({"action": "auto_start", "squareMm": 24.3}).encode()
            with urlopen(Request(url + "/api/control", content, {"Content-Type": "application/json"}),
                         timeout=4) as response:
                self.assertEqual(response.status, 202)
            deadline = time.monotonic() + 22
            while time.monotonic() < deadline:
                with urlopen(url + "/api/frame", timeout=4) as response:
                    packet = json.load(response)
                auto = packet["autoCalibration"]
                if auto["phase"] == "applied" and packet["frame"] is not None:
                    break
                self.assertNotEqual(auto["phase"], "failed", auto)
                time.sleep(.12)
            else:
                self.fail(auto)
            self.assertEqual(packet["frame"]["revision"], 2)
            self.assertGreaterEqual(auto["collected"], 16)
            self.assertEqual(auto["quality"]["validation_pairs"], 3)
            with urlopen(url + "/api/calibration", timeout=4) as response:
                calibration = json.load(response)
            self.assertEqual(calibration["live_quality"]["square_length_mm"], 24.3)


if __name__ == "__main__":
    unittest.main()

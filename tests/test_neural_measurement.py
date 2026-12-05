"""Test model-backed geometry with synthetic disparity/depth; never load a model."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from live_pipeline import StereoPipeline, Simulation, make_board, cv2
from live_server import Workbench
from measurement_geometry import fit_rectangle, rectangle_points
from neural_measurement import NeuralMeasurement, StereoObservation


class NeuralMeasurementTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Simulation(make_board())
        self.pipeline = StereoPipeline(Path(self.temp.name), self.source.calibration,
                                       las2=Path(self.temp.name) / "unused.pth", measurement_mode="neural")
        self.rotation = np.array(self.pipeline.data["left_camera_rectification_transform"])
        self.pose = np.array([.16, -.11, .08, .03, .02, .82, .28, .115])
        xyz = rectangle_points(self.pose)
        left, right = self.pipeline.rig.projections(xyz)
        self.observation = StereoObservation(left, right, fit_rectangle(self.pipeline.rig, left, right))

    def depth(self, projection, offset_mm=0):
        w, h = self.source.size
        # A true 3D plane, observed in the rectified left camera.
        normal = self.rotation @ cv2.Rodrigues(self.pose[:3])[0][:, 2]
        position = self.rotation @ self.pose[3:6]
        v, u = np.indices((h, w), dtype=float)
        denom = normal[0] * (u - projection[0, 2]) / projection[0, 0]
        denom += normal[1] * (v - projection[1, 2]) / projection[1, 1] + normal[2]
        return (normal @ position / denom * 1000 + offset_mm).astype(np.float32)

    def evaluate(self, session, depth, sequence=1, track=4):
        return session.evaluate(sequence, str(sequence), (1, 0, track), self.pipeline.rig,
                                self.observation, depth, self.pipeline.p1, self.rotation)

    def test_neural_depth_changes_fused_fit_and_wrong_plane_is_rejected(self):
        clean = self.evaluate(NeuralMeasurement(), self.depth(self.pipeline.p1))
        shifted = self.evaluate(NeuralMeasurement(), self.depth(self.pipeline.p1, 4.))
        wrong = self.evaluate(NeuralMeasurement(), self.depth(self.pipeline.p1, 100.))
        sparse = self.evaluate(NeuralMeasurement(), np.full((400, 640), np.nan, dtype=np.float32))
        self.assertTrue(clean["accepted"], clean)
        self.assertAlmostEqual(clean["length"], 280, places=4)
        self.assertAlmostEqual(clean["width"], 115, places=4)
        self.assertGreater(clean["samples"], 50)
        self.assertTrue(shifted["accepted"], shifted)
        self.assertGreater(abs(shifted["length"] - clean["length"]), .001)
        self.assertFalse(wrong["accepted"])
        self.assertIsNone(wrong["length"])
        self.assertFalse(sparse["accepted"])

    def test_fused_history_belongs_only_to_current_track(self):
        session = NeuralMeasurement()
        depth = self.depth(self.pipeline.p1)
        for seq in range(1, 4):
            result = self.evaluate(session, depth, sequence=seq)
        self.assertEqual(result["preciseCount"], 3)
        self.assertAlmostEqual(result["precise"]["length"], 280, places=3)
        result = self.evaluate(session, depth, sequence=4, track=5)
        self.assertEqual(result["preciseCount"], 1)
        self.assertIsNone(result["precise"])

    def test_workbench_feeds_same_tracked_frame_to_cpu_fusion_and_model_view(self):
        tracked = []

        def fake_tracker(sequence, frame_id, revision, epoch, timestamp, eyes, rig, rectification, calibration):
            tracked.append((sequence, id(eyes)))
            packet = dict(sequence=sequence, revision=revision,
                          measurement=dict(tracking={"id": 4}, length=None, width=None),
                          _fusion=self.observation)
            return packet, None

        calls = []

        def fake_depth(eyes, calibration, revision):
            calls.append(id(eyes))
            z = self.depth(self.pipeline.p1)
            d = -1000 * self.pipeline.p2[0, 3] / z
            return eyes[0], d, self.pipeline.p1, self.pipeline.p2, 5.

        worker = Workbench(self.source, self.pipeline, None, 5, fake_tracker)
        with patch.object(self.pipeline, "model_depth", side_effect=fake_depth):
            worker.start()
            try:
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    packet = worker.model_snapshot(-1, "fused")
                    if packet["frame"] and packet["frame"]["fused"]["accepted"]:
                        break
                    time.sleep(.03)
                else:
                    self.fail(packet)
                frame = packet["frame"]
                self.assertNotIn("inference", frame)
                self.assertEqual(frame["sequence"], frame["fused"]["seq"])
                self.assertEqual(frame["fused"]["trackId"], 4)
                self.assertIn(dict(tracked)[frame["sequence"]], calls)
                self.assertIsNone(worker.tracking_snapshot(-1)["frame"]["measurement"]["length"])
                self.assertNotIn("_fusion", worker.tracking_snapshot(-1)["frame"])
            finally:
                worker.close()

    def test_missing_default_las2_checkpoint_produces_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "setup.ps1 -Inference CPU"):
            self.pipeline.model_depth([], None, 1)

    def test_no_target_avoids_model_work_until_preview_is_requested(self):
        def tracker(*_):
            return None, None

        worker = Workbench(self.source, self.pipeline, None, 5, tracker)
        args = (1, "frame", 1, 0, 0., [], self.pipeline.rig, None, self.pipeline.data)
        frame = {"measurement": {"tracking": {"id": None}}, "_fusion": None}
        with worker.lock:
            worker.offer_tracked_depth(frame, args)
            self.assertIsNone(worker.model.job)
        worker.model_snapshot(-1, "inference")
        with worker.lock:
            worker.offer_tracked_depth(frame, args)
            self.assertIsNotNone(worker.model.job)


if __name__ == "__main__":
    unittest.main()

"""Test model-backed geometry with synthetic disparity/depth; never load a model."""
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from live_pipeline import StereoPipeline, Simulation, make_board, cv2
from live_server import Workbench
from measurement_geometry import fit_rectangle, rectangle_points
from neural_measurement import NeuralMeasurement, StereoObservation, combine_measurements, rectify_outline, stereo_window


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

    def test_stationary_comparison_checks_each_eye_and_rejects_geometry_or_exposure_change(self):
        width, height = self.source.size
        eyes = [np.full((height, width, 3), tone, np.uint8) for tone in (108, 96)]
        reference = self.observation.capture_scene(eyes, 1.).scene
        self.assertIsNotNone(reference)
        similar = self.observation.capture_scene([eyes[0] + 1, eyes[1]], 1.1).scene
        self.assertTrue(similar.matches(reference))
        brighter = self.observation.capture_scene([eyes[0], eyes[1] + 5], 1.1).scene
        self.assertFalse(brighter.matches(reference))
        right = eyes[1].copy()
        x, y = np.rint(self.observation.right.mean(axis=0)).astype(int)
        right[y:y + 12, x:x + 12] = 170
        changed = self.observation.capture_scene([eyes[0], right], 1.1).scene
        self.assertFalse(changed.matches(reference))
        displaced = StereoObservation(self.observation.left + [3, 0], self.observation.right,
                                      self.observation.geometry)
        self.assertFalse(displaced.capture_scene(eyes, 1.1).scene.matches(reference))

    def test_stationary_target_reuses_real_depth_until_refresh_or_content_change(self):
        worker = Workbench(self.source, self.pipeline, None, 8)
        revision = self.pipeline.revision
        rig = self.pipeline.rig
        calibration = self.pipeline.data
        w, h = self.source.size
        eyes = [np.full((h, w, 3), tone, np.uint8) for tone in (105, 120)]
        accepted_sequences = []

        def submit(sequence, timestamp, pair, *, preview=False):
            observation = self.observation.capture_scene(pair, timestamp)
            tracking_frame = {"measurement": {"tracking": {"id": 4, "verifiedSince": 1}}, "_fusion": observation}
            if preview:
                worker.model_preview_until = float("inf")
            args = (sequence, str(sequence), revision, 0, timestamp, pair, rig, None, calibration)
            worker.offer_tracked_depth(tracking_frame, args)
            return tracking_frame["measurement"]["tracking"]

        def accept_pending():
            args = worker.model.job[1]
            worker.model.job = None
            accepted_sequences.append(args[0])
            frame = {"fused": {"seq": args[0], "precise": {"frames": 3} if len(accepted_sequences) >= 3 else None}}
            worker.publish_depth(frame, args)

        with worker.lock:
            for ix in range(24):
                seq = ix + 1
                track = submit(seq, 10. + ix / 8, eyes)
                if worker.model.job:
                    accept_pending()
                else:
                    self.assertEqual(track["depthReference"], accepted_sequences[-1])
            self.assertEqual(accepted_sequences, [1, 2, 3, 11, 19])
            submit(25, 13.25, eyes)
            running = worker.model.job[1]
            submit(26, 13.375, eyes)
            self.assertEqual(worker.model.job[1][0], 26)
            worker.publish_depth({"fused": {"seq": 25, "precise": {"frames": 3}}}, running)
            self.assertIsNone(worker.model.job)
            changed = [eyes[0], eyes[1] + 9]
            after_change = submit(27, 13.5, changed)
            self.assertEqual(after_change["depthAfter"], 27)
            self.assertNotIn("depthReference", after_change)
            self.assertIsNotNone(worker.model.job)
            accept_pending()
            fresh = submit(28, 13.625, changed)
            self.assertEqual(fresh["depthReference"], 27)
            self.assertEqual(fresh["depthAfter"], 27)
            self.assertIsNone(worker.model.job)
            submit(29, 13.75, changed, preview=True)
            self.assertIsNotNone(worker.model.job)
            self.assertTrue(worker.model.job[1][-1])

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

    def test_size_jump_is_withheld_after_three_consistent_model_frames(self):
        session = NeuralMeasurement()
        projection, rig = self.pipeline.p1, self.pipeline.rig
        depth = self.depth(projection)
        for sequence in range(1, 4):
            self.assertTrue(self.evaluate(session, depth, sequence)["accepted"])
        scope = (1, 0, 4)
        other_pose = self.pose.copy()
        other_pose[6] += .008
        left, right = rig.projections(rectangle_points(other_pose))
        other = StereoObservation(left, right, fit_rectangle(rig, left, right))
        # The allowed model correction could still reconcile this stereo fit.
        self.assertFalse(session.geometry_conflicts(scope, other))
        result = session.evaluate(4, "changed", scope, rig, other, depth, projection, self.rotation)
        self.assertTrue(result["sizeJump"])
        self.assertFalse(result["accepted"])
        self.assertIsNone(result["length"])
        self.assertEqual(result["preciseCount"], 3)
        self.assertTrue(self.evaluate(session, depth, sequence=5)["accepted"])
        restarted = session.evaluate(6, "new group", (1, 1, 4), rig, other, depth, projection, self.rotation)
        self.assertTrue(restarted["accepted"], restarted)
        self.assertAlmostEqual(restarted["length"], 288, places=4)

    def test_impossible_stereo_size_jump_does_not_use_cpu_depth_forward(self):
        worker = Workbench(self.source, self.pipeline, None, 5)
        projection, rig = self.pipeline.p1, self.pipeline.rig
        revision = self.pipeline.revision
        depth = self.depth(projection)
        scope = (revision, 0, 1, 4)
        for seq in range(1, 4):
            valid = worker.neural_measurement.evaluate(
                seq, str(seq), scope, rig, self.observation, depth, projection, self.rotation)
            self.assertTrue(valid["accepted"])
        changed = self.pose.copy()
        changed[6] += .024
        left, right = rig.projections(rectangle_points(changed))
        observation = StereoObservation(left, right, fit_rectangle(rig, left, right))
        fusion = (0, 4, 1, rig, observation)
        args = (4, "other target", revision, self.pipeline.data, [])
        with patch.object(self.pipeline, "model_depth") as model:
            frame, mesh = worker.predict_depth(*args, fusion, False)
        model.assert_not_called()
        self.assertTrue(frame["fused"]["sizeJump"])
        self.assertEqual(frame["fused"]["verifiedSince"], 1)
        self.assertIsNone(mesh)
        projection_right = self.pipeline.p2
        disparity = -1000 * projection_right[0, 3] / depth
        image = np.zeros((*depth.shape, 3), np.uint8)
        full = (image, disparity, projection, projection_right, 5., None)
        with patch.object(self.pipeline, "model_depth", return_value=full) as model:
            preview, _ = worker.predict_depth(*args, fusion, True)
        model.assert_called_once()
        self.assertTrue(preview["fused"]["sizeJump"])
        self.assertIsNotNone(preview["inference"])
        self.assertIsNotNone(preview["cloud"])

    def test_multiframe_estimate_prefers_precise_fits_and_excludes_an_outlier(self):
        values = [(280.05, 115.04, [.3, .3]), (279.95, 114.96, [.3, .3]),
                  (280.92, 115.75, [1.4, 1.3]), (281., 115.85, [1.5, 1.4]),
                  (294., 103., [.2, .2])]
        frames = [dict(length=length, width=width, sigma=sigma) for length, width, sigma in values]
        result = combine_measurements(frames)
        self.assertEqual((result["frames"], result["excluded"]), (4, 1))
        np.testing.assert_allclose([result["length"], result["width"]], [280, 115], atol=.15)

    def test_empty_target_quadrant_rejects_otherwise_dense_plane(self):
        p1, rig = self.pipeline.p1, self.pipeline.rig
        footprint = rectify_outline(self.observation.left, rig.left, self.rotation, p1).astype(np.float32)
        transform = cv2.getPerspectiveTransform(footprint, np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
        depth = self.depth(p1)
        v, u = np.indices(depth.shape, dtype=np.float32)
        uv = cv2.perspectiveTransform(np.stack((u, v), axis=-1).reshape(1, -1, 2), transform)[0]
        depth.ravel()[(uv[:, 0] < .5) & (uv[:, 1] < .5)] = np.nan
        result = self.evaluate(NeuralMeasurement(), depth)
        self.assertFalse(result["accepted"])
        self.assertIn("部分区域", result["reason"])

    def test_local_depth_bias_is_rejected_despite_high_global_coverage(self):
        p1, rig = self.pipeline.p1, self.pipeline.rig
        outline = rectify_outline(self.observation.left, rig.left, self.rotation, p1).astype(np.float32)
        transform = cv2.getPerspectiveTransform(outline, np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
        depth = self.depth(p1)
        v, u = np.indices(depth.shape, dtype=np.float32)
        uv = cv2.perspectiveTransform(np.stack((u, v), axis=-1).reshape(1, -1, 2), transform)[0]
        biased = (uv[:, 0] < .35) & (uv[:, 1] < .5)
        depth.ravel()[biased] += 8.
        result = self.evaluate(NeuralMeasurement(), depth)
        self.assertFalse(result["accepted"])
        self.assertIn("局部偏离平面", result["reason"])

    def test_shared_window_preserves_millimetres_and_uses_fewer_padded_pixels(self):
        rig = self.pipeline.rig
        p1, p2 = self.pipeline.p1, self.pipeline.p2
        p1_scaled, p2_scaled = p1.copy(), p2.copy()
        for projection in (p1_scaled, p2_scaled):
            projection[:2] *= .75
        r2 = np.asarray(self.pipeline.data["right_camera_rectification_transform"])
        eyes = [np.zeros((400, 640, 3), np.uint8) for _ in range(2)]
        z = self.depth(p1_scaled)[:300, :480]
        d = -1000 * p2_scaled[0, 3] / z

        def mock_region(left, right, window):
            x, y, w, h = window
            for points, camera, rotation, projection in (
                    (self.observation.left, rig.left, self.rotation, p1_scaled),
                    (self.observation.right, rig.right, r2, p2_scaled)):
                uv = rectify_outline(points, camera, rotation, projection)
                self.assertTrue(np.all(uv >= [x, y]))
                self.assertTrue(np.all(uv < [x + w, y + h]))
            self.assertLess(w * h, .8 * 480 * 320)
            self.assertGreater(x + y, 0)
            return left[:h, :w], d[y:y + h, x:x + w], .01

        self.pipeline.las2 = SimpleNamespace(P1=p1, P2=p2, R1=self.rotation, R2=r2, scale=.75,
                                            out_w=480, out_h=300, infer_region=mock_region)
        self.pipeline.model_revision = self.pipeline.revision
        result = []

        def check_depth(depth, projection, window):
            x, y, _, _ = window
            np.testing.assert_allclose(projection[:2, 2] + [x, y], p1_scaled[:2, 2])
            result.append(NeuralMeasurement().evaluate(
                1, "1", (self.pipeline.revision, 0, 4), rig, self.observation, depth, projection, self.rotation))

        packet = self.pipeline.depth_and_cloud(None, 1, neural_input=(eyes, self.pipeline.data, self.pipeline.revision),
                                               target=(rig, self.observation), include_depth_view=False,
                                               include_cloud=False, on_depth=check_depth)
        self.assertEqual(packet, (None, None, None))
        self.assertTrue(result[0]["accepted"], result)
        self.assertAlmostEqual(result[0]["length"], 280, places=4)
        self.assertAlmostEqual(result[0]["width"], 115, places=4)
        self.assertIsNone(stereo_window(self.observation, rig, (350, 300), (self.rotation, r2), (p1, p2)))

    def test_region_runner_rectifies_only_the_shared_output_window(self):
        from examples.run_lite_stereo_rocm import StereoDepth

        engine = StereoDepth.__new__(StereoDepth)
        engine.use_gpu = False
        engine.region_inputs = None
        v, u = np.indices((160, 320), dtype=np.float32)
        inverse_maps = [(u + 7.25, v + .5), (u - 9, v + 1.)]
        engine.map1, engine.map2 = [cv2.convertMaps(*maps, cv2.CV_16SC2) for maps in inverse_maps]
        eyes = [np.stack((u % 251, v, np.full_like(u, value)), axis=-1).astype(np.uint8) for value in (10, 20)]
        slices = np.s_[12:140, 64:256]
        expected = [cv2.remap(eye, *maps, cv2.INTER_LINEAR)[slices]
                    for eye, maps in zip(eyes, (engine.map1, engine.map2))]

        def forward(left, right, inputs, hosts):
            np.testing.assert_array_equal(left, expected[0])
            np.testing.assert_array_equal(right, expected[1])
            self.assertEqual(inputs[0].shape, (1, 3, 128, 192))
            return np.ones(left.shape[:2], np.float32), .02

        torch = SimpleNamespace(uint8=np.uint8, zeros=lambda shape, device, dtype: np.zeros(shape, dtype=dtype))
        with patch.dict(sys.modules, {"torch": torch}), patch.object(engine, "_forward_rectified", side_effect=forward):
            _, disparity, elapsed = engine.infer_region(*eyes, (64, 12, 192, 128))
            first = engine.region_inputs
            engine.infer_region(*eyes, (64, 12, 192, 128))
        self.assertEqual(disparity.shape, (128, 192))
        self.assertEqual(elapsed, .02)
        self.assertIs(engine.region_inputs, first)

    def test_bad_crop_retries_identical_frame_with_full_model_and_then_uses_full(self):
        worker = Workbench(self.source, self.pipeline, None, 5)
        args = (1, "frame", self.pipeline.revision, self.pipeline.data, [])
        fusion = (0, 4, 1, self.pipeline.rig, self.observation)
        worker.latest_tracked_depth = (*args, fusion)
        z = self.depth(self.pipeline.p1)
        d = -1000 * self.pipeline.p2[0, 3] / z
        image = np.zeros((*z.shape, 3), np.uint8)

        def depth(*_, target):
            disp = np.full_like(d, np.nan) if target else d
            return image, disp, self.pipeline.p1, self.pipeline.p2, 5., (0, 0, 192, 128) if target else None

        with patch.object(self.pipeline, "model_depth", side_effect=depth) as model:
            frame, mesh = worker.predict_depth(*args, fusion, False)
            self.assertTrue(frame["fused"]["accepted"])
            self.assertTrue(frame["fused"]["fullFrameRetry"])
            self.assertEqual(frame["fused"]["preciseCount"], 1)

            self.assertIsNone(mesh)
            self.assertIsNone(frame["inference"])
            self.assertIsNotNone(model.call_args_list[0].kwargs["target"])
            self.assertIsNone(model.call_args_list[1].kwargs["target"])
            self.assertEqual(model.call_args_list[0].args, model.call_args_list[1].args)
            frame, _ = worker.predict_depth(2, "next", *args[2:], fusion, False)
            self.assertEqual(model.call_count, 3)
            self.assertIsNone(model.call_args.kwargs["target"])
            self.assertEqual(frame["fused"]["preciseCount"], 2)
            frame, _ = worker.predict_depth(3, "preview", *args[2:], fusion, True)
            self.assertIsNotNone(frame["inference"])
            self.assertIsNotNone(frame["cloud"])
            self.assertIsNone(model.call_args.kwargs["target"])
            self.assertEqual(frame["fused"]["preciseCount"], 3)
            self.assertEqual(frame["fused"]["verifiedSince"], 1)
            restarted = (0, 4, 5, self.pipeline.rig, self.observation)
            worker.latest_tracked_depth = (5, "reacquired", *args[2:], restarted)
            frame, _ = worker.predict_depth(5, "reacquired", *args[2:], restarted, False)
            self.assertEqual(frame["fused"]["trackId"], 4)
            self.assertEqual(frame["fused"]["verifiedSince"], 5)
            self.assertEqual(frame["fused"]["preciseCount"], 1)

    def test_target_lost_during_crop_prevents_full_frame_retry(self):
        worker = Workbench(self.source, self.pipeline, None, 5)
        args = (1, "frame", self.pipeline.revision, self.pipeline.data, [])
        fusion = (0, 4, 1, self.pipeline.rig, self.observation)
        worker.latest_tracked_depth = (*args, fusion)
        depth = np.full((128, 192), np.nan, dtype=np.float32)
        image = np.zeros((*depth.shape, 3), np.uint8)

        def depth_after_loss(*_, target):
            self.assertIsNotNone(target)
            with worker.lock:
                worker.latest_tracked_depth = (*args, (0, 4, None, self.pipeline.rig, None))
            return image, depth, self.pipeline.p1, self.pipeline.p2, 5., (0, 0, 192, 128)

        with patch.object(self.pipeline, "model_depth", side_effect=depth_after_loss) as model:
            frame, mesh = worker.predict_depth(*args, fusion, False)
        model.assert_called_once()
        self.assertFalse(frame["fused"]["accepted"])
        self.assertNotIn("fullFrameRetry", frame["fused"])
        self.assertIsNone(mesh)

    def test_workbench_feeds_same_tracked_frame_to_cpu_fusion_and_model_view(self):
        tracked = []

        def fake_tracker(sequence, frame_id, revision, epoch, timestamp, eyes, rig, rectification, calibration):
            tracked.append((sequence, id(eyes)))
            packet = dict(sequence=sequence, revision=revision,
                          measurement=dict(tracking={"id": 4, "verifiedSince": 1}, length=None, width=None),
                          _fusion=self.observation)
            return packet, None

        calls = []

        def fake_depth(eyes, calibration, revision, *, target):
            calls.append(id(eyes))
            z = self.depth(self.pipeline.p1)
            d = -1000 * self.pipeline.p2[0, 3] / z
            return eyes[0], d, self.pipeline.p1, self.pipeline.p2, 5., None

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
        frame = {"measurement": {"tracking": {"id": None, "verifiedSince": None}}, "_fusion": None}
        confirmed = {"measurement": {"tracking": {"id": 4, "verifiedSince": 1}}, "_fusion": self.observation}
        with worker.lock:
            worker.offer_tracked_depth(frame, args)
            self.assertIsNone(worker.model.job)
            worker.offer_tracked_depth(confirmed, args)
            self.assertIsNotNone(worker.model.job)
            generation = worker.model.generation
            worker.offer_tracked_depth(frame, args)
            self.assertIsNone(worker.model.job)
            self.assertGreater(worker.model.generation, generation)
        worker.model_snapshot(-1, "inference")
        with worker.lock:
            worker.offer_tracked_depth(frame, args)
            self.assertIsNotNone(worker.model.job)


if __name__ == "__main__":
    unittest.main()

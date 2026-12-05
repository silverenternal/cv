"""Offline stereo metrology tests. Run with python -m unittest discover -s tests -p test_measurement.py."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import cv2
import numpy as np

from measurement import choose_fit, fit_views, load_view, read_json, run, select_box
from measurement_demo import create_demo
from measurement_geometry import (InvalidFrame, StereoRig, dimension_observation,
                                  edge_linearization, fit_rectangle, rectangle_linearization, rectangle_points,
                                  refine_dimensions, roi_outline)


class StereoMeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.calib, cls.manifest = create_demo(cls.root / "fixture")
        cls.rig = StereoRig(read_json(cls.calib))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_exact_raw_points_distortion_and_tilt(self):
        xyz = rectangle_points(np.array([.42, -.24, .31, .02, .03, .81, .28, .115]))
        left, right = self.rig.projections(xyz)
        result, _ = choose_fit(self.rig, left, right, True, .1)
        np.testing.assert_allclose([result["length_mm"], result["width_mm"]], [280, 115], atol=1e-5)
        self.assertLess(result["joint_reprojection_rms_px"], 1e-6)

    def test_geometry_derivatives_match_numerical_projection(self):
        pose = np.array([.42, -.24, .31, .02, .03, .81, .28, .115])
        observed = self.rig.projections(rectangle_points(pose))
        _, jac = rectangle_linearization(self.rig, pose, observed)
        steps = np.eye(8) * 1e-6
        finite = np.column_stack([
            ((self.rig.projections(rectangle_points(pose + step))
              - self.rig.projections(rectangle_points(pose - step))) / 2e-6).ravel()
            for step in steps
        ])
        np.testing.assert_allclose(jac, finite, atol=1e-6)

    def test_joint_noisy_multiview_fit_improves_mean_error_and_excludes_outliers(self):
        median_errors, joint_errors = [], []
        for seed in range(16):
            rng = np.random.default_rng(seed)
            observations = []
            for index in range(8):
                sizes = [.28, .115] if index < 7 else [.29, .122]
                pose = np.r_[rng.uniform(-.23, .23, 3), [.015, .005, .50 + .17 * index], sizes]
                pixels = self.rig.projections(rectangle_points(pose)) + rng.normal(0, .36, (2, 4, 2))
                # A cyclic change of the first observed corner swaps the local rectangle axes.
                pixels = np.roll(pixels, index % 2, axis=1)
                fit, right = choose_fit(self.rig, *pixels, True, 2)
                observations.append(dimension_observation(fit, pixels[0], right))
            median = np.median([pose[6:] * 1000 for pose, *_ in observations], axis=0)
            joint = refine_dimensions(self.rig, observations)
            self.assertGreaterEqual(joint["excluded"], 1)
            median_errors.append(abs(median - [280, 115]))
            joint_errors.append(abs(np.array([joint["length"], joint["width"]]) - [280, 115]))
        self.assertTrue(np.all(np.mean(joint_errors, axis=0) < np.mean(median_errors, axis=0) * .9))

    def test_edge_quality_weighting_improves_noisy_stereo_dimensions(self):
        sigma = np.array([[.18, .18, .18, .18], [.18, .18, 1.25, 1.25]])
        unweighted, weighted = [], []
        for seed in range(24):
            rng = np.random.default_rng(seed)
            pose = np.r_[rng.uniform(-.2, .2, 3), [.02, .03, .88], [.28, .115]]
            views = self.rig.projections(rectangle_points(pose)) + rng.normal(size=(2, 4, 2)) * sigma[:, :, None]
            for values, uncertainty in ((unweighted, None), (weighted, sigma)):
                fit = fit_rectangle(self.rig, *views, sigma_px=uncertainty)
                values.append(np.abs(np.array([fit["length_mm"], fit["width_mm"]]) - [280, 115]))
        self.assertTrue(np.all(np.mean(weighted, axis=0) < np.mean(unweighted, axis=0) * .8))

    def test_dense_subpixel_edges_improve_dimensions_under_noisy_corners(self):
        baseline, refined = [], []
        for seed in range(16):
            rng = np.random.default_rng(seed + 420)
            pose = np.r_[rng.uniform(-.25, .25, 3), [.02, .035, .86], [.28, .115]]
            xyz = rectangle_points(pose)
            raw = self.rig.projections(xyz) + rng.normal(0, .65, (2, 4, 2))
            t = np.linspace(.15, .85, 12)
            edge_points = (xyz[:, None, :] * (1 - t[None, :, None]) +
                           np.roll(xyz, -1, axis=0)[:, None, :] * t[None, :, None])
            samples = self.rig.projections(edge_points.reshape(-1, 3)).reshape(2, 4, 12, 2)
            samples += rng.normal(0, .2, samples.shape)
            samples[:, 1, 3, 1] += 2.5  # a misplaced sample on each long edge
            edge_rays = [[cam.rays(points) for points in eye]
                         for cam, eye in zip((self.rig.left, self.rig.right), samples)]
            old = fit_rectangle(self.rig, *raw)
            new = fit_rectangle(self.rig, *raw, edge_rays=edge_rays, initial_pose=old["rectangle_pose_left_m"])
            for values, report in ((baseline, old), (refined, new)):
                values.append(np.abs(np.array([report["length_mm"], report["width_mm"]]) - [280, 115]))
            self.assertEqual(new["edge_samples"], 96)
        self.assertTrue(np.all(np.mean(refined, axis=0) < np.mean(baseline, axis=0) * .65),
                        (np.mean(baseline, axis=0), np.mean(refined, axis=0)))

    def test_edge_derivatives_match_finite_differences(self):
        pose = np.array([.27, .18, -.3, .015, .04, .9, .28, .115])
        rng = np.random.default_rng(88)
        samples = rng.uniform(-.2, .2, (2, 4, 12, 2))
        _, jacobian = edge_linearization(self.rig, pose, samples)
        finite = np.column_stack([
            (edge_linearization(self.rig, pose + step, samples)[0] -
             edge_linearization(self.rig, pose - step, samples)[0]) / 2e-6
            for step in np.eye(8) * 1e-6
        ])
        np.testing.assert_allclose(jacobian, finite, atol=5e-7)

    def test_uncertain_correspondence_and_far_object_rejected(self):
        xyz = rectangle_points(np.array([.18, .12, .02, .02, .03, .85, .28, .115]))
        left, right = self.rig.projections(xyz)
        wrong = right.copy()
        wrong[2, 1] += 29
        with self.assertRaisesRegex(InvalidFrame, "residual"):
            choose_fit(self.rig, left, wrong, True, 2.)
        far = xyz + [0, 0, 8]
        with self.assertRaisesRegex(InvalidFrame, "angle"):
            choose_fit(self.rig, *self.rig.projections(far), True, 2.)
        with self.assertRaisesRegex(InvalidFrame, "behind a camera"):
            choose_fit(self.rig, right, left, True, 2.)

    def test_known_ground_truth_and_box_bias(self):
        output = self.root / "valid"
        output.mkdir()
        report = run(self.calib, self.manifest, output)
        summary = report["summary"]
        self.assertEqual(summary["accepted"], 5)
        self.assertLess(abs(summary["length_mm"] - 280), .75)
        self.assertLess(abs(summary["width_mm"] - 115), .75)
        frames = read_json(self.manifest)["frames"]
        naive = []
        for frame, measured in zip(frames, report["frames"]):
            boxes = [np.array(frame[s]["detections"][0]["xyxy"]) for s in ("left", "right")]
            left, right = [(b[:2] + b[2:])[None, :] / 2 for b in boxes]
            center, _ = self.rig.triangulate(left, right)
            # Common box-only approximation: convert the axis-aligned left box
            # to physical extents using stereo centre depth and pinhole intrinsics.
            naive.append((boxes[0][2:] - boxes[0][:2]) * center[0, 2] * 1000 /
                         np.diag(self.rig.left.K)[:2])
            self.assertTrue((output / measured["overlay"]).is_file())
        self.assertTrue(np.all(np.median(naive, axis=0) - [280, 115] > 10))
        self.assertIsNotNone(summary["length_sample_sd_mm"])

    def test_live_fallback_measures_low_contrast_rectangles_in_both_polarities(self):
        frame = read_json(self.manifest)["frames"][0]
        views = []
        with patch.object(cv2, "grabCut", side_effect=AssertionError("live frames must avoid graph cuts")):
            with patch.object(cv2, "threshold", wraps=cv2.threshold) as threshold:
                for (side, camera, sign) in (("left", self.rig.left, 1), ("right", self.rig.right, -1)):
                    gray = cv2.imread(str(self.manifest.parent / frame[side]["image"]), cv2.IMREAD_GRAYSCALE)
                    low_contrast = np.rint(100 + sign * (gray.astype(float) - 39) * .13).astype(np.uint8)
                    views.append(load_view(frame[side], camera, self.manifest.parent, "keyboard", .5,
                                           image=cv2.cvtColor(low_contrast, cv2.COLOR_GRAY2BGR), realtime=True))
                self.assertEqual(threshold.call_count, 2)
        fit, _ = fit_views(self.rig, views, 2.)
        self.assertEqual(fit["edge_samples"], 96)
        np.testing.assert_allclose([fit["length_mm"], fit["width_mm"]], [280, 115], atol=.55)

    def test_live_outline_rejects_textured_background_without_graph_cut(self):
        camera = self.rig.left
        box = np.array([266., 162., 625., 431.])
        rng = np.random.default_rng(16)
        gray = rng.integers(20, 240, size=(camera.size[1], camera.size[0]), dtype=np.uint8)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        with patch.object(cv2, "grabCut", side_effect=AssertionError("live frames must avoid graph cuts")):
            with self.assertRaises(InvalidFrame):
                roi_outline(image, box, camera, realtime=True)

    def test_live_outline_rejects_a_side_with_only_local_gradient_support(self):
        camera = self.rig.left
        y, x = np.indices(camera.size[::-1])
        top_transition = np.clip((y - 166) / 20, 0., 1.)
        plate = ((y >= 176) & (y <= 408) & (x >= 283) & (x <= 636)).astype(float)
        faded = (x >= 405) & (x < 518) & (y < 190)
        plate[faded] = top_transition[faded]
        image = cv2.cvtColor(np.uint8(np.rint(60 + 26 * plate)), cv2.COLOR_GRAY2BGR)
        box = np.array([266., 159., 653., 425.])
        with self.assertRaisesRegex(InvalidFrame, "集中在局部"):
            roi_outline(image, box, camera, realtime=True)

    def test_live_outline_rejects_separate_competing_rectangle_inside_one_detection(self):
        camera = self.rig.left
        image = np.full((*camera.size[::-1], 3), 35, np.uint8)
        cv2.rectangle(image, (280, 200), (454, 360), (210, 210, 210), -1)
        cv2.rectangle(image, (469, 206), (594, 353), (185, 185, 185), -1)
        box = np.array([273., 194., 601., 366.])
        with self.assertRaisesRegex(InvalidFrame, "多个矩形轮廓"):
            roi_outline(image, box, camera, realtime=True)

    def test_live_outline_keeps_exterior_of_a_larger_nested_rectangle(self):
        camera = self.rig.left
        image = np.full((*camera.size[::-1], 3), 35, np.uint8)
        cv2.rectangle(image, (280, 200), (570, 380), (200, 200, 200), -1)
        cv2.rectangle(image, (310, 225), (540, 355), (90, 90, 90), -1)
        box = np.array([270., 191., 580., 390.])
        outline = roi_outline(image, box, camera, realtime=True)
        np.testing.assert_allclose(outline.min(axis=0), [280, 200], atol=.8)
        np.testing.assert_allclose(outline.max(axis=0), [570, 380], atol=.8)

    def test_archived_raw_corner_rejection_preserves_diagnostics(self):
        archive = Path(__file__).resolve().parents[1] / "samples" / "keyboard"
        output = self.root / "archived"
        output.mkdir()
        report = run(archive / "calibration_results.json", archive / "measurement_corner_review.json", output)
        entry = report["frames"][0]
        self.assertFalse(entry["accepted"])
        self.assertAlmostEqual(entry["joint_reprojection_rms_px"], 6.69, delta=.05)
        self.assertNotIn("length_mm", entry)
        self.assertNotIn("width_mm", report["summary"])
        self.assertTrue((output / entry["overlay"]).is_file())

    def test_detection_replay_errors(self):
        item = {"class": "keyboard", "confidence": .88, "xyxy": [100, 100, 320, 200]}
        cam = self.rig.left
        with self.assertRaisesRegex(InvalidFrame, "found 2"):
            select_box([item, item], "keyboard", .5, cam)
        with self.assertRaisesRegex(InvalidFrame, "found 0"):
            select_box([item], "keyboard", .90, cam)
        with self.assertRaisesRegex(InvalidFrame, "xyxy"):
            select_box([dict(item, xyxy=[.2, .2, .6, .6])], "keyboard", .5, cam)

    def test_ultralytics_pixel_json_replay(self):
        # Model-free example of the fields written by Results.to_json(normalize=False).
        data = read_json(self.manifest)
        data["frames"] = data["frames"][:1]
        for side in ("left", "right"):
            view = data["frames"][0][side]
            original = view["detections"][0]
            coords = dict(zip(("x1", "y1", "x2", "y2"), original["xyxy"]))
            prediction = {"name": "keyboard", "class": 66, "confidence": .91, "box": coords}
            saved = self.manifest.parent / f"{side}-ultralytics.json"
            saved.write_text(json.dumps([dict(prediction, name="mouse", **{"class": 64}), prediction]))
            view["detections"] = saved.name
        manifest = self.manifest.parent / "ultralytics.json"
        manifest.write_text(json.dumps(data))
        output = self.root / "ultralytics"
        output.mkdir()
        report = run(self.calib, manifest, output)
        self.assertTrue(report["frames"][0]["accepted"])
        self.assertLess(abs(report["summary"]["length_mm"] - 280), .75)
        np.testing.assert_allclose(select_box([prediction], 66, .5, self.rig.right), original["xyxy"])
        normalized = dict(prediction, box={"x1": .1, "x2": .7, "y1": .2, "y2": .9})
        with self.assertRaisesRegex(InvalidFrame, "normalize=False"):
            select_box([normalized], "keyboard", .5, self.rig.right)
        obb = dict(prediction, box=dict(coords, x3=10, x4=20, y3=50, y4=60))
        with self.assertRaisesRegex(InvalidFrame, "axis-aligned"):
            select_box([obb], "keyboard", .5, self.rig.right)

    def test_bad_frame_excluded_from_summary(self):
        data = read_json(self.manifest)
        data["frames"] = data["frames"][:2]
        data["frames"][0]["left"]["image"] = "missing.png"
        data["frames"][1]["left"]["detections"] = "saved.json"
        (self.manifest.parent / "saved.json").write_text(
            json.dumps(read_json(self.manifest)["frames"][1]["left"]["detections"]))
        path = self.manifest.parent / "mixed.json"
        path.write_text(json.dumps(data))
        output = self.root / "mixed"
        output.mkdir()
        report = run(self.calib, path, output)
        self.assertEqual(report["summary"]["rejected"], 1)
        self.assertEqual(report["summary"]["accepted"], 1)
        self.assertIsNone(report["summary"]["length_sample_sd_mm"])
        self.assertIn("missing.png", report["frames"][0]["reason"])
        data["coordinate_space"] = "rectified_pixels"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "raw_pixels"):
            run(self.calib, path, output)


if __name__ == "__main__":
    unittest.main()

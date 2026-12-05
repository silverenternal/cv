"""Exercise automatic stereo calibration on rendered boards and held-out observations."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from live_pipeline import Simulation, StereoPipeline, cv2
from auto_calibration import AutoCalibration, CalibrationQualityError, make_board, solve_validated
from measurement_geometry import StereoRig, fit_rectangle, rectangle_points


class AutoCalibrationTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    @staticmethod
    def make_observations():
        sim = Simulation(make_board())
        rig = StereoRig(sim.calibration)
        points = make_board(24.3).getChessboardCorners().astype(float)
        ids = list(range(len(points)))
        rng = np.random.default_rng(51)
        views = []
        for _ in range(16):
            rot = cv2.Rodrigues(rng.uniform(-.42, .42, 3))[0]
            xyz = (points - points.mean(axis=0)) @ rot.T + rng.uniform(
                [-.08, -.07, .70], [.08, .07, 1.15])
            left, right = rig.projections(xyz) + rng.normal(0, .045, (2, len(ids), 2))
            views.append((ids, left, right))
        return sim.size, rig, views

    def test_measured_square_size_corrects_scale_of_independent_target(self):
        size, rig, views = self.make_observations()
        nominal = solve_validated(views, size, 25.)
        measured = solve_validated(views, size, 24.3)
        self.assertEqual(measured["live_quality"]["validation_pairs"], 3)
        world = rectangle_points(np.array([.2, -.18, .09, .02, .05, .9, .28, .115]))
        pixels = rig.projections(world)
        wrong = fit_rectangle(StereoRig(nominal), *pixels)
        fixed = fit_rectangle(StereoRig(measured), *pixels)
        self.assertGreater(abs(wrong["length_mm"] - 280), 6.)
        self.assertLess(abs(fixed["length_mm"] - 280), 1.)
        self.assertLess(abs(fixed["width_mm"] - 115), .5)
        self.assertTrue(all(sigma > 0 for sigma in fixed["random_uncertainty_mm"]))

    def test_rejects_stereo_error_on_holdout_and_preserves_metrics(self):
        size, _, views = self.make_observations()
        for index in (3, 8, 12):
            ids, left, right = views[index]
            views[index] = ids, left, right + [0, 7]
        with self.assertRaises(CalibrationQualityError) as error:
            solve_validated(views, size, 24.3)
        self.assertGreater(error.exception.quality["heldout_vertical_p95_px"], 1.5)

    def test_static_view_cannot_complete_automatic_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            pipeline = StereoPipeline(Path(temp))
            sim = Simulation(pipeline.board)
            _, images, _ = sim.read(4)
            points = pipeline.corners(images)
            auto = AutoCalibration(25)
            auto.start(25, 0)
            for i in range(30):
                self.assertFalse(auto.observe(points, images, i * .3))
            self.assertEqual(len(auto.views), 1)
            auto.observe(points, images, 121)
            self.assertEqual(auto.phase, "failed")

    def test_rendered_moving_board_qualifies_without_manual_captures(self):
        with tempfile.TemporaryDirectory() as temp:
            pipeline = StereoPipeline(Path(temp))
            sim = Simulation(pipeline.board)
            auto = AutoCalibration(25)
            auto.start(25, 0)
            for i in range(1, 65):
                _, images, _ = sim.read(i)
                if auto.observe(pipeline.corners(images), images, i * .2):
                    auto_calibration = solve_validated(auto.views, auto.size, auto.square_mm)
                    quality = auto_calibration["live_quality"]
                    self.assertLess(quality["heldout_transfer_rms_px"], 1.5)
                    self.assertLess(quality["heldout_vertical_p95_px"], 1.5)
                    return
            self.fail(auto.snapshot())


if __name__ == "__main__":
    unittest.main()

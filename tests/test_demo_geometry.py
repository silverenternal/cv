import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/stereo-calib/stereo_calib/utils"))
from depth_surface import depth_surface


class DepthSurfaceTests(unittest.TestCase):
    def test_grid_has_metric_spacing_and_stops_at_depth_discontinuity(self):
        z = np.array([[1., 1., 2., 2.], [1., 1., 2., np.nan]])
        bgr = np.full((*z.shape, 3), [7, 8, 9], dtype=np.uint8)
        projection = np.array([[100., 0., 0., 0.], [0., 100., 0., 0.], [0., 0., 1., 0.]])
        xyz, rgb, faces = depth_surface(z, bgr, projection, step=1, max_depth_m=3, max_edge_m=.1)
        self.assertEqual(xyz.shape, (7, 3))
        np.testing.assert_allclose(xyz[1], [.01, 0., 1.])
        np.testing.assert_array_equal(rgb[0], [9, 8, 7])
        self.assertEqual(len(faces), 3)
        self.assertTrue((np.ptp(xyz[faces, 2], axis=1) == 0).all())

    def test_packaged_archive_stays_consistent(self):
        folder = ROOT / "docs/demo"
        js = (folder / "data.js").read_text(encoding="utf-8")
        data = json.loads(js.removeprefix("window.STEREO_DEMO=").removesuffix(";\n"))
        c, cloud, model, measure = [data[k] for k in ("calibration", "cloud", "inference", "measurement")]
        self.assertEqual(len(c["ids"]), len(c["before"]))
        self.assertEqual(len(c["before"]), len(c["after"]))
        for pt in c["before"] + c["after"]:
            self.assertTrue(np.all((np.array(pt) >= 0) & (np.array(pt) < c["size"] * 2)))
        faces = np.asarray(cloud["faces"])
        self.assertTrue(len(faces) > 0 and faces.min() >= 0 and faces.max() < len(cloud["points"]))
        g = model["grid"]
        self.assertEqual(len(g["depth"]), g["width"] * g["height"])
        self.assertEqual(len(g["disparity"]), len(g["depth"]))
        # Z (d - offset) = f B. Both displayed operands are rounded to 0.01 units.
        samples = [(z, d) for z, d in zip(g["depth"], g["disparity"]) if z is not None and d is not None]
        self.assertGreater(len(samples), 0)
        z, d = np.array(samples).T
        corrected = d - model["principalOffsetPx"]
        rounding_bound = .005 * (np.abs(z) + np.abs(corrected)) + .005 ** 2
        error = np.abs(z * corrected - model["focalBaselinePxMm"])
        self.assertTrue(np.all(error <= rounding_bound))
        for image in c["raw"] + c["rectified"] + list(model["images"].values()) + [
            cloud["meshUrl"], measure["overlay"], measure["validation"]["overlay"]
        ]:
            self.assertTrue((folder / image).is_file(), image)
        self.assertEqual(measure["archive"], json.loads((ROOT / "samples/keyboard/measurement.json").read_text()))
        board = measure["board"]
        observed = json.loads((ROOT / "samples/board/observations.json").read_text(encoding="utf-8"))
        self.assertEqual(board["truth"], observed["reference_dimensions_mm"])
        self.assertEqual([f["id"] for f in board["frames"]], [f["id"] for f in observed["frames"]])
        for f in board["frames"]:
            if f["accepted"]:
                self.assertGreater(min(f["length"], f["width"]), 0)
            else:
                self.assertTrue(f["reason"])
                self.assertIsNone(f["length"])
                self.assertIsNone(f["width"])


if __name__ == "__main__":
    unittest.main()

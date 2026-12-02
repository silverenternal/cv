import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/stereo-calib/examples"))
import depth_visualization as visual


class MetricDepthVisualizationTests(unittest.TestCase):
    def test_cli_uses_float_tiff_and_left_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for subdir in ("stereo_rectified", "disparity_map", "raw_depth_map"):
                (folder / subdir).mkdir()
            z = np.array([[2, 4, 0], [np.nan, -1, 10000]], dtype=np.float32)
            stereo = np.zeros((2, 6, 3), dtype=np.uint8)
            stereo[:, :3] = [4, 5, 6]
            visual.cv2.imwrite(str(folder / "raw_depth_map/01.tiff"), z)
            visual.cv2.imwrite(str(folder / "stereo_rectified/01.png"), stereo)
            preview = np.full((2, 3), 128, np.uint8)
            visual.cv2.imwrite(str(folder / "disparity_map/01.png"), preview)
            camera = SimpleNamespace(image_size=(3, 2), P1=np.array(
                [[2., 0., 1., 0.], [0., 4., 1., 0.], [0., 0., 1., 0.]]))
            argv = ["depth_visualization", "--results", tmp, "--save-dir", tmp,
                    "--pair-id", "01", "--mode", "ply"]
            with patch.object(sys, "argv", argv), patch.object(visual, "load_stereo_calibration", return_value=camera):
                visual.main()
            vertices = (folder / "cloud_01.ply").read_text().split("end_header\n")[1]
            np.testing.assert_allclose(np.loadtxt(vertices.splitlines()), [
                [-1., -.5, 2., 6., 5., 4.], [0., -1., 4., 6., 5., 4.]])

            visual.cv2.imwrite(str(folder / "raw_depth_map/01.tiff"), preview)
            with self.assertRaisesRegex(ValueError, "floating point metres"):
                visual.load_metric_pair(folder, "01", (3, 2))
            (folder / "raw_depth_map/01.tiff").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "metric depth TIFF"):
                visual.load_metric_pair(folder, "01", (3, 2))


if __name__ == "__main__":
    unittest.main()

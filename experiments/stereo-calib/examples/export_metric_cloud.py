"""Export a metric PLY from a calibration run's depth TIFF and rectified image."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from examples.depth_visualization import save_ply
from stereo_calib.utils.load_calibration import load_stereo_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("runs/calib"))
    parser.add_argument("--pair", default="00")
    parser.add_argument("--max-depth", type=float, default=3.0, help="far limit in metres")
    args = parser.parse_args()
    root, pair = args.results, args.pair
    calib = load_stereo_calibration(root / "calibration_results.json")
    z = cv2.imread(str(root / "raw_depth_map" / f"{pair}.tiff"), cv2.IMREAD_UNCHANGED)
    stereo = cv2.imread(str(root / "stereo_rectified" / f"{pair}.png"))
    if z is None or stereo is None:
        parser.error(f"Missing depth TIFF or rectified PNG for pair {pair} in {root}")
    w, h = calib.image_size
    if z.shape != (h, w) or stereo.shape[:2] != (h, 2 * w):
        parser.error("Depth and rectified image dimensions must match the calibration.")
    v, u = np.where(np.isfinite(z) & (z > 0) & (z < args.max_depth))
    if not v.size:
        parser.error("No valid depth in range.")
    depth, projection = z[v, u], calib.P1
    x = (u - projection[0, 2]) * depth / projection[0, 0]
    y = (v - projection[1, 2]) * depth / projection[1, 1]
    output = root / f"cloud_{pair}.ply"
    save_ply(output, np.column_stack((x, y, depth)), stereo[v, u])
    print(f"{output}: {len(depth)} points (metres)")


if __name__ == "__main__":
    main()

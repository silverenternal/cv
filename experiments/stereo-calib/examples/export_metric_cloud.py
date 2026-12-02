"""Export a metric PLY from a calibration run's depth TIFF and rectified image."""
import argparse
from pathlib import Path

import numpy as np

from examples.depth_visualization import load_metric_pair, save_ply
from stereo_calib.utils.depth_surface import depth_surface, write_mesh_ply
from stereo_calib.utils.load_calibration import load_stereo_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("runs/calib"))
    parser.add_argument("--pair", default="00")
    parser.add_argument("--max-depth", type=float, default=3.0, help="far limit in metres")
    parser.add_argument("--mesh", action="store_true", help="also export a triangle surface in metres")
    parser.add_argument("--mesh-step", type=int, default=8, help="mesh sample spacing in image pixels")
    parser.add_argument("--max-edge", type=float, default=0.12, help="longest triangle edge in metres")
    args = parser.parse_args()
    root, pair = args.results, args.pair
    calib = load_stereo_calibration(root / "calibration_results.json")
    try:
        left, z = load_metric_pair(root, pair, calib.image_size)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    v, u = np.where(np.isfinite(z) & (z > 0) & (z < args.max_depth))
    if not v.size:
        parser.error("No valid depth in range.")
    depth, projection = z[v, u], calib.P1
    x = (u - projection[0, 2]) * depth / projection[0, 0]
    y = (v - projection[1, 2]) * depth / projection[1, 1]
    output = root / f"cloud_{pair}.ply"
    if args.mesh:
        try:
            xyz, rgb, faces = depth_surface(z, left, projection, step=args.mesh_step,
                                            max_depth_m=args.max_depth, max_edge_m=args.max_edge)
            mesh = root / f"surface_{pair}.ply"
            write_mesh_ply(mesh, xyz, rgb, faces)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"{mesh}: {len(faces)} triangles (metres)")
    save_ply(output, np.column_stack((x, y, depth)), left[v, u])
    print(f"{output}: {len(depth)} points (metres)")


if __name__ == "__main__":
    main()

"""Generate synchronized views of the configured ChArUco board for camera-free tests."""
import sys
from pathlib import Path

import cv2
import numpy as np

dest = Path(sys.argv[1])
for side in ("left", "right"):
    (dest / side).mkdir(parents=True, exist_ok=True)
board = cv2.aruco.CharucoBoard((11, 8), 0.025, 0.0185, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250))
image = board.generateImage((1100, 800))
corners = np.float32([[0, 0], [1099, 0], [1099, 799], [0, 799]])
xyz = np.float32([[0, 0, 0], [.275, 0, 0], [.275, .200, 0], [0, .200, 0]])
K = np.float64([[1600, 0, 640], [0, 1600, 360], [0, 0, 1]])
rng = np.random.default_rng(42)
for i in range(18):
    rvec = rng.uniform(-0.35, 0.35, 3)
    t = rng.uniform([-.16, -.13, 0.85], [-.08, -.06, 1.15])
    for side, offset in (("left", 0), ("right", -.06)):
        xy, _ = cv2.projectPoints(xyz, rvec, t + [offset, 0, 0], K, None)
        transform = cv2.getPerspectiveTransform(corners, xy.reshape(4, 2))
        view = cv2.warpPerspective(image, transform, (1280, 720), borderValue=190)
        if not cv2.imwrite(str(dest / side / f"frame_{i:02d}.png"), view):
            raise OSError(f"Could not write {side} frame {i}")

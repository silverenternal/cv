"""Deterministic raw-image views of a rectangle with known metric dimensions."""
import json
from pathlib import Path

import cv2
import numpy as np


def create_demo(folder: Path):
    folder.mkdir()
    rng = np.random.default_rng(11)
    K = np.array([[970., 0., 480.], [0., 972., 320.], [0., 0., 1.]])
    D = np.array([-.04, .003, .0003, -.0001, 0.])
    camera = {"camera_matrix": K.tolist(), "dist_coeffs": D.tolist(), "image_width": 960, "image_height": 640}
    T = np.array([-.072, .0001, .0004])
    R = cv2.Rodrigues(np.array([.001, -.004, -.002]))[0]
    calibration = {"left_camera_calibration_data": camera, "right_camera_calibration_data": camera,
                   "rot": R.tolist(), "trans": T.tolist()}
    corners = np.float64([[-.14, -.0575, 0], [.14, -.0575, 0], [.14, .0575, 0], [-.14, .0575, 0]])
    frames = []
    for i in range(5):
        rotation = cv2.Rodrigues(np.array([.13 - .02*i, .17, .045*i]))[0]
        xyz = corners @ rotation.T + np.array([-.006 + .008*i, .012, .78 + .02*i])
        frame = {"id": f"synthetic_{i:02}"}
        for side, points in (("left", xyz), ("right", xyz @ R.T + T)):
            uv = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, D)[0].reshape(4, 2)
            # Render subpixel coverage so the nominal polygon lies at the transition centre.
            image = np.full((640 * 4, 960 * 4), 39, dtype=np.uint8)
            cv2.fillConvexPoly(image, np.int32(np.round((uv * 4 + 1.5) * 16)), 192, cv2.LINE_AA, shift=4)
            gray = cv2.resize(image, (960, 640), interpolation=cv2.INTER_AREA)
            gray = np.uint8(np.clip(gray.astype(float) + rng.normal(0, 1.1, gray.shape), 0, 255))
            filename = f"{frame['id']}-{side}.png"
            cv2.imencode(".png", gray)[1].tofile(folder / filename)
            # Simulated detector metadata, deliberately looser than the measured boundary.
            box = np.r_[uv.min(axis=0) - 14, uv.max(axis=0) + 15].round().astype(int)
            frame[side] = {"image": filename, "detections": [
                {"class": "keyboard", "confidence": .89, "xyxy": box.tolist()}]}
        frames.append(frame)
    (folder / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    manifest = {"coordinate_space": "raw_pixels", "target_class": "keyboard", "frames": frames}
    (folder / "frames.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return folder / "calibration.json", folder / "frames.json"

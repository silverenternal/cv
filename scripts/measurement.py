"""Measure a planar rectangular object from offline stereo observations (CPU only)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from dataclasses import dataclass

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np

from measurement_geometry import (InvalidFrame, StereoRig, check_corners, dimension_observation,
                                  fit_rectangle, refine_dimensions, roi_outline)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def select_box(items, target_class, min_confidence, camera):
    candidates = []
    for detection in items:
        if not isinstance(detection, dict):
            raise InvalidFrame("each detection must be an object")
        if target_class not in (detection.get("class"), detection.get("name")):
            continue
        confidence = float(detection["confidence"])
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise InvalidFrame("invalid detection confidence")
        if confidence < min_confidence:
            continue
        if "xyxy" in detection:
            coordinates = detection["xyxy"]
        else:
            # Results.summary(normalize=False) stores axis-aligned boxes by key.
            box_fields = detection.get("box")
            keys = ("x1", "y1", "x2", "y2")
            if not isinstance(box_fields, dict) or set(box_fields) != set(keys):
                raise InvalidFrame("expected an axis-aligned Ultralytics box with x1,y1,x2,y2 or an xyxy array")
            coordinates = [box_fields[key] for key in keys]
        box = np.asarray(coordinates, dtype=float)
        if box.shape == (4,) and np.all((box >= 0) & (box <= 1)):
            raise InvalidFrame("xyxy appears normalized; export full-image pixels with normalize=False")
        if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[:2] < 0)
                or np.any(box[2:] > camera.size) or np.any(box[2:] - box[:2] < 8)):
            raise InvalidFrame("invalid xyxy ROI in raw image pixels")
        candidates.append(box)
    if len(candidates) != 1:
        raise InvalidFrame(f"expected one {target_class} detection above threshold, found {len(candidates)}")
    return candidates[0]


@dataclass
class View:
    corners: np.ndarray
    gray: np.ndarray
    box: np.ndarray | None
    manual: bool
    sigma: list | None
    edges: list | None


def load_view(spec, camera, base, target_class, min_confidence, *, image=None, realtime=False):
    if not isinstance(spec, dict):
        raise InvalidFrame("view must contain observation fields")
    w, h = camera.size
    gray = None
    if image is None and "image" in spec:
        path = base / spec["image"]
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (h, w):
            raise InvalidFrame(f"{path.name}: image must decode at {w}x{h}")
    if image is not None:
        if image.shape[:2] != (h, w):
            raise InvalidFrame(f"Image must be {w}x{h}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    box = None
    if "detections" in spec:
        items = spec["detections"]
        if isinstance(items, str):
            items = read_json(base / items)
        if not isinstance(items, list):
            raise InvalidFrame("detections must be a list or path to a detection list")
        box = select_box(items, target_class, min_confidence, camera)
    manual = "corners_px" in spec
    sigma = None
    edges = None
    if manual:
        corners = check_corners(spec["corners_px"], camera)
    elif box is not None and gray is not None:
        outline, sigma, edges = roi_outline(image, box, camera, include_sigma=True, realtime=realtime)
        corners = check_corners(outline, camera)
    else:
        raise InvalidFrame("supply corners_px, or an image and saved detections")
    if box is not None and (np.any(corners < box[:2]) or np.any(corners > box[2:])):
        raise InvalidFrame("object corners extend beyond detection ROI")
    if gray is None:
        gray = np.full((h, w), 35, np.uint8)
    return View(corners, gray, box, manual, sigma, edges)


class RejectedFit(InvalidFrame):
    def __init__(self, reason, result, right):
        super().__init__(reason)
        self.result = result
        self.right = right


def choose_fit(rig, left, right, ordered, limit, *, sigma_px=None):
    left_sigma, right_sigma = np.asarray(sigma_px, dtype=float) if sigma_px is not None else (None, None)
    if not ordered and np.sign(cv2.contourArea(left.astype(np.float32), oriented=True)) != np.sign(
            cv2.contourArea(right.astype(np.float32), oriented=True)):
        right = right[::-1]
        if right_sigma is not None:
            right_sigma = right_sigma[::-1]
    fits, problems = [], []
    for shift in range(1 if ordered else 4):
        r = np.roll(right, shift, axis=0).copy()
        try:
            weights = None if sigma_px is None else (left_sigma, np.roll(right_sigma, shift))
            result = fit_rectangle(rig, left, r, sigma_px=weights)
        except (InvalidFrame, np.linalg.LinAlgError) as exc:
            problems.append(str(exc))
            continue
        fits.append((result, r))
    if not fits:
        raise InvalidFrame("no valid stereo correspondence: " + " / ".join(dict.fromkeys(problems)))
    fits.sort(key=lambda x: x[0]["joint_reprojection_rms_px"])
    good = [(f, r) for f, r in fits if f["joint_reprojection_rms_px"] <= limit
            and f["worst_corner_error_px"] <= 2 * limit]
    if not good:
        result, r = fits[0]
        raise RejectedFit(f"joint fit residual RMS {result['joint_reprojection_rms_px']:.2f} px, "
                          f"maximum {result['worst_corner_error_px']:.2f} px", result, r)
    if len(good) > 1 and good[1][0]["joint_reprojection_rms_px"] - good[0][0]["joint_reprojection_rms_px"] < .35:
        result, r = good[0]
        raise RejectedFit("ambiguous stereo corner correspondence", result, r)
    return good[0]


def fit_views(rig, views, limit):
    sigma = [v.sigma if v.sigma is not None else [.4] * 4 for v in views] if any(v.sigma for v in views) else None
    result, right = choose_fit(rig, *(v.corners for v in views), all(v.manual for v in views), limit, sigma_px=sigma)
    if not all(v.edges for v in views):
        return result, right

    left = views[0].corners
    edge_rays = []
    for view, matched in zip(views, (left, right)):
        order = np.argmin(np.linalg.norm(matched[:, None] - view.corners[None, :], axis=-1), axis=1)
        edge_rays.append([view.edges[a if b == (a + 1) % 4 else b] for a, b in zip(order, np.roll(order, -1))])
    try:
        refined = fit_rectangle(rig, left, right, sigma_px=result["corner_sigma_px"],
                                edge_rays=edge_rays, initial_pose=result["rectangle_pose_left_m"])
    except (InvalidFrame, np.linalg.LinAlgError, cv2.error):
        return result, right
    before = np.array([result["length_mm"], result["width_mm"]])
    after = np.array([refined["length_mm"], refined["width_mm"]])
    if (np.isfinite(after).all() and np.all(np.abs(after - before) <= .03 * before)
            and refined["joint_reprojection_rms_px"] <= limit and refined["worst_corner_error_px"] <= 2 * limit):
        refined["_edge_rays"] = edge_rays
        return refined, right
    return result, right


def measurement_overlay(views, corners, result, accepted, *, draw_roi=True):
    panels = []
    for side, (view, observed, projected) in enumerate(zip(views, corners, result["projected_corners_px"])):
        panel = cv2.cvtColor(view.gray, cv2.COLOR_GRAY2BGR)
        if draw_roi and view.box is not None:
            p = view.box.round().astype(int)
            cv2.rectangle(panel, tuple(p[:2]), tuple(p[2:]), (230, 155, 40), 2)
        line_color = (48, 214, 120) if accepted else (60, 60, 240)
        cv2.polylines(panel, [np.int32(np.rint(projected))], True, line_color, 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(np.int32(np.rint(observed))):
            cv2.circle(panel, (x, y), 4, (0, 180, 255), -1, cv2.LINE_AA)
            cv2.putText(panel, str(i+1), (x+5, y-6), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 180, 255), 2)
        eye = ("LEFT", "RIGHT")[side]
        status = "accepted" if accepted else "REJECTED"
        cv2.putText(panel, f"{eye} | {status} | RMS {result['joint_reprojection_rms_px']:.2f} px",
                    (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, line_color, 2)
        panels.append(panel)
    h = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT) for p in panels]
    return np.hstack(panels)


def write_overlay(path, views, corners, result, accepted):
    overlay = measurement_overlay(views, corners, result, accepted)
    ok, encoded = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise OSError("overlay encoding failed")
    encoded.tofile(path)


def run(calibration, manifest_file, folder, max_rms=2., min_confidence=.50):
    rig = StereoRig(read_json(calibration))
    manifest = read_json(manifest_file)
    if (not isinstance(manifest, dict) or manifest.get("coordinate_space") != "raw_pixels" or not isinstance(manifest.get("frames"), list)
            or not manifest["frames"]):
        raise ValueError("manifest requires coordinate_space=raw_pixels and a non-empty frames list")
    if not all(isinstance(frame, dict) for frame in manifest["frames"]):
        raise ValueError("each frame must be an object")
    ids = [s["id"] for s in manifest["frames"]]
    if not all(isinstance(k, str) and k for k in ids) or len(set(ids)) != len(ids):
        raise ValueError("frame ids must be unique, non-empty strings")
    frames, observations = [], []
    for index, spec in enumerate(manifest["frames"]):
        entry = {"id": spec["id"], "accepted": False}
        try:
            views = [load_view(spec[side], camera, manifest_file.parent, manifest.get("target_class", "keyboard"),
                               min_confidence) for side, camera in (("left", rig.left), ("right", rig.right))]
            left, right = [v.corners for v in views]
            accepted = True
            try:
                result, right = fit_views(rig, views, max_rms)
            except RejectedFit as exc:
                result, right = exc.result, exc.right
                # Keep only the fit diagnostics; accepted dimensions are used by downstream tools.
                result = {k: result[k] for k in ("joint_reprojection_rms_px", "worst_corner_error_px",
                                                "min_ray_angle_deg", "projected_corners_px")}
                entry["reason"] = str(exc)
                accepted = False
            result["observed_corners_px"] = [left.tolist(), right.tolist()]
            result["corner_sources"] = ["supplied" if v.manual else "edge_lines_in_roi" for v in views]
            result["roi_xyxy"] = [None if v.box is None else v.box.tolist() for v in views]
            overlay = f"overlay_{index:03d}.jpg"
            write_overlay(folder / overlay, views, (left, right), result, accepted)
            if accepted:
                observations.append(dimension_observation(result, left, right))
            result.pop("_edge_rays", None)
            entry.update(result, accepted=accepted, overlay=overlay)
        except (ValueError, KeyError, TypeError, FileNotFoundError, cv2.error) as exc:
            entry["reason"] = str(exc)
        frames.append(entry)
    good = [f for f in frames if f["accepted"]]
    summary = {"accepted": len(good), "rejected": len(frames) - len(good)}
    for dim in ("length", "width"):
        if good:
            values = [f[dim + "_mm"] for f in good]
            mid = float(np.median(values))
            summary.update({dim + "_mm": mid, dim + "_mad_mm": float(np.median(np.abs(np.array(values)-mid))),
                            dim + "_sample_sd_mm": float(np.std(values, ddof=1)) if len(values) > 1 else None})
    try:
        summary["joint_fit"] = refine_dimensions(rig, observations)
    except np.linalg.LinAlgError:
        summary["joint_fit"] = None
    return {"coordinate_space": "raw_pixels", "translation_unit": "m", "dimensions_unit": "mm",
            "baseline_mm": float(np.linalg.norm(rig.T)*1000), "max_rms_px": max_rms,
            "min_box_confidence": min_confidence, "min_ray_angle_deg": 1.,
            "calibration_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
            "summary": summary, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib", type=Path, help="stereo-calib JSON with trans in metres")
    parser.add_argument("--manifest", type=Path, help="frame and detection JSON")
    parser.add_argument("--demo", action="store_true", help="render a known 280 x 115 mm rectangle with simulated boxes")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--max-rms", type=float, default=2., help="maximum joint reprojection RMS in pixels")
    parser.add_argument("--min-confidence", type=float, default=.5, help="minimum saved detection confidence")
    args = parser.parse_args()
    if args.demo and (args.calib or args.manifest) or not args.demo and not (args.calib and args.manifest):
        parser.error("choose --demo or both --calib and --manifest")
    if not np.isfinite(args.max_rms) or args.max_rms <= 0 or not 0 <= args.min_confidence <= 1:
        parser.error("invalid quality thresholds")
    if args.output.exists():
        parser.error("output directory exists; choose a new run directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        if args.demo:
            from measurement_demo import create_demo
            args.calib, args.manifest = create_demo(stage / "synthetic")
        try:
            report = run(args.calib, args.manifest, stage, args.max_rms, args.min_confidence)
        except (OSError, ValueError, TypeError, KeyError, cv2.error) as exc:
            parser.exit(2, f"measurement: {exc}\n")
        report["source"] = "synthetic_known_rectangle" if args.demo else "manifest"
        if args.demo:
            report["ground_truth_mm"] = {"length": 280., "width": 115.}
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(args.output)
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

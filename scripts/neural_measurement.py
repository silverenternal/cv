"""Fuse a same-frame LAS2-S plane with the observed stereo rectangle."""
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

from measurement_geometry import InvalidFrame, fit_rectangle, rectangle_points


@dataclass(frozen=True)
class StereoObservation:
    left: np.ndarray
    right: np.ndarray
    geometry: dict


def neural_plane(depth_mm, projection, rotation, rig, observation):
    # These are the model's rectified output pixels. The measured geometry is
    # still expressed in the original left-camera coordinates.
    contour = cv2.undistortPoints(observation.left, rig.left.K, rig.left.D, R=rotation, P=projection)
    contour = contour.reshape(4, 2)
    center = contour.mean(axis=0)
    inner = np.rint(center + .68 * (contour - center)).astype(np.int32)
    mask = np.zeros(depth_mm.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, inner, 1)
    area = int(mask.sum())
    step = max(1, int(np.sqrt(area / 700)))
    v, u = np.nonzero(mask[::step, ::step])
    v, u = v * step, u * step
    z = depth_mm[v, u].astype(float) / 1000
    valid = np.isfinite(z) & (z >= .12) & (z <= 6.)
    if valid.sum() < max(24, .6 * len(z)):
        raise InvalidFrame("LAS2-S 深度在目标内部的有效覆盖不足。")
    z, u, v = z[valid], u[valid], v[valid]
    xyz = np.column_stack(((u - projection[0, 2]) * z / projection[0, 0],
                           (v - projection[1, 2]) * z / projection[1, 1], z)) @ rotation
    # An initial median depth filter limits the influence of isolated background matches.
    mid = float(np.median(z))
    z_mad = 1.4826 * np.median(np.abs(z - mid))
    keep = np.abs(z - mid) <= max(.018, 3.5 * z_mad)
    for _ in range(3):
        if keep.sum() < max(24, .58 * len(xyz)):
            raise InvalidFrame("LAS2-S 深度平面缺少稳定支持。")
        samples = xyz[keep]
        centroid = samples.mean(axis=0)
        _, spread, axes = np.linalg.svd(samples - centroid, full_matrices=False)
        if spread[1] < .001:
            raise InvalidFrame("模型平面样本集中在狭小区域。")
        normal = axes[-1]
        distance = (xyz - centroid) @ normal
        scatter = float(1.4826 * np.median(np.abs(distance[keep] - np.median(distance[keep]))))
        keep = keep & (np.abs(distance) <= max(.002, 3.0 * scatter))
    if scatter > max(.004, mid * .008):
        raise InvalidFrame("模型深度在目标面上的离散过大。")
    pose = np.asarray(observation.geometry["rectangle_pose_left_m"])
    stereo_normal = cv2.Rodrigues(pose[:3])[0][:, 2]
    if abs(float(normal @ stereo_normal)) < np.cos(np.deg2rad(15)):
        raise InvalidFrame("模型深度平面与双目边缘的朝向不一致。")
    offset = -float(centroid @ normal)
    disagreement = float(np.max(np.abs(rectangle_points(pose) @ normal + offset)))
    if disagreement > max(.010, .02 * mid):
        raise InvalidFrame(f"模型深度与双目边缘相差 {disagreement * 1000:.1f} mm，暂不输出尺寸。")
    return (normal, offset, max(.006, .008 * mid, 2 * scatter)), dict(
        samples=len(samples), scatterMm=1000 * scatter, agreementMm=1000 * disagreement)


class NeuralMeasurement:
    """Keep fused results by calibration revision, measurement group and track ID."""

    def __init__(self):
        self.scope = None
        self.accepted = OrderedDict()

    def evaluate(self, sequence, frame_id, scope, rig, observation, depth, projection, rotation):
        if scope != self.scope:
            self.accepted.clear()
            self.scope = scope
        result = dict(seq=sequence, trackId=scope[-1], accepted=False, length=None, width=None,
                      reason="目标边缘还未通过双目检查。", frames=[], precise=None)
        if observation is not None:
            try:
                plane, quality = neural_plane(depth, projection, rotation, rig, observation)
                old = observation.geometry
                new = fit_rectangle(rig, observation.left, observation.right, sigma_px=old["corner_sigma_px"],
                                    edge_rays=old.get("_edge_rays"), initial_pose=old["rectangle_pose_left_m"],
                                    plane=plane)
                before = np.array([old["length_mm"], old["width_mm"]])
                after = np.array([new["length_mm"], new["width_mm"]])
                if (not np.isfinite(after).all() or np.any(abs(after - before) > np.maximum(2., .025 * before))
                        or new["joint_reprojection_rms_px"] > 2. or new["worst_corner_error_px"] > 4.):
                    raise InvalidFrame("深度融合后尺寸或重投影残差超出质量门槛。")
                result.update(accepted=True, reason=None, length=float(after[0]), width=float(after[1]),
                              rms=new["joint_reprojection_rms_px"], sigma=new["random_uncertainty_mm"],
                              edgeSamples=new["edge_samples"], **quality)
            except (InvalidFrame, np.linalg.LinAlgError, cv2.error) as exc:
                result["reason"] = str(exc)
        if result["accepted"]:
            self.accepted[frame_id] = {k: result[k] for k in ("seq", "accepted", "length", "width")}
            self.accepted.move_to_end(frame_id)
            if len(self.accepted) > 8:
                self.accepted.popitem(last=False)
        result["frames"] = list(self.accepted.values())
        result["preciseCount"] = len(self.accepted)
        if result["accepted"] and len(self.accepted) >= 3:
            length, width = np.median([[f["length"], f["width"]] for f in self.accepted.values()], axis=0)
            result["precise"] = dict(length=float(length), width=float(width), frames=len(self.accepted), excluded=0)
        return result

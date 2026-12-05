"""Fuse a same-frame LAS2-S plane with the observed stereo rectangle."""
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

from measurement_geometry import InvalidFrame, dimension_inliers, fit_rectangle, rectangle_points


@dataclass(frozen=True)
class StereoObservation:
    left: np.ndarray
    right: np.ndarray
    geometry: dict
    scene: "DepthScene | None" = None

    def capture_scene(self, eyes, timestamp):
        scene = DepthScene.capture(eyes, self, timestamp)
        return StereoObservation(self.left, self.right, self.geometry, scene)


@dataclass(frozen=True)
class DepthScene:
    """Small raw-image samples used to detect a stable measured target."""

    timestamp: float
    corners: np.ndarray
    patches: tuple
    dimensions: np.ndarray
    sigma: np.ndarray | None

    @classmethod
    def capture(cls, eyes, observation, timestamp):
        corners = np.stack((observation.left, observation.right))
        patches = []
        grid = np.float32([[0, 0], [47, 0], [47, 31], [0, 31]])
        for eye, outline in zip(eyes, corners):
            center = outline.mean(axis=0)
            padded = center + 1.12 * (outline - center)
            if np.any(padded < 0) or np.any(padded >= np.asarray(eye.shape[1::-1]) - 1):
                return None
            transform = cv2.getPerspectiveTransform(padded.astype(np.float32), grid)
            patches.append(cv2.warpPerspective(eye, transform, (48, 32), flags=cv2.INTER_LINEAR))
        geometry = observation.geometry
        dimensions = np.array([geometry["length_mm"], geometry["width_mm"]])
        sigma = geometry.get("corner_sigma_px")
        return cls(timestamp, corners, tuple(patches), dimensions, np.asarray(sigma) if sigma is not None else None)

    def matches(self, reference):
        if np.max(np.linalg.norm(self.corners - reference.corners, axis=-1)) > 1.25:
            return False
        if np.any(np.abs(self.dimensions - reference.dimensions) > np.maximum(.65, .005 * reference.dimensions)):
            return False
        if self.sigma is not None and reference.sigma is not None:
            if np.any(np.abs(self.sigma - reference.sigma) > .35):
                return False
        for current, old in zip(self.patches, reference.patches):
            difference = cv2.absdiff(current, old)
            # A local block check catches changes that average away over the target.
            blocks = difference.reshape(4, 8, 6, 8, 3).mean(axis=(1, 3, 4))
            if blocks.mean() > 1.5 or blocks.max() > 3.:
                return False
        return True


def rectify_outline(points, camera, rotation, projection):
    return cv2.undistortPoints(points, camera.K, camera.D, R=rotation, P=projection).reshape(4, 2)


def stereo_window(observation, rig, size, rotations, projections):
    """Find a shared model window containing both rectified target outlines."""
    outlines = [rectify_outline(points, camera, rotation, projection)
                for points, camera, rotation, projection in zip(
                    (observation.left, observation.right), (rig.left, rig.right), rotations, projections)]
    points = np.vstack(outlines)
    if not np.isfinite(points).all() or np.any(points < 0) or np.any(points >= np.asarray(size) - 1):
        return None
    low = np.floor(points.min(axis=0)).astype(int)
    high = np.ceil(points.max(axis=0)).astype(int) + 1
    # Leave texture around the target and include its right-eye match at the
    # same crop origin. The minimum width also fits the model's disparity range.
    margin = np.array([32, 24])
    start = np.maximum(0, low - margin)
    end = np.minimum(size, high + margin)
    blocks = (np.maximum(end - start, [192, 128]) + 31) // 32
    full_blocks = (np.asarray(size) + 31) // 32
    if np.prod(np.minimum(blocks, full_blocks)) > .8 * np.prod(full_blocks):
        return None
    span = np.minimum(size, 32 * blocks)
    origin = np.clip((start + end - span) // 2, 0, np.asarray(size) - span)
    return (*map(int, origin), *map(int, span))


def neural_plane(depth_mm, projection, rotation, rig, observation):
    # These are the model's rectified output pixels. The measured geometry is
    # still expressed in the original left-camera coordinates.
    contour = rectify_outline(observation.left, rig.left, rotation, projection)
    center = contour.mean(axis=0)
    footprint = (center + .68 * (contour - center)).astype(np.float32)
    mask = np.zeros(depth_mm.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(footprint).astype(np.int32), 1)
    area = int(mask.sum())
    step = max(1, int(np.sqrt(area / 700)))
    v, u = np.nonzero(mask[::step, ::step])
    v, u = v * step, u * step
    z = depth_mm[v, u].astype(float) / 1000
    valid = np.isfinite(z) & (z >= .12) & (z <= 6.)
    if valid.sum() < max(24, .6 * len(z)):
        raise InvalidFrame("LAS2-S 深度在目标内部的有效覆盖不足。")
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    transform = cv2.getPerspectiveTransform(footprint, square)
    pixels = np.column_stack((u, v)).astype(np.float32)
    target_uv = cv2.perspectiveTransform(pixels[None], transform)[0]
    quadrant = (target_uv[:, 0] >= .5).astype(int) + 2 * (target_uv[:, 1] >= .5)
    expected = np.bincount(quadrant, minlength=4)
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
    valid_regions = quadrant[valid]
    support = np.bincount(valid_regions[keep], minlength=4)
    if np.any(support < np.maximum(3, .4 * expected)):
        raise InvalidFrame("LAS2-S 深度在目标部分区域缺少稳定支持，请移开遮挡物。")
    region_bias = max(abs(float(np.median(distance[valid_regions == region]))) for region in range(4))
    if region_bias > max(.003, .004 * mid):
        raise InvalidFrame("LAS2-S 深度在目标局部偏离平面，请检查反光或遮挡。")
    pose = np.asarray(observation.geometry["rectangle_pose_left_m"])
    stereo_normal = cv2.Rodrigues(pose[:3])[0][:, 2]
    if abs(float(normal @ stereo_normal)) < np.cos(np.deg2rad(15)):
        raise InvalidFrame("模型深度平面与双目边缘的朝向不一致。")
    offset = -float(centroid @ normal)
    disagreement = float(np.max(np.abs(rectangle_points(pose) @ normal + offset)))
    if disagreement > max(.010, .02 * mid):
        raise InvalidFrame(f"模型深度与双目边缘相差 {disagreement * 1000:.1f} mm，暂不输出尺寸。")
    return (normal, offset, max(.006, .008 * mid, 2 * scatter)), dict(
        samples=int(support.sum()), scatterMm=1000 * scatter, agreementMm=1000 * disagreement,
        worstCoverage=float(np.min(support / expected)))


def combine_measurements(frames):
    """Use bounded inverse-variance weights on consistent model-fused observations."""
    if len(frames) < 3:
        return None
    dimensions = np.array([[f["length"], f["width"]] for f in frames])
    keep = dimension_inliers(dimensions / 1000)
    if keep.sum() < 3:
        return None
    sigma = np.array([f["sigma"] if f["sigma"] is not None else (np.inf, np.inf) for f in frames])[keep]
    weights = np.zeros_like(sigma, dtype=float)
    valid = np.isfinite(sigma) & (sigma >= 0)
    np.divide(1., np.maximum(sigma, .25)**2, out=weights, where=valid)
    strongest = weights.max(axis=0)
    # Keep any one observation from dominating the readout or an unknown
    # variance from appearing more certain than a well-conditioned fit.
    weights = np.maximum(weights, np.where(strongest > 0, strongest / 9, 1.))
    length, width = sorted(np.average(dimensions[keep], axis=0, weights=weights), reverse=True)
    return dict(length=float(length), width=float(width), frames=int(keep.sum()), excluded=int((~keep).sum()))


def fusion_size_allowance(dimensions):
    """Maximum size change allowed when adding model evidence to the stereo fit."""
    return np.maximum(2., .025 * dimensions)


class NeuralMeasurement:
    """Keep fused results within a single continuously verified target segment."""

    def __init__(self):
        self.scope = None
        self.accepted = OrderedDict()

    def size_conflicts(self, scope, dimensions, *, allowance=0.):
        if scope != self.scope or len(self.accepted) < 3:
            return False
        history = np.array([[frame["length"], frame["width"]] for frame in self.accepted.values()])
        reference = history[dimension_inliers(history / 1000)]
        if len(reference) < 3:
            return False
        center = np.median(reference, axis=0)
        scatter = 1.4826 * np.median(np.abs(reference - center), axis=0)
        limit = np.maximum(np.maximum(3., .02 * center), 6 * scatter)
        return bool(np.any(np.abs(dimensions - center) > limit + allowance))

    def geometry_conflicts(self, scope, observation):
        geometry = observation.geometry
        measured = np.array([geometry["length_mm"], geometry["width_mm"]])
        return self.size_conflicts(scope, measured, allowance=fusion_size_allowance(measured))

    def readout(self, sequence, scope, reason):
        return dict(seq=sequence, trackId=scope[-1], accepted=False, length=None, width=None,
                    reason=reason, frames=list(self.accepted.values()), preciseCount=len(self.accepted), precise=None)

    def reject_size_jump(self, sequence, scope):
        return dict(self.readout(sequence, scope, "尺寸偏离本组已验证范围。请重新确认目标或开始新一组。"),
                    sizeJump=True)

    def evaluate(self, sequence, frame_id, scope, rig, observation, depth, projection, rotation):
        if scope != self.scope:
            self.accepted.clear()
            self.scope = scope
        result = self.readout(sequence, scope, "目标边缘还未通过双目检查。")
        if observation is not None:
            try:
                plane, quality = neural_plane(depth, projection, rotation, rig, observation)
                old = observation.geometry
                new = fit_rectangle(rig, observation.left, observation.right, sigma_px=old["corner_sigma_px"],
                                    edge_rays=old.get("_edge_rays"), initial_pose=old["rectangle_pose_left_m"],
                                    plane=plane)
                before = np.array([old["length_mm"], old["width_mm"]])
                after = np.array([new["length_mm"], new["width_mm"]])
                if (not np.isfinite(after).all() or np.any(abs(after - before) > fusion_size_allowance(before))
                        or new["joint_reprojection_rms_px"] > 2. or new["worst_corner_error_px"] > 4.):
                    raise InvalidFrame("深度融合后尺寸或重投影残差超出质量门槛。")
                if self.size_conflicts(scope, after):
                    return self.reject_size_jump(sequence, scope)
                result.update(accepted=True, reason=None, length=float(after[0]), width=float(after[1]),
                              rms=new["joint_reprojection_rms_px"], sigma=new["random_uncertainty_mm"],
                              edgeSamples=new["edge_samples"], **quality)
            except (InvalidFrame, np.linalg.LinAlgError, cv2.error) as exc:
                result["reason"] = str(exc)
        if result["accepted"]:
            self.accepted[frame_id] = {k: result[k] for k in ("seq", "accepted", "length", "width", "sigma")}
            self.accepted.move_to_end(frame_id)
            if len(self.accepted) > 8:
                self.accepted.popitem(last=False)
        result["frames"] = list(self.accepted.values())
        result["preciseCount"] = len(self.accepted)
        if result["accepted"]:
            result["precise"] = combine_measurements(result["frames"])
        return result

"""CPU stereo geometry for a planar rectangular target in raw, full-resolution views."""
import os
from dataclasses import dataclass

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")
import cv2
import numpy as np


class InvalidFrame(ValueError):
    pass


@dataclass
class Camera:
    K: np.ndarray
    D: np.ndarray
    size: tuple

    @classmethod
    def load(cls, data):
        K = np.asarray(data["camera_matrix"], dtype=float)
        D = np.asarray(data["dist_coeffs"], dtype=float).reshape(-1)
        size = (int(data["image_width"]), int(data["image_height"]))
        if (K.shape != (3, 3) or D.size not in (4, 5, 8, 12, 14)
                or not np.isfinite(K).all() or not np.isfinite(D).all()
                or min(K[0, 0], K[1, 1], *size) <= 0):
            raise ValueError("Invalid intrinsics, distortion or image size")
        return cls(K, D, size)

    def rays(self, uv):
        uv = np.ascontiguousarray(uv, dtype=float).reshape(-1, 1, 2)
        return cv2.undistortPointsIter(uv, self.K, self.D, None, None,
                                       (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-10)).reshape(-1, 2)

    def project(self, xyz):
        return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)

    def project_with_jacobian(self, xyz):
        projected, jacobian = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.K, self.D)
        # Camera translation adds directly to XYZ, so columns 3:6 give d(pixel)/d(XYZ).
        return projected.reshape(-1, 2), jacobian[:, 3:6].reshape(-1, 2, 3)


class StereoRig:
    def __init__(self, data):
        self.left = Camera.load(data["left_camera_calibration_data"])
        self.right = Camera.load(data["right_camera_calibration_data"])
        self.R = np.asarray(data["rot"], dtype=float)
        self.T = np.asarray(data["trans"], dtype=float).reshape(3)  # metres, left -> right
        if (self.R.shape != (3, 3) or not np.isfinite(self.T).all()
                or not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.R), 1) or np.linalg.norm(self.T) < 1e-7):
            raise ValueError("Invalid stereo extrinsics or zero baseline")

    def projections(self, xyz):
        return np.stack([self.left.project(xyz), self.right.project(xyz @ self.R.T + self.T)])

    def triangulate(self, left, right):
        l, r = self.left.rays(left), self.right.rays(right)
        P = np.column_stack((np.eye(3), np.zeros(3)))
        Q = np.column_stack((self.R, self.T))
        h = cv2.triangulatePoints(P, Q, l.T, r.T)
        if not np.isfinite(h).all() or np.any(np.abs(h[3]) < 1e-10):
            raise InvalidFrame("untriangulable corners")
        xyz = (h[:3] / h[3]).T.copy()
        other = xyz @ self.R.T + self.T
        if np.min(xyz[:, 2]) <= 0 or np.min(other[:, 2]) <= 0:
            raise InvalidFrame("corners behind a camera")
        a = xyz / np.linalg.norm(xyz, axis=1)[:, None]
        b = (other @ self.R) / np.linalg.norm(other, axis=1)[:, None]
        angles = np.degrees(np.arccos(np.clip((a * b).sum(axis=1), -1, 1)))
        if angles.min() < 1:
            raise InvalidFrame(f"weak triangulation angle {angles.min():.3f} deg (< 1)")
        return xyz, angles


RECTANGLE = np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]])


def rectangle_points(params):
    rot = cv2.Rodrigues(params[:3])[0]
    return (RECTANGLE * [*params[6:8], 1]) @ rot.T + params[3:6]


def rectangle_xyz_jacobian(pose):
    rotation, derivative = cv2.Rodrigues(pose[:3])
    local = RECTANGLE * [*pose[6:8], 1.]
    xyz = local @ rotation.T + pose[3:6]
    xyz_jac = np.empty((4, 3, 8))
    xyz_jac[:, :, :3] = np.einsum("nj,kij->nik", local, derivative.reshape(3, 3, 3))
    xyz_jac[:, :, 3:6] = np.eye(3)
    xyz_jac[:, :, 6:8] = RECTANGLE[:, None, :2] * rotation[:, :2]
    return xyz, xyz_jac


def rectangle_linearization(rig, pose, observed):
    xyz, xyz_jac = rectangle_xyz_jacobian(pose)
    left, left_jac = rig.left.project_with_jacobian(xyz)
    right, right_jac = rig.right.project_with_jacobian(xyz @ rig.R.T + rig.T)
    jacobian = np.concatenate((left_jac @ xyz_jac, right_jac @ rig.R @ xyz_jac)).reshape(16, 8)
    return (np.stack((left, right)) - observed).reshape(16), jacobian


def edge_linearization(rig, pose, edge_rays):
    """Distances from undistorted edge samples to projected rectangle sides."""
    xyz, jac_xyz = rectangle_xyz_jacobian(pose)
    eye_geometry = ((xyz, jac_xyz), (xyz @ rig.R.T + rig.T, rig.R @ jac_xyz))
    errors, jacobians = [], []
    rotation90 = np.array([[0., -1.], [1., 0.]])
    for cam, (points, jac), samples in zip((rig.left, rig.right), eye_geometry, edge_rays):
        z = points[:, 2:3]
        rays = points[:, :2] / z
        ray_jac = (jac[:, :2] - rays[:, :, None] * jac[:, 2:3]) / z[:, :, None]
        focal = np.sqrt(cam.K[0, 0] * cam.K[1, 1])
        for i, support in enumerate(samples):
            j = (i + 1) % 4
            direction = rays[j] - rays[i]
            length = max(1e-10, np.linalg.norm(direction))
            tangent = direction / length
            normal = rotation90 @ tangent
            d_normal = (rotation90 - np.outer(normal, tangent)) @ (ray_jac[j] - ray_jac[i]) / length
            relative = support - rays[i]
            errors.append((relative @ normal) * focal)
            jacobians.append((relative @ d_normal - normal @ ray_jac[i]) * focal)
    return np.concatenate(errors), np.concatenate(jacobians)


def huber_loss(errors):
    distance = np.abs(errors)
    return np.where(distance <= 1, .5 * distance ** 2, distance - .5).sum()


def fit_rectangle(rig, left, right, *, sigma_px=None, edge_rays=None, initial_pose=None, plane=None):
    """Fit one rectangle to both distorted images using damped least squares."""
    xyz, angles = rig.triangulate(left, right)
    edge = (np.roll(xyz, -1, axis=0) - xyz)
    sides = np.linalg.norm(edge, axis=1)
    U = edge[0] - edge[2]
    normal = np.cross(U, edge[1] - edge[3])
    if min(sides) <= 0 or min(np.linalg.norm(U), np.linalg.norm(normal)) < 1e-9:
        raise InvalidFrame("degenerate corners")
    U /= np.linalg.norm(U)
    normal /= np.linalg.norm(normal)
    rotation = np.column_stack((U, np.cross(normal, U), normal))
    pose = np.r_[cv2.Rodrigues(rotation)[0].ravel(), xyz.mean(axis=0),
                 sides[::2].mean(), sides[1::2].mean()]
    if initial_pose is not None:
        pose = np.asarray(initial_pose, dtype=float)
    observed = np.stack((left, right))
    confidence = corner_confidence(sigma_px)
    robust = edge_rays is not None or plane is not None

    def linearize(p):
        error, jac = rectangle_linearization(rig, p, observed)
        error, jac = error * confidence, jac * confidence[:, None]
        if edge_rays is not None:
            edge_error, edge_jac = edge_linearization(rig, p, edge_rays)
            error, jac = np.r_[.5 * error, edge_error], np.vstack((.5 * jac, edge_jac))
        if plane is not None:
            normal, offset, sigma_m = plane
            points, points_jac = rectangle_xyz_jacobian(p)
            # All corners share one estimated plane, so downweight its correlated residuals.
            weight = .2 / sigma_m
            plane_error = (points @ normal + offset) * weight
            plane_jac = (normal @ points_jac) * weight
            error, jac = np.r_[error, plane_error], np.vstack((jac, plane_jac))
        return error, jac

    damping = 1e-3
    errors, jac = linearize(pose)
    for _ in range(12 if robust else 35):
        weights = np.sqrt(1. / np.maximum(1., np.abs(errors))) if robust else np.ones_like(errors)
        weighted_jac = jac * weights[:, None]
        H = weighted_jac.T @ weighted_jac
        delta = np.linalg.solve(H + damping * np.diag(np.maximum(np.diag(H), 1)),
                                -(weighted_jac.T @ (errors * weights)))
        trial = pose + delta
        if min(trial[6:]) <= 0:
            damping *= 5
            continue
        if not robust:
            trial_errors = (rig.projections(rectangle_points(trial)) - observed).ravel() * confidence
        else:
            trial_errors, trial_jac = linearize(trial)
        loss = huber_loss if robust else np.linalg.norm
        if loss(trial_errors) < loss(errors):
            pose = trial
            damping = max(damping / 3, 1e-9)
            if np.linalg.norm(delta) < 1e-8:
                break
            errors, jac = (trial_errors, trial_jac) if robust else linearize(pose)
        else:
            damping *= 5
            if damping > 1e9:
                break
    fitted = rectangle_points(pose)
    if min(fitted[:, 2].min(), (fitted @ rig.R.T + rig.T)[:, 2].min()) <= 0:
        raise InvalidFrame("fitted rectangle behind a camera")
    pix = rig.projections(fitted)
    dist = np.linalg.norm(pix - observed, axis=-1)
    side_mm = sorted(pose[6:] * 1000, reverse=True)
    weighted_errors, final_jac = linearize(pose)
    _, singular, axes = np.linalg.svd(final_jac, full_matrices=False)
    uncertainty = None
    if singular[-1] > singular[0] * 1e-9:
        pixel_noise = max(.15, float(np.sqrt(np.sum(weighted_errors ** 2) / (len(weighted_errors) - 8))))
        variances = ((axes[:, 6:] / singular[:, None]) ** 2).sum(axis=0)
        order = np.argsort(-pose[6:])
        uncertainty = (1000 * pixel_noise * np.sqrt(variances[order])).tolist()
    return {
        "length_mm": float(side_mm[0]), "width_mm": float(side_mm[1]),
        "min_ray_angle_deg": float(angles.min()),
        "joint_reprojection_rms_px": float(np.sqrt(np.mean(dist**2))),
        "worst_corner_error_px": float(dist.max()),
        "random_uncertainty_mm": uncertainty,
        "triangulated_opposite_sides_mm": (sides * 1000).tolist(),
        "fitted_corners_left_camera_mm": (fitted * 1000).tolist(),
        "projected_corners_px": pix.tolist(),
        "rectangle_pose_left_m": pose.tolist(),
        "corner_sigma_px": None if sigma_px is None else np.asarray(sigma_px).tolist(),
        "edge_samples": 0 if edge_rays is None else sum(len(s) for eye in edge_rays for s in eye),
    }


def corner_confidence(sigma_px):
    if sigma_px is None:
        return np.ones(16)
    return np.repeat(np.clip(.4 / np.asarray(sigma_px, dtype=float).reshape(8), .25, 2.), 2)


def dimension_observation(result, left, right):
    """Canonicalize each fitted pose so its first edge is the longer dimension."""
    pose = np.asarray(result["rectangle_pose_left_m"], dtype=float)
    observed = np.stack((left, right))
    sigma = result.get("corner_sigma_px")
    edges = result.get("_edge_rays")
    if pose[6] < pose[7]:
        rotate_quarter_turn = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        rotation = cv2.Rodrigues(pose[:3])[0] @ rotate_quarter_turn
        pose[:3] = cv2.Rodrigues(rotation)[0].ravel()
        pose[6:] = pose[6:][::-1]
        observed = np.roll(observed, -1, axis=1)
        if sigma is not None:
            sigma = np.roll(sigma, -1, axis=1)
        if edges is not None:
            edges = [eye[1:] + eye[:1] for eye in edges]
    return pose, observed, corner_confidence(sigma), edges


def shared_linearization(rig, pose, observed, confidence, edges):
    error, jac = rectangle_linearization(rig, pose, observed)
    error, jac = error * confidence, jac * confidence[:, None]
    if edges is None:
        return error, jac
    e, j = edge_linearization(rig, pose, edges)
    padded_error = np.zeros((len(e), 2))
    padded_jac = np.zeros((len(e), 2, 8))
    padded_error[:, 0] = e
    padded_jac[:, 0] = j
    return np.r_[.5 * error, padded_error.ravel()], np.vstack((.5 * jac, padded_jac.reshape(-1, 8)))


def dimension_inliers(dimensions):
    """Select consistent pairs of dimensions measured in metres."""
    center = np.median(dimensions, axis=0)
    mad = np.median(np.abs(dimensions - center), axis=0)
    limits = np.maximum(.0015, np.minimum(np.maximum(.03 * center, .003), 3.5 * 1.4826 * mad))
    return (np.abs(dimensions - center) <= limits).all(axis=1)


def refine_dimensions(rig, observations):
    """Fit shared dimensions and independent poses in the original image planes."""
    if len(observations) < 3:
        return None
    dimensions = np.array([pose[6:] for pose, *_ in observations])
    keep = dimension_inliers(dimensions)
    selected = [item for item, valid in zip(observations, keep) if valid]
    if len(selected) < 3:
        return None
    sizes = np.median(dimensions[keep], axis=0)
    poses = np.array([pose[:6] for pose, *_ in selected])
    views = [item[1:] for item in selected]
    damping = 1e-4

    def loss(residuals):
        distance = np.linalg.norm(residuals.reshape(-1, 2), axis=1)
        return np.where(distance <= 1., .5 * distance**2, distance - .5).sum()

    for _ in range(8):
        normal = np.zeros((2, 2))
        gradient = np.zeros(2)
        local_steps = []
        current_loss = 0.
        for pose, view in zip(poses, views):
            errors, jac = shared_linearization(rig, np.r_[pose, sizes], *view)
            current_loss += loss(errors)
            distance = np.linalg.norm(errors.reshape(-1, 2), axis=1)
            weight = np.repeat(np.sqrt(1. / np.maximum(1., distance)), 2)
            weighted = jac * weight[:, None]
            P, S = weighted[:, :6], weighted[:, 6:]
            error = errors * weight
            local = P.T @ P
            cross = P.T @ S
            marginal = np.linalg.solve(local + damping * np.diag(np.maximum(np.diag(local), 1.)),
                                       np.column_stack((-P.T @ error, cross)))
            offset, response = marginal[:, 0], marginal[:, 1:]
            normal += S.T @ S - cross.T @ response
            gradient += -S.T @ error - cross.T @ offset
            local_steps.append((offset, response))
        delta = np.linalg.solve(normal + damping * np.diag(np.maximum(np.diag(normal), 1.)), gradient)
        next_sizes = sizes + delta
        next_poses = poses + np.array([offset - response @ delta for offset, response in local_steps])
        trial_loss = 0.
        for pose, (observed, confidence, edges) in zip(next_poses, views):
            xyz = rectangle_points(np.r_[pose, next_sizes])
            if min(xyz[:, 2].min(), (xyz @ rig.R.T + rig.T)[:, 2].min()) <= 0:
                trial_loss = np.inf
                break
            if edges is None:
                trial_loss += loss((rig.projections(xyz) - observed).ravel() * confidence)
            else:
                trial_loss += loss(shared_linearization(rig, np.r_[pose, next_sizes], observed, confidence, edges)[0])
        if min(next_sizes) > 0 and trial_loss <= current_loss:
            poses, sizes = next_poses, next_sizes
            damping = max(damping / 4, 1e-9)
            if np.linalg.norm(delta) < 1e-7:
                break
        else:
            damping *= 10
    return dict(length=float(max(sizes) * 1000), width=float(min(sizes) * 1000),
                frames=len(selected), excluded=len(observations) - len(selected))


def check_corners(points, camera):
    points = np.asarray(points, dtype=float)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise InvalidFrame("four finite image corners required")
    if np.any(points < 0) or np.any(points >= camera.size):
        raise InvalidFrame("corners outside image")
    contour = points.astype(np.float32)
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < 100:
        raise InvalidFrame("corners must follow a convex perimeter of at least 100 px^2")
    return points


def roi_outline(image, box, camera, *, include_sigma=False, realtime=False):
    """Extract the exterior boundary in an ROI and intersect four robustly fitted edge lines."""
    height, width = image.shape[:2]
    x, y = np.maximum(np.floor(box[:2]).astype(int) - 5, 0)
    xx, yy = np.minimum(np.ceil(box[2:]).astype(int) + 5, [width, height])
    color_crop = image[y:yy, x:xx]
    crop = cv2.GaussianBlur(cv2.cvtColor(color_crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    lo, hi, _, _ = cv2.minMaxLoc(crop)
    if hi - lo <= 15:
        raise InvalidFrame("目标框内的边缘对比度不足。")
    edge = cv2.Canny(crop, 35, 105)
    box_area = (box[2] - box[0]) * (box[3] - box[1])

    def quadrilaterals(mask, *, foreground=False):
        mode = cv2.RETR_EXTERNAL if foreground else cv2.RETR_LIST
        contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_NONE)
        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < .30 * box_area:
                continue
            if realtime:
                col, row, w, h = cv2.boundingRect(c)
                if col == 0 or row == 0 or col + w == crop.shape[1] or row + h == crop.shape[0]:
                    continue
            length = cv2.arcLength(c, True)
            poly = cv2.approxPolyDP(c, .025 * length, True).reshape(-1, 2)
            if len(poly) != 4 or not cv2.isContourConvex(poly) or cv2.contourArea(poly) < .85 * area:
                continue
            candidates.append((area, poly.astype(float), c.reshape(-1, 2).astype(float)))
        return candidates

    candidates = quadrilaterals(edge)
    if not candidates:
        if realtime:
            # Repair small gaps or seed a closed contrast boundary. Verify
            # the seed using real gradients on the original pixel grid.
            closed = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            candidates = quadrilaterals(closed)
            if not candidates:
                _, bright = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                candidates = quadrilaterals(bright, foreground=True) + quadrilaterals(255 - bright, foreground=True)
        else:
            # Preserve graph-cut segmentation for offline image review.
            x0, y0 = np.floor(box[:2]).astype(int) - [x, y]
            x1, y1 = np.ceil(box[2:]).astype(int) - [x, y]
            if x0 == y0 == 0 and (y1, x1) == crop.shape:
                raise InvalidFrame("ROI needs surrounding background for segmentation")
            mask = np.zeros(crop.shape, np.uint8)
            cv2.setRNGSeed(11)
            cv2.grabCut(color_crop, mask, (int(x0), int(y0), int(x1-x0), int(y1-y0)),
                        None, None, 3, cv2.GC_INIT_WITH_RECT)
            candidates = quadrilaterals(np.uint8(mask % 2 * 255))
    if not candidates:
        if realtime:
            raise InvalidFrame("目标外轮廓不完整，请调整目标或光照。")
        raise InvalidFrame("no complete quadrilateral boundary in ROI")
    candidates.sort(key=lambda item: item[0], reverse=True)
    largest, poly, contour = candidates[0]
    # Canny often returns both sides of the same one-pixel outline.
    for area, other, _ in candidates[1:]:
        if area < (.55 if realtime else .8) * largest:
            break
        nearest = np.linalg.norm(other[:, None] - poly[None, :], axis=-1).min(axis=1)
        if nearest.max() <= 5:
            continue
        if realtime:
            overlap, _ = cv2.intersectConvexConvex(poly.astype(np.float32), other.astype(np.float32))
            if area >= .8 * largest or overlap < .8 * area:
                raise InvalidFrame("同一检测框内有多个矩形轮廓，请分开待测物。")
        else:
            raise InvalidFrame("multiple plausible object contours")
    if cv2.contourArea(poly.astype(np.float32), oriented=True) < 0:
        poly = poly[::-1]
    lines, line_support, edge_rays = [], [], []
    focal = float(np.sqrt(camera.K[0, 0] * camera.K[1, 1]))
    for start, end in zip(poly, np.roll(poly, -1, axis=0)):
        vec = end - start
        side = np.linalg.norm(vec)
        t = ((contour - start) @ vec) / side**2
        normal = np.array([-vec[1], vec[0]]) / side
        near = (t > .12) & (t < .88) & (np.abs((contour - start) @ normal) < max(3., .025 * side))
        support, positions = contour[near], t[near]
        if len(support) < 8:
            raise InvalidFrame("insufficient edge support")
        # Locate the intensity transition between pixels, then fit in an ideal
        # pinhole plane; a straight physical edge can be curved in the raw view.
        offsets = np.arange(-2., 2.01, .25, dtype=np.float32)
        sample = support[:, None, :] + offsets[None, :, None] * normal
        values = cv2.remap(crop, sample[:, :, 0].astype(np.float32), sample[:, :, 1].astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
        changes = np.diff(values, axis=1)
        gradients = np.abs(changes)
        variation = gradients.sum(axis=1)
        good = variation > 15
        if realtime:
            contrast = values[:, -1] - values[:, 0]
            good &= (np.abs(contrast) > 15) & (np.abs(contrast) >= .55 * variation)
            polarity = 1 if (contrast[good] > 0).sum() >= (contrast[good] < 0).sum() else -1
            good &= polarity * contrast > 0
            gradients = np.maximum(polarity * changes, 0)
        if good.sum() < 8:
            raise InvalidFrame("insufficient edge contrast")
        weights = gradients[good]
        shifts = weights @ ((offsets[1:] + offsets[:-1]) / 2) / weights.sum(axis=1)
        raw = support[good] + shifts[:, None] * normal + [x, y]
        rays = camera.rays(raw)
        vx, vy, cx, cy = cv2.fitLine(rays.astype(np.float32), cv2.DIST_HUBER, .001, 1e-6, 1e-6).ravel()
        if realtime:
            errors = ((rays - [cx, cy]) @ [-vy, vx]) * focal
            center = np.median(errors)
            spread = 1.4826 * np.median(np.abs(errors - center))
            inliers = np.abs(errors - center) <= np.clip(3.5 * spread, .65, 2.)
            sections = np.searchsorted([.37, .63], positions)
            available = np.bincount(sections, minlength=3)
            verified = np.bincount(sections[good][inliers], minlength=3)
            if inliers.sum() < 8 or np.any(verified < np.maximum(2, .35 * available)):
                raise InvalidFrame("目标边缘的有效支持集中在局部，暂不输出尺寸。")
            if not inliers.all():
                rays = rays[inliers]
                vx, vy, cx, cy = cv2.fitLine(rays.astype(np.float32), cv2.DIST_HUBER, .001, 1e-6, 1e-6).ravel()
        line = np.array([-vy, vx, vy * cx - vx * cy])
        lines.append(line)
        if include_sigma:
            residuals = (rays @ line[:2] + line[2]) * focal
            noise = 1.4826 * np.median(np.abs(residuals - np.median(residuals)))
            sample_axis = rays @ [vx, vy]
            line_support.append((max(.15, noise), np.mean(sample_axis), max(1e-7, np.std(sample_axis)), vx, vy))
            # A fixed budget with uniform along-edge coverage keeps the solve bounded.
            ordered = np.argsort(sample_axis)
            indexes = np.linspace(0, len(ordered) - 1, min(12, len(ordered))).round().astype(int)
            edge_rays.append(rays[ordered[indexes]])
    vertices, sigma = [], []
    for i, (a, b) in enumerate(zip(np.roll(lines, 1, axis=0), lines)):
        hit = np.cross(a, b)
        if abs(hit[2]) < .1:
            raise InvalidFrame("adjacent edge lines nearly parallel")
        vertex = hit / hit[2]
        vertices.append(vertex)
        if include_sigma:
            errors = []
            for noise, center, spread, vx, vy in (line_support[i-1], line_support[i]):
                leverage = (vertex[:2] @ [vx, vy] - center) / spread
                errors.append(noise * np.sqrt(1 + .2 * leverage**2))
            sigma.append(float(np.clip(np.hypot(*errors) / abs(hit[2]), .18, 2.5)))
    projected = camera.project(np.asarray(vertices, dtype=float))
    return (projected, sigma, edge_rays) if include_sigma else projected

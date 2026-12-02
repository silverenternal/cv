"""Triangulate neighbouring samples in a rectified depth map, in metres."""
from pathlib import Path

import numpy as np


def depth_surface(depth_m, bgr, projection, *, step, max_depth_m, max_edge_m):
    if step < 1 or not (0 < max_depth_m < np.inf and 0 < max_edge_m < np.inf):
        raise ValueError("The sampling step and metric limits must be positive and finite.")
    z = depth_m[::step, ::step]
    valid = np.isfinite(z) & (z > 0) & (z < max_depth_m)
    row, col = np.nonzero(valid)
    z_m = z[valid]
    x = (col * step - projection[0, 2]) * z_m / projection[0, 0]
    y = (row * step - projection[1, 2]) * z_m / projection[1, 1]
    xyz = np.column_stack((x, y, z_m))
    rgb = bgr[::step, ::step][valid][:, ::-1]
    index = np.full(valid.shape, -1, dtype=np.int32)
    index[valid] = np.arange(len(xyz))
    tl, tr = index[:-1, :-1], index[:-1, 1:]
    bl, br = index[1:, :-1], index[1:, 1:]
    faces = np.concatenate([np.stack(t, axis=-1).reshape(-1, 3)
                            for t in [(tl, bl, tr), (tr, bl, br)]])
    faces = faces[np.all(faces >= 0, axis=1)]
    # Skip triangles crossing missing pixels or foreground/background boundaries.
    vertices = xyz[faces]
    edges = vertices - np.roll(vertices, 1, axis=1)
    faces = faces[(np.sum(edges * edges, axis=2) <= max_edge_m ** 2).all(axis=1)]
    return xyz, rgb, faces


def write_mesh_ply(path: Path, xyz, rgb, faces):
    if not len(faces):
        raise ValueError("No connected surface inside the depth and edge limits.")
    vertices = np.empty(len(xyz), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    vertices["xyz"], vertices["rgb"] = xyz, rgb
    triangles = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    triangles["count"], triangles["indices"] = 3, faces
    header = (
        f"ply\nformat binary_little_endian 1.0\ncomment coordinates in metres\n"
        f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"property uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(faces)}\n"
        "property list uchar int vertex_indices\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)
        triangles.tofile(stream)

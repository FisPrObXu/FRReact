"""Explicit coordinate contracts for SEM sections and CT volumes.

All image indices are zero-based PIXEL/VOXEL CENTRES. Physical coordinates are
metres; array access is ZYX; physical vectors are XYZ. No implicit mirror,
half-pixel shift, axis transpose or unit conversion is performed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


def _points(value, n, name):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != n or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite (N,{n}) array")
    return a


def _vector(value, n, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite length-{n} vector")
    return a


@dataclass(frozen=True)
class VolumeFrame:
    spacing_xyz_m: tuple
    origin_xyz_m: tuple
    direction_xyz: np.ndarray

    def validated(self):
        s = _vector(self.spacing_xyz_m, 3, "spacing")
        o = _vector(self.origin_xyz_m, 3, "origin")
        d = np.asarray(self.direction_xyz, dtype=np.float64)
        if (s <= 0).any():
            raise ValueError("spacing must be positive")
        if d.shape != (3, 3) or not np.isfinite(d).all():
            raise ValueError("direction must be finite 3x3")
        if not np.allclose(d.T @ d, np.eye(3), rtol=0, atol=1e-8):
            raise ValueError("direction must contain orthonormal direction cosines")
        return s, o, d

    def zyx_to_world(self, indices_zyx):
        p = _points(indices_zyx, 3, "indices_zyx")
        s, o, d = self.validated()
        return (p[:, ::-1] * s) @ d.T + o

    def world_to_zyx(self, points_xyz_m):
        p = _points(points_xyz_m, 3, "points_xyz_m")
        s, o, d = self.validated()
        return (((p - o) @ d) / s)[:, ::-1]


@dataclass(frozen=True)
class SectionFrame:
    """A 2D section embedded in 3D. p0 corresponds to reference_uv."""
    p0_xyz_m: tuple
    basis_u_xyz: tuple
    basis_v_xyz: tuple
    pixel_size_uv_m: tuple
    reference_uv: tuple = (0.0, 0.0)
    normal_xyz: tuple | None = None
    provenance: dict = field(default_factory=dict)

    def validated(self):
        p0 = _vector(self.p0_xyz_m, 3, "p0")
        u = _vector(self.basis_u_xyz, 3, "basis_u")
        v = _vector(self.basis_v_xyz, 3, "basis_v")
        s = _vector(self.pixel_size_uv_m, 2, "pixel_size_uv")
        ref = _vector(self.reference_uv, 2, "reference_uv")
        if (s <= 0).any():
            raise ValueError("pixel sizes must be positive")
        if not np.isclose(np.linalg.norm(u), 1.0) or not np.isclose(np.linalg.norm(v), 1.0):
            raise ValueError("section basis vectors must be unit length")
        if not np.isclose(u @ v, 0.0, atol=1e-8):
            raise ValueError("section basis vectors must be orthogonal")
        return p0, u, v, s, ref

    def uv_to_world(self, points_uv):
        p = _points(points_uv, 2, "points_uv")
        p0, u, v, s, ref = self.validated()
        q = (p - ref) * s
        return p0 + q[:, :1] * u + q[:, 1:] * v

    def world_to_uv_and_distance(self, points_xyz_m):
        p = _points(points_xyz_m, 3, "points_xyz_m")
        p0, u, v, s, ref = self.validated()
        q = p - p0
        uv = np.column_stack([q @ u, q @ v]) / s + ref
        signed = q @ np.cross(u, v)
        return uv, signed


def fit_similarity_2d(source_xy, target_xy):
    """Fit source->target positive-scale rotation+translation; NO mirror."""
    x = _points(source_xy, 2, "source_xy")
    y = _points(target_xy, 2, "target_xy")
    if x.shape != y.shape or len(x) < 3:
        raise ValueError("at least 3 paired points required")
    xc, yc = x - x.mean(0), y - y.mean(0)
    if np.linalg.matrix_rank(xc) < 2 or np.linalg.matrix_rank(yc) < 2:
        raise ValueError("points must not be collinear")
    u, sv, vt = np.linalg.svd(xc.T @ yc)
    parity = np.eye(2)
    parity[-1, -1] = np.linalg.det(u @ vt)
    row_rotation = u @ parity @ vt
    scale = float(np.sum(sv * np.diag(parity)) / np.sum(xc * xc))
    if scale <= 0:
        raise ValueError("nonpositive scale")
    m = np.eye(3)
    m[:2, :2] = scale * row_rotation.T
    m[:2, 2] = y.mean(0) - m[:2, :2] @ x.mean(0)
    return m


def apply_2d(matrix, points_xy):
    h = np.asarray(matrix, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all() or not np.allclose(h[2], [0, 0, 1]):
        raise ValueError("matrix must be finite affine homogeneous 3x3")
    p = _points(points_xy, 2, "points_xy")
    return p @ h[:2, :2].T + h[:2, 2]


def target_errors(matrix, source_holdout, target_holdout, pixel_size_m=None):
    x = _points(source_holdout, 2, "source_holdout")
    y = _points(target_holdout, 2, "target_holdout")
    if x.shape != y.shape or len(x) == 0:
        raise ValueError("paired nonempty holdout points required")
    e = np.linalg.norm(apply_2d(matrix, x) - y, axis=1)
    out = {"count": int(len(e)), "rmse_px": float(np.sqrt(np.mean(e ** 2))),
           "median_px": float(np.median(e)), "p95_px": float(np.quantile(e, 0.95)),
           "max_px": float(e.max()), "errors_px": e.tolist(),
           # compatibility aliases for the supplied reference contract
           "rmse": float(np.sqrt(np.mean(e ** 2))), "median": float(np.median(e)),
           "p95": float(np.quantile(e, 0.95)), "maximum": float(e.max())}
    if pixel_size_m:
        px = float(np.mean(pixel_size_m))
        out.update({"rmse_m": out["rmse_px"] * px, "median_m": out["median_px"] * px,
                    "p95_m": out["p95_px"] * px, "max_m": out["max_px"] * px,
                    "pixel_size_m": px})
    return out


def matrix_to_params(matrix):
    m = np.asarray(matrix, dtype=np.float64)
    scale = float(np.hypot(m[0, 0], m[1, 0]))
    rotation_deg = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    return {"scale": scale, "rotation_deg": rotation_deg,
            "translation_uv": [float(m[0, 2]), float(m[1, 2])],
            "determinant": float(np.linalg.det(m[:2, :2])),
            "mirror": bool(np.linalg.det(m[:2, :2]) < 0)}

"""Read-only, field-bound geometry for the desktop's CT and Darcy overlays."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


def region_fractions(labels, shape):
    """XYZ volume shares on a nested grid. Never classify a mixed cell by majority."""
    shape = tuple(shape)
    if labels.ndim != 3 or not all(n >= m > 0 and n % m == 0
                                   for n, m in zip(labels.shape, shape, strict=True)):
        raise ValueError("CT grid does not nest into field grid")
    blocks = tuple(d for n, m in zip(labels.shape, shape) for d in (m, n // m))
    classes = np.unique(labels)
    if not 1 < len(classes) <= 64 or not np.isfinite(classes).all():
        return {}
    return {int(i): (labels == i).reshape(blocks).mean((1, 3, 5), dtype=np.float32)
            for i in classes}


@lru_cache(maxsize=4)
def _nested(path, digest, signature, native_shape, shape):
    raw = Path(path).read_bytes()
    if len(raw) != int(np.prod(native_shape)) or sha256(raw).hexdigest() != digest:
        raise ValueError("CT labels do not match frozen input")
    return region_fractions(np.frombuffer(raw, np.uint8).reshape(native_shape).T, shape)


def ct_regions(reader, plan, stride, meta=None):
    """Prefer original labels tied to this exact field or its frozen CT request."""
    info = reader.info
    shape = tuple(info.shape or ())
    if len(shape) != 3:
        return {}, {}
    for key in ("rock_phase_labels", "hydraulic_domain_labels", "pore_candidate", "roi_mask"):
        if key in info.keys:
            labels = reader.raw(key)[::stride, ::stride, ::stride]
            if labels.shape == tuple((n + stride - 1) // stride for n in shape):
                return region_fractions(labels, labels.shape), {}
    ref = plan.get("inputs", {}).get("labels")
    package = None
    if meta and meta.get("accepted_checkpoint") and meta.get("package_path"):
        from .accepted_fields import verified_package
        package = verified_package(dict(package=meta["package_path"], package_sha256=meta["package_sha256"]))
        grid = package["grid"]
    elif ref:
        grid = plan["physical"]["grid"]
    else:
        return {}, {}
    native = grid["native_coordinates"]
    factor = grid["factor"]
    spacing = np.asarray(native["spacing"])
    direction = np.asarray(native["direction"])
    origin = np.asarray(native["origin"]) + direction @ (spacing * (factor-1) / 2)
    native_shape = tuple(native["shape_zyx"])
    if (native_shape != tuple(n * factor for n in shape[::-1])
            or native.get("axis_order") != "ZYX"
            or not np.allclose(spacing * factor, info.spacing, rtol=1e-9, atol=1e-15)
            or not np.allclose(origin, info.origin, rtol=1e-9, atol=1e-15)
            or not np.allclose(direction, info.direction, rtol=1e-9, atol=1e-15)):
        raise ValueError("CT and field coordinates differ")
    if package:
        with np.load(package["path"] / "arrays.npz", allow_pickle=False) as arrays:
            if "source--by_class_m3" not in arrays:
                return {}, {}
            ids = arrays["source--class_ids"]
            parts = arrays["source--by_class_m3"] / package["bulk"]
        if (parts.shape != (len(ids), *shape[::-1]) or np.any(parts < 0)
                or not np.allclose(parts.sum(0), 1., atol=1e-8, rtol=0)):
            raise ValueError("Invalid CT volume shares")
        weights = {int(k): a.T[::stride, ::stride, ::stride] for k, a in zip(ids, parts) if a.any()}
        roles = {int(k): str(v).split("。")[0] for k, v in grid.get("role_by_class", {}).items()}
        return weights, roles
    path = Path(ref["path"])
    stat = path.stat()
    fractions = _nested(path, ref["sha256"], (stat.st_size, stat.st_ctime_ns), native_shape, shape)
    classes = plan["physical"]["config"].get("classes", {})
    mapping = plan.get("initial", {}).get("label_to_slot", {})
    roles = {k: classes.get(str(mapping.get(str(k), k)), {}).get("role", "") for k in fractions}
    return {k: v[::stride, ::stride, ::stride] for k, v in fractions.items()}, roles


def ct_plan(reader, meta):
    # analysis.reader_for has already verified the checkpoint/request binding.
    if not meta.get("gem_checkpoint"):
        return {}
    root = Path(reader.path).parent
    return json.loads((root / (root.name + ".json")).read_bytes())["plan"]


def flow_source(reader, meta):
    info = reader.info
    if info.spacing is None or info.origin is None or not info.shape:
        return ""
    if meta.get("gem_checkpoint"):
        if all(f"darcy_q{axis}_m3_s" in info.keys for axis in "xyz"):
            return "darcy"
        if not meta.get("snapshot") and Path(meta["manifest_path"]).with_name("darcy.npz").is_file():
            return "checkpoint"
        return ""
    for prefix in ("end", "applied", "last_applied"):
        if all(f"{prefix}_q{axis}_m3_s" in info.keys for axis in "xyz"):
            return prefix
    for name in ("end_darcy_velocity_m_s", "Darcy_velocity_m_s", "darcy_velocity_m_s"):
        if name in info.keys or any(v.get("member") == name for v in info.npz_views.values()):
            return name
    if all(key in info.keys for key in ("qx", "qy", "qz")):
        return "internal"
    return ""


def velocity(reader, meta, plan, source):
    """Return local XYZ velocities on ZYX, inlet and any conservative face field."""
    from geochemistry.v250.campaign_results import cell_velocity, full_faces
    from geochemistry.v250.gem_faces import internal

    info = reader.info
    spacing = np.asarray(info.spacing, dtype=float)
    shape = tuple(info.shape[::-1])
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Invalid grid spacing")
    axis = None
    conservative = None
    if source.endswith("velocity_m_s"):
        if source in info.keys:
            v = reader.raw(source).swapaxes(0, 2)
        else:
            with np.load(reader.path, allow_pickle=False) as z:
                v = z[source]
    else:
        if source in ("checkpoint", "darcy"):
            axis = plan["physical"]["grid"]["hydraulic"]["axis"]
            if axis not in ("x", "y", "z"):
                raise ValueError("Unknown driving axis")
        if source == "checkpoint":
            from geochemistry.v250.runtime_checkpoint import Checkpoint
            path = Path(meta["manifest_path"])
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != meta["manifest_sha256"]:
                raise ValueError("Checkpoint changed")
            cp = Checkpoint(path.parent, json.loads(raw))
            if cp.manifest["id"] != meta["gem_checkpoint"]:
                raise ValueError("Wrong flow checkpoint")
            data = cp.read_artifact("darcy.npz")
            with np.load(BytesIO(data), allow_pickle=False) as z:
                faces = internal(z, shape, {}, exact=False)
        elif source == "internal":
            faces = internal({k: reader.raw(k) for k in ("qx", "qy", "qz")}, shape, {}, exact=False)
        else:
            arrays = {}
            for i, a in enumerate("xyz"):
                q = reader.raw(f"{source}_q{a}_m3_s")
                arrays["q"+a] = np.take(q, range(q.shape[i]-1), axis=i).T
            faces = internal(arrays, shape, {}, exact=False)
        if axis:
            # Fixed inlet/outlet pair, impermeable transverse sides. Reconstruct
            # boundary fluxes by local conservation using the solver convention.
            full = full_faces(faces, "zyx".index(axis))
            conservative = full
        else:
            # Imported interior faces have no prescribed external boundary.
            # Use one-sided estimates only at the outermost centres.
            full = [np.pad(q, [(int(i==j),)*2 for j in range(3)], mode="edge")
                    for i, q in enumerate(faces)]
        v = cell_velocity(full, spacing[::-1])
    if v.shape != shape + (3,) or not np.isfinite(v).all():
        raise ValueError("Invalid Darcy field")
    if axis is None:
        axis = "xyz"[int(np.argmax(np.abs(v.mean((0, 1, 2)))))]
    direction = 1 if v[..., "xyz".index(axis)].mean() >= 0 else -1
    return v, axis, direction, conservative


def _face_streamlines(full, spacing, axis, direction):
    """Integrate each cell's linear normal flux exactly up to its first exit.

    In fractional cell coordinates du/dt = (q_low + u * (q_high-q_low)) / V.
    A zero face is approached asymptotically and can never be crossed. Only
    the prescribed inlet supplies seeds. No endpoint is extended to the outlet.
    """
    from math import expm1, log, log1p

    h = np.asarray(spacing, dtype=float)
    faces = [a.T for a in reversed(full)]
    shape = np.array([q.shape[i] - 1 for i, q in enumerate(faces)])
    drive = "xyz".index(axis)
    side = 0 if direction > 0 else -1
    inlet = np.take(faces[drive], side, axis=drive) * direction
    seeds = np.argwhere(inlet > 0)
    if not len(seeds):
        raise ValueError("No inflow on the declared inlet")
    if len(seeds) > 48:
        seeds = seeds[np.linspace(0, len(seeds)-1, 48).round().astype(int)]
    volume = float(np.prod(h))
    area = volume / h
    points, speeds, offsets, records = [], [], [0], []
    for seed in seeds:
        cell = np.insert(seed, drive, 0 if side == 0 else shape[drive]-1)
        u = np.full(3, .5)
        u[drive] = 0. if side == 0 else 1.
        status = "MAX_STEPS"
        for _ in range(min(3000, 8 * sum(shape))):
            idx = tuple(cell)
            low = np.array([q[idx] for q in faces])
            high = np.array([q[idx[:i] + (idx[i]+1,) + idx[i+1:]] for i, q in enumerate(faces)])
            slope = high - low
            q0 = low * (1.-u) + high * u
            if len(points) == offsets[-1]:
                points.append((cell+u)*h)
                speeds.append(float(np.linalg.norm(q0 / area)))
            exits = []
            for i in range(3):
                sign = 1 if q0[i] > 0 else -1
                end_flux = high[i] if sign > 0 else low[i]
                if sign * end_flux <= 0 or q0[i] == 0:
                    continue
                distance = (1.-u[i]) if sign > 0 else -u[i]
                # Work in t/V. log1p keeps nearly uniform fields accurate,
                # logs of the separate rates avoid cancellation near a sink.
                rel = slope[i] * distance / q0[i]
                if abs(rel) < 1.e-9:
                    tau = distance / q0[i]
                elif rel < -.5:
                    tau = (log(abs(end_flux)) - log(abs(q0[i]))) / slope[i]
                else:
                    tau = log1p(rel) / slope[i]
                exits.append((tau, i, sign))
            if not exits:
                status = "STAGNATION"
                break
            tau, out, sign = min(exits)
            if not np.isfinite(tau) or tau < 0:
                raise ValueError("Invalid face transit")
            # Simultaneous exits have no unique downstream cell. Stop here
            # instead of taking a diagonal shortcut across a closed corner.
            corner = sum(abs(t - tau) <= tau * 1.e-12 for t, _, _ in exits) > 1
            for part in (1/3, 2/3, 1.):
                dt = tau * part
                delta = [q * (expm1(g * dt) / g if g else dt) for q, g in zip(q0, slope)]
                nxt = np.clip(u + delta, 0., 1.)
                if part == 1.:
                    nxt[out] = float(sign > 0)
                points.append((cell+nxt)*h)
                speeds.append(float(np.linalg.norm((low*(1.-nxt) + high*nxt) / area)))
            if corner:
                status = "EDGE"
                break
            cell[out] += sign
            if not 0 <= cell[out] < shape[out]:
                status = "TARGET_OUTLET" if (out, sign) == (drive, direction) else "OTHER_FACE"
                break
            u = nxt
            u[out] = float(sign < 0)
        offsets.append(len(points))
        records.append(dict(status=status))
    if not np.any(np.diff(offsets) > 1):
        raise ValueError("No connected inlet flow")
    return dict(points_xyz_m=np.asarray(points), speed_m_s=np.asarray(speeds),
                records=records, offsets=np.asarray(offsets))


def streamlines(v, spacing, axis, direction, faces=None):
    """Use exact face crossings when available, otherwise the export RK2 tracer."""
    if faces is not None:
        return _face_streamlines(faces, spacing, axis, direction)
    from visualization.flow_paths import integrate_streamlines

    spacing = np.asarray(spacing, dtype=float)
    speed = np.linalg.norm(v, axis=-1)
    if not np.isfinite(speed).all() or not speed.size or speed.max() == 0:
        raise ValueError("No nonzero Darcy velocity")
    # Scale out units so stagnation detection is relative to this flow. Restore
    # physical speeds and travel times before handing results to the renderer.
    scale = float(speed.max())
    result = integrate_streamlines(v / scale, speed > 0, spacing, spacing / 2,
                                   axis=axis, direction=direction, max_seeds=48,
                                   max_steps=min(3000, 24 * max(speed.shape)))
    result["speed_m_s"] *= scale
    result["path_time_s"] /= scale
    for record in result["records"]:
        record["path_time_s"] /= scale
    if not np.any(np.diff(result["offsets"]) > 1):
        raise ValueError("No connected inlet flow")
    return result

"""CT slice/reslice helpers for SEM registration; explicit physical frames."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .geometry import VolumeFrame, SectionFrame

_CACHE = {}


def find_ct_geometry(project_dir):
    project = Path(project_dir)
    candidates = [project / "model" / "geometry.vti",
                  project / "model" / "solver_geometry.vti"]
    candidates += sorted((project / "input" / "A_package").glob("*/geometry.vti"))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("no CT geometry.vti in project model or A_package")


def load_ct(project_dir, array_name=None):
    key = (str(Path(project_dir).resolve()), array_name)
    if key in _CACHE:
        return _CACHE[key]
    import pyvista as pv
    path = find_ct_geometry(project_dir)
    grid = pv.read(path)
    names = list(grid.point_data.keys())
    if array_name is None:
        for preferred in ("ctpro_pore", "roi_gray", "pore_candidate"):
            if preferred in names:
                array_name = preferred
                break
    if array_name not in names:
        raise ValueError(f"CT array {array_name!r} not in {names}")
    arr = np.asarray(grid.point_data[array_name])
    dims = tuple(int(v) for v in grid.dimensions)  # x,y,z
    arr = arr.reshape(dims[::-1])  # z,y,x
    spacing_xyz = tuple(float(v) for v in grid.spacing)
    origin_xyz = tuple(float(v) for v in (grid.bounds[0], grid.bounds[2], grid.bounds[4]))
    frame = VolumeFrame(spacing_xyz, origin_xyz, np.eye(3))
    result = {"array": arr, "array_name": array_name, "path": str(path),
              "shape_zyx": list(arr.shape), "frame": frame,
              "spacing_xyz_m": spacing_xyz, "origin_xyz_m": origin_xyz,
              "point_arrays": names,
              "direction_status": "UNKNOWN_GLOBAL_DIRECTION; local CT frame only"}
    _CACHE[key] = result
    return result


def _slice_array(ct, axis, index, tilt_u_deg=0.0, tilt_v_deg=0.0):
    arr = ct["array"]; frame = ct["frame"]
    sx, sy, sz = frame.spacing_xyz_m
    ox, oy, oz = frame.origin_xyz_m
    nz, ny, nx = arr.shape
    if abs(tilt_u_deg) < 1e-12 and abs(tilt_v_deg) < 1e-12:
        if axis == "XY":
            index = int(np.clip(index, 0, nz - 1))
            img = arr[index, :, :]
            p0 = (ox, oy, oz + index * sz); u = (1, 0, 0); v = (0, 1, 0)
            psize = (sx, sy); normal = (0, 0, 1)
        elif axis == "XZ":
            index = int(np.clip(index, 0, ny - 1))
            img = arr[:, index, :]
            p0 = (ox, oy + index * sy, oz); u = (1, 0, 0); v = (0, 0, 1)
            psize = (sx, sz); normal = (0, 1, 0)
        elif axis == "YZ":
            index = int(np.clip(index, 0, nx - 1))
            img = arr[:, :, index]
            p0 = (ox + index * sx, oy, oz); u = (0, 1, 0); v = (0, 0, 1)
            psize = (sy, sz); normal = (1, 0, 0)
        else:
            raise ValueError("axis must be XY, XZ, YZ or OBLIQUE")
        return img, SectionFrame(p0, u, v, psize, (0.0, 0.0), normal,
                                 {"axis": axis, "index": index,
                                  "tilt_u_deg": 0.0, "tilt_v_deg": 0.0})
    # Oblique plane through the volume centre.  Sample an isotropic display
    # grid at native spacing, with no resampling of the stored CT data.
    if axis == "OBLIQUE":
        base_normal = np.array([0.0, 0.0, 1.0])
    elif axis == "XY":
        base_normal = np.array([0.0, 0.0, 1.0])
    elif axis == "XZ":
        base_normal = np.array([0.0, 1.0, 0.0])
    elif axis == "YZ":
        base_normal = np.array([1.0, 0.0, 0.0])
    else:
        raise ValueError("invalid axis")
    ru = np.radians(float(tilt_u_deg)); rv = np.radians(float(tilt_v_deg))
    Rx = np.array([[1, 0, 0], [0, np.cos(ru), -np.sin(ru)], [0, np.sin(ru), np.cos(ru)]])
    Ry = np.array([[np.cos(rv), 0, np.sin(rv)], [0, 1, 0], [-np.sin(rv), 0, np.cos(rv)]])
    normal = Ry @ Rx @ base_normal
    normal /= np.linalg.norm(normal)
    u = np.cross(normal, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(u) < 1e-8:
        u = np.array([1.0, 0.0, 0.0])
    u /= np.linalg.norm(u); v = np.cross(normal, u)
    centre = np.array([ox, oy, oz]) + 0.5 * np.array([nx * sx, ny * sy, nz * sz])
    extent = 0.5 * np.sqrt((nx * sx) ** 2 + (ny * sy) ** 2 + (nz * sz) ** 2)
    nu = max(32, int(round(2 * extent / sx))); nv = max(32, int(round(2 * extent / sy)))
    uu, vv = np.meshgrid((np.arange(nu) - (nu - 1) / 2) * sx,
                         (np.arange(nv) - (nv - 1) / 2) * sy)
    pts = centre[None, None, :] + uu[..., None] * u + vv[..., None] * v
    idx = ((pts - np.array([ox, oy, oz])) / np.array([sx, sy, sz]))
    from scipy.ndimage import map_coordinates
    img = map_coordinates(arr.astype(np.float32),
                          [idx[..., 2], idx[..., 1], idx[..., 0]], order=1, mode="constant", cval=0)
    p0 = centre - ((nu - 1) / 2) * sx * u - ((nv - 1) / 2) * sy * v
    return img, SectionFrame(tuple(p0), tuple(u), tuple(v), (sx, sy), (0.0, 0.0),
                             tuple(normal), {"axis": "OBLIQUE", "tilt_u_deg": tilt_u_deg,
                                             "tilt_v_deg": tilt_v_deg, "index": None,
                                             "sampling": "native-spacing oblique reslice; no storage resampling"})


def ct_slice(project_dir, axis="XY", index=None, tilt_u_deg=0.0, tilt_v_deg=0.0):
    ct = load_ct(project_dir)
    arr = ct["array"]; nz, ny, nx = arr.shape
    if index is None:
        index = {"XY": nz // 2, "XZ": ny // 2, "YZ": nx // 2, "OBLIQUE": None}[axis]
    img, frame = _slice_array(ct, axis, int(index) if index is not None else 0,
                              tilt_u_deg, tilt_v_deg)
    finite = np.isfinite(img)
    lo, hi = np.percentile(img[finite], [1, 99]) if finite.any() else (0, 1)
    disp = np.clip((img - lo) / max(hi - lo, 1e-12), 0, 1)
    return {"image": disp, "raw": img, "frame": frame,
            "shape_yx": list(img.shape), "axis": axis,
            "ct_array": ct["array_name"], "ct_path": ct["path"],
            "plane_status": "CANDIDATE_PLANE_NOT_YET_VERIFIED",
            "global_direction": "UNKNOWN_GLOBAL_DIRECTION; local CT frame only"}

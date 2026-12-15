"""Generate XY/XZ/YZ thumbnails directly from the project CT arrays."""
from __future__ import annotations
from pathlib import Path
import io
import numpy as np
from PIL import Image
from .ct import load_ct

# display-only palette; labels keep their numeric identity, colours are not
# scientific phase colours.
_ZONE_COLOURS = np.array([
    [244, 162, 97],   # unassigned / background
    [76, 201, 240],   # resolved void
    [67, 170, 139],   # domain 2
    [157, 78, 221],   # domain 3
    [239, 71, 111],
    [255, 209, 102],
    [131, 56, 236],
    [6, 214, 160],
    [17, 138, 178],
], dtype=np.uint8)


def _normalise_gray(a):
    a = np.asarray(a, np.float32)
    finite = np.isfinite(a)
    if not finite.any():
        return np.zeros(a.shape, np.uint8)
    lo, hi = np.percentile(a[finite], [1, 99])
    out = np.zeros(a.shape, np.uint8)
    out[finite] = np.clip((a[finite] - lo) / max(float(hi - lo), 1e-12) * 255, 0, 255).astype(np.uint8)
    return out


def plane_arrays(project_dir, plane, index):
    plane = str(plane or "XY").upper()
    ct = load_ct(project_dir)
    nz, ny, nx = ct["array"].shape
    if index is None:
        index = {"XY": nz // 2, "XZ": ny // 2, "YZ": nx // 2}[plane]
    index = int(index)
    limits = {"XY": nz, "XZ": ny, "YZ": nx}
    if plane not in limits:
        raise ValueError("plane must be XY, XZ or YZ")
    index = max(0, min(index, limits[plane] - 1))
    gray = load_ct(project_dir, "roi_gray" if "roi_gray" in ct["point_arrays"] else ct["array_name"])["array"]
    labels = None
    if "hydraulic_domain_label" in ct["point_arrays"]:
        labels = load_ct(project_dir, "hydraulic_domain_label")["array"]
    if plane == "XY":
        g = gray[index, :, :]
        lab = labels[index, :, :] if labels is not None else None
    elif plane == "XZ":
        g = gray[:, index, :]
        lab = labels[:, index, :] if labels is not None else None
    else:
        g = gray[:, :, index]
        lab = labels[:, :, index] if labels is not None else None
    return g, lab, plane, index, ct


def plane_png(project_dir, plane="XY", index=None, rotation=0, transpose=False):
    g, lab, plane, index, ct = plane_arrays(project_dir, plane, index)
    # Gray preview must remain grayscale; zone_png is the only label renderer.
    im = Image.fromarray(_normalise_gray(g), mode="L").convert("RGB")
    if transpose:
        im = im.transpose(Image.Transpose.TRANSPOSE)
    if rotation % 360:
        im = im.rotate(-int(rotation) % 360, expand=True)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return buf.getvalue(), {"plane": plane, "index": index,
                            "shape_yx": list(im.size[::-1]),
                            "index_max": int({"XY": ct["array"].shape[0],
                                              "XZ": ct["array"].shape[1],
                                              "YZ": ct["array"].shape[2]}[plane] - 1)}


def zone_png(project_dir, plane="XY", index=None, rotation=0, transpose=False):
    g, lab, plane, index, ct = plane_arrays(project_dir, plane, index)
    if lab is None:
        lab = np.where(g > 0, 1, 0)
    lab = np.asarray(lab, np.int64)
    colour = np.zeros(lab.shape + (3,), np.uint8)
    for value in np.unique(lab):
        colour[lab == value] = (32, 32, 32) if value <= 0 else _ZONE_COLOURS[int(value) % len(_ZONE_COLOURS)]
    im = Image.fromarray(colour, mode="RGB")
    if transpose:
        im = im.transpose(Image.Transpose.TRANSPOSE)
    if rotation % 360:
        im = im.rotate(-int(rotation) % 360, expand=True)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return buf.getvalue(), {"plane": plane, "index": index,
                            "shape_yx": list(im.size[::-1])}

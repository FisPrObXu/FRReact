#!/usr/bin/env python3
"""Pore-network and voxel-connectivity rendering.

Sphere-stick rendering is only used for topology-audited networks.  The current
v1.8.2 project has no such network, so the figure engine uses the voxel-only
diagnostic renderer instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def render_sphere_stick(pores: list[dict], throats: list[dict],
                        out_png: str | Path, style, *, color_by="coordination",
                        cmap="cividis", clim=None) -> dict:
    """Render pore spheres and throat cylinders from audited network arrays.

    ``pores``: dicts with x,y,z (m), radius (m), coordination (int).
    ``throats``: dicts with x1,y1,z1,x2,y2,z2, radius (m).
    """
    from .render_3d import get_pv
    pv = get_pv()
    pl = pv.Plotter(off_screen=True, window_size=(1800, 1500), border=False)
    pl.set_background(style.values["background"])
    pl.enable_lightkit()
    pl.camera.parallel_projection = True
    values = [p.get("coordination", 0) for p in pores]
    for p, val in zip(pores, values):
        sph = pv.Sphere(radius=float(p["radius"]), center=(p["x"], p["y"], p["z"]))
        pl.add_mesh(sph, scalars=np.full(sph.n_points, val), cmap=cmap,
                    clim=clim or (min(values), max(values)) if values else None,
                    show_scalar_bar=False, smooth_shading=True)
    for t in throats:
        p0 = np.array([t["x1"], t["y1"], t["z1"]])
        p1 = np.array([t["x2"], t["y2"], t["z2"]])
        if np.allclose(p0, p1):
            continue
        line = pv.Line(p0, p1)
        tube = line.tube(radius=float(t["radius"]), n_sides=8)
        pl.add_mesh(tube, color="#6F4E37", smooth_shading=True)
    pl.view_isometric()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out))
    pl.close()
    return {"png": str(out), "pores": len(pores), "throats": len(throats),
            "color_by": color_by}


def render_voxel_components(mask_zyx, spacing_xyz, origin_xyz,
                            out_png: str | Path, style, *, top_n=6,
                            stride=2) -> dict:
    """Real connected-component surfaces; explicitly not a pore network."""
    from scipy import ndimage
    from .render_3d import get_pv, to_image

    mask = np.asarray(mask_zyx, dtype=bool)
    structure = ndimage.generate_binary_structure(3, 1)  # 6-connected
    labels, n = ndimage.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    order = np.argsort(sizes)[::-1][:top_n]
    order = [int(i) for i in order if sizes[i] > 0]
    display_labels = labels[::stride, ::stride, ::stride]
    display = np.zeros_like(display_labels, dtype=np.uint16)
    for k, label in enumerate(order, start=1):
        display[display_labels == label] = k
    spacing = tuple(float(v) * stride for v in spacing_xyz)
    pv = get_pv()
    grid = to_image(pv, display, spacing, origin_xyz, "component")
    pl = pv.Plotter(off_screen=True, window_size=(1800, 1500), border=False)
    pl.set_background(style.values["background"])
    pl.enable_lightkit()
    pl.camera.parallel_projection = True
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
    for k, label in enumerate(order, start=1):
        sub = grid.threshold((k - 0.5, k + 0.5))
        if sub.n_points == 0:
            continue
        surf = sub.extract_surface(algorithm="dataset_surface")
        pl.add_mesh(surf, color=colors[(k - 1) % len(colors)], opacity=0.95,
                    smooth_shading=False)
    pl.add_mesh(grid.outline(), color="#595959", line_width=1.0)
    pl.view_isometric()
    pl.camera.zoom(1.15)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out))
    pl.close()
    return {"png": str(out), "components_total": int(n),
            "components_shown": len(order), "voxels_total": int(mask.sum()),
            "display_stride": stride,
            "largest_component_voxels": int(sizes[order[0]]) if order else 0,
            "component_sizes_shown": [int(sizes[i]) for i in order]}

#!/usr/bin/env python3
"""Headless VTK/PyVista rendering with fixed camera, scale and colormap rules."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .style import FigureStyle, color_for_domain

DOMAIN_NAMES = {0: "OUTSIDE_OR_UNASSIGNED", 1: "RESOLVED_VOID", 2: "HIGH_K_POROUS",
                3: "LOW_K_POROUS", 4: "IMPERMEABLE_SOLID", 5: "UNCERTAIN"}


def get_pv():
    os.environ.pop("DISPLAY", None)
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    os.environ["EGL_PLATFORM"] = "surfaceless"
    os.environ.setdefault("LP_NUM_THREADS", "2")
    os.environ.setdefault("VTK_SMP_MAX_THREADS", "2")
    import pyvista as pv
    import pyvista._vtk as _vtk
    from vtkmodules.vtkRenderingOpenGL2 import vtkEGLRenderWindow
    _vtk.vtkRenderWindow = vtkEGLRenderWindow
    from vtkmodules.vtkCommonCore import vtkSMPTools
    vtkSMPTools.Initialize(int(os.environ.get("CTPRO_RENDER_THREADS", "2")))
    pv.OFF_SCREEN = True
    return pv


def to_image(pv, values_zyx, spacing_xyz, origin_xyz, name="value"):
    arr = np.asarray(values_zyx)
    xyz = np.transpose(arr, (2, 1, 0))
    grid = pv.ImageData(dimensions=xyz.shape,
                        spacing=tuple(float(v) for v in spacing_xyz),
                        origin=tuple(float(v) for v in origin_xyz))
    grid.point_data[name] = xyz.ravel(order="F")
    return grid


def _base_plotter(pv, style: FigureStyle, size=(2000, 1500)):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background(style.values["background"])
    pl.enable_lightkit()
    pl.camera.parallel_projection = True
    return pl


def _scale_bar(pl, bounds, pv, length_m: float = 0.2e-3, style=None):
    """Camera-projected world scale with its label attached to the same line."""
    from vtkmodules.vtkRenderingCore import vtkTextActor
    from pyvista import _vtk
    from .style import resolve_font
    pl.render()
    renderer=pl.renderer
    focal=np.asarray(pl.camera.focal_point,float)
    direction=np.asarray(pl.camera.direction,float)
    right=np.cross(direction,np.asarray(pl.camera.up,float));right/=np.linalg.norm(right)
    renderer.SetWorldPoint(*focal,1.0);renderer.WorldToDisplay();depth=renderer.GetDisplayPoint()[2]
    width,height=pl.window_size
    renderer.SetDisplayPoint(.10*width,.095*height,depth);renderer.DisplayToWorld()
    wp=np.asarray(renderer.GetWorldPoint());p0=wp[:3]/wp[3];p1=p0+right*length_m
    pl.add_mesh(pv.Line(p0,p1),color='black',line_width=5,lighting=False,reset_camera=False)
    screens=[]
    for point in (p0,p1):
        renderer.SetWorldPoint(*point,1.0);renderer.WorldToDisplay();screens.append(renderer.GetDisplayPoint()[:2])
    actor=vtkTextActor();actor.SetInput(f'{length_m*1e6:g} \u00b5m')
    prop=actor.GetTextProperty();prop.SetColor(0,0,0);prop.SetFontFamily(_vtk.VTK_FONT_FILE)
    prop.SetFontFile(resolve_font(style.font_family if style else 'Arial')['file'])
    prop.SetFontSize(int(round((style.font_size if style else 7)*4)))
    prop.SetJustificationToCentered();prop.SetVerticalJustificationToTop()
    mid=np.mean(np.asarray(screens),axis=0);actor.SetDisplayPosition(int(mid[0]),int(mid[1]-8))
    pl.add_actor(actor,reset_camera=False)
    return {'physical_length_m':float(length_m),'world_points':[p0.tolist(),p1.tolist()],
            'screen_points':[list(v) for v in screens],'screen_length_px':float(np.linalg.norm(np.diff(screens,axis=0))),
            'label_anchor_px':[int(mid[0]),int(mid[1]-8)],'label_font_family':style.font_family if style else 'Arial','label_text':f'{length_m*1e6:g} \u00b5m'}


def render_domain_slices(labels_zyx, spacing_xyz, origin_xyz, out_png: str | Path,
                         style: FigureStyle, *, slice_fractions=(0.5, 0.5, 0.5),
                         camera="isometric", zoom=1.15) -> dict:
    pv = get_pv()
    labels = np.asarray(labels_zyx)
    # 0 outside, 1 void, 2 high-K, 3 low-K, 4 solid, 5 uncertain
    idx = np.zeros_like(labels, dtype=np.uint8)
    for code in (1, 2, 3, 4, 5):
        idx[labels == code] = code
    grid = to_image(pv, idx, spacing_xyz, origin_xyz, "domain")
    colors = [color_for_domain(c) for c in (0, 1, 2, 3, 4, 5)]
    pl = _base_plotter(pv, style)
    dims = np.asarray(grid.dimensions)
    bounds = np.asarray(grid.bounds)
    for axis, frac in zip(("x", "y", "z"), slice_fractions):
        i = {"x": 0, "y": 1, "z": 2}[axis]
        center = bounds[2 * i] + (bounds[2 * i + 1] - bounds[2 * i]) * frac
        origin = [0, 0, 0]
        origin[i] = center
        sl = grid.slice(normal=axis, origin=origin)
        pl.add_mesh(sl, scalars="domain", cmap=colors, clim=(0.5, 5.5),
                    show_scalar_bar=False, lighting=False)
    pl.add_mesh(grid.outline(), color="#595959", line_width=1.2)
    if camera == "isometric":
        pl.view_isometric()
    elif camera == "xy":
        pl.view_xy()
    pl.camera.zoom(zoom)
    _scale_bar(pl, grid.bounds, pv, style=style)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out), scale=1)
    pl.close()
    return {"png": str(out), "camera": camera, "slice_fractions": list(slice_fractions),
            "domain_colors": dict(zip([str(i) for i in range(6)], colors)),
            "display_decimation": 1}


def render_scalar_slices(scalar_zyx, spacing_xyz, origin_xyz, out_png: str | Path,
                         style: FigureStyle, *, cmap="cividis", clim=None,
                         label="value", slice_fractions=(0.5, 0.5, 0.5),
                         active=None, camera="isometric", zoom=1.15) -> dict:
    pv = get_pv()
    arr = np.asarray(scalar_zyx, dtype=float)
    if active is not None:
        arr = np.where(np.asarray(active, dtype=bool), arr, np.nan)
    grid = to_image(pv, arr, spacing_xyz, origin_xyz, "value")
    pl = _base_plotter(pv, style)
    bounds = np.asarray(grid.bounds)
    vmin, vmax = (clim if clim else (float(np.nanmin(arr)), float(np.nanmax(arr))))
    for axis, frac in zip(("x", "y", "z"), slice_fractions):
        i = {"x": 0, "y": 1, "z": 2}[axis]
        center = bounds[2 * i] + (bounds[2 * i + 1] - bounds[2 * i]) * frac
        origin = [0, 0, 0]
        origin[i] = center
        sl = grid.slice(normal=axis, origin=origin)
        pl.add_mesh(sl, scalars="value", cmap=cmap, clim=(vmin, vmax),
                    show_scalar_bar=False, lighting=False, nan_color="white",
                    nan_opacity=0.0)
    pl.add_mesh(grid.outline(), color="#595959", line_width=1.2)
    if camera == "isometric":
        pl.view_isometric()
    elif camera == "xy":
        pl.view_xy()
    pl.camera.zoom(zoom)
    _scale_bar(pl, grid.bounds, pv, style=style)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out), scale=1)
    pl.close()
    return {"png": str(out), "cmap": cmap, "clim": [vmin, vmax],
            "camera": camera, "slice_fractions": list(slice_fractions)}


def render_streamlines(velocity_xyz_zyx, active_zyx, spacing_xyz, origin_xyz,
                       out_png: str | Path, style: FigureStyle, *,
                       cmap="cividis", clim=None, n_seeds=60,
                       max_length=None) -> dict:
    pv = get_pv()
    v = np.asarray(velocity_xyz_zyx, dtype=float)
    active = np.asarray(active_zyx, dtype=bool)
    speed = np.where(active, np.linalg.norm(v, axis=-1), np.nan)
    grid = to_image(pv, speed, spacing_xyz, origin_xyz, "speed")
    vel_xyz = np.transpose(v, (2, 1, 0, 3))  # x,y,z,3
    comps = [vel_xyz[..., c].ravel(order="F") for c in range(3)]
    grid.point_data["velocity"] = np.column_stack(comps)
    idx = np.argwhere(active)
    if len(idx) == 0:
        raise ValueError("no active cells for streamlines")
    rng = np.random.default_rng(0)
    take = min(int(n_seeds), len(idx))
    sel = idx[rng.choice(len(idx), take, replace=False)]
    pts = np.column_stack([
        origin_xyz[0] + sel[:, 2] * spacing_xyz[0],
        origin_xyz[1] + sel[:, 1] * spacing_xyz[1],
        origin_xyz[2] + sel[:, 0] * spacing_xyz[2]])
    sources = pv.PolyData(pts)
    diag = float(np.linalg.norm(np.asarray(spacing_xyz) * (np.asarray(active.shape)[::-1] - 1)))
    try:
        streams = grid.streamlines_from_source(
            sources, vectors="velocity", integration_direction="forward",
            max_length=(max_length or diag * 1.2))
    except Exception:
        streams = pv.PolyData()
    pl = _base_plotter(pv, style)
    if streams.n_points:
        pts = np.asarray(streams.points)
        ijk = np.rint((pts - np.asarray(origin_xyz)) / np.asarray(spacing_xyz)).astype(int)
        nz, ny, nx = active.shape
        ijk[:, 0] = np.clip(ijk[:, 0], 0, nx - 1)
        ijk[:, 1] = np.clip(ijk[:, 1], 0, ny - 1)
        ijk[:, 2] = np.clip(ijk[:, 2], 0, nz - 1)
        sp_vals = np.nan_to_num(speed[ijk[:, 2], ijk[:, 1], ijk[:, 0]], nan=0.0)
        streams.point_data["speed"] = sp_vals
        tubes = streams.tube(radius=float(min(spacing_xyz)) * 0.28, n_sides=6)
        tpts = np.asarray(tubes.points)
        tijk = np.rint((tpts - np.asarray(origin_xyz)) / np.asarray(spacing_xyz)).astype(int)
        tijk[:, 0] = np.clip(tijk[:, 0], 0, nx - 1)
        tijk[:, 1] = np.clip(tijk[:, 1], 0, ny - 1)
        tijk[:, 2] = np.clip(tijk[:, 2], 0, nz - 1)
        tubes.point_data["speed"] = np.nan_to_num(
            speed[tijk[:, 2], tijk[:, 1], tijk[:, 0]], nan=0.0)
        pl.add_mesh(tubes, scalars="speed", cmap=cmap, clim=clim,
                    show_scalar_bar=False, lighting=True, specular=0.1)
    pl.add_mesh(grid.outline(), color="#595959", line_width=1.0)
    pl.view_isometric()
    pl.camera.zoom(1.05)
    _scale_bar(pl, grid.bounds, pv, style=style)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out))
    pl.close()
    return {"png": str(out), "seed_count": int(take),
            "streamline_points": int(streams.n_points),
            "cmap": cmap, "clim": list(clim) if clim else None}


def render_window_surface(labels_zyx, spacing_xyz, origin_xyz, crop_zyx,
                          out_png: str | Path, style: FigureStyle, *,
                          stride: int = 1, void_value: int = 1) -> dict:
    """Render the resolved-void surface inside a sub-window (display only)."""
    pv = get_pv()
    z0, z1, y0, y1, x0, x1 = crop_zyx
    sub = np.asarray(labels_zyx)[z0:z1:stride, y0:y1:stride, x0:x1:stride]
    spacing = [float(v) * stride for v in spacing_xyz]
    origin = [float(origin_xyz[0]) + x0 * float(spacing_xyz[0]),
              float(origin_xyz[1]) + y0 * float(spacing_xyz[1]),
              float(origin_xyz[2]) + z0 * float(spacing_xyz[2])]
    grid = to_image(pv, sub, spacing, origin, "label")
    pl = _base_plotter(pv, style)
    sub_grid = grid.threshold((void_value - 0.5, void_value + 0.5))
    surf = sub_grid.extract_surface(algorithm="dataset_surface")
    if surf.n_points:
        surf = surf.triangulate()
        pl.add_mesh(surf, color=color_for_domain(1), opacity=1.0,
                    smooth_shading=True, specular=0.0, diffuse=0.9)
    pl.add_mesh(grid.outline(), color="#344054", line_width=1.2)
    pl.view_isometric()
    pl.camera.zoom(1.05)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out))
    pl.close()
    return {"png": str(out), "crop_zyx": [z0, z1, y0, y1, x0, x1],
            "display_stride": stride, "display_decimation": 0.0,
            "void_voxels": int((sub == void_value).sum()),
            "surface_points": int(surf.n_points)}






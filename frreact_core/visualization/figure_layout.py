#!/usr/bin/env python3
"""Layout, panel labels, scale bars and file output for publication figures."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from .style import FigureStyle, MM_PER_INCH


def create_figure(style: FigureStyle, *, nrows: int = 1, ncols: int = 1,
                  height_ratios=None, width_ratios=None, squeeze=True):
    fig, axes = plt.subplots(nrows, ncols, figsize=style.size_inches,
                             gridspec_kw={"height_ratios": height_ratios,
                                          "width_ratios": width_ratios,
                                          "wspace": float(style.values["panel_spacing"]) * 4,
                                          "hspace": float(style.values["panel_spacing"]) * 3},
                             constrained_layout=False, squeeze=squeeze)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.13, top=0.96,
                        wspace=float(style.values["panel_spacing"]) * 4,
                        hspace=float(style.values["panel_spacing"]) * 3)
    return fig, axes


def panel_label(ax, letter: str, style: FigureStyle) -> None:
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=float(style.values["panel_label_size"]), fontweight="bold")


def panel_label_inside(ax, letter: str, style: FigureStyle) -> None:
    ax.text(0.015, 0.985, letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=float(style.values["panel_label_size"]), fontweight="bold")


def style_geo_axis(ax, extent_mm: tuple[float, float, float, float],
                   xlabel: str = "x (mm)", ylabel: str = "y (mm)") -> None:
    ax.set_xlim(extent_mm[0], extent_mm[1])
    ax.set_ylim(extent_mm[2], extent_mm[3])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal")


def scale_bar(ax, length_mm: float, *, text: str | None = None,
              loc: tuple[float, float] = (0.04, 0.06),
              color: str = "black", lw: float = 1.2) -> None:
    """Draw a physical scale bar in axes coordinates (length is in mm)."""
    x0, x1 = ax.get_xlim()
    span = x1 - x0
    if span <= 0 or length_mm <= 0:
        return
    frac = length_mm / span
    if frac > 0.9 - loc[0]:
        raise ValueError("physical scale bar exceeds visible axis span")
    ax_x, ax_y = loc
    ax.plot([ax_x, ax_x + frac], [ax_y, ax_y], transform=ax.transAxes,
            color=color, lw=lw, solid_capstyle="butt", clip_on=False)
    label = text if text is not None else f"{length_mm:g} mm"
    ax.text(ax_x + frac / 2, ax_y + 0.025, label, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6, color=color)


def embed_raster(ax, png_path: str | Path, *, label: str | None = None) -> None:
    import numpy as np
    from PIL import Image, ImageChops
    im = Image.open(png_path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        pad = 18
        box = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
               min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad))
        im = im.crop(box)
    img = np.asarray(im) / 255.0
    ax.imshow(img)
    ax.set_axis_off()
    if label:
        ax.text(0.01, 0.99, label, transform=ax.transAxes, ha="left", va="top",
                fontsize=6, color="0.25")


def colorbar(fig, mappable, ax, *, label: str, style: FigureStyle,
             orientation: str = "vertical", pad: float = 0.015):
    cb = fig.colorbar(mappable, ax=ax, orientation=orientation, pad=pad,
                      fraction=0.045)
    cb.set_label(label, fontsize=float(style.values["axis_label_size"]))
    cb.ax.tick_params(labelsize=float(style.values["tick_size"]), width=0.6, length=2.2)
    cb.outline.set_linewidth(0.5)
    return cb


def save_figure(fig, out_dir: str | Path, stem: str, *,
                formats: Iterable[str] = ("pdf", "svg", "png", "tif"),
                dpi: int = 600, preview_dpi: int = 150,
                metadata: dict | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in formats:
        ext = ext.lower()
        path = out / f"{stem}.{ext}"
        kwargs = {"bbox_inches": None, "dpi": dpi if ext in {"png", "tif", "tiff"} else None}
        if kwargs["dpi"] is None:
            kwargs.pop("dpi")
        if metadata and ext == "pdf":
            kwargs["metadata"] = {str(k): str(v) for k, v in metadata.items()}
        if metadata and ext == "svg":
            allowed = {k: str(v) for k, v in metadata.items()
                       if k in {"Creator", "Title", "Description", "Date",
                                "Publisher", "Rights", "Keywords"}}
            kwargs["metadata"] = allowed
        fig.savefig(path, **{k: v for k, v in kwargs.items() if v is not None})
        paths["tif" if ext == "tiff" else ext] = path
    # A preview PNG is always smaller than the publication raster.
    preview = out / f"{stem}_preview.png"
    fig.savefig(preview, dpi=preview_dpi, bbox_inches=None)
    paths["preview"] = preview
    return paths


def text_bboxes_within_canvas(fig) -> tuple[bool, list[str]]:
    """Check that every text artist stays inside the figure canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_box = fig.bbox
    # Fixed publication dimensions cannot rely on bbox='tight' to rescue text.
    # Allow only subpixel rounding at the canvas boundary.
    tol_x = tol_y = 1.0
    # Matplotlib retains locator ticks outside the view interval, but does not
    # draw those tick labels. They must not count as overflowing visible text.
    hidden_ticks = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo <= tick.get_loc() <= hi:
                    hidden_ticks.update((id(tick.label1), id(tick.label2)))
    bad = []
    for text in fig.findobj(match=plt.Text):
        if id(text) in hidden_ticks or not text.get_visible() or not text.get_text().strip():
            continue
        try:
            box = text.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if (box.x0 < -tol_x or box.y0 < -tol_y
                or box.x1 > fig_box.x1 + tol_x or box.y1 > fig_box.y1 + tol_y):
            bad.append(f"{text.get_text()[:24]}|{box.x0:.0f},{box.y0:.0f},{box.x1:.0f},{box.y1:.0f}|fig{fig_box.x0:.0f},{fig_box.y0:.0f},{fig_box.x1:.0f},{fig_box.y1:.0f}")
    return (not bad), bad

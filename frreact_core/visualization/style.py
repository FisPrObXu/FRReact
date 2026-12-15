#!/usr/bin/env python3
"""One style system for every figure.

Fonts are real: a requested family is resolved to an installed font file
(including Windows fonts exposed through /mnt/c/Windows/Fonts).  If the family
cannot be resolved the renderer raises; it never silently falls back.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

WINDOWS_FONTS = Path("/mnt/c/Windows/Fonts")
FONT_VARIANTS = {
    "Arial": ("arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    "Calibri": ("calibrib.ttf", "calibrii.ttf", "calibriz.ttf"),
    "Times New Roman": ("timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
}
FONT_CANDIDATES = {
    "Arial": [WINDOWS_FONTS / "arial.ttf", WINDOWS_FONTS / "Arial.ttf"],
    "Calibri": [WINDOWS_FONTS / "calibri.ttf", WINDOWS_FONTS / "Calibri.ttf"],
    "Times New Roman": [WINDOWS_FONTS / "times.ttf", WINDOWS_FONTS / "Times New Roman.ttf"],
}

MM_PER_INCH = 25.4
NATURE_SINGLE_MM = 89.0
NATURE_DOUBLE_MM = 183.0
MAX_HEIGHT_MM = 170.0
MIN_PT = 5.0

CATEGORICAL = {
    "OUTSIDE_OR_UNASSIGNED": "#9E9E9E",
    "RESOLVED_VOID": "#0072B2",
    "HIGH_K_POROUS": "#E69F00",
    "LOW_K_POROUS": "#009E73",
    "IMPERMEABLE_SOLID": "#6F4E37",
    "UNCERTAIN": "#CC79A7",
}
CATEGORICAL_FALLBACK = ["#0072B2", "#E69F00", "#009E73", "#CC79A7",
                        "#56B4E9", "#D55E00", "#F0E442", "#000000"]

DEFAULT_STYLE: dict[str, Any] = {
    "schema": "ctpro-figure-style/1.0",
    "font_family": "Arial",
    "style_profile": "research",
    "network_mode": "structural",
    "font_size": 8.0,
    "panel_label_size": 9.0,
    "axis_label_size": 8.0,
    "tick_size": 7.0,
    "legend_size": 7.0,
    "width_mm": NATURE_DOUBLE_MM,
    "height_mm": 100.0,
    "max_height_mm": MAX_HEIGHT_MM,
    "dpi": 600,
    "preview_dpi": 150,
    "sequential_palette": "cividis",
    "diverging_palette": "RdBu_r",
    "categorical_palette": "okabe_ito_hydraulic",
    "background": "white",
    "colorbar_min": None,
    "colorbar_max": None,
    "line_width": 0.8,
    "panel_spacing": 0.06,
    "show_scale_bar": True,
}


@dataclass
class FigureStyle:
    values: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_STYLE))

    @classmethod
    def load(cls, profile: str | Path | dict | None = None) -> "FigureStyle":
        data = dict(DEFAULT_STYLE)
        if profile is None:
            return cls(data)
        if isinstance(profile, dict):
            data.update(profile)
        else:
            data.update(json.loads(Path(profile).read_text(encoding="utf-8")))
        return cls(data)

    @property
    def font_family(self) -> str:
        return str(self.values["font_family"])

    @property
    def font_size(self) -> float:
        return float(self.values["font_size"])

    @property
    def size_inches(self) -> tuple[float, float]:
        return (float(self.values["width_mm"]) / MM_PER_INCH,
                float(self.values["height_mm"]) / MM_PER_INCH)

    def with_overrides(self, overrides: dict[str, Any] | None) -> "FigureStyle":
        data = dict(self.values)
        data.update({k: v for k, v in (overrides or {}).items() if v is not None})
        return FigureStyle(data)

    def warnings(self) -> list[str]:
        out = []
        for key in ("font_size", "axis_label_size", "tick_size", "legend_size"):
            if float(self.values[key]) < MIN_PT:
                out.append(f"{key}={self.values[key]} pt is below the {MIN_PT} pt readability floor")
        if self.values.get("style_profile") == "nature" and float(self.values["height_mm"]) > MAX_HEIGHT_MM + 1e-9:
            out.append(f"height {self.values['height_mm']} mm exceeds the Nature {MAX_HEIGHT_MM} mm limit")
        if self.values.get("style_profile") == "nature" and not 5 <= float(self.values["font_size"]) <= 7:
            out.append("Nature final-size body text is normally 5–7 pt; the custom value is retained")
        return out


_FONT_CACHE: dict[str, dict] = {}


def resolve_font(family: str) -> dict:
    """Register and verify a real font file; raise instead of substituting."""
    family = str(family)
    if family in _FONT_CACHE:
        return _FONT_CACHE[family]
    candidates = FONT_CANDIDATES.get(family)
    if not candidates:
        raise ValueError(f"unsupported font family: {family}; choose Arial, Calibri or Times New Roman")
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            f"{family} is not available. Expected one of: "
            + ", ".join(str(p) for p in candidates)
            + ". Install the font or expose it under /mnt/c/Windows/Fonts.")
    font_manager.fontManager.addfont(str(path))
    variants = []
    for name in FONT_VARIANTS.get(family, ()):
        extra = path.with_name(name)
        if extra.is_file():
            font_manager.fontManager.addfont(str(extra))
            variants.append(str(extra))
    actual = FontProperties(fname=str(path)).get_name()
    if actual != family:
        raise ValueError(f"font file {path} reports family {actual!r}, not {family!r}")
    resolved = font_manager.findfont(FontProperties(family=family), fallback_to_default=False)
    if Path(resolved).resolve() != path.resolve():
        # findfont may pick another registered copy of the same family; only
        # accept it when the family name matches, otherwise fail loudly.
        chosen = FontProperties(fname=resolved).get_name()
        if chosen != family:
            raise ValueError(f"font substitution detected: asked {family}, got {chosen} ({resolved})")
    info = {
        "family": family,
        "file": str(path),
        "resolved_file": str(Path(resolved).resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
        "variants": variants,
    }
    _FONT_CACHE[family] = info
    return info


def apply_style(style: FigureStyle) -> dict:
    font = resolve_font(style.font_family)
    matplotlib.rcParams.update({
        "font.family": font["family"],
        "font.size": style.font_size,
        "axes.labelsize": float(style.values["axis_label_size"]),
        "axes.titlesize": float(style.values["axis_label_size"]),
        "xtick.labelsize": float(style.values["tick_size"]),
        "ytick.labelsize": float(style.values["tick_size"]),
        "legend.fontsize": float(style.values["legend_size"]),
        "axes.linewidth": float(style.values["line_width"]),
        "xtick.major.width": float(style.values["line_width"]),
        "ytick.major.width": float(style.values["line_width"]),
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "axes.grid": False,
        "figure.facecolor": style.values["background"],
        "savefig.facecolor": style.values["background"],
        "mathtext.fontset": "custom",
        "mathtext.rm": font["family"],
        "mathtext.it": font["family"],
        "mathtext.bf": font["family"],
        "mathtext.sf": font["family"],
        "mathtext.tt": font["family"],
        "mathtext.cal": font["family"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "ctpro-v182",
        "figure.dpi": int(style.values["preview_dpi"]),
        "savefig.dpi": int(style.values["dpi"]),
        "savefig.bbox": None,
        "savefig.pad_inches": 0.02,
        "text.usetex": False,
    })
    return font


def categorical_colors() -> dict[str, str]:
    return dict(CATEGORICAL)


def color_for_domain(code: str | int) -> str:
    mapping = {1: "RESOLVED_VOID", 2: "HIGH_K_POROUS", 3: "LOW_K_POROUS",
               4: "IMPERMEABLE_SOLID", 5: "UNCERTAIN",
               10: "RESOLVED_VOID", 20: "HIGH_K_POROUS", 30: "LOW_K_POROUS",
               40: "IMPERMEABLE_SOLID", 50: "UNCERTAIN", 0: "OUTSIDE_OR_UNASSIGNED"}
    key = mapping.get(code, str(code)) if isinstance(code, (int,)) else str(code)
    if key in CATEGORICAL:
        return CATEGORICAL[key]
    try:
        idx = int(code) % len(CATEGORICAL_FALLBACK)
    except (TypeError, ValueError):
        idx = 0
    return CATEGORICAL_FALLBACK[idx]


def science_status_allowed() -> list[str]:
    return ["PUBLICATION_CANDIDATE", "RESEARCH_QC_PASSED", "DIAGNOSTIC_ONLY",
            "TEST_ONLY", "BLOCKED", "NOT_SUPPORTED"]


def style_dict(style: FigureStyle, font: dict | None = None) -> dict:
    data = asdict(style)
    if font:
        data["font_actual"] = font
    data["warnings"] = style.warnings()
    return data

#!/usr/bin/env python3
"""Named style profiles and project-level style persistence."""
from __future__ import annotations

import json
from pathlib import Path

from .style import DEFAULT_STYLE, NATURE_DOUBLE_MM, NATURE_SINGLE_MM

PROFILES = {
    "nature_single": {
        "label": "Nature single column (89 mm)",
        "style": {**DEFAULT_STYLE, "width_mm": NATURE_SINGLE_MM, "height_mm": 60.0},
    },
    "nature_double": {
        "label": "Nature double column (183 mm)",
        "style": {**DEFAULT_STYLE, "width_mm": NATURE_DOUBLE_MM, "height_mm": 120.0},
    },
    "custom": {
        "label": "Custom width / height",
        "style": {**DEFAULT_STYLE, "width_mm": 120.0, "height_mm": 90.0},
    },
}

FONT_CHOICES = ("Arial", "Calibri", "Times New Roman")
EXPORT_FORMATS = ("pdf", "svg", "png", "tif")


def profiles_json() -> dict:
    return {"schema": "ctpro-figure-style-profiles/1.0",
            "default_font": "Arial", "font_choices": list(FONT_CHOICES),
            "export_formats": list(EXPORT_FORMATS),
            "profiles": PROFILES,
            "rules": {
                "min_pt": 5.0,
                "nature_max_height_mm": 170.0,
                "pdf_fonttype": 42,
                "svg_fonttype": "none",
                "raster_dpi": {"render_3d": 600, "combination": 600, "preview": 150},
            }}


def settings_path(project_dir: str | Path) -> Path:
    return Path(project_dir) / "settings" / "figure_style.json"


def load_project_style(project_dir: str | Path) -> dict:
    path = settings_path(project_dir)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        merged = dict(DEFAULT_STYLE)
        merged.update(data.get("style") or {})
        return {"profile": data.get("profile", "nature_single"),
                "style": merged, "updated_utc": data.get("updated_utc")}
    return {"profile": "nature_single", "style": dict(DEFAULT_STYLE), "updated_utc": None}


def save_project_style(project_dir: str | Path, style: dict,
                       profile: str = "custom") -> Path:
    path = settings_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "ctpro-project-figure-style/1.0",
               "profile": profile,
               "style": {k: v for k, v in style.items()
                         if k not in {"font_actual", "warnings", "schema"}},
               "updated_utc": __import__("datetime").datetime.now(
                   __import__("datetime").timezone.utc).replace(
                       microsecond=0).isoformat()}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path

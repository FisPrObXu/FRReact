#!/usr/bin/env python3
"""Figure manifest construction and hashing."""
from __future__ import annotations

from ctpro_version import VERSION
import datetime as dt
import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_info(path: Path, role: str | None = None) -> dict:
    data = {"path": str(path), "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size}
    if role:
        data["role"] = role
    return data


def build_manifest(*, figure_id: str, number: str, title: str,
                   project_id: str, run_id: str, status: str,
                   style: dict, font: dict, files: dict,
                   data_sources: list[dict], processing: dict,
                   qa: dict, caption: str, limitations: list[str],
                   blocking_reason: str | None = None,
                   camera: dict | None = None) -> dict:
    return {
        "schema": "ctpro-figure-manifest/1.0",
        "figure_id": figure_id,
        "number": number,
        "title": title,
        "project_id": project_id,
        "run_id": run_id,
        "scientific_status": status,
        "execution": {"status":"COMPLETED","render_wall_time_s":processing.get("render_wall_time_s"),"process_peak_rss_kb":processing.get("process_peak_rss_kb")},
        "scientific_validation": {"status":status,"input_hashes":{d['role']:d['sha256'] for d in data_sources},
            "checks":processing.get('validation_checks') or processing.get('coverage_checks') or processing.get('numerical_checks')},
        "applicability_scope": {"title":title,"limitations":limitations},
        "visual_review": {"status":"REVIEW_REQUIRED","text_bounds_passed":next((c['passed'] for c in qa.get('checks',[]) if c['id']=='text_within_canvas'),False),
            "legend_bbox_px":processing.get('legend_bbox_px'),"legend_overlap_axes":processing.get('legend_overlap_axes'),
            "scene_recipes":{k:v for k,v in processing.items() if k.startswith('scene_recipe')}},
        "format_validation": {c['id']:c['passed'] for c in qa.get('checks',[]) if c['id'] in ['pdf_svg_editable','font_really_loaded','size_and_resolution']},
        "caption": caption,
        "blocking_reason": blocking_reason,
        "created_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "software_version": VERSION,
        "style": style,
        "font": font,
        "files": {k: file_info(Path(v)) for k, v in files.items()},
        "data_sources": data_sources,
        "processing": processing,
        "camera": camera,
        "quality_control": qa,
        "limitations": limitations,
        "reproduction": "visualization.engine.generate; recipe.json and source_data.csv",
    }

#!/usr/bin/env python3
"""Scientific and production quality control for publication figures."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

ALLOWED_STATUS = ["PUBLICATION_CANDIDATE", "RESEARCH_QC_PASSED", "DIAGNOSTIC_ONLY",
                  "TEST_ONLY", "BLOCKED", "NOT_SUPPORTED"]
FORBIDDEN_TEXT = re.compile(
    r"(caption|figure shows|this figure|conclusion|not converged|warning|copyright|"
    r"doi|source:|data source|method|软件|结论|警告|来源)", re.IGNORECASE)


def _check(cid: str, passed: bool, detail) -> dict:
    return {"id": cid, "passed": bool(passed), "detail": detail}


def run_checks(ctx: dict) -> dict:
    style = ctx.get("style") or {}
    files = {k: Path(v) for k, v in (ctx.get("files") or {}).items()}
    data_sources = ctx.get("data_sources") or []
    arrays = ctx.get("arrays") or []
    checks = []

    checks.append(_check("real_input_data",
                         bool(data_sources) and all(Path(d["path"]).is_file() for d in data_sources),
                         f"{len(data_sources)} source files"))
    unowned = [d for d in data_sources if not d.get("project_owned", True)]
    ownership_ok = all(d.get("note") for d in unowned)
    checks.append(_check("data_belongs_to_project", ownership_ok,
                         {"project_owned": len(data_sources) - len(unowned),
                          "external_baseline": [d.get("path") for d in unowned],
                          "external_justified": ownership_ok}))
    prov_ok = all(d.get("sha256") for d in data_sources) and ctx.get("project_id") and ctx.get("run_id")
    checks.append(_check("complete_provenance", prov_ok,
                         {"project_id": ctx.get("project_id"), "run_id": ctx.get("run_id")}))
    units = ctx.get("units") or {}
    checks.append(_check("coordinates_and_units", bool(units),
                         units or "no units declared"))
    finite_ok = True
    anomalies = []
    for name, arr in arrays:
        a = np.asarray(arr, dtype=float)
        if a.size == 0:
            finite_ok = False
            anomalies.append(f"{name}: empty")
        elif np.isinf(a).any() or np.isnan(a).all():
            finite_ok = False
            anomalies.append(f"{name}: non-finite")
        elif not np.isfinite(a).any():
            finite_ok = False
            anomalies.append(f"{name}: all non-finite")
    checks.append(_check("no_empty_or_invalid_data", finite_ok, anomalies or "finite"))
    checks.append(_check("consistent_colorbars", ctx.get("clim_consistent", True),
                         ctx.get("clim") or "single-panel or shared limits"))
    font_req = style.get("font_family")
    font_act = (ctx.get("font") or {}).get("family")
    checks.append(_check("font_really_loaded", bool(font_req) and font_req == font_act,
                         {"requested": font_req, "actual": font_act,
                          "file": (ctx.get("font") or {}).get("file")}))
    text_ok = ctx.get("text_within_canvas", True)
    checks.append(_check("text_within_canvas", bool(text_ok),
                         ctx.get("text_overflow") or "ok"))
    legend_ok = ctx.get("legend_ok", True)
    checks.append(_check("legend_does_not_cover_data", bool(legend_ok),
                         ctx.get("legend_detail") or "legends placed outside data area"))
    texts = [str(t) for t in (ctx.get("texts") or []) if str(t).strip()]
    long_text = [t for t in texts if len(t) > 90]
    bad_words = [t for t in texts if FORBIDDEN_TEXT.search(t)]
    checks.append(_check("no_unnecessary_text", not long_text and not bad_words,
                         {"long": long_text[:3], "forbidden": bad_words[:3]}))
    pdf = files.get("pdf")
    svg = files.get("svg")
    pdf_ok = bool(pdf and pdf.is_file() and b"/Font" in pdf.read_bytes())
    svg_ok = bool(svg and svg.is_file() and b"<text" in svg.read_bytes())
    checks.append(_check("pdf_svg_editable", pdf_ok and svg_ok,
                         {"pdf_fonts": pdf_ok, "svg_text": svg_ok}))
    png = files.get("png")
    width_mm = float(style.get("width_mm") or 0)
    dpi_ok = False
    dpi_detail = {}
    if png and png.is_file() and width_mm > 0:
        from PIL import Image
        with Image.open(png) as im:
            px = im.size[0]
        effective = px / (width_mm / 25.4)
        dpi_ok = effective >= 299
        dpi_detail = {"pixels": px, "width_mm": width_mm, "effective_dpi": round(effective, 1)}
    checks.append(_check("size_and_resolution", dpi_ok, dpi_detail))
    status = ctx.get("status")
    status_ok = status in ALLOWED_STATUS
    if ctx.get("blocking_reason"):
        status_ok = status == "BLOCKED"
    if ctx.get("diagnostic") and status in {"PUBLICATION_CANDIDATE", "RESEARCH_QC_PASSED"}:
        status_ok = False
    checks.append(_check("status_matches_data", status_ok, {"status": status,
                                                           "blocking": ctx.get("blocking_reason")}))
    passed = all(c["passed"] for c in checks)
    return {"checks": checks, "passed": passed,
            "failed": [c["id"] for c in checks if not c["passed"]],
            "checked_utc": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc).replace(microsecond=0).isoformat()}

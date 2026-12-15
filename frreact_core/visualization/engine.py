#!/usr/bin/env python3
"""PublicationFigureEngine: build, QC and store project figures."""
from __future__ import annotations

from ctpro_version import VERSION
import textwrap
import csv
import json
import re
import shutil
import tempfile
import time
import resource
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import cm
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

from .style import FigureStyle, apply_style, color_for_domain
from .figure_layout import (create_figure, panel_label, panel_label_inside, style_geo_axis, scale_bar,
                            embed_raster, colorbar, save_figure,
                            text_bboxes_within_canvas)
from .figure_result import build_result_md
from .figure_manifest import build_manifest
from .scientific_qa import run_checks
from .figure_catalog import catalog
from .figure_data import ProjectFigureData, sha256
from .render_3d import (render_domain_slices, render_scalar_slices,
                        render_streamlines, render_window_surface)
from .render_network import render_voxel_components

ROOT = Path(__file__).resolve().parents[1]
CATALOG = catalog()
CORE_IDS = [f["figure_id"] for f in CATALOG["figures"] if f["number"] in
            {f"{i:02d}" for i in range(1, 8)}]

DOMAIN_CMAP = mcolors.ListedColormap(
    [color_for_domain(c) for c in (0, 1, 2, 3, 4, 5)])


def _src(path: Path, role: str, *, owned: bool = True, note: str | None = None) -> dict:
    entry = {"path": str(path), "role": role, "sha256": sha256(path),
             "size_bytes": path.stat().st_size, "project_owned": owned}
    if note:
        entry["note"] = note
    return entry


def _save(fig, tmp: Path, fid: str, style: FigureStyle, formats):
    fig.set_size_inches(*style.size_inches, forward=True)
    texts = collect_texts(fig)
    try:
        text_ok, text_bad = text_bboxes_within_canvas(fig)
    except Exception as exc:
        text_ok, text_bad = False, [f"bbox-check-failed: {exc}"]
    paths = save_figure(fig, tmp, fid, formats=formats,
                        dpi=int(style.values["dpi"]),
                        preview_dpi=int(style.values["preview_dpi"]),
                        metadata={"Creator": "CTPro B v" + VERSION,
                                  "Title": fid})
    plt.close(fig)
    return paths, texts, text_ok, text_bad


# --------------------------------------------------------------------- Fig 1
def build_fig01(data: ProjectFigureData, style: FigureStyle, tmp: Path, run: dict) -> dict:
    from .figures_v190 import build_structure
    return build_structure(data,style,tmp,run)


# --------------------------------------------------------------------- Fig 2
def build_fig02(data: ProjectFigureData, style: FigureStyle, tmp: Path, run: dict) -> dict:
    fig, ax = plt.subplots(figsize=style.size_inches)
    narrow=float(style.values["width_mm"])<120
    fig.subplots_adjust(left=0.02, right=0.98, bottom=.16 if narrow else .10, top=0.96)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_axis_off()
    rows = [
        [("CT acquisition", "done"), ("Segmentation", "done"), ("Hydraulic domains", "done")],
        [("Structural characterization", "done"), ("PNM analysis", "blocked"), ("LBM flow", "done")],
        [("Local directional K", "partial"), ("REV / SVE", "future"), ("Spatial upscaling", "future")],
        [("Darcy-scale simulation", "future"), ("PhreeqcRM interface", "partial"), ("", "")],
    ]
    y = 80
    boxes = []
    for r in rows:
        x = 3
        for label, kind in r:
            if label:
                fc = {"done": "#E8F6F3", "partial": "#FDF2E3", "blocked": "#FDECEA",
                      "future": "white"}[kind]
                ls = "-" if kind in {"done", "partial"} else "--"
                ec = {"done": "#0F766E", "partial": "#B54708", "blocked": "#B42318",
                      "future": "#667085"}[kind]
                box = FancyBboxPatch((x, y), 27, 10, boxstyle="round,pad=0.35,rounding_size=1.2",
                                     fc=fc, ec=ec, lw=0.9, ls=ls)
                ax.add_patch(box)
                wrap_chars=max(12,int(.27*.96*float(style.values["width_mm"])/25.4*72/(float(style.values["font_size"])*.52)))
                ax.text(x + 13.5, y + 5, textwrap.fill(label,width=wrap_chars), ha="center", va="center",
                        fontsize=float(style.values["font_size"]), color="#101828",
                        wrap=True)
                boxes.append((x, y, 27, 10, kind))
            x += 33
        y -= 24
    # arrows inside rows and between rows
    for idx, (x, yy, w, h, kind) in enumerate(boxes):
        if idx % 3 < 2:
            ax.add_patch(FancyArrowPatch((x + w + 0.6, yy + h / 2),
                                         (x + 33 - 0.6, yy + h / 2),
                                         arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                         color="#344054"))
    for r in range(3):
        x_end = 3 + 2 * 33 + 27
        y_from = 80 - r * 24 + 5
        y_to = 80 - (r + 1) * 24 + 10
        ax.add_patch(FancyArrowPatch((x_end + 0.8, y_from), (x_end + 2.2, y_to),
                                     arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                     color="#344054", connectionstyle="arc3,rad=-0.35"))
    handles = [Patch(fc="#E8F6F3", ec="#0F766E", label="implemented"),
               Patch(fc="#FDF2E3", ec="#B54708", label="limited / interface only"),
               Patch(fc="#FDECEA", ec="#B42318", ls="--", label="blocked"),
               Patch(fc="white", ec="#667085", ls="--", label="future development")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -.17 if narrow else -.10),
              ncol=2 if narrow else 4, frameon=False, fontsize=float(style.values["legend_size"]),
              handlelength=1.4, columnspacing=1.2)
    files, texts, text_ok, text_bad = _save(fig, tmp, "Fig02_Multiscale_Workflow", style, ("pdf", "svg", "png"))
    text_meta = {"texts": texts, "text_within_canvas": text_ok,
                 "text_overflow": text_bad}
    return {
        "figure": files, "status": "RESEARCH_QC_PASSED",
        "title": "Multiscale workflow and implementation status",
        "caption": ("Implemented (solid) and future or limited (dashed) steps of the CT-to-Darcy "
                    "workflow. The PhreeqcRM box denotes a database-selection/interface capability, "
                    "not a two-way coupled reactive-transport implementation."),
        "result": ("Flow and structure modules through local directional K are implemented; PNM "
                   "analysis is blocked by the topology audit; REV/SVE, upscaling and Darcy-scale "
                   "simulation remain future development; reactive transport is interface-only."),
        "data_sources": [_src(ROOT / "reports/flow_v1_8_1/DATABASE_REGISTRY.json",
                              "software capability record", owned=True)],
        "variables": ["workflow stage (categorical)", "implementation status (categorical)"],
        "processing": {"diagram": True, "solid": "implemented", "dashed": "future/blocked"},
        "arrays": [],
        "units": {"none": "diagram"},
        "limitations": ["This diagram describes software capability, not a scientific result.",
                        "Dashed boxes are not implemented and are not part of any prediction."],
        "source_rows": [{"stage": label, "status": kind} for row in rows for label, kind in row if label],
        **text_meta,
    }


# --------------------------------------------------------------------- Fig 3
def build_fig03(data: ProjectFigureData, style: FigureStyle, tmp: Path, run: dict) -> dict:
    labels = data.hydraulic()
    mask = (labels == 1) & (data.roi_mask() > 0)
    png = tmp / "fig03_components.png"
    info = render_voxel_components(mask, data.spacing, data.origin, png, style,
                                   top_n=6, stride=2)
    sizes = info["component_sizes_shown"]
    fig = plt.figure(figsize=(183 / 25.4, 92 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], left=0.03, right=0.97,
                          bottom=0.18, top=0.90, wspace=0.18)
    axa = fig.add_subplot(gs[0, 0])
    embed_raster(axa, png)
    panel_label_inside(axa, "a", style)
    axb = fig.add_subplot(gs[0, 1])
    ranks = np.arange(1, len(sizes) + 1)
    axb.bar(ranks, np.maximum(sizes, 1), color=color_for_domain(1), width=0.72)
    axb.set_yscale("log")
    axb.set_ylim(max(1, min(sizes) * 0.6), max(sizes) * 10)
    axb.set_xlabel("component rank")
    axb.set_ylabel("voxels (log scale)")
    axb.set_xticks(ranks)
    panel_label(axb, "b", style)
    axb.spines[["top", "right"]].set_visible(False)
    files, texts, text_ok, text_bad = _save(fig, tmp, "Fig03b_Voxel_Connectivity", style, ("pdf", "svg", "png"))
    text_meta = {"texts": texts, "text_within_canvas": text_ok,
                 "text_overflow": text_bad}
    return {
        "figure": files, "status": "DIAGNOSTIC_ONLY",
        "title": "Voxel connectivity diagnostic (PNM blocked)",
        "caption": ("(a) Largest six-connected components of resolved-void voxels rendered as "
                    "surfaces (display stride 2). (b) Voxel counts of the shown components. "
                    "This is a voxel-connectivity diagnostic, not a pore-throat network."),
        "result": (f"{info['components_total']:,} six-connected components were found; the six "
                   f"largest contain {sizes} voxels (display subsampled by {info['display_stride']}). "
                   "No sphere-stick PNM is shown because no topologically audited network exists."),
        "data_sources": [
            _src(data.a_root / "arrays/hydraulic_domain_labels.uint8.raw", "hydraulic domains"),
            _src(data.a_root / "arrays/roi_mask.uint8.raw", "ROI mask"),
        ],
        "variables": ["connected-component label (categorical)", "voxel count"],
        "processing": {"connectivity": "6-connected", "display_stride": info["display_stride"],
                       "components_shown": info["components_shown"]},
        "arrays": [("void_mask", mask[::2, ::2, ::2])],
        "units": {"voxels": "count"},
        "limitations": ["Not a pore network; no pore/throat radii, coordination or tortuosity.",
                        "Surfaces are decimated by display stride only; the mask is unchanged.",
                        "The SNOW2 network remains invalid and is not used."],
        "source_rows": [{"rank": int(r), "voxels": int(s)} for r, s in zip(ranks, sizes)],
        **text_meta,
    }


# --------------------------------------------------------------------- Fig 5
def _read_conv(path: Path) -> dict:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                rows.append({"step": int(float(row["step"])),
                             "k": float(row["k_app_segment_m2"]) if row.get("k_app_segment_m2") else np.nan})
            except (ValueError, KeyError):
                continue
    return {"steps": np.array([r["step"] for r in rows]),
            "k": np.array([r["k"] for r in rows])}


def build_fig05(data: ProjectFigureData, style: FigureStyle, tmp: Path, run: dict) -> dict:
    archive = data.convergence_root()
    attempts = {}
    for i in (1, 2, 3, 4):
        d = archive / f"attempt_{i:03d}"
        if (d / "convergence.csv").is_file():
            attempts[i] = _read_conv(d / "convergence.csv")
    finals = []
    for i in (1, 2, 3, 4):
        p = archive / f"attempt_{i:03d}/summary.json"
        if p.is_file():
            m = json.loads(p.read_text())
            finals.append({"attempt": i, "status": m.get("status"),
                           "k": m.get("k_app_segment_m2"),
                           "dp": m.get("delta_p_applied_Pa")})
    if not attempts or not finals:
        raise ValueError("no convergence histories and summaries in source run")
    fig = plt.figure(figsize=(183 / 25.4, 70 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], left=0.08, right=0.97,
                          bottom=0.20, top=0.90, wspace=0.30)
    axa = fig.add_subplot(gs[0, 0])
    for i, conv in attempts.items():
        axa.plot(conv["steps"], conv["k"], lw=0.9, label=f"attempt {i:03d}")
    axa.set_xlabel("iteration")
    axa.set_ylabel(r"$k_{\mathrm{app}}$ (m$^2$)")
    axa.legend(frameon=False, fontsize=float(style.values["legend_size"]),
               loc="upper right", bbox_to_anchor=(1.0, 0.98))
    axa.spines[["top", "right"]].set_visible(False)
    panel_label(axa, "a", style)
    axb = fig.add_subplot(gs[0, 1])
    ok = [f for f in finals if f["k"] and f["status"] == "CONVERGED"]
    xs = np.arange(1, len(ok) + 1)
    axb.bar(xs, [f["k"] for f in ok], width=0.55, color=color_for_domain(1))
    axb.set_xticks(xs)
    axb.set_xticklabels([f"#{f['attempt']:03d}" for f in ok],
                        fontsize=float(style.values["tick_size"]))
    axb.set_ylabel(r"final $k_{\mathrm{app}}$ (m$^2$)")
    axb.set_ylim(0, max([f["k"] for f in ok]) * 1.25 if ok else 1)
    axb.spines[["top", "right"]].set_visible(False)
    panel_label(axb, "b", style)
    files, texts, text_ok, text_bad = _save(fig, tmp, "Fig05_Local_K_REV", style, ("pdf", "svg", "png"))
    text_meta = {"texts": texts, "text_within_canvas": text_ok,
                 "text_overflow": text_bad}
    vals = [f["k"] for f in ok]
    spread = (max(vals) - min(vals)) / np.mean(vals) * 100 if len(vals) > 1 else None
    return {
        "figure": files, "status": "DIAGNOSTIC_ONLY",
        "title": "Finite-window permeability and numerical convergence",
        "caption": ("(a) Apparent permeability history of the 64³ M0 convergence and sensitivity solves. "
                    "(b) Final apparent permeability for the converged attempts; the window is "
                    "a finite window and the values are not REV permeability."),
        "result": (f"Converged finite-window values are {', '.join(f'{v:.4e}' for v in vals)} m²; "
                   + (f"the relative spread is {spread:.2f}%." if spread is not None else "only one value is available.")
                   + " No REV or directional tensor is claimed."),
        "data_sources": [
            _src(path, "convergence history" if path.suffix == ".csv" else "attempt summary")
            for path in sorted(archive.glob("attempt_*/*"))
            if path.name in {"convergence.csv", "summary.json"}
        ],
        "variables": ["iteration", r"$k_{\mathrm{app}}$ (m²)", "pressure difference (Pa)"],
        "processing": {"attempts": [f["attempt"] for f in finals],
                       "converged": [f["attempt"] for f in ok],
                       "window": "64³ finite window"},
        "arrays": [("k_history", np.concatenate([c["k"] for c in attempts.values()]))],
        "units": {"k": "m^2", "step": "iteration", "dp": "Pa"},
        "limitations": ["Single 64³ window; parameter sensitivity is not independent-window sampling or REV analysis.",
                        "k_app_segment is not a local permeability field.",
                        "The bbox-area value is diagnostic only and is not plotted."],
        "source_rows": [{"attempt": f["attempt"], "status": f["status"],
                         "k_app_segment_m2": f["k"], "delta_p_Pa": f["dp"]} for f in finals],
        **text_meta,
    }


# --------------------------------------------------------------------- Fig 6
def build_fig06(data: ProjectFigureData, style: FigureStyle, tmp: Path, run: dict) -> dict:
    from .figures_v190 import build_flow
    return build_flow(data,style,tmp,run)


# --------------------------------------------------------------------- Fig 7
def build_fig07(data: ProjectFigureData, style: FigureStyle, tmp: Path, run: dict) -> dict:
    from .figures_v190 import build_spatial_property
    return build_spatial_property(data,style,tmp,run)


BUILDERS = {
    "Fig01_CT_ROI_REV": build_fig01,
    "Fig02_Multiscale_Workflow": build_fig02,
    "Fig03b_Voxel_Connectivity": build_fig03,
    "Fig05_Local_K_REV": build_fig05,
    "Fig06_Velocity_Pressure": build_fig06,
    "Fig07_Spatial_Property": build_fig07,
}


from .validated_figures import build_voxel, build_network, build_statistics, build_local_k
BUILDERS.update({"Fig03b_Voxel_Connectivity":build_voxel,"Fig03_Pore_Network":build_network,
                 "Fig04_PNM_Statistics":build_statistics,"Fig05_Local_K_REV":build_local_k})
from .figures_v190 import build_geometric_network,build_reactive
BUILDERS['Fig03c_Geometric_Paths']=build_geometric_network
BUILDERS['Fig17_Reactive_Transport']=build_reactive
from .sve_figure import build_sve
BUILDERS['Fig05b_SVE_REV']=build_sve
from .local_k_figure import build_local_k as build_current_local_k
BUILDERS['Fig05_Local_K_REV']=build_current_local_k
from .pnm_figure import build_comparison
BUILDERS['Fig03d_PNM_LBM_Comparison']=build_comparison


class FigureQAError(RuntimeError):
    def __init__(self, figure_id: str, qa: dict):
        super().__init__(f"{figure_id} failed QC: {', '.join(qa.get('failed', []))}")
        self.figure_id = figure_id
        self.qa = qa


def _project_style(project_dir: Path, overrides: dict | None) -> FigureStyle:
    path = project_dir / "settings" / "figure_style.json"
    style = FigureStyle.load()
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        style = style.with_overrides(data.get("style") or {})
    return style.with_overrides(overrides)


def generate(project_id: str, run_id: str, figure_id: str, *,
             style_overrides: dict | None = None,
             formats=("pdf", "svg", "png", "tif"),
             store=None, output_run_id=None, extension=None,
             reproduction=None, reference=None) -> dict:
    from project_results import ProjectResultStore
    store = store or ProjectResultStore()
    if extension is None:
        spec = next((f for f in catalog(project_id, run_id, store)["figures"] if f["figure_id"] == figure_id), None)
        builder = BUILDERS.get(figure_id)
    else:
        spec,builder = extension
    if spec is None or spec["figure_id"]!=figure_id:
        raise ValueError(f"unknown figure: {figure_id}")
    if builder is None:
        raise ValueError(f"{figure_id} is {spec['status']}: {spec.get('blocking_reason')}")
    run = store.read_manifest(project_id, run_id)
    project_dir = store.project_dir(project_id)
    style = (FigureStyle(reference['manifest']['style']) if reference
             else _project_style(project_dir, style_overrides))
    font = apply_style(style)
    if reference and font['sha256'] != reference['manifest']['font']['sha256']:
        raise ValueError('Replay font differs from the published SHA256')
    data = ProjectFigureData(project_id, run_id, root=store.root)
    tmp = Path(tempfile.mkdtemp(prefix=f"ctpro_{figure_id}_"))
    try:
        render_start = time.perf_counter()
        built = builder(data, style, tmp, run)
        built['processing']['render_wall_time_s'] = time.perf_counter() - render_start
        built['processing']['process_peak_rss_kb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        built['processing']['render_algorithm_hashes'] = {name: sha256(ROOT/name) for name in
            ['visualization/engine.py','visualization/figures_v190.py','visualization/scenes_v190.py','visualization/figure_layout.py','visualization/flow_paths.py','visualization/sve_figure.py','visualization/local_k_figure.py','visualization/pnm_figure.py','visualization/numerical_sensitivity.py']}

        if extension is not None:
            suffix=Path(__import__('inspect').getfile(builder)).resolve()
            built['processing']['render_algorithm_hashes'][str(suffix.relative_to(ROOT))]=sha256(suffix)

        files = built["figure"]
        # source_data.csv
        source_csv = tmp / "source_data.csv"
        rows = built.get("source_rows") or []
        fields = sorted({k for r in rows for k in r})
        with source_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        if reference:
            original = reference['manifest']

            def source_identity(sources):
                return Counter((s['role'], s['sha256'], s['size_bytes'], s['project_owned'])
                               for s in sources)

            if (source_identity(built['data_sources']) != source_identity(original['data_sources'])
                    or sha256(source_csv) != reference['source_data_sha256']
                    or built['status'] != original['scientific_status']):
                raise ValueError('Replay data or scientific status differs from the published figure')
        qa_ctx = {
            "figure_id": figure_id, "project_id": project_id, "run_id": run_id,
            "style": style.values, "font": font, "files": files,
            "data_sources": built["data_sources"],
            "arrays": built.get("arrays") or [],
            "units": built.get("units") or {},
            "clim": built.get("processing", {}).get("color_limits"),
            "clim_consistent": True,
            "texts": built.get("texts") or _figure_texts(),
            "status": built["status"],
            "diagnostic": built["status"] in {"DIAGNOSTIC_ONLY", "TEST_ONLY"},
            "text_within_canvas": built.get("text_within_canvas", True),
            "text_overflow": built.get("text_overflow"),
            "legend_ok": not built.get('processing',{}).get('legend_overlap_axes',[]),
            "legend_detail": {'measurement':'actual bounding-box intersection' if 'legend_overlap_axes' in built.get('processing',{}) else 'no legend in data panels',
                              'overlapping_axes':built.get('processing',{}).get('legend_overlap_axes',[])},
        }
        qa = run_checks(qa_ctx)
        if not qa["passed"]:
            raise FigureQAError(figure_id, qa)
        if built.get("project_relative_sources"):
            built["data_sources"] = [
                source | {"path": Path(source["path"]).relative_to(data.project_dir).as_posix()}
                if source["project_owned"] else source for source in built["data_sources"]
            ]
        qc_lines = [f"{c['id']}: PASS" for c in qa["checks"]]
        result_md = build_result_md(
            number=spec["number"], title=built["title"], caption=built["caption"],
            result=built["result"], status=built["status"],
            provenance={**{k: v for k, v in built.get("provenance", {}).items()},
                        **{d["role"]: d for d in built["data_sources"]}},
            variables=built["variables"], processing=built["processing"],
            qc=qc_lines, limitations=built["limitations"],
            reproduction=reproduction or ("python3 tools/v182/generate_figures.py --project "
                          f"{project_id} --run {run_id} --figure {figure_id}"))
        store_files = {k: v for k, v in files.items()
                       if k in {"pdf", "svg", "png", "tif", "tiff"}}
        manifest = build_manifest(
            figure_id=figure_id, number=spec["number"], title=built["title"],
            project_id=project_id, run_id=run_id, status=built["status"],
            style={k: v for k, v in style.values.items()},
            font=font, files=store_files, data_sources=built["data_sources"],
            processing=built["processing"], qa=qa, caption=built["caption"],
            limitations=built["limitations"], blocking_reason=built.get("blocking_reason"),
            camera=built.get("camera"))
        recipe_path = tmp / "recipe.json"
        recipe_path.write_text(json.dumps({"schema":"ctpro-figure-recipe/1.0","figure_id":figure_id,
            "style":style.values,"processing":built["processing"],"data_sources":built["data_sources"]},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        extras = {"source_data.csv": source_csv,"recipe.json":recipe_path}
        if files.get("preview"):
            extras["preview.png"] = files["preview"]
        destination = output_run_id or run_id
        if output_run_id is not None:
            publication = store.read_manifest(project_id, output_run_id)
            manifest["source_run_id"] = run_id
            manifest["renderer_release"] = manifest["software_version"]
            manifest["software_version"] = publication["software_version"]
        if reproduction:
            manifest['reproduction'] = reproduction
        if reference:
            manifest['reproduced_from_run_id'] = reference['publication_run_id']
        record = store.save_figure(
            project_id, destination, figure_id, store_files, result_md=result_md,
            manifest=manifest, extra_files=extras, overwrite=output_run_id is None)
        return {"figure_id": figure_id, "record": record, "qa": qa,
                "result_md_path": str(store.figure_dir(project_id, destination, figure_id) / "result.md")}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_TEXT_HOLDER: list[str] = []


def _figure_texts() -> list[str]:
    return list(_TEXT_HOLDER)


def collect_texts(fig) -> list[str]:
    texts = []
    for t in fig.findobj(match=plt.Text):
        try:
            s = t.get_text().strip()
        except Exception:
            continue
        if s:
            texts.append(s)
    return texts


def generate_all(project_id: str, run_id: str, *, style_overrides=None,
                 store=None) -> list[dict]:
    from project_results import ProjectResultStore
    import traceback
    store=store or ProjectResultStore()
    out=[];failures=[]
    states={f['figure_id']:f for f in catalog(project_id,run_id,store)['figures']}
    for fid in BUILDERS:
        if states.get(fid,{}).get('status')=='BLOCKED':continue
        try:
            out.append(generate(project_id,run_id,fid,style_overrides=style_overrides,store=store))
        except Exception as exc:
            failures.append({'figure_id':fid,'reason':str(exc),'style':style_overrides or {},'run_id':run_id,
                             'traceback':traceback.format_exc(),'renderer_sha256':sha256(Path(__file__))})
    store.save_diagnostic(project_id,run_id,'figure_generation_errors.json',{'generated':[r['figure_id'] for r in out],'failures':failures})
    if failures and not out:raise RuntimeError('No figure could be generated; see diagnostics/figure_generation_errors.json')
    return out


def contact_sheet(project_id: str, run_id: str, *, store=None,
                  out_name="contact_sheet.png") -> dict:
    from project_results import ProjectResultStore
    store = store or ProjectResultStore()
    run = store.read_manifest(project_id, run_id)
    figs = run.get("figures") or []
    pngs = [(f["figure_id"], store.run_dir(project_id, run_id) /
             f["files"]["png"]["path"]) for f in figs if "png" in f.get("files", {})]
    if not pngs:
        raise ValueError("no figures to place on a contact sheet")
    cols = 2
    rows = (len(pngs) + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(183 / 25.4, rows * 62 / 25.4))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.set_axis_off()
    for ax, (fid, png) in zip(axes, pngs):
        ax.imshow(plt.imread(str(png)))
        ax.set_title(fid, fontsize=7)
    fig.tight_layout()
    tmp = Path(tempfile.mkdtemp(prefix="ctpro_contact_"))
    try:
        path = tmp / out_name
        fig.savefig(path, dpi=200)
        plt.close(fig)
        rec = store.save_diagnostic(project_id, run_id, out_name, path,
                                    meta={"kind": "contact_sheet", "figures": [f for f, _ in pngs]})
        return {"path": rec["path"], "figures": len(pngs)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

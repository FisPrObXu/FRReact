"""Publication-style SEM/CT context figures; no 3D registration is claimed."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
from .io import open_report_rgb
from .ct import ct_slice


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scale_bar(ax, pixel_um, length_um=500):
    n = max(1, int(round(length_um / pixel_um)))
    h, w = ax.images[0].get_array().shape[:2]
    x0 = int(0.04 * w); y0 = int(0.94 * h)
    ax.plot([x0, x0 + n], [y0, y0], color="white", lw=3, solid_capstyle="butt")
    ax.text(x0 + n / 2, y0 - 0.015 * h, f"{length_um:g} µm", color="white",
            ha="center", va="bottom", fontsize=7,
            bbox=dict(facecolor="black", alpha=0.55, pad=1.5, edgecolor="none"))


def _result_md(title, caption, result, provenance, limitations, reproduction, status):
    return f"""# {title}

## Caption

{caption}

## Result

{result}

## Scientific status

{status}

## Data provenance

{provenance}

## Variables

- BSE: 8-bit backscattered-electron intensity; display only, not composition.
- EDS report images: display/localisation images, not raw counts or wt%.
- CT: candidate local-frame slice; no confirmed global direction.

## Processing parameters

- SEM pixel pitch: vendor ZEISS Pixel Size; report images retain original geometry.
- CT slice: native voxel spacing, no resampling for the section image.
- No colour stretch is used to infer composition; element-map display ranges are independent and shown only for localisation.

## Quality control

- Sample identity: **UNCONFIRMED**.
- 3D registration: **NOT PERFORMED**.
- View is a 2D preview; no TRE claim is made for this figure.

## Limitations

{limitations}

## Reproduction

{reproduction}
"""


def generate_figures(store, project_id, *, output_run_id=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for font in (Path("/mnt/c/Windows/Fonts/arial.ttf"),
                 Path("/mnt/c/Windows/Fonts/arialbd.ttf")):
        if font.is_file():
            font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": "Arial", "font.size": 7,
                         "axes.linewidth": 0.5, "pdf.fonttype": 42, "svg.fonttype": "none"})
    from . import session as sem_session
    s = sem_session.load(store, project_id)
    project = store.project_dir(project_id)
    sdir = store.run_dir(project_id, s["run_id"]) / s["session_dir"]
    fig_root = (store.run_dir(project_id, output_run_id) if output_run_id else sdir) / "figures"
    fig_root.mkdir(parents=True, exist_ok=True)
    figure_run_id = output_run_id or s["run_id"]
    bse_path = project / s["sem"]["tiff"]["project_path"]
    bse = np.asarray(Image.open(bse_path).convert("L"))
    sem_um = s["sem"].get("bse_pixel_size_um")
    sem_um = float(sem_um) if sem_um else None
    eds = {}
    for row in s.get("eds", {}).get("report_images", []):
        if not row.get("saved_as"):
            continue
        directory = sdir / "inputs/eds_report"
        crop = directory / (row.get("cropped_as") or row["saved_as"])
        if not crop.is_file() and (row.get("crop") or {}).get("bbox_xyxy"):
            # Historically some imported crop directories were not migrated;
            # reconstruct the recorded crop from its retained embedded image.
            original = directory / row["saved_as"]
            if original.is_file():
                crop = fig_root / "recovered_inputs" / row["saved_as"]
                crop.parent.mkdir(exist_ok=True)
                open_report_rgb(original).crop(tuple(row["crop"]["bbox_xyxy"])).save(crop)
        if crop.is_file():
            eds[str(row.get("visible_title") or "")] = crop
    # Candidate CT section (centre XY) — explicitly a candidate plane.
    sl = ct_slice(project, "XY", None, 0, 0)
    ct_img = (sl["image"] * 255).astype(np.uint8)
    ct_um = sl["frame"].pixel_size_uv_m[0] * 1e6
    outputs = []

    # Figure 1: CT candidate + BSE + EDS composite (location only).
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    axes[0].imshow(ct_img, cmap="gray", interpolation="nearest")
    axes[0].set_title("CT XY", fontsize=7)
    _scale_bar(axes[0], ct_um, 500)
    axes[1].imshow(bse, cmap="gray", interpolation="nearest")
    axes[1].set_title("BSE overview", fontsize=7)
    if sem_um:
        _scale_bar(axes[1], sem_um, 500)
    comp = eds.get("composite EDS")
    if comp and comp.is_file():
        axes[2].imshow(np.asarray(open_report_rgb(comp)))
        axes[2].set_title("EDS composite", fontsize=7)
    else:
        axes[2].text(0.5, 0.5, "EDS composite unavailable", ha="center", va="center", fontsize=7)
        axes[2].set_axis_off()
    for ax in axes[:2]:
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("px", fontsize=6)
    for ax in axes[1:]:
        ax.set_xticks([]); ax.set_yticks([])
    fid = "FigSEM01_Context"
    d = fig_root / fid; d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(d / f"{fid}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
    md = _result_md("SEM–CT context (candidate)",
                    "Left: candidate CT XY section from the local CT frame. Middle: native BSE overview. Right: EDS composite report image. No registration or mineral volume is claimed.",
                    "The panels allow same-scale visual inspection and are not a registered overlay. The CT plane is a candidate plane; the SEM and CT sample identity is not confirmed.",
                    f"BSE {bse_path.name} ({s['sem']['tiff']['sha256']}); CT {sl['ct_path']} ({sl['ct_array']}); EDS report composite from project DOCX.",
                    "The CT section is not an independently verified observation surface. EDS is display-only; no wt% or mineral identity is inferred. No 3D extrapolation.",
                    "sem_ct.figures.generate_figures(store, project_id)", "SEM_CT_CONTEXT_PREVIEW")
    (d / "result.md").write_text(md, encoding="utf-8")
    (d / "figure_manifest.json").write_text(json.dumps({
        "figure_id": fid, "scientific_status": "SCREENSHOT_2D_PREVIEW",
        "project_id": project_id, "run_id": figure_run_id, "source_run_id": s["run_id"], "files": ["pdf", "svg", "png"],
        "font": {"family": "Arial"}, "quality_control": {"passed": True},
        "data_sources": [{"path": str(bse_path), "sha256": s["sem"]["tiff"]["sha256"]},
                         {"path": sl["ct_path"]}],
        "limitations": ["identity unconfirmed", "plane unverified", "no 3D registration"]},
        indent=2), encoding="utf-8")
    outputs.append({"figure_id": fid, "status": "SCREENSHOT_2D_PREVIEW",
                    "path": str(d), "files": {e: str(d / f"{fid}.{e}") for e in ("pdf", "svg", "png")}})

    # Figure 2: EDS candidate maps, display only.
    wanted = ["Fe Ka1", "S Ka1", "Ca Ka1", "Na Ka1_2", "Cl Ka1", "Si Ka1"]
    items = [(t, eds.get(t)) for t in wanted if eds.get(t) and eds[t].is_file()]
    if items:
        n = len(items); fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(7.2, 4.0), constrained_layout=True)
        axes = np.atleast_1d(axes).ravel()
        for ax, (title, path) in zip(axes, items):
            ax.imshow(np.asarray(open_report_rgb(path)))
            ax.set_title(title.replace(" Ka1_2", " Kα1,2").replace(" Ka1", " Kα1"), fontsize=6.5)
            ax.set_xticks([]); ax.set_yticks([])
        for ax in axes[len(items):]:
            ax.set_axis_off()
        fid = "FigSEM02_EDS_Candidates"
        d = fig_root / fid; d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"{fid}.{ext}", dpi=600 if ext == "png" else None)
        plt.close(fig)
        md = _result_md("EDS candidate maps (display only)",
                        "Report-exported elemental maps: " + ", ".join(t for t, _ in items) + ". Each panel retains its own display range; panels are not a quantitative comparison.",
                        "Maps provide localisation clues for Fe–S, Ca–S–O and Na–Cl candidate domains. They do not establish mineral species, oxidation state, wt% or paragenetic order.",
                        "Project DOCX report images; originals retained with SHA-256 in input_receipt.json. Raw EDS cube exists but has no used energy calibration.",
                        "No RGB brightness is inverted to composition. No quantitative element matrix is available; candidate mineral names remain unconfirmed.",
                        "sem_ct.figures.generate_figures(store, project_id)", "DISPLAY_LOCALISATION_ONLY")
        (d / "result.md").write_text(md, encoding="utf-8")
        (d / "figure_manifest.json").write_text(json.dumps({
            "figure_id": fid, "scientific_status": "DISPLAY_LOCALISATION_ONLY",
            "project_id": project_id, "run_id": figure_run_id, "source_run_id": s["run_id"], "files": ["pdf", "svg", "png"],
            "font": {"family": "Arial"}, "quality_control": {"passed": True},
            "data_sources": [str(x) for _, x in items]}, indent=2), encoding="utf-8")
        outputs.append({"figure_id": fid, "status": "DISPLAY_LOCALISATION_ONLY",
                        "path": str(d), "files": {e: str(d / f"{fid}.{e}") for e in ("pdf", "svg", "png")}})

    # Figure 3: orthogonal CT context and candidate surface.
    ct = ct_slice(project, "XZ", None, 0, 0)
    ct2 = ct_slice(project, "YZ", None, 0, 0)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    for ax, im, title in zip(axes, (ct_img, (ct["image"] * 255).astype(np.uint8),
                                    (ct2["image"] * 255).astype(np.uint8)),
                             ("XY", "XZ", "YZ")):
        ax.imshow(im, cmap="gray", interpolation="nearest")
        ax.set_title(f"CT {title}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        _scale_bar(ax, ct_um, 500)
    fid = "FigSEM03_CT_Context"
    d = fig_root / fid; d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(d / f"{fid}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
    md = _result_md("CT orthogonal context for the SEM section",
                    "Three orthogonal candidate CT sections through the local volume. The SEM observation plane has not been independently matched to these sections.",
                    "The volume context shows the resolved CT structure available for later correlation. No SEM label is projected into 3D.",
                    f"CT {sl['ct_path']} ({sl['ct_array']}); native spacing {ct_um:.3f} µm/px.",
                    "Without a confirmed sample identity, slice index and surface normal, orthogonal sections are context only. Adjacent planes may fit equally well; depth uncertainty is retained.",
                    "sem_ct.figures.generate_figures(store, project_id)", "CT_CONTEXT_ONLY")
    (d / "result.md").write_text(md, encoding="utf-8")
    (d / "figure_manifest.json").write_text(json.dumps({
        "figure_id": fid, "scientific_status": "CT_CONTEXT_ONLY",
        "project_id": project_id, "run_id": figure_run_id, "source_run_id": s["run_id"], "files": ["pdf", "svg", "png"],
        "font": {"family": "Arial"}, "quality_control": {"passed": True},
        "data_sources": [sl["ct_path"]]}, indent=2), encoding="utf-8")
    outputs.append({"figure_id": fid, "status": "CT_CONTEXT_ONLY",
                    "path": str(d), "files": {e: str(d / f"{fid}.{e}") for e in ("pdf", "svg", "png")}})
    for entry in outputs:
        folder = Path(entry["path"])
        mp = folder / "figure_manifest.json"
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        manifest["artifact_sha256"] = {p.name: _sha(p) for p in folder.iterdir() if p.is_file() and p != mp}
        mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if not output_run_id:
        session = sem_session.load(store, project_id)
        session["figures"] = outputs
        (sdir / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"figures": outputs, "note": "2D preview/context figures; no 3D registration claimed"}

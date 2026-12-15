#!/usr/bin/env python3
"""v1.8.2 project result store + publication figure API."""
from __future__ import annotations

import json
import re
from pathlib import Path

_ctx = {}
ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT.parent / 'research' / 'projects'
FIG_EXT = {"pdf", "svg", "png", "tif", "tiff"}


def configure(ctx: dict) -> None:
    _ctx.update(ctx)


def _root() -> Path:
    return Path(_ctx.get("PROJECTS_ROOT") or PROJECTS)


def _store():
    from project_results import ProjectResultStore
    return ProjectResultStore(_root())


def projects() -> dict:
    store = _store()
    out = []
    for p in sorted(_root().iterdir()):
        if not p.is_dir() or not (p / "project.json").is_file():
            continue
        try:
            data = json.loads((p / "project.json").read_text(encoding="utf-8"))
            summary = store.project_summary(p.name)
        except Exception as exc:
            out.append({"project_id": p.name, "error": str(exc)})
            continue
        out.append({
            "project_id": p.name,
            "name": data.get("name") or p.name,
            "path": str(p),
            "is_test": bool(data.get("is_test")),
            "import_status": data.get("import_status"),
            "n_runs": summary["n_runs"],
            "n_figures": summary["n_figures"],
            "latest_run": summary["latest_run"],
            "latest_figure": summary["latest_figure"],
            "results_root": summary["results_root"],
        })
    return {"projects": out, "projects_root": str(_root())}


def runs(project_id: str) -> dict:
    store = _store()
    return {"project_id": project_id, "runs": store.list_runs(project_id),
            "latest": store.latest(project_id)}


def catalog(project_id=None, run_id=None) -> dict:
    from visualization.figure_catalog import catalog as cat
    return cat(project_id, run_id, _store())


def fonts() -> dict:
    from visualization.style import FONT_CANDIDATES, resolve_font
    out = []
    for family in ("Arial", "Calibri", "Times New Roman"):
        try:
            out.append({"family": family, "available": True, **resolve_font(family)})
        except Exception as exc:
            out.append({"family": family, "available": False, "error": str(exc)})
    return {"fonts": out}


def style_get(project_id: str) -> dict:
    from visualization.style_profiles import load_project_style
    store = _store()
    return load_project_style(store.project_dir(project_id))


def style_save(payload: dict) -> dict:
    from visualization.style_profiles import save_project_style
    from visualization.style import FigureStyle
    store = _store()
    style = FigureStyle.load().with_overrides(payload.get("style") or {})
    path = save_project_style(store.project_dir(payload["project_id"]),
                              style.values, payload.get("profile", "custom"))
    return {"status": "saved", "path": str(path), "warnings": style.warnings()}


def generate(payload: dict) -> dict:
    from visualization.engine import generate as gen
    result = gen(payload["project_id"], payload["run_id"], payload["figure_id"],
                 style_overrides=payload.get("style"),
                 store=_store())
    return {"status": "generated", **result}


def generate_all(payload: dict) -> dict:
    from visualization.engine import generate_all as gen_all
    results = gen_all(payload["project_id"], payload["run_id"],
                      style_overrides=payload.get("style"), store=_store())
    return {"status": "generated", "count": len(results),
            "figures": [r["figure_id"] for r in results]}


def figure_record(project_id: str, run_id: str, figure_id: str) -> dict:
    store = _store()
    run = store.read_manifest(project_id, run_id)
    rec = next((f for f in run.get("figures", []) if f["figure_id"] == figure_id), None)
    if not rec:
        raise ValueError(f"figure not generated: {figure_id}")
    fig_dir = store.figure_dir(project_id, run_id, figure_id)
    result = (fig_dir / "result.md").read_text(encoding="utf-8")
    manifest = json.loads((fig_dir / "figure_manifest.json").read_text(encoding="utf-8"))
    return {"record": rec, "result_md": result, "manifest": manifest,
            "directory": str(fig_dir)}


def figure_file(project_id: str, run_id: str, figure_id: str, fmt: str) -> Path:
    fmt = fmt.lower().lstrip(".")
    if fmt not in FIG_EXT:
        raise ValueError("unsupported figure format")
    store = _store()
    path = store.figure_dir(project_id, run_id, figure_id) / f"{figure_id}.{fmt}"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path


def qa(project_id: str, run_id: str) -> dict:
    store = _store()
    run = store.read_manifest(project_id, run_id)
    rows = []
    for f in run.get("figures", []):
        p = store.figure_dir(project_id, run_id, f["figure_id"]) / "figure_manifest.json"
        m = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"figure_id": f["figure_id"], "status": f.get("status"),
                     "passed": (m.get("quality_control") or {}).get("passed"),
                     "failed": (m.get("quality_control") or {}).get("failed")})
    return {"project_id": project_id, "run_id": run_id, "figures": rows,
            "all_passed": all(r["passed"] for r in rows if r["status"] != "BLOCKED") if any(r["status"] != "BLOCKED" for r in rows) else False,
            "scientific_pending": [r["figure_id"] for r in rows if r["status"] == "BLOCKED"]}


def contact_sheet(payload: dict) -> dict:
    from visualization.engine import contact_sheet as cs
    return cs(payload["project_id"], payload["run_id"], store=_store())


def export(payload: dict) -> dict:
    store = _store()
    return store.export_run(payload["project_id"], payload["run_id"],
                            payload["destination"])


def validate_four(payload):
    from datetime import datetime, timezone
    from tools.v182.repair_four_figures import run
    from visualization.engine import generate
    store = _store()
    pid = payload['project_id']
    selected = store.read_manifest(pid, payload['run_id'])
    field = selected.get('parameters', {}).get('source_field_run_id')
    if not field:
        from visualization.figure_data import ProjectFigureData
        data = ProjectFigureData(pid, payload['run_id'], root=store.root)
        data.field_run()
        field = next(r['run_id'] for r in store.list_runs(pid)
                     if store.run_dir(pid, r['run_id']) in data._field['npz'].parents)
    rid = 'four_figures_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    bundle = run(pid, rid, field, store=store)
    generated = []
    render_errors = []
    from visualization.validation_state import derive_states
    for fid, state in derive_states(bundle).items():
        if state['status'] != 'BLOCKED':
            try:
                generate(pid, rid, fid, store=store, style_overrides=payload.get('style'))
                generated.append(fid)
            except Exception as exc:
                store.save_log(pid,rid,fid+'_render_error.txt',str(exc))
                render_errors.append({'figure_id':fid,'reason':str(exc)})
    return {'project_id':pid,'run_id':rid,'figures':generated,'render_errors':render_errors}

"""Seed a synthetic end-to-end demonstration project (no heavy compute).

Run after a catalog reset:

    python scripts/seed_demo.py

It creates a synthetic project, a model revision bound to a registered
thermodynamic database, a governed three-stage run, executes the lightweight
synthetic solver (clearly labelled), and exports one analysis figure + CSV.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("FRREACT_DESKTOP_HOME", str(ROOT))
os.environ.setdefault("FRREACT_EXTERNAL_STORES", "")
os.environ.setdefault("FRREACT_LOCAL_STORES", str(ROOT / "var" / "seed_store"))
sys.path.insert(0, str(ROOT))

from frreact_desktop.core import analysis as engine  # noqa: E402
from frreact_desktop.core.catalog import Catalog  # noqa: E402
from frreact_desktop.core.governance import ComputeService, RunRequest  # noqa: E402
from frreact_desktop.core.project_service import ProjectService  # noqa: E402
from frreact_desktop.core.object_model import slugify as projects_slug  # noqa: E402
from frreact_desktop.core.sandbox import execute_synthetic_run  # noqa: E402


def main() -> int:
    catalog = Catalog()
    projects = ProjectService(catalog)
    compute = ComputeService(catalog)
    name = "科研工作流演示项目"
    existing = catalog.query("SELECT * FROM projects WHERE name=?", (name,)) or []
    for row in existing:
        projects.delete_project(row["id"])
    leftover = projects.projects_dir / projects_slug(name)
    if leftover.exists():
        shutil.rmtree(leftover)
    project, sample = projects.create_synthetic_project(name)
    revision = projects.latest_revision(project.id)
    spec = dict(revision["spec"])
    spec["notes"] = f"演示 {time.time_ns()}"
    spec["name"] = "演示反应输运模型"
    from frreact_desktop.core.databases import requires_ht_adapter
    databases = [d for d in catalog.list_databases() if not requires_ht_adapter(d["id"])]
    if databases:
        spec["database_id"] = databases[0]["id"]
    model = catalog.query("SELECT id FROM models WHERE project_id=?", (project.id,))[0]
    revision = projects.create_revision(project.id, model["id"], spec,
                                        note="演示模型版本").to_dict()
    stages = spec["stages"]
    database_id = spec.get("database_id") or (databases[0]["id"] if databases else "")
    request = RunRequest(
        project_id=project.id, model_revision_id=revision["id"],
        database_id=database_id, title="演示：A → MIX2 → B 三阶段反应输运",
        purpose="演示科研工作流（合成数据，不得用于科学结论）", kind="synthetic",
        grid=16, boundary=spec["boundary"],
        temperature_C=stages[0]["temperature_C"], stages=stages,
        fluid_sequence=[s["fluid"] for s in stages], spec=spec)
    report = compute.preflight(request)
    if not report.approved:
        print("preflight blocked:", report.blocked_reason)
        for check in report.failures:
            print("  ", check.label, check.message)
        return 1
    submission = compute.submit(request)
    if not submission.accepted:
        print("submission refused:", submission.reason)
        return 1
    compute.transition(submission.run_id, "RUNNING")
    status = execute_synthetic_run(
        catalog, submission.run_id,
        {"project_id": project.id, "title": request.title, "grid": 16, "stages": stages},
        Path(project.store_path),
        progress=lambda message, fraction: print(f"  [{fraction * 100:5.1f}%] {message}"))
    print("run:", submission.run_id, status)
    fields = [f for f in catalog.field_sets(submission.run_id) if f["format"] == "vti"]
    if not fields:
        print("no VTI fields produced")
        return 1
    exports = Path(project.store_path) / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    result = engine.whole_rock(catalog, fields[0]["id"], "pH")
    figure = engine.build_figure(result)
    figure.savefig(exports / "demo_ph_histogram.png", dpi=180)
    engine.export_csv(result, exports / "demo_ph_histogram.csv")
    series = engine.time_series(catalog, [f["id"] for f in fields], "pH")
    fig2 = engine.build_figure(series)
    fig2.savefig(exports / "demo_ph_timeseries.png", dpi=180)
    print("analysis export:", exports)
    print("project:", project.id, project.name)
    print("run:", submission.run_id, "field sets:", len(fields),
          "variables:", catalog.scalar("SELECT COUNT(*) FROM variables v JOIN field_sets f"
                                       " ON f.id=v.field_set_id WHERE f.run_id=?",
                                       (submission.run_id,), 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

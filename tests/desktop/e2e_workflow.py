"""End-to-end research workflow check (synthetic project, no heavy compute)."""
from __future__ import annotations
import json, os, sys, threading, time
from pathlib import Path

os.environ.setdefault("FRREACT_DESKTOP_HOME", str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("FRREACT_EXTERNAL_STORES", "")
os.environ.setdefault("FRREACT_LOCAL_STORES", "")

from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.governance import ComputeService, RunRequest
from frreact_desktop.core.project_service import ProjectService
from frreact_desktop.core.sandbox import execute_synthetic_run
from frreact_desktop.core import analysis as engine


def _tiny_ct_bundle(root: Path) -> Path:
    """Build a tiny CT structure package (same contract as the real exporter)."""
    import zipfile
    from hashlib import sha256
    import numpy as np
    z, y, x = np.mgrid[0:6, 0:5, 0:4]
    values = (z * 20 + y * 4 + x).astype(np.uint8)
    prefix = "e2e_structure_export"
    metadata = {
        "schema_version": "1.3",
        "package_kind": "structure_data_package",
        "identity": {"sample_id": "e2e", "project_name": "E2E", "roi_id": "roi1"},
        "shape_zyx": [6, 5, 4],
        "spacing_m_xyz": [1e-5, 1e-5, 1e-5],
        "array_contract": {"arrays/rock_phase_labels.uint8.raw": {
            "dtype": "uint8", "unit": "-", "sha256": sha256(values.tobytes()).hexdigest(),
            "bytes": int(values.size),
            "shape_zyx": [6, 5, 4], "axis_order": "ZYX", "order": "C"}},
    }
    roi = {"rois": [{"roi_id": "roi1", "name": "ROI e2e",
                     "spacing_m_xyz": [1e-5, 1e-5, 1e-5],
                     "origin_m_xyz": [-1e-5, -1e-5, -1e-5],
                     "spacing_evidence": "measured", "origin_evidence": "measured"}]}
    path = root / "e2e_structure_export.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr(f"{prefix}/metadata.json", json.dumps(metadata))
        bundle.writestr(f"{prefix}/manifest.json", json.dumps(metadata))
        bundle.writestr(f"{prefix}/roi.json", json.dumps(roi))
        bundle.writestr(f"{prefix}/arrays/rock_phase_labels.uint8.raw", values.tobytes())
    return path


def main() -> int:
    catalog = Catalog()
    projects = ProjectService(catalog)
    compute = ComputeService(catalog)
    project, sample = projects.create_synthetic_project("E2E 合成验收项目")
    print("project", project.id, project.name)

    # --- phase 3: import a CT structure package as a traceable diagnostic run
    from frreact_desktop.core.analysis import reader_for
    from frreact_desktop.core.ct_package import import_ct_package
    ct_run, ct_field = import_ct_package(
        catalog, project.id, _tiny_ct_bundle(Path(project.store_path)))
    ct_sample = catalog.query("SELECT * FROM samples WHERE id=?",
                              (catalog.get_run(ct_run)["sample_id"],))[0]
    ct_array = reader_for(catalog, ct_field).values("rock_phase_labels")
    print("CT import:", ct_field, "shape", ct_sample["shape_json"], "array", ct_array.shape)
    assert tuple(json.loads(ct_sample["shape_json"])) == (4, 5, 6)
    assert ct_array.shape == (4, 5, 6)
    revision = projects.latest_revision(project.id)
    assert revision, "no revision"
    spec = dict(revision["spec"])
    spec["notes"] = f"e2e {time.time_ns()}"  # unique identity per acceptance run
    model_row = catalog.query("SELECT id FROM models WHERE project_id=?", (project.id,))[0]
    revision = projects.create_revision(
        project.id, model_row["id"], spec, note="E2E 唯一版本").to_dict()
    spec = revision["spec"]
    if not catalog.list_databases():
        from frreact_desktop.core.discovery import DiscoveryService
        DiscoveryService(catalog).import_databases()
    database = catalog.list_databases()[0]
    stages = spec["stages"]
    request = RunRequest(
        project_id=project.id, model_revision_id=revision["id"],
        database_id=database["id"], title="E2E 合成三阶段计算",
        purpose="端到端工作流验收（合成数据）", kind="synthetic",
        grid=16, boundary=spec["boundary"], temperature_C=stages[0]["temperature_C"],
        stages=stages, fluid_sequence=[s["fluid"] for s in stages],
        spec=spec, requested_cores=1,
    )
    report = compute.preflight(request)
    print("preflight approved:", report.approved, "duplicate:", report.duplicate)
    for check in report.checks:
        print(f"  {check.status:4} {check.label}: {check.message}")
    assert not report.failures, "preflight failed"
    result = compute.submit(request)
    assert result.accepted, result.reason
    run_id = result.run_id
    print("submitted", run_id)

    # pause after the first stage, then resume from the checkpoint
    pause = threading.Event()
    first = execute_synthetic_run(
        catalog, run_id, {"project_id": project.id, "title": request.title,
                          "grid": 16, "stages": stages}, Path(project.store_path),
        progress=lambda message, fraction: (print(" ", message),
                                            pause.set() if fraction > 0.36 else None),
        pause_requested=pause.is_set)
    print("first pass:", first, catalog.get_run(run_id)["status"])
    second = execute_synthetic_run(
        catalog, run_id, {"project_id": project.id, "title": request.title,
                          "grid": 16, "stages": stages}, Path(project.store_path),
        progress=lambda message, fraction: None, pause_requested=lambda: False)
    print("second pass:", second, catalog.get_run(run_id)["status"])
    assert catalog.get_run(run_id)["status"] == "COMPLETED"

    fields = catalog.field_sets(run_id)
    print("field sets:", [(f["stage"], f["format"]) for f in fields])
    assert fields, "no fields"
    vti_fields = [f for f in fields if f["format"] == "vti"]
    assert vti_fields, "no VTI fields"
    field_id = vti_fields[0]["id"]
    variables = catalog.variables(field_id)
    print("variables:", len(variables), [v["key"] for v in variables[:8]])
    assert len(variables) > 10

    whole = engine.whole_rock(catalog, field_id, "pH")
    print("whole-rock pH mean:", round(whole.summary["mean"], 4))
    series = engine.time_series(catalog, [f["id"] for f in vti_fields], "pH")
    print("time series:", series.arrays["x"], [round(v, 3) for v in series.arrays["y"]])
    minerals = engine.mineral_budget(catalog, field_id)
    print("mineral budget rows:", len(minerals.table), minerals.table[:2])
    assert minerals.table

    second_result = compute.submit(request)
    print("duplicate submission refused:", not second_result.accepted,
          second_result.reusable_run_id == run_id)
    assert not second_result.accepted and second_result.reusable_run_id == run_id

    export_path = projects.export_project(project.id)
    print("export:", export_path, export_path.stat().st_size)

    # --- phase 3: imported project bundle must be a usable new project
    imported = projects.import_project_bundle(export_path, name="E2E 导入副本")
    imported_runs = catalog.list_runs(project_id=imported.id)
    imported_fields = catalog.scalar(
        "SELECT COUNT(*) FROM field_sets f JOIN runs r ON r.id=f.run_id"
        " WHERE r.project_id=?", (imported.id,))
    print("import:", imported.name, "runs", len(imported_runs),
          "fields", imported_fields)
    assert imported.id != project.id
    assert imported_runs and int(imported_fields or 0) > 0
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

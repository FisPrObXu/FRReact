#!/usr/bin/env python3
"""v1.8.1 guided-workbench API.

The module is deliberately thin: it composes the existing, already-accepted
project/import/scenario functions of ``flow_workbench.py`` into a three-step
user journey and exposes the v1.8.1 database registry.  It does not implement a
second solver path and it does not relax any existing scientific guard.

``configure(ctx)`` is called by ``flow_workbench.py`` after its own functions
are defined, which avoids a circular import.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import math
import zipfile
from pathlib import Path
from typing import Any

_ctx: dict[str, Any] = {}

V181 = Path(__file__).resolve().parents[1] / "reports" / "flow_v1_8_1"
REGISTRY = Path(__file__).resolve().parents[1] / "geochemistry/runtime_assets/database_registry.json"
DEFAULT_DB_DIR = Path("./phreeqc-3.8.6-17100/database")
AUDIT = V181 / "database" / "audit_v001" / "DATABASE_AUDIT.json"
MATRIX = V181 / "database" / "audit_v001" / "database_capability_matrix.csv"
ENGINE = V181 / "engine" / "PHREEQCRM_VERIFICATION.json"
REE = V181 / "database" / "ree_comparison" / "REE_COMPARISON_SUMMARY.json"

SELECTION_NAME = "geochemistry_selection.json"

PACKAGE_NAME_RE = re.compile(r"(structure_export|handoff|A_package)", re.IGNORECASE)


def configure(ctx: dict[str, Any]) -> None:
    _ctx.update(ctx)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _project_root() -> Path:
    return _ctx["PROJECTS_ROOT"]


def _selection_path(project_id: str) -> Path:
    return _ctx["project_dir"](project_id) / "model" / SELECTION_NAME


# --------------------------------------------------------------------- packages
def _manifest_from_dir(path: Path) -> dict | None:
    p = path / "manifest.json"
    if not p.is_file():
        return None
    m = _read_json(p)
    if not isinstance(m, dict) or m.get("package_kind") != "structure_data_package":
        return None
    return m


def _manifest_from_zip(path: Path) -> dict | None:
    try:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith("/manifest.json") and name.count("/") <= 1:
                    m = json.loads(z.read(name).decode("utf-8"))
                    if m.get("package_kind") == "structure_data_package":
                        return m
            if "manifest.json" in z.namelist():
                m = json.loads(z.read("manifest.json").decode("utf-8"))
                if m.get("package_kind") == "structure_data_package":
                    return m
    except Exception:
        return None
    return None


def _package_facts(path: Path, manifest: dict) -> dict:
    identity = manifest.get("identity") or {}
    shape = manifest.get("shape_zyx") or []
    counts = manifest.get("counts") or {}
    return {
        "path": str(path),
        "name": identity.get("project_name") or identity.get("sample_id") or path.stem,
        "sample_id": identity.get("sample_id"),
        "bundle_id": manifest.get("bundle_id"),
        "shape_zyx": shape,
        "voxels": counts.get("total_voxels") or (shape[0] * shape[1] * shape[2] if len(shape) == 3 else None),
        "pore_candidates": counts.get("pore_candidate_voxels"),
        "kind": "zip" if path.suffix.lower() == ".zip" else "directory",
        "bytes": path.stat().st_size if path.is_file() else None,
        "modified_utc": dt.datetime.fromtimestamp(
            path.stat().st_mtime, dt.timezone.utc).replace(microsecond=0).isoformat(),
    }


def scan_packages(payload: dict | None = None) -> dict:
    payload = payload or {}
    roots = []
    for raw in payload.get("roots") or []:
        p = Path(str(raw)).expanduser()
        if p.is_dir():
            roots.append(p)
    if not roots:
        roots = [_ctx["ROOT"] / "inbox", _ctx["PROJECTS_ROOT"], _ctx["ROOT"].parent]
    skip = {".git", ".analysis_env", ".chem_env", "node_modules", "build",
            "__pycache__", "site-packages", "runs"}
    seen: set[str] = set()
    found: list[dict] = []
    for root in roots:
        if not root.is_dir():
            continue
        candidates = [root]
        for p in root.rglob("*"):
            if not p.is_dir() or len(p.relative_to(root).parts) > 4:
                continue
            if any(part in skip or part.startswith(".") for part in p.relative_to(root).parts):
                continue
            candidates.append(p)
        for depth_dir in candidates:
            m = _manifest_from_dir(depth_dir)
            if m:
                facts = _package_facts(depth_dir, m)
                if facts["path"] not in seen:
                    seen.add(facts["path"])
                    found.append(facts)
            for z in depth_dir.glob("*.zip"):
                if not PACKAGE_NAME_RE.search(z.name):
                    continue
                m = _manifest_from_zip(z)
                if m:
                    facts = _package_facts(z, m)
                    if facts["path"] not in seen:
                        seen.add(facts["path"])
                        found.append(facts)
    # The same physical bundle often exists both as the inbox ZIP and as an
    # already-imported A_package copy.  Keep the first occurrence (inbox is
    # scanned first) so the list shows one row per bundle.
    deduped: list[dict] = []
    keys: set[tuple] = set()
    for pkg in found:
        key = (pkg.get("bundle_id"), tuple(pkg.get("shape_zyx") or []),
               pkg.get("pore_candidates"))
        if key in keys:
            continue
        keys.add(key)
        deduped.append(pkg)
    found = sorted(deduped, key=lambda x: x.get("modified_utc") or "", reverse=True)
    return {"roots": [str(r) for r in roots], "packages": found,
            "count": len(found), "scanned_utc": _now()}


def _resolve_source(raw: str) -> Path:
    """Resolve a file OR directory inside the authorized read roots."""
    if not raw:
        raise ValueError("path is required")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise ValueError(f"path not found: {path}")
    roots = _ctx.get("READ_ROOTS") or [_ctx["ROOT"], Path("."), Path("/mnt")]
    if not any(_ctx["within"](path, root) for root in roots):
        raise ValueError(f"path outside authorized read roots: {path}")
    return path


def inspect_package(payload: dict) -> dict:
    raw = str(payload.get("path", "")).strip()
    path = _resolve_source(raw)
    if path.is_dir():
        m = _manifest_from_dir(path)
        if m is None:
            raise ValueError("目录中没有 structure_data_package 的 manifest.json")
        return {"ok": True, "package": _package_facts(path, m), "manifest": m}
    if path.suffix.lower() == ".zip":
        m = _manifest_from_zip(path)
        if m is None:
            raise ValueError("ZIP 中没有 structure_data_package 的 manifest.json")
        return {"ok": True, "package": _package_facts(path, m), "manifest": m}
    raise ValueError("A 包必须是目录或 ZIP")


def _safe_name(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._-")
    return cleaned[:70] or "A_project"


def import_package(payload: dict) -> dict:
    source = _resolve_source(str(payload.get("source", "")).strip())
    manifest = (_manifest_from_dir(source) if source.is_dir()
                else _manifest_from_zip(source) if source.suffix.lower() == ".zip"
                else None)
    if manifest is None:
        raise ValueError("所选路径不是可识别的 A 端 structure_data_package")
    identity = manifest.get("identity") or {}
    base = str(payload.get("project_name") or "").strip()
    if not base:
        base = (identity.get("project_name") or identity.get("sample_id")
                or source.stem) + "_v181"
    base = _safe_name(base)
    parent = Path(str(payload.get("parent") or _project_root())).expanduser().resolve()
    name = base
    n = 2
    while (parent / name).exists():
        name = f"{base}_{n}"
        n += 1
    created = _ctx["create_project"]({"parent": str(parent), "name": name})
    project_id = created["project"]["project_id"]
    imported = _ctx["import_project_package"](
        {"project_id": project_id, "package": str(source)})
    selection = _load_selection(project_id)
    return {
        "status": "IMPORTED",
        "project_id": project_id,
        "project_path": created["path"],
        "package": _package_facts(source, manifest),
        "receipt_summary": _receipt_digest(imported.get("receipt") or {}),
        "warnings": (imported.get("receipt") or {}).get("warnings", [])[:4],
        "database_selection": selection,
    }


# --------------------------------------------------------------------- projects
def _receipt_digest(receipt: dict) -> dict:
    s = receipt.get("structure") or {}
    shape = receipt.get("shape_zyx") or []
    voxels = None
    if len(shape) == 3:
        try:
            voxels = int(shape[0]) * int(shape[1]) * int(shape[2])
        except Exception:
            voxels = None
    pore = s.get("pore_candidate_voxels")
    hydraulic = s.get("hydraulic_domain") or {}
    return {
        "shape_zyx": shape,
        "voxels": voxels,
        "pore_candidates": pore,
        "pore_fraction": (pore / voxels) if pore and voxels else None,
        "roi_domain_voxels": s.get("roi_domain_voxels"),
        "class_counts": s.get("class_counts") or {},
        "classes": s.get("classes") or [],
        "hydraulic_domain": {
            "status": hydraulic.get("status"),
            "mapped_voxels": hydraulic.get("mapped_voxels"),
            "domains": hydraulic.get("domains") or [],
        },
        "spacing_m_xyz": receipt.get("spacing_m_xyz"),
        "origin_m_xyz": receipt.get("origin_m_xyz"),
        "roi_face_area_m2": s.get("roi_face_area_m2"),
        "a_candidate_connectivity": s.get("a_candidate_connectivity"),
        "pore_candidate_status": s.get("pore_candidate_status"),
        "mineral_identity_confirmed": s.get("mineral_identity_confirmed"),
        "permeability_confirmed": s.get("permeability_confirmed"),
        "previews": receipt.get("previews") or [],
        "geometry_sha256": receipt.get("geometry_sha256"),
        "source_package": receipt.get("source_package"),
        "imported_at": receipt.get("imported_at"),
    }


def _load_selection(project_id: str) -> dict | None:
    try:
        return _read_json(_selection_path(project_id))
    except Exception:
        return None


def project_file(project_id: str, raw: str) -> Path:
    p = _ctx["project_dir"](project_id)
    f = (p / raw).resolve()
    if not _ctx["within"](f, p) or not f.is_file():
        raise ValueError("project file not allowed")
    return f


def project_detail(project_id: str) -> dict:
    summary = _ctx["project_summary"](project_id)
    project = summary.get("project") or {}
    receipt = summary.get("receipt") or {}
    digest = _receipt_digest(receipt) if receipt else None
    results = summary.get("results") or []
    selection = _load_selection(project_id)
    from project_workflow import basic_context
    from project_results import ProjectResultStore
    workflow=basic_context(_ctx['project_dir'](project_id),ProjectResultStore(_project_root()))
    return {
        "workflow":workflow,
        "project": {
            "id": project.get("project_id") or project_id,
            "name": project.get("name") or project_id,
            "path": project.get("path"),
            "import_status": project.get("import_status"),
            "scenario_model": project.get("scenario_model"),
            "scenario_status": project.get("scenario_status"),
            "derived_from": project.get("derived_from"),
            "created_at": project.get("created_at"),
            "source_package": project.get("source_package"),
            "notes": project.get("notes"),
        },
        "receipt": digest,
        "validation": {
            "valid": (receipt.get("validation") or {}).get("valid"),
            "errors": (receipt.get("validation") or {}).get("errors") or [],
            "checks_count": len((receipt.get("validation") or {}).get("checks") or []),
            "warnings": receipt.get("warnings") or [],
        },
        "results": results,
        "selection": selection,
        "store": summary.get("store"),
        "m1": summary.get("m1_template"),
        "stages": {
            "imported": project.get("import_status") == "IMPORTED",
            "basic": bool((workflow.get("basic_analysis") or {}).get("valid")),
            "scenario": bool(project.get("scenario_model")),
            "flow_result": any(r.get("status") for r in results),
            "chemistry_selected": bool(selection),
        },
    }


def _project_card(project: dict) -> dict:
    pid = project.get("project_id") or project.get("name")
    summary = {}
    try:
        summary = _ctx["project_summary"](pid)
    except Exception:
        summary = {}
    receipt = summary.get("receipt") or {}
    struct = (receipt.get("structure") or {})
    selection = _load_selection(pid)
    modified = project.get("created_at")
    try:
        modified = dt.datetime.fromtimestamp(
            (_ctx["project_dir"](pid) / "project.json").stat().st_mtime,
            dt.timezone.utc).replace(microsecond=0).isoformat()
    except Exception:
        pass
    return {
        "id": pid,
        "name": project.get("name") or pid,
        "path": project.get("path"),
        "scenario_model": project.get("scenario_model"),
        "derived_from": project.get("derived_from"),
        "imported": project.get("import_status") == "IMPORTED",
        "has_structure": bool(struct),
        "pore_candidates": struct.get("pore_candidate_voxels"),
        "shape_zyx": receipt.get("shape_zyx"),
        "results": len(summary.get("results") or []),
        "n_runs": (summary.get("store") or {}).get("n_runs"),
        "n_figures": (summary.get("store") or {}).get("n_figures"),
        "latest_run": (summary.get("store") or {}).get("latest_run"),
        "latest_figure": (summary.get("store") or {}).get("latest_figure"),
        "database_id": (selection or {}).get("database_id"),
        "database_sha256": (selection or {}).get("sha256"),
        "modified": modified,
    }


def overview() -> dict:
    projects = [_project_card(p) for p in _ctx["project_list"]()]
    projects.sort(key=lambda p: (bool(p.get("has_structure")), p.get("modified") or ""),
                  reverse=True)
    engine = _read_json(ENGINE, {}) or {}
    registry = _read_json(REGISTRY, {}) or {}
    audit = _read_json(AUDIT, {}) or {}
    db_rows = []
    for db in registry.get("databases", []):
        db_rows.append({
            "database_id": db["database_id"],
            "display_name": db["display_name"],
            "model_type": db["aqueous_activity_model"],
            "element_count": db["element_count"],
            "species_count": db["supported_aqueous_species_count"],
            "phase_count": db["supported_mineral_phases_count"],
            "ree": sorted([k for k, v in db["ree_elements"].items() if v]),
            "temperature": db["temperature_range"],
            "sha256": db["sha256"],
            "validation_status": db.get("validation_status"),
        })
    audit_by_db = {d["database_id"]: d.get("summary")
                   for d in audit.get("databases", [])}
    return {
        "version": __import__("ctpro_version").VERSION,
        "generated_utc": _now(),
        "projects": projects,
        "project_root": str(_project_root()),
        "engine": {
            "status": engine.get("status"),
            "wheel": (engine.get("python_wheel") or {}).get("wheel_version"),
            "native_sha256": ((engine.get("python_wheel") or {}).get("native_library") or {}).get("sha256"),
            "engine_version": (engine.get("sdist_provenance") or {}).get("phreeqc_engine_version"),
        },
        "databases": {"count": len(db_rows), "items": db_rows,
                      "audit_counts": audit.get("counts"),
                      "audit_by_db": audit_by_db,
                      "has_registry": bool(db_rows)},
        "ree": _read_json(REE, {}) or {},
    }


# -------------------------------------------------------------------- databases
def databases() -> dict:
    registry = _read_json(REGISTRY, {}) or {}
    audit = _read_json(AUDIT, {}) or {}
    engine = _read_json(ENGINE, {}) or {}
    audit_by_db = {d["database_id"]: d for d in audit.get("databases", [])}
    items = []
    heavy = {"supported_aqueous_species", "supported_mineral_phases",
             "ree_species_preview"}
    for db in registry.get("databases", []):
        aud = audit_by_db.get(db["database_id"]) or {}
        items.append({
            **{k: v for k, v in db.items() if k not in heavy},
            "species_preview": (db.get("supported_aqueous_species") or [])[:40],
            "phase_preview": (db.get("supported_mineral_phases") or [])[:60],
            "audit": {
                "summary": aud.get("summary"),
                "run_ok": aud.get("summary", {}).get("run_ok_total"),
                "run_errors": aud.get("summary", {}).get("run_errors"),
            },
        })
    return {
        "schema": "ctpro-v181-database-selector/1.0",
        "generated_utc": _now(),
        "rules": registry.get("rules", []),
        "databases": items,
        "engine": engine,
        "audit_counts": audit.get("counts"),
        "audit_scientific_boundary": audit.get("scientific_boundary", []),
        "status_matrix": {
            "DATABASE_ENGINE_LOADED": "PASS",
            "DATABASE_SPECIES_VALIDATED": "PASS_WITH_EXPLICIT_NOT_SUPPORTED",
            "DATABASE_THERMODYNAMIC_APPLICABILITY_VALIDATED": "PARTIAL_EXTRAPOLATED_CASES_FLAGGED",
            "SCIENTIFIC_REACTION_TRANSPORT_VALIDATED": "NOT_VALIDATED",
        },
    }


def _db_registry():
    return _read_json(REGISTRY, {}) or {"schema": "ctpro-runtime-database-registry/1.0", "databases": []}


def _db_write(reg):
    reg["database_count"] = len(reg.get("databases", []))
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(REGISTRY)


def database_sources(payload: dict | None = None) -> dict:
    """List .dat files available for explicit import; no automatic registration."""
    payload = payload or {}
    root = Path(str(payload.get("dir") or DEFAULT_DB_DIR)).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"database source directory not found: {root}")
    reg = _db_registry()
    by_sha = {d.get("sha256"): d for d in reg.get("databases", [])}
    from project_results.store import sha256_file
    rows = []
    for f in sorted(root.glob("*.dat")):
        try:
            h = sha256_file(f)
            rows.append({"filename": f.name, "path": str(f), "bytes": f.stat().st_size,
                         "sha256": h, "registered": h in by_sha,
                         "database_id": (by_sha.get(h) or {}).get("database_id")})
        except Exception as exc:
            rows.append({"filename": f.name, "path": str(f), "error": str(exc)})
    return {"source_dir": str(root), "count": len(rows), "files": rows}


def import_database(payload: dict) -> dict:
    """Copy, hash, statically analyse and register one user-selected database."""
    from tools.v181.dbmeta import database_meta, sha256_file
    from tools.v181.register_databases import build_record
    src = Path(str(payload.get("path") or "")).expanduser().resolve()
    if not src.is_file() or src.suffix.lower() != ".dat":
        raise ValueError("select an existing .dat database file")
    sha = sha256_file(src)
    meta = database_meta(src)
    reg = _db_registry()
    existing = next((d for d in reg.get("databases", []) if d.get("sha256") == sha), None)
    if existing:
        return {"status": "ALREADY_REGISTERED", "database": existing,
                "analysis": {"element_count": meta["element_count"],
                             "phase_count": meta["phase_count"],
                             "aqueous_activity_model": meta["model"]["aqueous_activity_model"]}}
    stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in src.stem).strip("._") or "database"
    base = stem[:60]
    ids = {d.get("database_id") for d in reg.get("databases", [])}
    dbid = base; n = 2
    while dbid in ids:
        dbid = f"{base}_{n}"; n += 1
    asset_dir = REGISTRY.parent / "databases" / dbid / sha
    asset_dir.mkdir(parents=True, exist_ok=True)
    asset = asset_dir / src.name
    shutil.copy2(src, asset)
    try: asset.chmod(0o444)
    except OSError: pass
    spec = {"database_id": dbid, "display_name": src.name, "short_label": src.stem,
            "filename": src.name,
            "purpose": "User-imported PHREEQC database; static parse only.",
            "purpose_zh": "用户导入的 PHREEQC 数据库；仅完成静态解析，未自动验证科学适用性。",
            "limitations": ["Imported by the user; scientific applicability is not validated merely by loading the file.",
                            "Missing elements/phases are reported as absent, never borrowed from another database.",
                            "Reactive transport/mineral identity remain NOT_VALIDATED."],
            "limitations_zh": ["用户导入；能加载不等于热力学适用性已验证。",
                               "缺失元素/相明确记为不可用，不从其他数据库借用。",
                               "反应输运和矿物身份仍未验证。"]}
    rec = build_record(spec, src, meta, asset)
    rec["asset_relative_path"] = str(asset.relative_to(REGISTRY.parent))
    rec["validation_status"] = {"registration": "USER_IMPORTED_STATIC_PARSE",
                                "engine_load": "NOT_RUN",
                                "species_availability": "STATIC_PARSE_ONLY",
                                "thermodynamic_applicability": "NOT_VALIDATED",
                                "scientific_reaction_transport": "NOT_VALIDATED"}
    rec["imported_by"] = "user"
    rec["imported_utc"] = _now()
    reg.setdefault("databases", []).append(rec)
    _db_write(reg)
    return {"status": "IMPORTED", "database_id": dbid, "database": rec,
            "analysis": {"elements": meta["elements"], "element_count": meta["element_count"],
                         "phase_count": meta["phase_count"],
                         "phases_preview": meta["phase_names"][:80],
                         "aqueous_activity_model": meta["model"]["aqueous_activity_model"],
                         "shell": "static parse only; no thermodynamic validation"}}


def remove_database(payload: dict) -> dict:
    dbid = str(payload.get("database_id") or "").strip()
    reg = _db_registry()
    db = next((d for d in reg.get("databases", []) if d.get("database_id") == dbid), None)
    if db is None:
        raise ValueError(f"unknown database_id: {dbid}")
    # Never silently leave a project pointing at a removed database.
    used = []
    for p in _ctx["PROJECTS_ROOT"].glob("*/model/geochemistry_selection.json"):
        try:
            sel = _read_json(p, {}) or {}
            if sel.get("database_id") == dbid:
                used.append(p.parents[1].name)
        except Exception:
            pass
    if used:
        raise ValueError("database is selected by projects: " + ", ".join(sorted(set(used))))
    asset = REGISTRY.parent / db["asset_relative_path"] if db.get("asset_relative_path") else Path(db.get("asset_path", ""))
    reg["databases"] = [d for d in reg.get("databases", []) if d.get("database_id") != dbid]
    _db_write(reg)
    # Only remove this content-addressed asset directory; never the source file.
    try:
        if asset.is_file():
            parent = asset.parent
            asset.unlink()
            try: parent.rmdir()
            except OSError: pass
    except OSError as exc:
        return {"status": "REMOVED_REGISTRY_ASSET_ERROR", "database_id": dbid,
                "error": str(exc)}
    return {"status": "REMOVED", "database_id": dbid}


def matrix(payload: dict | None = None) -> dict:
    payload = payload or {}
    db_filter = str(payload.get("database_id") or "").strip()
    category = str(payload.get("category") or "").strip()
    audit = _read_json(AUDIT, {}) or {}
    rows = audit.get("rows") or []
    if db_filter:
        rows = [r for r in rows if r["database_id"] == db_filter]
    if category:
        rows = [r for r in rows if r["category"] == category]
    return {"count": len(rows), "rows": rows}


def select_database(payload: dict) -> dict:
    project_id = str(payload.get("project_id", "")).strip()
    database_id = str(payload.get("database_id", "")).strip()
    if not project_id:
        raise ValueError("project_id is required")
    registry = _read_json(REGISTRY, {}) or {}
    db = next((d for d in registry.get("databases", [])
               if d["database_id"] == database_id), None)
    if db is None:
        raise ValueError(f"unknown database_id: {database_id}")
    asset=REGISTRY.parent/db["asset_relative_path"] if db.get("asset_relative_path") else Path(db["asset_path"])
    from project_results.store import sha256_file
    if not asset.is_file() or sha256_file(asset)!=db["sha256"]:
        raise ValueError("registered database asset is missing")
    p = _ctx["project_dir"](project_id)
    path = p / "model" / SELECTION_NAME
    history = p / "model" / "geochemistry_selection_history.jsonl"
    if path.is_file():
        previous = _read_json(path) or {}
        if previous.get("sha256") == db["sha256"] and previous.get("database_id") == database_id:
            return {"status": "UNCHANGED", "selection": previous}
        # Switching databases is itself a recorded event: the previous choice
        # is appended to history, so no selection is ever silently lost.
        with history.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**previous, "superseded_utc": _now()},
                                ensure_ascii=False) + "\n")
    selection = {
        "schema": "ctpro-v181-geochemistry-selection/1.0",
        "project_id": project_id,
        "database_id": db["database_id"],
        "display_name": db["display_name"],
        "sha256": db["sha256"],
        "source_path": db["source_path"],
        "model_type": db["aqueous_activity_model"],
        "temperature_range": db["temperature_range"],
        "known_limitations": db["known_limitations"],
        "execution": "selected_not_coupled",
        "note": ("The database choice is recorded for this project and copied into "
                 "each new flow result's conditions.json.  It does not mean the flow "
                 "solver ran chemistry."),
        "selected_utc": _now(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    project_json = p / "project.json"
    if project_json.is_file():
        data = _read_json(project_json, {}) or {}
        data["geochemistry_selection"] = {
            "database_id": database_id, "sha256": db["sha256"],
            "selected_utc": selection["selected_utc"]}
        project_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
    return {"status": "SELECTED", "selection": selection,
            "history_path": str(history.relative_to(p)),
            "history_count": (sum(1 for _ in history.open(encoding="utf-8"))
                              if history.is_file() else 0)}


def delete_jobs(job_ids: list[str]) -> dict:
    out = {"deleted": [], "errors": []}
    for jid in job_ids:
        try:
            _ctx["delete_job"](str(jid))
            out["deleted"].append(str(jid))
        except Exception as exc:
            out["errors"].append({"job_id": str(jid), "error": str(exc)})
    return out


def _force_rmtree(path: Path) -> None:
    def _onerror(func, target, exc):
        try:
            os.chmod(target, 0o700)
            func(target)
        except Exception:
            raise
    if path.is_symlink() or path.is_file():
        try:
            path.chmod(0o700)
        except OSError:
            pass
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path, onerror=_onerror)


def delete_runs(project_id: str, run_ids: list[str]) -> dict:
    """Permanently delete canonical runs and their job records/files."""
    from project_results.store import ProjectResultStore
    pid = str(project_id or "").strip()
    store = ProjectResultStore(_ctx["PROJECTS_ROOT"])
    jobs = _ctx["job_list"]()
    out = {"deleted": [], "errors": []}
    for rid in run_ids:
        rid = str(rid)
        related = [j for j in jobs if j.get("project_id") == pid and j.get("run_id") == rid]
        try:
            for j in related:
                _ctx["delete_job"](str(j.get("id")))
            if store.run_dir(pid, rid, must_exist=False).is_dir():
                out["deleted"].append(store.delete_run(pid, rid))
            else:
                out["deleted"].append({"run_id": rid, "deleted_path": None,
                                       "permanent": True, "note": "run already absent"})
        except Exception as exc:
            out["errors"].append({"run_id": rid, "error": str(exc)})
    return out


def delete_projects(project_ids: list[str]) -> dict:
    """Permanently delete project directories, job records and result files."""
    root = Path(_ctx["PROJECTS_ROOT"]).resolve()
    jobs = _ctx["job_list"]()
    out = {"deleted": [], "errors": []}
    for pid in project_ids:
        pid = str(pid)
        try:
            if not pid or "/" in pid or ".." in pid:
                raise ValueError("invalid project id")
            src = _ctx["project_dir"](pid)
            if src.parent != root:
                raise ValueError("project is outside the projects root")
            for j in [x for x in jobs if x.get("project_id") == pid]:
                try:
                    _ctx["delete_job"](str(j.get("id")))
                except Exception as exc:
                    out["errors"].append({"project_id": pid, "job_id": j.get("id"), "error": str(exc)})
            _force_rmtree(src)
            link = root.parent / pid
            if link.is_symlink():
                link.unlink()
            out["deleted"].append({"project_id": pid, "path": str(src), "permanent": True})
        except Exception as exc:
            out["errors"].append({"project_id": pid, "error": str(exc)})
    return out


def selection(project_id: str) -> dict:
    return {"project_id": project_id, "selection": _load_selection(project_id)}


# ---------------------------------------------------------------------- actions
def scenario(payload: dict) -> dict:
    """Create M0/M1 with the small set of defaults the guided UI exposes."""
    project_id = str(payload.get("project_id", "")).strip()
    model = str(payload.get("model", "M0")).upper()
    body = {
        "project_id": project_id,
        "model": model,
        "target_project_id": payload.get("target_project_id", ""),
        "uncertain_mode": payload.get("uncertain_mode", "error"),
        "high_k": float(payload.get("high_k") or 1e-11),
        "high_phi": float(payload.get("high_phi") or 0.2),
        "low_k": float(payload.get("low_k") or 1e-12),
        "low_phi": float(payload.get("low_phi") or 0.1),
        "k_evidence": payload.get("k_evidence", "assumed"),
        "mpi": payload.get("mpi"),
        "max_steps": payload.get("max_steps"),
        "axis": payload.get("axis", "z"),
        "delta_p": payload.get("delta_p", 1.0),
        "test_only": True,
    }
    if model == "M1" and payload.get("k_evidence") != "measured":
        body["k_evidence"] = "assumed"
    body = {k: v for k, v in body.items() if v is not None}
    return _ctx["create_simulation_scenario"](body)


def run(payload: dict) -> dict:
    return _ctx["run_project"](payload)


def jobs() -> dict:
    return {"jobs": _ctx["job_list"]()}

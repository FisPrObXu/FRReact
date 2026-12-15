#!/usr/bin/env python3
"""CTPro v1.3 Flow Simulator workbench.

A dependency-free local web GUI and job queue around the existing
``ctpro_rock3d`` OpenLB solver.  It deliberately does not implement LBM in
Python and does not claim unimplemented multiphase/anisotropic/reactive models.

Launch:
    python3 gui/flow_workbench.py --port 8765
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import mimetypes
import numpy as np
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from vti import array_slice, parse_vti, raw_labels_to_vti
from structure_package import (build_flow_labels, build_flow_labels_from_hydraulic,
                               derive_raw_geometry, find_manifest, validate_structure_package)
import analysis_v15 as analysis15

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ctpro_version import VERSION, SOLVER_RELATIVE
GUI_ROOT = Path(__file__).resolve().parent
STATIC = GUI_ROOT / "static"
V162_ROOT = ROOT / "reports" / "flow_v1_6_2"
V162_PROJECTS = V162_ROOT / "projects"
V17_ROOT = ROOT / "reports" / "flow_v1_7"
V17_CHEM_PROJECT = V17_ROOT / "projects" / "55R_v17_chemistry"
V18_ROOT = ROOT / "reports" / "flow_v1_8"
V18_M0_DEFAULT = V18_ROOT / "m0_flow" / "m0_64_attempt_002_v006"
ANALYSIS_PY = ROOT / ".analysis_env" / "venv" / "bin" / "python"
CHEM_PY = ROOT / ".chem_env" / "venv" / "bin" / "python"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
try:
    from v162 import project_manager as v162_projects_mod
except Exception:  # GUI must still start and report the missing module
    v162_projects_mod = None
try:
    import v18_routes as v18_routes_mod
except Exception:  # GUI must still start and report the missing module
    v18_routes_mod = None
try:
    import v181_routes as v181_routes_mod
except Exception:  # GUI must still start and report the missing module
    v181_routes_mod = None
try:
    import v182_routes as v182_routes_mod
except Exception:  # GUI must still start and report the missing module
    v182_routes_mod = None
try:
    import sem_routes as sem_routes_mod
except Exception:  # SEM optional; keep the rest of the workbench operational
    sem_routes_mod = None
V162_JOBS: dict[str, dict] = {}
V162_JOBS_LOCK = threading.RLock()
V17_JOBS: dict[str, dict] = {}
V17_JOBS_LOCK = threading.RLock()
try:
    from project_results import ProjectResultStore
except Exception:  # GUI still starts if the store is unavailable
    ProjectResultStore = None  # type: ignore
V18_JOBS: dict[str, dict] = {}
V18_JOBS_LOCK = threading.RLock()
from solver_build_identity import build_identity, select_solver
SOLVER = select_solver(ROOT, SOLVER_RELATIVE)
CONFIG_DIR = ROOT.parent / "var" / "state" / "legacy_workbench"
USER_SETTINGS = CONFIG_DIR / "user_settings.json"
JOBS_FILE = ROOT / "runs" / "gui" / "jobs.json"
RUNS = ROOT / "runs" / "gui"
JOB_STORE_VERSION = None
BENCH_OUT = ROOT / "tests" / "benchmarks" / "flow_v1_1" / "outputs"
PROJECTS_ROOT = ROOT.parent / 'research' / 'projects'
TMP = ROOT / ".tmp" / "gui"
GEOCHEM = ROOT / "geochemistry" / "geochemistry_schema.json"
GEOCHEM_V13 = ROOT / "geochemistry" / "geochemistry_interface_v1_3.json"
DOCS = ROOT / "docs"
READ_ROOTS = [ROOT, Path("/mnt")] + [
    Path(p).expanduser() for p in
    __import__("os").environ.get("FRLBM_READ_ROOTS", "").split(__import__("os").pathsep)
    if p.strip()
]
PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
sys.path.insert(0, str(ROOT / "tools"))
try:
    import figures_v16.generate_all as figures_v16
    from figures_v16.data_loader import FigureData as V16FigureData
    from figures_v16.matrix import build_matrix as v16_build_matrix
except Exception:  # pragma: no cover - GUI can report the import failure
    figures_v16 = None
    V16FigureData = None
    v16_build_matrix = None

JOBS: dict[str, dict] = {}
JOB_ORDER: list[str] = []
JOB_LOCK = threading.RLock()
WORK_QUEUE: "queue.Queue[str]" = queue.Queue()
WORKER_STARTED = False
ACTIVE_PROCESSES: dict[str, subprocess.Popen] = {}
DEFAULT_SETTINGS = {"schema_version": "ctpro-user-settings/1.0",
                     "preferred_mpi_ranks": 30,
                     "mpi_policy": "require_available_slots_no_oversubscribe"}

# Reuse the already validated legacy runner's source-hash definition.  The
# material queue extends run_batch.py's solver; it does not fork the solver
# signature or the existing synthetic framework.
sys.path.insert(0, str(ROOT))
try:
    import run_batch as legacy_runner
except Exception:  # pragma: no cover - GUI can still report the import failure
    legacy_runner = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_user_settings() -> dict:
    data = dict(DEFAULT_SETTINGS)
    if USER_SETTINGS.is_file():
        try:
            raw = json.loads(USER_SETTINGS.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data.update(raw)
        except Exception:
            pass
    try:
        data["preferred_mpi_ranks"] = int(data.get("preferred_mpi_ranks", 30))
    except Exception:
        data["preferred_mpi_ranks"] = 30
    if not (1 <= data["preferred_mpi_ranks"] <= 64):
        data["preferred_mpi_ranks"] = 30
    return data


def preferred_mpi_ranks() -> int:
    return int(load_user_settings()["preferred_mpi_ranks"])


def save_user_settings(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("settings must be an object")
    mpi = int(payload.get("preferred_mpi_ranks", preferred_mpi_ranks()))
    if not (1 <= mpi <= 64):
        raise ValueError("preferred_mpi_ranks must be between 1 and 64")
    data = load_user_settings()
    data.update(payload)
    data["schema_version"] = "ctpro-user-settings/1.0"
    data["preferred_mpi_ranks"] = mpi
    data["updated_at"] = now()
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    USER_SETTINGS.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"status": "saved", "path": str(USER_SETTINGS), "settings": data}


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "UNKNOWN"


def _mem_available_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def system_resources() -> dict:
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    mpirun = shutil.which("mpirun")
    mpi_version = None
    if mpirun:
        try:
            p = subprocess.run([mpirun, "--version"], capture_output=True, text=True, timeout=10)
            mpi_version = (p.stdout or p.stderr).splitlines()[0] if (p.stdout or p.stderr) else None
        except Exception:
            mpi_version = None
    try:
        disk = shutil.disk_usage(PROJECTS_ROOT if PROJECTS_ROOT.exists() else ROOT)
    except Exception:
        disk = None
    return {
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "affinity_cpus": len(affinity),
        "affinity_list": affinity,
        "mpi_available": bool(mpirun),
        "mpirun": mpirun,
        "mpi_version": mpi_version,
        "mem_available_bytes": _mem_available_bytes(),
        "disk_free_bytes": disk.free if disk else None,
        "preferred_mpi_ranks": preferred_mpi_ranks(),
        "oversubscribe_allowed": False,
    }


def validate_mpi_request(mpi: int) -> dict:
    if mpi < 1:
        raise ValueError("MPI ranks must be at least 1")
    res = system_resources()
    capacity = int(res.get("affinity_cpus") or res.get("cpu_count") or 1)
    if mpi > capacity:
        raise ValueError(
            f"MPI={mpi} exceeds the {capacity} CPUs available to this WSL process; "
            "reduce the rank count or change the WSL/CPU affinity explicitly; "
            "CTPro will not silently oversubscribe or reduce to 1")
    if mpi > 1 and not res.get("mpi_available"):
        raise ValueError("mpirun is not available; MPI>1 cannot be started")
    return res


def _mpi_preflight(mpi: int) -> dict:
    """Launch only hostname ranks, never the solver, to verify slots/binding."""
    if mpi <= 1:
        return {"ranks": 1, "verified": True, "mode": "direct_solver"}
    res = validate_mpi_request(mpi)
    cmd = ["mpirun", "-np", str(mpi), "--map-by", "core", "--bind-to", "core", "hostname"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise ValueError((p.stderr or p.stdout or "MPI hostname preflight failed").strip()[:500])
    lines = [x.strip() for x in p.stdout.splitlines() if x.strip()]
    if len(lines) < mpi:
        raise ValueError(f"MPI preflight returned {len(lines)} hosts for requested {mpi} ranks")
    return {"ranks": mpi, "verified": True, "mode": "mpirun_map_by_core",
            "available_cpus": res.get("affinity_cpus"), "bindings": lines[:mpi]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def solver_hash() -> str:
    if legacy_runner is not None:
        return legacy_runner.solver_hash()
    parts = []
    for name in ("ctpro_rock3d.cpp", "Makefile", "ctpro_vti_probe.cpp"):
        p = ROOT / "source" / name
        if p.is_file():
            parts.append(f"{name}:{sha256(p)}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def infer_case_kind(src: Path) -> str:
    parts = {p.lower() for p in src.parts}
    if "tests" in parts or "contracts" in parts or "synthetic" in parts:
        return "synthetic"
    if "inbox" in parts:
        return "real_CT"
    return "not_classified"


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def read_path(raw: str, must_exist: bool = True) -> Path:
    p = Path(raw).expanduser().resolve()
    if must_exist and not p.is_file():
        raise ValueError(f"file not found: {p}")
    if not any(within(p, root) for root in READ_ROOTS):
        raise ValueError(f"path outside authorized read roots: {p}")
    return p


def project_dir(project_id: str) -> Path:
    if not PROJECT_NAME_RE.fullmatch(project_id or ""):
        raise ValueError("invalid project id")
    p = (PROJECTS_ROOT / project_id).resolve()
    if not within(p, PROJECTS_ROOT) or not (p / "project.json").is_file():
        raise ValueError(f"project not found: {project_id}")
    return p


def project_summary(project_id: str) -> dict:
    p = project_dir(project_id)
    project = json.loads((p / "project.json").read_text(encoding="utf-8"))
    receipt_path = p / "input" / "import_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else None
    draft_path = p / "model" / "flow_assignment.draft.json"
    active_path = p / "model" / "flow_assignment.json"
    draft = json.loads(draft_path.read_text(encoding="utf-8")) if draft_path.is_file() else None
    active = json.loads(active_path.read_text(encoding="utf-8")) if active_path.is_file() else None
    results = []
    if (p / "results").is_dir():
        for summary in sorted((p / "results").rglob("summary.json")):
            try:
                d = json.loads(summary.read_text(encoding="utf-8"))
            except Exception:
                continue
            run_ref = str(summary.parent.relative_to(ROOT)) if within(summary.parent, ROOT) else str(summary.parent)
            context = {}
            ctx_path = summary.parent / "conditions.json"
            if ctx_path.is_file():
                try:
                    context = json.loads(ctx_path.read_text(encoding="utf-8"))
                except Exception:
                    context = {}
            results.append({"run": run_ref, "case_id": d.get("case_id"),
                            "status": d.get("status"), "k_app_segment_m2": d.get("k_app_segment_m2"),
                            "k_app_roi_m2": d.get("k_app_roi_m2"),
                            "A_effective_m2": d.get("A_effective_m2"),
                            "A_effective_source": d.get("A_effective_source"),
                            "Qmean_m3_s": d.get("Qmean_m3_s"),
                            "case_kind": context.get("case_kind", "not_classified")})
    store_info = None
    if ProjectResultStore is not None:
        try:
            store_info = ProjectResultStore(PROJECTS_ROOT).project_summary(project_id)
        except Exception as exc:  # missing results directory is not fatal
            store_info = {"error": f"{type(exc).__name__}: {exc}"}
    return {"project": project, "receipt": receipt, "draft": draft,
            "active": active, "results": results,
            "m1_template": _m1_summary(p, receipt, active),
            "store": store_info}


def _m1_summary(project: Path, receipt: dict, active: dict | None) -> dict:
    path = _m1_template_path(project)
    if not path.is_file():
        return {"status": "NOT_CREATED", "path": "model/M1_scenario.template.json",
                "execution_allowed": False}
    try:
        template = json.loads(path.read_text(encoding="utf-8"))
        v = _m1_validation(template, project, receipt, active)
        return {"status": template.get("status"), "review_status": v["status"],
                "execution_allowed": v["execution_allowed"],
                "runner_available": v.get("runner_available"),
                "ready_to_submit": v.get("ready_to_submit"),
                "path": str(path.relative_to(project)),
                "sha256": sha256(path),
                "blocked_reasons": v["blocked_reasons"],
                "warnings": v["warnings"]}
    except Exception as exc:
        return {"status": "INVALID", "path": str(path.relative_to(project)), "error": str(exc),
                "execution_allowed": False}


def create_project(payload: dict) -> dict:
    parent_raw = str(payload.get("parent", PROJECTS_ROOT)).strip()
    parent = Path(parent_raw).expanduser().resolve()
    if not any(within(parent, root) for root in READ_ROOTS):
        raise ValueError(f"project parent outside authorized roots: {parent}")
    if within(parent, ROOT):
        raise ValueError("project parent must be outside the ctpro_flow software/synthetic tree")
    name = str(payload.get("name", "")).strip()
    if not PROJECT_NAME_RE.fullmatch(name):
        raise ValueError("project name must be 1-80 chars: letters, digits, dot, underscore, hyphen")
    target = (parent / name).resolve()
    if not within(target, parent):
        raise ValueError("invalid project target")
    if target.exists():
        raise ValueError(f"project directory already exists: {target}")
    target.mkdir(parents=True, exist_ok=False)
    for sub in ("input", "model", "results"):
        (target / sub).mkdir()
    project = {
        "schema_version": "ctpro-simulation-project/1.0",
        "project_id": name,
        "name": name,
        "parent": str(parent),
        "path": str(target),
        "created_at": now(),
        "import_status": "EMPTY",
        "assignment_status": "EMPTY",
        "notes": "Simulation project kept outside ctpro_flow source/tests; A package is copied read-only.",
    }
    (target / "project.json").write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")
    return {"project": project, "path": str(target)}


def _relative_candidates(root: Path, names: tuple[str, ...]) -> list[Path]:
    hits = []
    for name in names:
        for p in root.rglob(name):
            if p.is_file():
                hits.append(p)
    return sorted(set(hits), key=lambda p: (len(p.relative_to(root).parts), str(p)))


def _copy_package_file(src: Path, package_root: Path, project: Path, copied: list[dict]) -> Path:
    rel = src.relative_to(package_root)
    dest = project / "input" / "A_package" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    copied.append({"source": str(src), "relative": rel.as_posix(),
                   "bytes": dest.stat().st_size, "sha256": sha256(dest)})
    return dest


def _safe_extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(zip_path) as zf:
        if zf.testzip() is not None:
            raise ValueError("package ZIP CRC failure")
        for name in zf.namelist():
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unsafe ZIP path: {name}")
            target = (dest / rel).resolve()
            if not within(target, dest):
                raise ValueError(f"ZIP escape: {name}")
        zf.extractall(dest)


def _shape_from_metadata(meta: dict) -> list[int] | None:
    for key in ("shape_zyx", "shape_ZYX", "shape"):
        value = meta.get(key)
        if isinstance(value, list) and len(value) == 3:
            return [int(v) for v in value]
    return None


def _read_json_if(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _resource_budget(audit: dict, project: Path) -> dict:
    """Estimate B-side import/solve scale without imposing a voxel hard limit."""
    shape = [int(v) for v in audit.get("shape_zyx", [])]
    total = shape[0] * shape[1] * shape[2] if len(shape) == 3 else None
    raw_bytes = sum(int(a.get("bytes", 0)) for a in (audit.get("arrays") or {}).values())
    vti_bytes = int((audit.get("geometry") or {}).get("bytes", 0))
    available_gib = None
    try:
        mem = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in mem.splitlines():
            if line.startswith("MemAvailable:"):
                available_gib = int(line.split()[1]) / (1024 * 1024)
                break
    except OSError:
        pass
    disk_free_gib = None
    try:
        disk_free_gib = shutil.disk_usage(PROJECTS_ROOT).free / (1024 ** 3)
    except OSError:
        pass
    # Conservative import estimate only; the solver's actual peak depends on
    # OpenLB fields, MPI ranks and output shards.
    estimated_lbm_gib = (total * 19 * 8 * 2 / (1024 ** 3)) if total else None
    warning = []
    if available_gib is not None and estimated_lbm_gib is not None and estimated_lbm_gib > 0.75 * available_gib:
        warning.append("estimated LBM storage exceeds 75% of currently available RAM; review MPI/output budget before solving")
    if disk_free_gib is not None and disk_free_gib < 2.0 * ((raw_bytes + vti_bytes) / (1024 ** 3)):
        warning.append("free project disk is less than twice the package raw+VTI size")
    return {
        "shape_zyx": shape,
        "total_voxels": total,
        "raw_array_bytes": raw_bytes,
        "geometry_vti_bytes": vti_bytes,
        "package_import_bytes_estimate": raw_bytes + vti_bytes,
        "available_ram_gib_at_import": available_gib,
        "project_disk_free_gib_at_import": disk_free_gib,
        "estimated_lbm_storage_gib_conservative": estimated_lbm_gib,
        "roi_resampled_or_shrunk": False,
        "fixed_voxel_hard_limit": False,
        "status": "REVIEW_SOLVER_BUDGET" if warning else "WITHIN_IMPORT_ESTIMATE",
        "warnings": warning,
        "note": "This is a resource estimate, not a convergence or memory guarantee; no ROI reduction is applied.",
    }


def _import_structure_project(project: Path, src: Path, import_root: Path,
                              package_root: Path) -> dict:
    """Import and audit an A structure-only package without inventing flow data."""
    derived_geometry = None
    try:
        if not (package_root / "geometry.vti").exists():
            derived_geometry = project / "model" / "geometry_from_a_raw.vti"
            derive_raw_geometry(package_root,derived_geometry)
        audit = validate_structure_package(package_root,derived_geometry=derived_geometry)
    except Exception:
        shutil.rmtree(import_root, ignore_errors=True)
        raise
    if not audit["valid"]:
        shutil.rmtree(import_root, ignore_errors=True)
        raise ValueError("A structure package failed validation: " + "; ".join(audit["errors"][:6]))
    # Preserve A bytes read-only. Directories stay traversable so the project can
    # still be archived; no B output is ever written below this tree.
    for p in import_root.rglob("*"):
        if p.is_file():
            try:
                p.chmod(0o444)
            except OSError:
                pass
    package_rel = package_root.relative_to(import_root)
    a_rel = "input/A_package" if package_rel.as_posix() == "." else "input/A_package/" + package_rel.as_posix()
    copied = []
    for p in sorted(import_root.rglob("*")):
        if p.is_file():
            copied.append({"source": str(src / p.relative_to(import_root)),
                           "relative": p.relative_to(import_root).as_posix(),
                           "bytes": p.stat().st_size, "sha256": sha256(p)})
    model = project / "model"
    model.mkdir(parents=True, exist_ok=True)
    audit["case_kind"] = infer_case_kind(src)
    audit["imported_at"] = now()
    (model / "structure.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    legacy = None
    legacy_path = package_root / "migration" / "flow_assignment.draft.json"
    if legacy_path.is_file():
        raw_legacy = _read_json_if(legacy_path)
        if raw_legacy is not None:
            legacy = {
                "status": "draft_needs_review",
                "source": str(legacy_path.relative_to(project)),
                "reason": "A migration draft is not an active B hydraulic assignment",
                "content": raw_legacy,
            }
            (model / "legacy_flow_assignment.draft.json").write_text(
                json.dumps(legacy, indent=2) + "\n", encoding="utf-8")
    previews = []
    for p in sorted((package_root / "preview").glob("*.png")):
        previews.append(str(p.relative_to(project)))
    metadata_files = []
    for p in sorted(import_root.rglob("*.json")):
        try:
            if p.stat().st_size <= 2_000_000:
                metadata_files.append(str(p.relative_to(project)))
        except OSError:
            pass
    structure = audit["structure"]
    structure_summary = {
        "bundle_id": structure.get("bundle_id"),
        "structure_id": structure.get("structure_id"),
        "sample_id": structure.get("sample_id"),
        "sample_id_status": structure.get("sample_id_status"),
        "roi_id": structure.get("roi_id"),
        "roi_name": structure.get("roi_name"),
        "roi_domain_voxels": structure.get("roi_domain_voxels"),
        "outside_roi_voxels": structure.get("outside_roi_voxels"),
        "sample_envelope_voxels": structure.get("sample_envelope_voxels"),
        "pore_candidate_voxels": structure.get("pore_candidate_voxels"),
        "pore_candidate_outside_roi": structure.get("pore_candidate_outside_roi"),
        "class1_matches_pore_candidate": structure.get("class1_matches_pore_candidate"),
        "class_counts": structure.get("class_counts"),
        "classes": structure.get("classes"),
        "hydraulic_domain": structure.get("hydraulic_domain"),
        "roi_face_counts": structure.get("roi_face_counts"),
        "roi_face_area_m2": structure.get("roi_face_area_m2"),
        "original_volume_index": structure.get("original_volume_index"),
        "local_coordinates": structure.get("local_coordinates"),
        "pore_candidate_status": structure.get("pore_candidate_status"),
        "mineral_identity_confirmed": structure.get("mineral_identity_confirmed"),
        "permeability_confirmed": structure.get("permeability_confirmed"),
        "a_candidate_connectivity": structure.get("a_candidate_connectivity"),
    }
    receipt = {
        "schema_version": "ctpro-A-import-receipt/2.0",
        "package_kind": "structure_data_package",
        "case_kind": audit["case_kind"],
        "imported_at": audit["imported_at"],
        "source_package": str(src),
        "source_package_sha256": sha256(src) if src.is_file() else None,
        "project_id": project.name,
        "identifiers": {
            "bundle_id": structure.get("bundle_id"),
            "structure_id": structure.get("structure_id"),
            "sample_id": structure.get("sample_id"),
            "sample_id_status": structure.get("sample_id_status"),
            "roi_id": structure.get("roi_id"),
            "roi_name": structure.get("roi_name"),
        },
        "shape_zyx": audit["shape_zyx"],
        "shape_xyz": audit["shape_xyz"],
        "dtype_by_array": audit["dtype_by_array"],
        "axis_order": audit["axis_order"],
        "linear_index": "x fastest, then y, then z",
        "spacing_m_xyz": audit["spacing_m_xyz"],
        "spacing_evidence": structure["local_coordinates"].get("spacing_evidence"),
        "origin_m_xyz": audit["origin_m_xyz"],
        "origin_evidence": structure["local_coordinates"].get("origin_evidence"),
        "direction": structure["local_coordinates"].get("direction"),
        "direction_evidence": (audit.get("evidence") or {}).get("direction_evidence")
        if isinstance(audit.get("evidence"), dict) else None,
        "a_package_root": a_rel,
        "geometry": str(derived_geometry.relative_to(project)) if derived_geometry is not None else a_rel + "/geometry.vti",
        "geometry_origin": "B_derived_from_verified_A_RAW" if derived_geometry is not None else "A_exported",
        "geometry_sha256": audit["geometry"]["sha256"],
        "flow_labels": None,
        "flow_labels_sha256": None,
        "labels_source_mode": "A_structure_only_no_flow_labels",
        "flow_label_counts": {},
        "hydraulic_domain": structure.get("hydraulic_domain"),
        "porous_present": False,
        "flow_model_requirement": "requires_B_material_interpretation",
        "binary_no_span_policy": "A connectivity is candidate-only; NO_SPAN is evaluated on the explicit B flow model, not on an invented threshold or connection",
        "structure": structure_summary,
        "structure_audit": audit,
        "arrays": {rel: {**info, "path": a_rel + "/" + rel}
                   for rel, info in audit["arrays"].items()},
        "metadata_files": metadata_files,
        "copied_files": copied,
        "previews": previews,
        "gray_inputs": [{"path": a_rel + "/arrays/roi_gray.uint16.raw",
                         "dtype": "uint16", "sha256": audit["arrays"]["arrays/roi_gray.uint16.raw"]["sha256_a_raw"],
                         "note": "measured CT intensity; never used as permeability"}],
        "legacy_assignment": legacy,
        "validation": {"valid": audit["valid"], "checks": audit["checks"], "errors": audit["errors"]},
        "checksums": audit["checksums"],
        "resource_budget": _resource_budget(audit, project),
        "warnings": list(audit["warnings"]) + [
            "A structure package has no flow labels; import/view/draft are allowed, but solving requires a reviewed B class interpretation.",
            "sample_id is not present in the A manifest/roi/metadata; it is recorded as missing rather than guessed.",
        ],
    }
    (project / "input" / "import_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n",
                                                            encoding="utf-8")
    project_json = json.loads((project / "project.json").read_text(encoding="utf-8"))
    project_json.update(import_status="IMPORTED", package_kind="structure_data_package",
                        case_kind=audit["case_kind"], import_receipt="input/import_receipt.json",
                        source_package=str(src), labels_mode=receipt["labels_source_mode"],
                        porous_present=False, imported_at=receipt["imported_at"],
                        structure_summary=structure_summary)
    (project / "project.json").write_text(json.dumps(project_json, indent=2) + "\n", encoding="utf-8")
    return {"project": project_json, "receipt": receipt}


def import_project_package(payload: dict) -> dict:
    project = project_dir(str(payload.get("project_id", "")))
    src_raw = str(payload.get("package", "")).strip()
    if not src_raw:
        raise ValueError("package path is required")
    src = Path(src_raw).expanduser().resolve()
    if not src.exists():
        raise ValueError(f"package not found: {src}")
    if not any(within(src, root) for root in READ_ROOTS):
        raise ValueError(f"package outside authorized read roots: {src}")
    if not src.is_dir() and src.suffix.lower() != ".zip":
        raise ValueError("package must be a directory or a ZIP")
    import_root = project / "input" / "A_package"
    if import_root.exists():
        raise ValueError("project already has an A package; create a new project or use a new versioned import")
    # Extract/copy into the project without touching the source package.
    structure_mode = False
    if src.suffix.lower() == ".zip":
        _safe_extract_zip(src, import_root)
        package_root = import_root
        if find_manifest(package_root) is None:
            children = [p for p in sorted(import_root.iterdir()) if p.is_dir()]
            if len(children) == 1 and find_manifest(children[0]) is not None:
                package_root = children[0]
        structure_mode = find_manifest(package_root) is not None
    elif find_manifest(src) is not None:
        # A structure package is an explicit, bounded A delivery. Preserve its
        # complete input tree (arrays, sidecars, previews) as a read-only copy.
        shutil.copytree(src, import_root)
        package_root = import_root
        structure_mode = True
    else:
        # Do not copy an arbitrary full package (it may contain gigabytes of
        # raw CT). Only structural inputs and metadata are copied below.
        import_root.mkdir(parents=True, exist_ok=False)
        package_root = src
    if structure_mode:
        return _import_structure_project(project, src, import_root, package_root)
    copied: list[dict] = []
    # Record/copy the small structural inputs; large external gray RAW is referenced.
    exact = {
        "geometry": ("export/geometry.vti", "geometry.vti"),
        "pore": ("export/pore_u8.raw", "pore_u8.raw"),
        "flow_labels_raw": ("rock_model/flow_model_labels.raw", "flow_model_labels.raw"),
        "flow_labels_vti": ("rock_model/flow_model_labels.vti", "labels.vti"),
        "porosity": ("rock_model/porosity_map.raw", "porosity_map.raw"),
        "permeability": ("rock_model/permeability_map.raw", "permeability_map.raw"),
        "legacy_assignment": ("rock_model/flow_assignment.json", "flow_assignment.json"),
        "uncertainty": ("rock_model/uncertainty.json", "uncertainty.json"),
        "mesh_manifest": ("export/mesh_manifest.json", "mesh_manifest.json"),
        "dataset_manifest": ("dataset/dataset_manifest.json", "dataset_manifest.json"),
        "project_json": ("project.json",),
    }
    found: dict[str, Path] = {}
    for key, names in exact.items():
        for name in names:
            p = package_root / name
            if p.is_file():
                found[key] = p
                break
    selected_mesh = None
    # Old A packages use mesh_manifest.json with paths such as
    # geometries/<mesh_id>/geometry.vti and .../pore_u8.raw. Resolve that
    # manifest first so geometry and mask always belong to the same mesh.
    if "mesh_manifest" in found:
        manifest = _read_json_if(found["mesh_manifest"]) or {}
        meshes = manifest.get("meshes") or []
        if meshes:
            selected_mesh = meshes[0]
            base = found["mesh_manifest"].parent
            for key, field in (("geometry", "geometry"), ("pore", "raw"),
                               ("flow_labels_raw", "flow_labels"),
                               ("flow_labels_vti", "flow_labels_vti")):
                rel = selected_mesh.get(field)
                if not rel or key in found:
                    continue
                for candidate in (base / rel, package_root / rel):
                    if candidate.is_file():
                        found[key] = candidate
                        break
    if "geometry" not in found:
        candidates = _relative_candidates(package_root, ("geometry.vti",))
        if candidates:
            found["geometry"] = candidates[0]
    if "flow_labels_raw" not in found:
        candidates = _relative_candidates(package_root, ("flow_model_labels.raw",))
        if candidates:
            found["flow_labels_raw"] = candidates[0]
    if "flow_labels_vti" not in found:
        candidates = _relative_candidates(package_root, ("labels.vti", "flow_model_labels.vti"))
        if candidates:
            found["flow_labels_vti"] = candidates[0]
    if "pore" not in found:
        candidates = _relative_candidates(
            package_root, ("pore_u8.raw", "mask_u8.raw", "pore_mask.raw", "mask.raw"))
        if candidates:
            found["pore"] = candidates[0]
    if "geometry" not in found:
        raise ValueError("A package has no geometry.vti (checked export/geometry.vti and package root)")
    # Copy selected files into the project's stable input tree.
    stable: dict[str, str] = {}
    for key, p in found.items():
        if p.suffix.lower() in (".vti", ".raw", ".json"):
            dest = _copy_package_file(p, package_root, project, copied)
            stable[key] = str(dest)
    geometry = Path(stable["geometry"])
    parsed = parse_vti(geometry)
    header = parsed["header"]
    shape_xyz = header["shape_xyz"]
    shape_zyx = [shape_xyz[2], shape_xyz[1], shape_xyz[0]]
    meta = {}
    for key in ("mesh_manifest", "dataset_manifest", "project_json"):
        if key in stable:
            d = _read_json_if(Path(stable[key]))
            if d:
                meta.update(d)
    meta_shape = _shape_from_metadata(meta)
    if meta_shape and meta_shape != shape_zyx:
        raise ValueError(f"A metadata shape {meta_shape} conflicts with geometry {shape_zyx}")
    spacing = header["spacing"]
    origin = header["origin"]
    labels_source = None
    labels_mode = "binary_geometry"
    if "flow_labels_raw" in stable:
        labels_source = Path(stable["flow_labels_raw"])
        labels_mode = "flow_labels_raw"
    elif "flow_labels_vti" in stable:
        labels_source = Path(stable["flow_labels_vti"])
        labels_mode = "flow_labels_vti"
    elif "pore" in stable:
        labels_source = Path(stable["pore"])
        labels_mode = "binary_pore_raw"
    model = project / "model"
    model_geometry = model / "geometry.vti"
    shutil.copy2(geometry, model_geometry)
    labels_vti = model / "flow_label.vti"
    if labels_source is None:
        arr = parsed["arrays"].get("ctpro_pore")
        if not arr:
            raise ValueError("A package has no flow labels, pore mask, or ctpro_pore array")
        values = [int(round(v)) for v in arr["values"]]
        from vti import write_label_vti
        write_label_vti(labels_vti, values, shape_xyz[0], shape_xyz[1], shape_xyz[2], spacing, origin)
        labels_info = {"mode": "binary_geometry", "counts": {}, "labels": str(labels_vti)}
    elif labels_source.suffix.lower() == ".raw":
        from vti import raw_labels_to_vti
        raw_labels_to_vti(labels_source, shape_zyx, labels_vti, spacing, origin)
        labels_info = {"mode": labels_mode, "counts": {}, "labels": str(labels_vti)}
    else:
        label_parsed = parse_vti(labels_source)
        values = None
        for name in ("ctpro_flow_label", "labels", "ctpro_pore"):
            if name in label_parsed["arrays"]:
                values = label_parsed["arrays"][name]["values"]
                break
        if values is None:
            raise ValueError("flow-label VTI has no ctpro_flow_label/labels/ctpro_pore array")
        from vti import write_label_vti
        write_label_vti(labels_vti, [int(round(v)) for v in values], shape_xyz[0], shape_xyz[1], shape_xyz[2], spacing, origin)
        labels_info = {"mode": labels_mode, "counts": {}, "labels": str(labels_vti)}
    # Count normalized labels exactly once.
    normalized = parse_vti(labels_vti)
    counts: dict[str, int] = {}
    for v in normalized["arrays"]["ctpro_flow_label"]["values"]:
        code = int(round(v))
        name = {0: "IMPERMEABLE_SOLID", 1: "RESOLVED_VOID", 10: "RESOLVED_VOID",
                20: "HIGH_K_POROUS", 30: "LOW_K_POROUS", 40: "IMPERMEABLE_SOLID",
                50: "UNCERTAIN"}.get(code, str(code))
        counts[name] = counts.get(name, 0) + 1
    labels_info["counts"] = counts
    legacy = None
    if "legacy_assignment" in stable:
        raw_legacy = _read_json_if(Path(stable["legacy_assignment"]))
        if raw_legacy is not None:
            legacy = {"status": "draft_needs_review", "source": stable["legacy_assignment"],
                      "reason": "old A assignment is preserved as a draft and is not automatically active",
                      "content": raw_legacy}
            (model / "legacy_flow_assignment.draft.json").write_text(json.dumps(legacy, indent=2) + "\n", encoding="utf-8")
    porous_present = any(counts.get(k, 0) > 0 for k in ("HIGH_K_POROUS", "LOW_K_POROUS", "UNCERTAIN"))
    # Record all small package metadata JSONs and any gray-level RAW references.
    metadata_files = []
    selected_paths = {Path(v).resolve() for v in stable.values()}
    for p in sorted(package_root.rglob("*.json")):
        try:
            if p.stat().st_size > 2_000_000 or p.resolve() in selected_paths:
                continue
            rel = p.relative_to(package_root)
            if rel.parts and rel.parts[0] in ("results", "flow_cases"):
                continue
            dest = _copy_package_file(p, package_root, project, copied)
            metadata_files.append(str(dest.relative_to(project)))
        except OSError:
            continue
    gray_files = []
    for p in sorted(package_root.rglob("*.raw")):
        name = p.name.lower()
        if any(x in name for x in ("pore", "label", "porosity", "permeability")):
            continue
        try:
            size = p.stat().st_size
            entry = {"source": str(p), "bytes": size,
                     "note": "gray/intensity candidate; never used as a permeability source"}
            if size <= 64 * 1024 * 1024:
                dest = _copy_package_file(p, package_root, project, copied)
                entry["stored"] = str(dest.relative_to(project))
            else:
                entry["note"] += "; large file referenced externally, not duplicated"
            gray_files.append(entry)
        except OSError:
            pass
    binary_pore_info = None
    if stable.get("pore"):
        pore_path = Path(stable["pore"])
        try:
            size = pore_path.stat().st_size
            expected = int(shape_zyx[0]) * int(shape_zyx[1]) * int(shape_zyx[2])
            nonzero = 0
            distinct: set[int] = set()
            with pore_path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    nonzero += sum(1 for b in chunk if b)
                    distinct.update(chunk)
            binary_pore_info = {
                "path": str(pore_path.relative_to(project)),
                "sha256": sha256(pore_path),
                "bytes": size,
                "shape_zyx": shape_zyx,
                "bytes_match_shape": size == expected,
                "nonzero_values": nonzero,
                "zero_values": size - nonzero,
                "distinct_values": sorted(distinct)[:16],
            }
        except OSError:
            binary_pore_info = {"path": str(pore_path), "error": "unreadable"}
    receipt = {
        "schema_version": "ctpro-A-import-receipt/1.0",
        "imported_at": now(),
        "source_package": str(src),
        "source_package_sha256": sha256(src) if src.is_file() else None,
        "project_id": project.name,
        "selected_mesh_id": selected_mesh.get("mesh_id") if selected_mesh else None,
        "shape_zyx": shape_zyx,
        "shape_xyz": shape_xyz,
        "spacing_m_xyz": spacing,
        "origin_m_xyz": origin,
        "geometry": str(model_geometry.relative_to(project)),
        "geometry_sha256": sha256(model_geometry),
        "flow_labels": str(labels_vti.relative_to(project)),
        "flow_labels_sha256": sha256(labels_vti),
        "labels_source_mode": labels_info["mode"],
        "flow_label_counts": counts,
        "binary_pore": binary_pore_info,
        "porous_present": porous_present,
        "flow_model_requirement": "resolved_plus_porous" if porous_present else "resolved_void",
        "binary_no_span_policy": "not applied to effective porous cases; the actual material model is solved",
        "metadata": {k: str(Path(v).relative_to(project)) for k, v in stable.items() if k not in ("geometry", "flow_labels_raw", "flow_labels_vti", "pore")},
        "metadata_files": metadata_files,
        "copied_files": copied,
        "gray_inputs": gray_files or [{"path": str(src), "note": "package contains no separate gray RAW; metadata/geometry only"}],
        "legacy_assignment": legacy,
        "warnings": (["A package has no flow labels; binary pore/resolved labels were generated."] if labels_mode.startswith("binary") else []),
    }
    (project / "input" / "import_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    project_json = json.loads((project / "project.json").read_text(encoding="utf-8"))
    project_json.update(import_status="IMPORTED", import_receipt="input/import_receipt.json",
                        source_package=str(src), labels_mode=labels_info["mode"],
                        porous_present=porous_present, imported_at=receipt["imported_at"])
    (project / "project.json").write_text(json.dumps(project_json, indent=2) + "\n", encoding="utf-8")
    return {"project": project_json, "receipt": receipt}


def parse_float(payload: dict, key: str, default: float | None = None,
                minimum: float | None = None, maximum: float | None = None) -> float:
    value = payload.get(key, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be numeric")
    if minimum is not None and value < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{key} must be <= {maximum}")
    return value


def parse_int(payload: dict, key: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(payload.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be an integer")
    if value < minimum or value > maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}")
    return value


def inspect_labels(labels: Path | None, shape_zyx: list[int] | None) -> dict:
    if labels is None:
        return {"mode": "binary", "counts": {}, "labels": None}
    if labels.suffix.lower() == ".raw":
        if not shape_zyx or len(shape_zyx) != 3:
            raise ValueError("raw labels require shape_zyx=[nz,ny,nx]")
        nz, ny, nx = [int(v) for v in shape_zyx]
        data = labels.read_bytes()
        if len(data) != nx * ny * nz:
            raise ValueError(f"raw label size {len(data)} != shape product {nx * ny * nz}")
        allowed = {0, 1, 10, 20, 30, 40, 50}
        counts: dict[str, int] = {}
        for value in data:
            code = int(value)
            if code not in allowed:
                raise ValueError(f"raw labels contain unsupported value {code}")
            key = {0: "IMPERMEABLE_SOLID", 1: "RESOLVED_VOID"}.get(code, {
                10: "RESOLVED_VOID", 20: "HIGH_K_POROUS", 30: "LOW_K_POROUS",
                40: "IMPERMEABLE_SOLID", 50: "UNCERTAIN",
            }.get(code, str(code)))
            counts[key] = counts.get(key, 0) + 1
        return {"mode": "labels_raw", "counts": counts, "labels": str(labels),
                "shape_zyx": [nz, ny, nx], "sha256": sha256(labels)}
    parsed = parse_vti(labels)
    arrays = parsed["arrays"]
    if "ctpro_flow_label" not in arrays:
        raise ValueError("labels VTI has no ctpro_flow_label array")
    values = arrays["ctpro_flow_label"]["values"]
    counts = {}
    for value in values:
        code = int(round(value))
        key = {0: "IMPERMEABLE_SOLID", 1: "RESOLVED_VOID"}.get(code, {
            10: "RESOLVED_VOID", 20: "HIGH_K_POROUS", 30: "LOW_K_POROUS",
            40: "IMPERMEABLE_SOLID", 50: "UNCERTAIN",
        }.get(code, str(code)))
        counts[key] = counts.get(key, 0) + 1
    return {"mode": "labels_vti", "counts": counts, "labels": str(labels),
            "shape_xyz": parsed["header"]["shape_xyz"], "sha256": sha256(labels)}


def inspect_payload(payload: dict) -> dict:
    geometry = read_path(str(payload.get("geometry", "")))
    if geometry.suffix.lower() != ".vti":
        raise ValueError("geometry must be a .vti file")
    header = parse_vti(geometry)["header"]
    labels_raw = str(payload.get("labels", "")).strip()
    labels = read_path(labels_raw) if labels_raw else None
    shape = payload.get("shape_zyx")
    if shape is not None:
        shape = [int(v) for v in shape]
    labels_info = inspect_labels(labels, shape)
    if labels_info.get("mode") == "labels_vti":
        if labels_info["shape_xyz"] != header["shape_xyz"]:
            raise ValueError(f"labels shape {labels_info['shape_xyz']} != geometry {header['shape_xyz']}")
    return {
        "geometry": str(geometry),
        "geometry_sha256": sha256(geometry),
        "geometry_header": header,
        "labels": labels_info,
        "supported_flow_labels": {"10": "RESOLVED_VOID", "20": "HIGH_K_POROUS",
                                  "30": "LOW_K_POROUS", "40": "IMPERMEABLE_SOLID",
                                  "50": "UNCERTAIN (requires explicit scenario)"},
        "warnings": [
            "UNCERTAIN is never assigned silently; choose a scenario.",
            "K/phi are assumed material properties unless an evidence file is supplied.",
            "No anisotropic tensor K or multiphase model is implemented.",
        ],
    }


def _fluid_metadata(payload: dict, rho: float, mu: float) -> dict:
    """Validate optional property provenance without inventing T or P."""
    raw = payload.get("fluid_properties") or payload.get("fluid_metadata")
    if raw in (None, {}, ""):
        return {}
    if not isinstance(raw, dict):
        raise ValueError("fluid_properties must be an object")
    meta = dict(raw)
    if "rho_kg_m3" not in meta or "mu_Pa_s" not in meta:
        meta = analysis15.resolve_isothermal_properties(meta)
    try:
        mrho = float(meta["rho_kg_m3"])
        mmu = float(meta["mu_Pa_s"])
    except Exception:
        raise ValueError("fluid_properties must include numeric rho_kg_m3 and mu_Pa_s")
    if abs(mrho - rho) > 1e-9 * max(abs(rho), 1.0):
        raise ValueError("rho does not match the resolved fluid_properties")
    if abs(mmu - mu) > 1e-9 * max(abs(mu), 1e-30):
        raise ValueError("mu does not match the resolved fluid_properties")
    meta.setdefault("schema", "ctpro-isothermal-properties/1.0")
    meta.setdefault("validation_status", "NOT_APPLICABLE_MANUAL")
    meta.setdefault("notes", "Isothermal constant properties; no temperature field was solved.")
    return meta


def _save_structure_assignment(project: Path, receipt: dict, payload: dict) -> dict:
    """Interpret A structure classes explicitly and create B flow labels.

    A never supplies flow labels, phi/K or solver IDs.  The reviewed B
    interpretation is the only source of those values.
    """
    audit_path = project / "model" / "structure.json"
    if not audit_path.is_file():
        raise ValueError("structure audit is missing; re-import a valid A structure package")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    classes = [str(c["phase_id"]) for c in audit["structure"]["classes"]]
    hydraulic = audit["structure"].get("hydraulic_domain") or {}
    hydraulic_status = hydraulic.get("mapping_status") or "MAPPING_NOT_PROVIDED"
    hydraulic_auto = (
        hydraulic_status in ("PROVIDED_CONFIRMED", "PROVIDED", "REQUIRES_REVIEW")
        and bool(hydraulic.get("labels_path"))
        and str(payload.get("assignment_mode", "auto")) != "class"
        and (hydraulic_status != "REQUIRES_REVIEW" or bool(payload.get("hydraulic_reviewed")))
    )
    raw_models = payload.get("class_models") or {}
    if not isinstance(raw_models, dict):
        raise ValueError("class_models must be an object keyed by structure class id")
    class_models = {}
    if hydraulic_auto:
        # Derive a display-only attenuation-class summary. The solver labels
        # come from the per-voxel hydraulic_domain_labels layer, not from this
        # one-to-one summary.
        source_map: dict[str, list[str]] = {}
        for d in hydraulic.get("domains", []):
            model = str(d.get("domain_name") or "")
            if model not in ("RESOLVED_VOID", "HIGH_K_POROUS", "LOW_K_POROUS",
                             "IMPERMEABLE_SOLID", "UNCERTAIN"):
                model = "UNCERTAIN"
            for cid in d.get("source_attenuation_classes", []) or []:
                source_map.setdefault(str(cid), []).append(model)
        for cid in classes:
            models_for_class = sorted(set(source_map.get(cid, ["UNCERTAIN"])))
            class_models[cid] = models_for_class[0] if len(models_for_class) == 1 else "MULTIPLE_HYDRAULIC_DOMAINS"
    else:
        for cid in classes:
            model = str(raw_models.get(cid, "UNCERTAIN")).strip()
            if model not in ("RESOLVED_VOID", "HIGH_K_POROUS", "LOW_K_POROUS",
                             "IMPERMEABLE_SOLID", "UNCERTAIN"):
                raise ValueError(f"class {cid}: invalid flow model {model!r}")
            class_models[cid] = model
    reviewed = bool(payload.get("reviewed"))
    if reviewed and not hydraulic_auto and any(cid not in raw_models for cid in classes):
        raise ValueError("reviewed assignment requires an explicit flow model for every structure class")
    high_k = parse_float(payload, "high_k", 0.0, 0.0)
    high_phi = parse_float(payload, "high_phi", 0.0, 0.0, 1.0)
    low_k = parse_float(payload, "low_k", 0.0, 0.0)
    low_phi = parse_float(payload, "low_phi", 0.0, 0.0, 1.0)
    uncertain_mode = str(payload.get("uncertain_mode", "error"))
    if uncertain_mode not in ("error", "solid", "resolved", "high_k", "low_k"):
        raise ValueError("invalid uncertain scenario")
    domain_models_raw = payload.get("hydraulic_domain_models") or {}
    if not isinstance(domain_models_raw, dict):
        raise ValueError("hydraulic_domain_models must be an object keyed by domain id")
    domain_models: dict[int, str] = {}
    for key, model in domain_models_raw.items():
        try:
            hid = int(key)
        except Exception:
            raise ValueError(f"invalid hydraulic domain id: {key!r}")
        model = str(model)
        if model not in ("RESOLVED_VOID", "HIGH_K_POROUS", "LOW_K_POROUS",
                         "IMPERMEABLE_SOLID", "UNCERTAIN"):
            raise ValueError(f"hydraulic domain {hid}: invalid flow model {model!r}")
        domain_models[hid] = model
    analysis_mode = str(payload.get("analysis_mode", "auto"))
    if analysis_mode not in ("auto", "resolved_pore_only", "m1_porous_medium"):
        raise ValueError("analysis_mode must be auto, resolved_pore_only or m1_porous_medium")
    k_evidence = str(payload.get("k_evidence", "assumed")).strip()
    if k_evidence not in ("assumed", "measured"):
        raise ValueError("k_evidence must be assumed or measured")
    rho = parse_float(payload, "rho", 1000.0, 1e-12)
    mu = parse_float(payload, "mu", 1e-3, 1e-15)
    fluid_meta = _fluid_metadata(payload, rho, mu)
    delta_p = parse_float(payload, "delta_p", 1.0, 1e-15)
    initial_pressure = parse_float(payload, "initial_pressure", 0.0)
    initial_ux = parse_float(payload, "initial_ux", 0.0)
    initial_uy = parse_float(payload, "initial_uy", 0.0)
    initial_uz = parse_float(payload, "initial_uz", 0.0)
    axis = str(payload.get("axis", "x"))
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be x, y or z")
    if str(payload.get("inlet_type", "pressure")) != "pressure" or str(payload.get("outlet_type", "pressure")) != "pressure":
        raise ValueError("only pressure inlet/outlet is implemented")
    tau = parse_float(payload, "tau", 0.8, 0.5000001, 1.999)
    max_steps = parse_int(payload, "max_steps", 12000, 1, 2_000_000)
    sample_interval = parse_int(payload, "sample_interval", 1000, 1, 1_000_000)
    reservoir_layers = parse_int(payload, "reservoir_layers", 3, 0, 20)
    mpi = parse_int(payload, "mpi", preferred_mpi_ranks(), 1, 64)
    validate_mpi_request(mpi)
    project_json = json.loads((project / "project.json").read_text(encoding="utf-8"))
    case_kind = str(project_json.get("case_kind") or receipt.get("case_kind") or "not_classified")
    generated = None
    counts = {}
    porous = False
    if reviewed:
        label_path = project / "model" / "flow_label.vti"
        geometry_path = project / "model" / "solver_geometry.vti"
        a_package_root = project / str(receipt.get("a_package_root", "input/A_package"))
        if hydraulic_auto:
            generated = build_flow_labels_from_hydraulic(a_package_root, audit,
                                                         label_path, geometry_path,
                                                         domain_models=domain_models)
        else:
            generated = build_flow_labels(a_package_root, audit, class_models,
                                          label_path, geometry_path)
        counts = generated["flow_label_counts"]
        porous = bool(generated["porous_present"])
        uncertain_count = int(counts.get("UNCERTAIN", 0))
        if analysis_mode == "resolved_pore_only" and (
                int(counts.get("HIGH_K_POROUS", 0)) or int(counts.get("LOW_K_POROUS", 0))):
            raise ValueError("resolved_pore_only cannot contain HIGH_K_POROUS/LOW_K_POROUS labels; "
                             "choose M1 porous medium or explicitly change the material mapping")
        if analysis_mode == "m1_porous_medium" and not porous:
            raise ValueError("m1_porous_medium requires at least one HIGH_K_POROUS/LOW_K_POROUS label")
        if porous and (high_k <= 0 or low_k <= 0 or high_phi <= 0 or low_phi <= 0):
            raise ValueError("porous structure classes require positive high/low K and phi with an explicit evidence status")
        if uncertain_count > 0 and uncertain_mode == "error":
            raise ValueError("UNCERTAIN labels require an explicit scenario before activation")
        if not porous:
            high_k = high_phi = low_k = low_phi = 0.0
    legacy_path = project / "model" / "legacy_flow_assignment.draft.json"
    legacy = json.loads(legacy_path.read_text(encoding="utf-8")) if legacy_path.is_file() else None
    assignment = {
        "schema_version": "ctpro-B-flow-assignment/2.0",
        "project_id": project.name,
        "generated_by": "B_flow_workbench",
        "created_at": now(),
        "status": "active_reviewed" if reviewed else "draft_pending_review",
        "effective": reviewed,
        "case_kind": case_kind,
        "source_package_kind": "structure_data_package",
        "source_labels": str(project / "model" / "flow_label.vti") if reviewed else None,
        "source_labels_sha256": generated["flow_labels_sha256"] if generated else None,
        "flow_label_counts": counts,
        "porous_present": porous,
        "interpretation": {
            "mode": "A_hydraulic_domain_mapping" if hydraulic_auto else "structure_classes_reviewed_by_B",
            "analysis_mode": analysis_mode,
            "class_models": class_models,
            "hydraulic_domain": hydraulic,
            "hydraulic_domain_models": {str(k): v for k, v in sorted(domain_models.items())},
            "hydraulic_mapping_status": hydraulic_status,
            "class1_matches_pore_candidate": audit["structure"]["class1_matches_pore_candidate"],
            "pore_candidate_status": audit["structure"]["pore_candidate_status"],
            "candidate_binary_trial": any(v == "RESOLVED_VOID" for v in class_models.values()),
            "a_flow_labels_present": hydraulic_auto,
            "a_flow_parameters_included": False,
            "note": "A hydraulic domain labels were used per voxel" if hydraulic_auto else "A class labels are structure candidates; B mapped them explicitly. No A flow labels or phi/K were auto-applied.",
        },
        "generated_geometry": str(project / "model" / "solver_geometry.vti") if reviewed else None,
        "generated_flow_labels_sha256": generated["flow_labels_sha256"] if generated else None,
        "material_model": {
            "HIGH_K_POROUS": {"k_effective_m2": high_k, "phi": high_phi, "evidence": k_evidence if porous else "unused_no_porous_labels",
                              "used": bool(counts.get("HIGH_K_POROUS", 0))},
            "LOW_K_POROUS": {"k_effective_m2": low_k, "phi": low_phi, "evidence": k_evidence if porous else "unused_no_porous_labels",
                             "used": bool(counts.get("LOW_K_POROUS", 0))},
            "IMPERMEABLE_SOLID": "bounce_back",
            "RESOLVED_VOID": "explicit_bgk",
            "UNCERTAIN": {"scenario": uncertain_mode, "source_count": int(counts.get("UNCERTAIN", 0))},
            "structure_classes": class_models,
            "openlb_material_ids": {"10": 1, "20": 7, "30": 8, "40": 2},
            "k_mapping": "K_model_field = K_effective * phi (validated against OpenLB 1.9r0 benchmark)",
        },
        "fluid": {"density_kg_m3": rho, "dynamic_viscosity_Pa_s": mu,
                  "temperature_K": fluid_meta.get("temperature_K"),
                  "properties_metadata": fluid_meta},
        "initial_conditions": {"pressure_gauge_Pa": initial_pressure,
                               "velocity_m_s": [initial_ux, initial_uy, initial_uz]},
        "boundary_conditions": {"flow_axis": axis, "inlet": "pressure", "outlet": "pressure",
                                "delta_p_Pa": delta_p, "lateral": "no_slip",
                                "domain": "actual roi_mask; outside ROI is solid"},
        "numerics": {"max_steps": max_steps, "sample_interval": sample_interval,
                     "reservoir_layers": reservoir_layers, "tau": tau, "mpi_ranks": mpi},
        "legacy_assignment": {"status": "draft_needs_review" if legacy else "not_present",
                              "source": legacy.get("source") if legacy else None,
                              "auto_applied": False},
        "notes": "A structure package has no flow labels. This reviewed B interpretation is the only solver input.",
    }
    draft_path = project / "model" / "flow_assignment.draft.json"
    draft_path.write_text(json.dumps(assignment, indent=2) + "\n", encoding="utf-8")
    if not reviewed:
        project_json["assignment_status"] = "DRAFT_PENDING_REVIEW"
        (project / "project.json").write_text(json.dumps(project_json, indent=2) + "\n", encoding="utf-8")
        return {"assignment": assignment, "active": False}
    active_path = project / "model" / "flow_assignment.json"
    active_path.write_text(json.dumps(assignment, indent=2) + "\n", encoding="utf-8")
    (project / "model" / "material_model.json").write_text(json.dumps({
        "project_id": project.name,
        "case_kind": case_kind,
        "package_kind": "structure_data_package",
        "structure_classes": class_models,
        "label_counts": counts,
        "porous_present": porous,
        "mapping": assignment["material_model"],
        "source_labels_sha256": assignment["source_labels_sha256"],
        "binary_no_span_policy": "evaluate NO_SPAN on the reviewed B flow model; never change thresholds or create connections",
    }, indent=2) + "\n", encoding="utf-8")
    project_json["assignment_status"] = "ACTIVE_REVIEWED"
    project_json["active_assignment"] = "model/flow_assignment.json"
    project_json["active_assignment_sha256"] = sha256(active_path)
    project_json["porous_present"] = porous
    project_json["flow_label_counts"] = counts
    (project / "project.json").write_text(json.dumps(project_json, indent=2) + "\n", encoding="utf-8")
    return {"assignment": assignment, "active": True}


def save_project_assignment(payload: dict) -> dict:
    project = project_dir(str(payload.get("project_id", "")))
    receipt_path = project / "input" / "import_receipt.json"
    if not receipt_path.is_file():
        raise ValueError("project has no imported A package")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("package_kind") == "structure_data_package":
        return _save_structure_assignment(project, receipt, payload)
    counts = receipt.get("flow_label_counts", {})
    porous = bool(receipt.get("porous_present"))
    uncertain_count = int(counts.get("UNCERTAIN", 0))
    high_k = parse_float(payload, "high_k", 0.0)
    high_phi = parse_float(payload, "high_phi", 0.0, 0.0, 1.0)
    low_k = parse_float(payload, "low_k", 0.0)
    low_phi = parse_float(payload, "low_phi", 0.0, 0.0, 1.0)
    uncertain_mode = str(payload.get("uncertain_mode", "error"))
    if uncertain_mode not in ("error", "solid", "resolved", "high_k", "low_k"):
        raise ValueError("invalid uncertain scenario")
    if porous and (high_k <= 0 or low_k <= 0 or high_phi <= 0 or low_phi <= 0):
        raise ValueError("porous labels require positive high/low effective K and phi")
    if not porous:
        # The values are retained as unused assignment metadata when no porous
        # label exists; give the solver valid neutral placeholders.
        high_k = high_k or 1e-12
        high_phi = high_phi or 1.0
        low_k = low_k or 1e-12
        low_phi = low_phi or 1.0
    if uncertain_count > 0 and uncertain_mode == "error" and bool(payload.get("reviewed")):
        raise ValueError("UNCERTAIN labels require an explicit scenario before activation")
    rho = parse_float(payload, "rho", 1000.0, 1e-12)
    mu = parse_float(payload, "mu", 1e-3, 1e-15)
    fluid_meta = _fluid_metadata(payload, rho, mu)
    delta_p = parse_float(payload, "delta_p", 1.0, 1e-15)
    initial_pressure = parse_float(payload, "initial_pressure", 0.0)
    initial_ux = parse_float(payload, "initial_ux", 0.0)
    initial_uy = parse_float(payload, "initial_uy", 0.0)
    initial_uz = parse_float(payload, "initial_uz", 0.0)
    axis = str(payload.get("axis", "x"))
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be x, y or z")
    if str(payload.get("inlet_type", "pressure")) != "pressure" or str(payload.get("outlet_type", "pressure")) != "pressure":
        raise ValueError("only pressure inlet/outlet is implemented")
    tau = parse_float(payload, "tau", 0.8, 0.5000001, 1.999)
    max_steps = parse_int(payload, "max_steps", 12000, 1, 2_000_000)
    sample_interval = parse_int(payload, "sample_interval", 1000, 1, 1_000_000)
    reservoir_layers = parse_int(payload, "reservoir_layers", 3, 0, 20)
    mpi = parse_int(payload, "mpi", preferred_mpi_ranks(), 1, 64)
    validate_mpi_request(mpi)
    legacy_path = project / "model" / "legacy_flow_assignment.draft.json"
    legacy = json.loads(legacy_path.read_text(encoding="utf-8")) if legacy_path.is_file() else None
    assignment = {
        "schema_version": "ctpro-B-flow-assignment/1.0",
        "project_id": project.name,
        "generated_by": "B_flow_workbench",
        "created_at": now(),
        "status": "active_reviewed" if bool(payload.get("reviewed")) else "draft_pending_review",
        "effective": bool(payload.get("reviewed")),
        "source_labels": receipt.get("flow_labels"),
        "source_labels_sha256": receipt.get("flow_labels_sha256"),
        "flow_label_counts": counts,
        "porous_present": porous,
        "material_model": {
            "HIGH_K_POROUS": {"k_effective_m2": high_k, "phi": high_phi, "evidence": "B_user_assumed"},
            "LOW_K_POROUS": {"k_effective_m2": low_k, "phi": low_phi, "evidence": "B_user_assumed"},
            "IMPERMEABLE_SOLID": "bounce_back",
            "RESOLVED_VOID": "explicit_bgk",
            "UNCERTAIN": {"scenario": uncertain_mode, "source_count": uncertain_count},
            "openlb_material_ids": {"10": 1, "20": 7, "30": 8, "40": 2},
            "k_mapping": "K_model_field = K_effective * phi (validated against OpenLB 1.9r0 benchmark)",
        },
        "fluid": {"density_kg_m3": rho, "dynamic_viscosity_Pa_s": mu,
                  "temperature_K": fluid_meta.get("temperature_K"),
                  "properties_metadata": fluid_meta},
        "initial_conditions": {"pressure_gauge_Pa": initial_pressure,
                               "velocity_m_s": [initial_ux, initial_uy, initial_uz]},
        "boundary_conditions": {"flow_axis": axis, "inlet": "pressure", "outlet": "pressure",
                                "delta_p_Pa": delta_p, "lateral": "no_slip"},
        "numerics": {"max_steps": max_steps, "sample_interval": sample_interval,
                     "reservoir_layers": reservoir_layers, "tau": tau, "mpi_ranks": mpi},
        "legacy_assignment": {
            "status": "draft_needs_review" if legacy else "not_present",
            "source": legacy.get("source") if legacy else None,
            "auto_applied": False,
        },
        "notes": "A package phi/K are not required. This reviewed assignment is the only input to the B solver.",
    }
    draft_path = project / "model" / "flow_assignment.draft.json"
    draft_path.write_text(json.dumps(assignment, indent=2) + "\n", encoding="utf-8")
    if not bool(payload.get("reviewed")):
        project_json = json.loads((project / "project.json").read_text(encoding="utf-8"))
        project_json["assignment_status"] = "DRAFT_PENDING_REVIEW"
        (project / "project.json").write_text(json.dumps(project_json, indent=2) + "\n", encoding="utf-8")
        return {"assignment": assignment, "active": False}
    active_path = project / "model" / "flow_assignment.json"
    active_path.write_text(json.dumps(assignment, indent=2) + "\n", encoding="utf-8")
    (project / "model" / "material_model.json").write_text(json.dumps({
        "project_id": project.name,
        "label_counts": counts,
        "porous_present": porous,
        "mapping": assignment["material_model"],
        "binary_no_span_policy": "do not skip a porous case from binary pore NO_SPAN; solve actual material model",
    }, indent=2) + "\n", encoding="utf-8")
    project_json = json.loads((project / "project.json").read_text(encoding="utf-8"))
    project_json["assignment_status"] = "ACTIVE_REVIEWED"
    project_json["active_assignment"] = "model/flow_assignment.json"
    project_json["active_assignment_sha256"] = sha256(active_path)
    project_json["porous_present"] = porous
    project_json["flow_label_counts"] = counts
    (project / "project.json").write_text(json.dumps(project_json, indent=2) + "\n", encoding="utf-8")
    return {"assignment": assignment, "active": True}


def _scenario_project_id(source_id: str, model: str, requested: str = "") -> str:
    requested = str(requested or "").strip()
    if requested:
        if not PROJECT_NAME_RE.match(requested):
            raise ValueError("target scenario project id has invalid characters")
        return requested
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = f"{source_id}_{model}_{stamp}"
    return base[:80]


def _fluid_span_precheck(label_path: Path, shape_zyx: list[int], axis: str) -> dict:
    """Six-connected fluid span check on the generated B labels.

    This is a geometric warning only.  The OpenLB solver remains authoritative.
    """
    from collections import deque
    parsed = parse_vti(label_path)["arrays"]["ctpro_flow_label"]
    values = parsed["values"]
    nz, ny, nx = int(shape_zyx[0]), int(shape_zyx[1]), int(shape_zyx[2])
    if len(values) != nx * ny * nz:
        raise ValueError("generated flow labels do not match the declared shape")
    fluid = bytearray(1 if int(v) in (10, 20, 30) else 0 for v in values)
    axis = {"x": 0, "y": 1, "z": 2}[axis]
    dims = [nx, ny, nz]
    strides = [1, nx, nx * ny]

    def face_indices(coord: int):
        if axis == 0:
            for z in range(nz):
                base = z * nx * ny + coord
                for y in range(ny):
                    yield base + y * nx
        elif axis == 1:
            for z in range(nz):
                base = z * nx * ny + coord * nx
                for x in range(nx):
                    yield base + x
        else:
            base = coord * nx * ny
            for y in range(ny):
                for x in range(nx):
                    yield base + y * nx + x

    low_face = [idx for idx in face_indices(0) if fluid[idx]]
    high_face = [idx for idx in face_indices(dims[axis] - 1) if fluid[idx]]
    connected = False
    visited_count = 0
    if low_face and high_face:
        q = deque()
        seen = bytearray(len(fluid))
        for idx in low_face:
            if not seen[idx]:
                seen[idx] = 1
                q.append(idx)
        target = set(high_face)
        while q:
            idx = q.popleft()
            visited_count += 1
            if idx in target:
                connected = True
                break
            z, rem = divmod(idx, nx * ny)
            y, x = divmod(rem, nx)
            if x > 0 and fluid[idx - 1] and not seen[idx - 1]:
                seen[idx - 1] = 1; q.append(idx - 1)
            if x + 1 < nx and fluid[idx + 1] and not seen[idx + 1]:
                seen[idx + 1] = 1; q.append(idx + 1)
            if y > 0 and fluid[idx - nx] and not seen[idx - nx]:
                seen[idx - nx] = 1; q.append(idx - nx)
            if y + 1 < ny and fluid[idx + nx] and not seen[idx + nx]:
                seen[idx + nx] = 1; q.append(idx + nx)
            if z > 0 and fluid[idx - nx * ny] and not seen[idx - nx * ny]:
                seen[idx - nx * ny] = 1; q.append(idx - nx * ny)
            if z + 1 < nz and fluid[idx + nx * ny] and not seen[idx + nx * ny]:
                seen[idx + nx * ny] = 1; q.append(idx + nx * ny)
    return {
        "flow_axis": "xyz"[axis],
        "inlet_face_fluid_cells": len(low_face),
        "outlet_face_fluid_cells": len(high_face),
        "six_connected_span": connected,
        "visited_cells": visited_count,
        "status": ("SPAN_CONNECTED" if connected
                   else "NO_SPAN_OR_FACE_RISK"),
        "policy": "warning only; do not create connections or modify A geometry",
    }


def create_simulation_scenario(payload: dict) -> dict:
    """Create an explicit M0 or M1 scenario from A hydraulic-domain labels.

    The source project is read and copied; its A package, model and results are
    never modified.  M0 maps every non-void hydraulic domain to solid.  M1 maps
    HIGH_K/LOW_K to porous materials and requires one explicit K/phi tuple.
    """
    source = project_dir(str(payload.get("project_id", "")))
    model = str(payload.get("model", "")).upper()
    if model not in ("M0", "M1"):
        raise ValueError("model must be M0 or M1")
    receipt_path = source / "input" / "import_receipt.json"
    if not receipt_path.is_file():
        raise ValueError("source project has no imported A package")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("package_kind") != "structure_data_package":
        raise ValueError("M0/M1 scenario creation requires an A structure_data_package")
    audit = json.loads((source / "model" / "structure.json").read_text(encoding="utf-8"))
    hydraulic = audit.get("structure", {}).get("hydraulic_domain") or {}
    if not hydraulic.get("labels_path"):
        raise ValueError("A package has no hydraulic-domain labels; use the explicit class mapping editor")
    target_id = _scenario_project_id(source.name, model, str(payload.get("target_project_id", "")))
    target = (source.parent / target_id).resolve()
    if not within(target, PROJECTS_ROOT):
        raise ValueError("target scenario path is outside the authorized projects root")
    if target.exists():
        raise ValueError(f"target scenario project already exists: {target}")
    shutil.copytree(source, target,
                    ignore=shutil.ignore_patterns("results", "runs", "tmp",
                                                  "__pycache__", "*.tmp"))
    target_project = json.loads((target / "project.json").read_text(encoding="utf-8"))
    target_project.update(
        project_id=target.name, name=target.name, parent=str(target.parent),
        created_at=now(), derived_from=source.name, scenario_model=model,
        import_status="IMPORTED", assignment_status="SCENARIO_PENDING",
        notes=f"Independent {model} scenario derived from {source.name}; source A package was not modified.")
    target_project.pop("active_assignment", None)
    target_project.pop("active_assignment_sha256", None)
    (target / "project.json").write_text(json.dumps(target_project, indent=2) + "\n", encoding="utf-8")

    domain_counts = {int(d.get("hydraulic_domain_id", -1)): int(d.get("voxel_count", 0))
                     for d in hydraulic.get("domains", [])}
    uncertain_mode = str(payload.get("uncertain_mode", "error"))
    if uncertain_mode not in ("error", "solid", "resolved", "high_k", "low_k"):
        raise ValueError("invalid uncertain scenario")
    models = {0: "IMPERMEABLE_SOLID", 1: "RESOLVED_VOID", 4: "IMPERMEABLE_SOLID"}
    if model == "M0":
        models.update({2: "IMPERMEABLE_SOLID", 3: "IMPERMEABLE_SOLID"})
    else:
        models.update({2: "HIGH_K_POROUS", 3: "LOW_K_POROUS"})
    domain_override = payload.get("domain_models") or payload.get("hydraulic_domain_models") or {}
    if domain_override:
        if not isinstance(domain_override, dict):
            raise ValueError("domain_models must be an object keyed by hydraulic domain id")
        allowed = {"RESOLVED_VOID", "HIGH_K_POROUS", "LOW_K_POROUS", "IMPERMEABLE_SOLID", "UNCERTAIN"}
        for key, value in domain_override.items():
            try:
                did = int(key)
            except Exception:
                raise ValueError(f"invalid hydraulic domain id: {key!r}")
            value = str(value)
            if value not in allowed:
                raise ValueError(f"hydraulic domain {did}: invalid material {value!r}")
            if did not in domain_counts:
                raise ValueError(f"hydraulic domain {did} is not present in the A hydraulic mapping")
            models[did] = value
    if uncertain_mode == "solid":
        models[5] = "IMPERMEABLE_SOLID"
    elif uncertain_mode == "resolved":
        models[5] = "RESOLVED_VOID"
    elif uncertain_mode == "high_k":
        models[5] = "HIGH_K_POROUS"
    elif uncertain_mode == "low_k":
        models[5] = "LOW_K_POROUS"
    elif domain_counts.get(5, 0) > 0:
        raise ValueError("UNCERTAIN hydraulic-domain voxels exist; choose an explicit scenario "
                         "(solid/resolved/high_k/low_k) before creating the model")
    assignment_payload = {
        "project_id": target.name,
        "reviewed": True, "assignment_mode": "auto", "hydraulic_reviewed": True,
        "hydraulic_domain_models": {str(k): v for k, v in models.items()},
        "analysis_mode": "resolved_pore_only" if model == "M0" else "m1_porous_medium",
        "uncertain_mode": uncertain_mode,
        "high_k": payload.get("high_k", 0.0), "high_phi": payload.get("high_phi", 0.0),
        "low_k": payload.get("low_k", 0.0), "low_phi": payload.get("low_phi", 0.0),
        "k_evidence": payload.get("k_evidence", "assumed"),
        "rho": payload.get("rho", 1000.0), "mu": payload.get("mu", 1e-3),
        "fluid_properties": payload.get("fluid_properties") or {},
        "delta_p": payload.get("delta_p", 1.0), "axis": payload.get("axis", "x"),
        "initial_pressure": payload.get("initial_pressure", 0.0),
        "initial_ux": payload.get("initial_ux", 0.0),
        "initial_uy": payload.get("initial_uy", 0.0),
        "initial_uz": payload.get("initial_uz", 0.0),
        "tau": payload.get("tau", 0.8),
        "max_steps": payload.get("max_steps", 12000),
        "sample_interval": payload.get("sample_interval", 250),
        "reservoir_layers": payload.get("reservoir_layers", 3),
        "mpi": payload.get("mpi", preferred_mpi_ranks()),
    }
    try:
        result = _save_structure_assignment(target, receipt, assignment_payload)
        try:
            precheck = _fluid_span_precheck(target / "model" / "flow_label.vti",
                                            audit.get("shape_zyx") or receipt["shape_zyx"],
                                            str(payload.get("axis", "x")))
        except Exception as exc:
            precheck = {"status": "PRECHECK_ERROR", "error": str(exc)}
        target_project = json.loads((target / "project.json").read_text(encoding="utf-8"))
        target_project.update(scenario_model=model, scenario_status="ACTIVE_REVIEWED",
                              derived_from=source.name,
                              scenario_mapping={str(k): v for k, v in sorted(models.items())},
                              scenario_assumption=(str(payload.get("k_evidence", "assumed"))
                                                   if model == "M1" else "resolved_pore_baseline"),
                              scenario_precheck=precheck,
                              scenario_test_only=bool(payload.get("test_only", True)))
        (target / "project.json").write_text(json.dumps(target_project, indent=2) + "\n", encoding="utf-8")
    except Exception:
        # Keep the half-created target for diagnosis, but never alter source.
        raise
    return {"status": "created", "scenario_model": model, "source_project": source.name,
            "target_project": target.name, "project": project_summary(target.name),
            "precheck": precheck,
            "assignment": result.get("assignment", {}).get("material_model", {}),
            "flow_label_counts": result.get("assignment", {}).get("flow_label_counts", {})}


def _m1_template_path(project: Path) -> Path:
    return project / "model" / "M1_scenario.template.json"


def _m1_default_template(project: Path, receipt: dict, active: dict | None) -> dict:
    """Build an empty, explicit M1 scaffold. No K/phi values are guessed."""
    axis = (active or {}).get("boundary_conditions", {}).get("flow_axis", "x")
    receipt_structure = receipt.get("structure", {}) or {}
    measured_area = (receipt_structure.get("roi_face_area_m2", {}).get(axis, {}) or {}).get("low")
    ids = receipt.get("identifiers", {}) or {}
    class_models = ((active or {}).get("interpretation", {}) or {}).get("class_models", {}) or {}
    classes = []
    for c in receipt_structure.get("classes", []) or []:
        cid = str(c.get("phase_id"))
        classes.append({
            "structure_class_id": cid,
            "class_candidate_name": c.get("candidate_name", ""),
            "voxel_count": c.get("voxels"),
            "m0_flow_model": class_models.get(cid, "UNCERTAIN"),
            "m1_flow_model": class_models.get(cid, "UNCERTAIN"),
            "uncertain_scenario": "error",
            "k_effective_m2": None,
            "phi": None,
            "evidence": {"status": "UNSET", "source": "", "method": "",
                         "applicable_scale": "", "measured_at": ""},
            "uncertainty": {"relative_k": None, "relative_phi": None, "notes": ""},
            "risk_flags": [],
            "notes": "",
        })
    active_ref = None
    if active and (project / "model" / "flow_assignment.json").is_file():
        active_path = project / "model" / "flow_assignment.json"
        active_ref = {"path": "model/flow_assignment.json", "sha256": sha256(active_path),
                      "status": active.get("status"),
                      "role": "M0 reference only; saving or loading M1 does not modify it"}
    hydraulic = receipt_structure.get("hydraulic_domain") or {}
    hydraulic_domains = [d for d in (hydraulic.get("domains") or [])
                         if int(d.get("hydraulic_domain_id", 0) or 0) != 0
                         and int(d.get("voxel_count", 0) or 0) > 0]
    hydraulic_mode = (bool(hydraulic.get("labels_path")) and bool(hydraulic_domains)
                      and hydraulic.get("mapping_status") == "PROVIDED_CONFIRMED")
    assignments = classes
    if hydraulic_mode:
        assignments = []
        for d in hydraulic_domains:
            did = int(d["hydraulic_domain_id"])
            model = str(d.get("domain_name") or "UNCERTAIN")
            if model not in ("RESOLVED_VOID", "HIGH_K_POROUS", "LOW_K_POROUS",
                             "IMPERMEABLE_SOLID", "UNCERTAIN"):
                model = "UNCERTAIN"
            assignments.append({
                "hydraulic_domain_id": did,
                "domain_name": model,
                "source_attenuation_classes": d.get("source_attenuation_classes", []),
                "voxel_count": d.get("voxel_count"),
                "m0_flow_model": model,
                "m1_flow_model": model,
                "uncertain_scenario": "error",
                "k_effective_m2": None,
                "phi": None,
                "evidence": {"status": "UNSET", "source": "", "method": "",
                             "applicable_scale": "", "measured_at": ""},
                "uncertainty": {"relative_k": None, "relative_phi": None, "notes": ""},
                "risk_flags": [],
                "notes": "",
            })
    return {
        "schema_version": "ctpro-M1-porous-scenario-template/1.0",
        "template_kind": "M1_POROUS_SCENARIO",
        "scenario_id": "M1",
        "mapping_mode": "hydraulic_domain" if hydraulic_mode else "structure_class",
        "status": "TEMPLATE_NOT_EXECUTED",
        "project_id": project.name,
        "created_at": now(),
        "updated_at": None,
        "active_M0_reference": active_ref,
        "hydraulic_domain_reference": {
            "status": hydraulic.get("mapping_status", "MAPPING_NOT_PROVIDED"),
            "labels_path": hydraulic.get("labels_path"),
            "mapping_path": hydraulic.get("mapping_path"),
            "domains": hydraulic_domains,
            "automatic_source": "A hydraulic_domain_mapping.json and per-voxel labels; B must not invent a mapping when absent.",
        },
        "scope": {
            "sample_id": ids.get("sample_id", ""),
            "sample_id_status": ids.get("sample_id_status", "unknown"),
            "roi_id": ids.get("roi_id", ""),
            "case_kind": receipt.get("case_kind", "not_classified"),
            "flow_axis": axis,
            "effective_area": {
                "m2": measured_area,
                "status": "MEASURED_GEOMETRY" if measured_area else "UNSET",
                "source": ("roi_mask_and_sample_envelope_face_count" if measured_area else ""),
                "note": "Face area of the actual ROI mask intersected with the sample envelope; this is a measured geometry fact, not an M1 material guess.",
            },
            "spatial_regions": hydraulic_domains if hydraulic_mode else [],
        },
        "material_assignments": assignments,
        "base_conditions": {
            "inherit_from": "model/flow_assignment.json" if active_ref else None,
            "base_assignment_sha256": active_ref["sha256"] if active_ref else None,
            "inherit_fields": ["fluid", "initial_conditions", "boundary_conditions"],
            "numerics_override": None,
            "note": "M1 is a new scenario. It must not silently replace the active M0 assignment.",
        },
        "evidence_policy": {
            "explicit_values_only": True,
            "no_auto_porous_k_or_phi": True,
            "no_mineral_identity_from_ct_grayscale": True,
            "measured_requires_source": True,
            "assumed_requires_note": True,
            "distinguish_pore_volume_connectivity_conductance_permeability": True,
        },
        "risk_and_uncertainty": {
            "acknowledged": False,
            "known_limitations": [],
            "sensitivity_cases": [],
            "notes": "",
        },
        "execution": {
            "allowed": False,
            "solver_called": False,
            "status": "TEMPLATE_NOT_EXECUTED",
            "reason": "M1 runner is available, but a template itself is never executed. A completed and reviewed template must be submitted explicitly to a new M1 project.",
        },
        "template_hash": None,
        "case_signature": None,
        "notes": "Fill every enabled porous class explicitly. Do not treat this template as a result or as evidence of permeability.",
    }


def _m1_validation(template: dict, project: Path, receipt: dict, active: dict | None) -> dict:
    blocked: list[str] = []
    warnings: list[str] = []
    if not isinstance(template, dict):
        return {"status": "INVALID", "execution_allowed": False,
                "blocked_reasons": ["template must be a JSON object"], "warnings": []}
    if template.get("schema_version") != "ctpro-M1-porous-scenario-template/1.0":
        blocked.append("schema_version must be ctpro-M1-porous-scenario-template/1.0")
    if template.get("template_kind") != "M1_POROUS_SCENARIO" or template.get("scenario_id") != "M1":
        blocked.append("template_kind/scenario_id must identify M1_POROUS_SCENARIO")
    if template.get("status") != "TEMPLATE_NOT_EXECUTED":
        blocked.append("status must remain TEMPLATE_NOT_EXECUTED; M1 has no execution runner")
    execution = template.get("execution") or {}
    if execution.get("allowed") is not False:
        blocked.append("execution.allowed must be false; M1 has no execution runner")
    if execution.get("solver_called") is not False:
        blocked.append("execution.solver_called must be false in a template")
    if template.get("project_id") != project.name:
        blocked.append("project_id does not match selected project")
    scope = template.get("scope") or {}
    area = scope.get("effective_area") or {}
    area_m2 = area.get("m2")
    if area_m2 is None:
        blocked.append("scope.effective_area.m2 is unset")
    else:
        try:
            area_m2 = float(area_m2)
            if not math.isfinite(area_m2) or area_m2 <= 0:
                blocked.append("scope.effective_area.m2 must be finite and positive")
        except Exception:
            blocked.append("scope.effective_area.m2 is not numeric")
    if area_m2 is not None and not str(area.get("source", "")).strip():
        blocked.append("scope.effective_area.source is required when an area is supplied")
    if str(area.get("status", "")).upper() not in ("MEASURED_GEOMETRY", "USER_PROVIDED"):
        warnings.append("effective-area status should be MEASURED_GEOMETRY or USER_PROVIDED")
    ref = template.get("active_M0_reference") or {}
    current_active_sha = None
    active_path = project / "model" / "flow_assignment.json"
    if active_path.is_file():
        current_active_sha = sha256(active_path)
    if ref.get("sha256") != current_active_sha:
        warnings.append("the template was created against a different active M0 assignment hash; review base conditions")
    assignments = template.get("material_assignments")
    if not isinstance(assignments, list):
        blocked.append("material_assignments must be an array")
        assignments = []
    mapping_mode = str(template.get("mapping_mode", "structure_class"))
    if mapping_mode == "hydraulic_domain":
        hydraulic = ((receipt.get("structure") or {}).get("hydraulic_domain") or {})
        valid_ids = {str(d.get("hydraulic_domain_id")) for d in (hydraulic.get("domains") or [])
                     if int(d.get("hydraulic_domain_id", 0) or 0) != 0
                     and int(d.get("voxel_count", 0) or 0) > 0}
        if not valid_ids:
            blocked.append("hydraulic_domain mapping_mode requires A hydraulic domains")
        key_field = "hydraulic_domain_id"
        key_label = "hydraulic domain"
    else:
        valid_ids = {str(c.get("phase_id")) for c in ((receipt.get("structure") or {}).get("classes", []) or [])}
        key_field = "structure_class_id"
        key_label = "class"
    seen = set()
    complete_porous = 0
    porous_total = 0
    porous_groups: dict[str, tuple] = {}
    for i, row in enumerate(assignments):
        if not isinstance(row, dict):
            blocked.append(f"material_assignments[{i}] must be an object")
            continue
        cid = str(row.get(key_field, ""))
        if not cid or cid not in valid_ids:
            blocked.append(f"material_assignments[{i}] unknown {key_field}")
            continue
        if cid in seen:
            blocked.append(f"duplicate {key_label} {cid}")
        seen.add(cid)
        model = str(row.get("m1_flow_model", "UNCERTAIN"))
        if model not in ("RESOLVED_VOID", "HIGH_K_POROUS", "LOW_K_POROUS",
                         "IMPERMEABLE_SOLID", "UNCERTAIN"):
            blocked.append(f"{key_label} {cid}: invalid m1_flow_model")
            continue
        if model == "UNCERTAIN":
            scenario = str(row.get("uncertain_scenario", "error"))
            if scenario not in ("solid", "resolved", "high_k", "low_k"):
                blocked.append(f"{key_label} {cid}: UNCERTAIN requires explicit uncertain_scenario solid/resolved/high_k/low_k")
                continue
            if scenario not in ("high_k", "low_k"):
                continue
            # UNCERTAIN -> porous must carry the same explicit material fields
            # as a directly assigned porous class.
            model = "HIGH_K_POROUS" if scenario == "high_k" else "LOW_K_POROUS"
        if model not in ("HIGH_K_POROUS", "LOW_K_POROUS"):
            continue
        porous_total += 1
        class_ok = True
        try:
            k = float(row.get("k_effective_m2"))
            if not math.isfinite(k) or k <= 0:
                raise ValueError
        except Exception:
            blocked.append(f"{key_label} {cid}: porous M1 requires finite positive k_effective_m2")
            class_ok = False
        try:
            phi = float(row.get("phi"))
            if not math.isfinite(phi) or not (0.0 < phi <= 1.0):
                raise ValueError
        except Exception:
            blocked.append(f"{key_label} {cid}: porous M1 requires finite 0 < phi <= 1")
            class_ok = False
        ev = row.get("evidence") or {}
        ev_status = str(ev.get("status", "UNSET")).upper()
        if ev_status not in ("ASSUMED", "MEASURED"):
            blocked.append(f"{key_label} {cid}: evidence.status must be ASSUMED or MEASURED")
            class_ok = False
        if not str(ev.get("source", "")).strip():
            blocked.append(f"{key_label} {cid}: evidence.source is required")
            class_ok = False
        if not str(ev.get("applicable_scale", "")).strip():
            blocked.append(f"{key_label} {cid}: evidence.applicable_scale is required")
            class_ok = False
        unc = row.get("uncertainty") or {}
        for key in ("relative_k", "relative_phi"):
            if unc.get(key) is not None:
                try:
                    u = float(unc[key])
                    if not math.isfinite(u) or u < 0:
                        raise ValueError
                except Exception:
                    blocked.append(f"{key_label} {cid}: uncertainty.{key} must be finite and non-negative")
                    class_ok = False
        if class_ok:
            complete_porous += 1
            group_sig = (float(row["k_effective_m2"]), float(row["phi"]),
                         str(ev.get("status", "")).upper(), str(ev.get("source", "")),
                         str(ev.get("applicable_scale", "")))
            previous = porous_groups.get(model)
            if previous is None:
                porous_groups[model] = group_sig
            elif previous != group_sig:
                blocked.append(
                    f"{key_label}s assigned {model} must share one K/phi/evidence tuple; "
                    "the current solver has one material field per label")
    if valid_ids - seen:
        blocked.append(f"material_assignments does not cover every {key_label}: " + ", ".join(sorted(valid_ids - seen)))
    if porous_total == 0:
        blocked.append("no class is assigned HIGH_K_POROUS or LOW_K_POROUS; M1 porous scenario is empty")
    risk = template.get("risk_and_uncertainty") or {}
    if not risk.get("acknowledged"):
        blocked.append("risk_and_uncertainty.acknowledged must be true")
    if not isinstance(risk.get("known_limitations"), list) or not risk.get("known_limitations"):
        blocked.append("risk_and_uncertainty.known_limitations must be a non-empty list")
    base = template.get("base_conditions") or {}
    if base.get("base_assignment_sha256") != current_active_sha:
        warnings.append("base_conditions.base_assignment_sha256 does not match the active M0 assignment")
    # A template hash is deliberately computed over content, not the timestamp.
    content = {k: v for k, v in template.items() if k not in ("template_hash", "case_signature", "updated_at")}
    digest = hashlib.sha256(canonical(content).encode("utf-8")).hexdigest()
    case_sig = "M1:" + hashlib.sha256(canonical({
        "scenario_id": "M1", "project_id": project.name,
        "assignments": template.get("material_assignments"),
        "effective_area": scope.get("effective_area"),
        "base_assignment_sha256": base.get("base_assignment_sha256"),
    }).encode("utf-8")).hexdigest()
    ready = not blocked and complete_porous == porous_total and porous_total > 0
    return {
        "status": "READY_FOR_REVIEW_NOT_EXECUTED" if ready else "INCOMPLETE_TEMPLATE",
        "execution_allowed": False,
        "runner_available": True,
        "ready_to_submit": ready,
        "execution_blocker": (
            "template is complete; submit explicitly to create an independent M1 project"
            if ready else "; ".join(blocked)
        ),
        "porous_classes_total": porous_total,
        "porous_classes_complete": complete_porous,
        "blocked_reasons": blocked,
        "warnings": warnings,
        "template_hash": digest,
        "case_signature": case_sig,
        "M0_active_assignment_sha256": current_active_sha,
        "distinct_from_M0_signature": current_active_sha is None or case_sig != current_active_sha,
        "M0_modified": False,
    }


def get_m1_template(project_id: str) -> dict:
    project = project_dir(project_id)
    receipt_path = project / "input" / "import_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    active_path = project / "model" / "flow_assignment.json"
    active = json.loads(active_path.read_text(encoding="utf-8")) if active_path.is_file() else None
    path = _m1_template_path(project)
    if path.is_file():
        template = json.loads(path.read_text(encoding="utf-8"))
        source = "stored"
    else:
        template = _m1_default_template(project, receipt, active)
        source = "generated_not_saved"
    return {"project_id": project.name, "path": str(path.relative_to(project)),
            "source": source, "template": template,
            "validation": _m1_validation(template, project, receipt, active)}


def save_m1_template(payload: dict) -> dict:
    project = project_dir(str(payload.get("project_id", "")))
    receipt_path = project / "input" / "import_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    active_path = project / "model" / "flow_assignment.json"
    active = json.loads(active_path.read_text(encoding="utf-8")) if active_path.is_file() else None
    template = payload.get("template")
    if not isinstance(template, dict):
        raise ValueError("template must be a JSON object")
    validation = _m1_validation(template, project, receipt, active)
    if validation["status"] == "INVALID":
        raise ValueError("; ".join(validation["blocked_reasons"]))
    if template.get("schema_version") != "ctpro-M1-porous-scenario-template/1.0":
        raise ValueError("template schema_version is invalid")
    if template.get("template_kind") != "M1_POROUS_SCENARIO" or template.get("scenario_id") != "M1":
        raise ValueError("template_kind/scenario_id must identify M1_POROUS_SCENARIO")
    if template.get("project_id") != project.name:
        raise ValueError("template project_id does not match selected project")
    if template.get("status") != "TEMPLATE_NOT_EXECUTED":
        raise ValueError("M1 status must remain TEMPLATE_NOT_EXECUTED")
    execution = template.get("execution") or {}
    if execution.get("allowed") is not False or execution.get("solver_called") is not False:
        raise ValueError("M1 execution flags must remain false; this workbench does not run M1")
    path = _m1_template_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        old_bytes = path.read_bytes()
        old_hash = hashlib.sha256(old_bytes).hexdigest()
        archive = project / "model" / "M1_template_history" / f"M1_scenario.template.{old_hash[:12]}.json"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.is_file():
            archive.write_bytes(old_bytes)
    template = dict(template)
    template["updated_at"] = now()
    template["template_hash"] = validation["template_hash"]
    template["case_signature"] = validation["case_signature"]
    path.write_text(json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    validation = _m1_validation(template, project, receipt, active)
    return {"project_id": project.name, "path": str(path.relative_to(project)),
            "saved": True, "template": template, "validation": validation,
            "execution": "not_started_template_only", "M0_modified": False}


def _m1_target_project_id(source_id: str, template: dict, requested: str = "") -> str:
    if requested:
        if not PROJECT_NAME_RE.fullmatch(requested):
            raise ValueError("M1 target project id must be 1-80 chars: letters, digits, dot, underscore, hyphen")
        if (PROJECTS_ROOT / requested).exists():
            raise ValueError(f"M1 target project already exists: {requested}")
        return requested
    label = str(template.get("scenario_name") or "materials")
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")[:40] or "materials"
    base = f"{source_id}_M1_{label}"[:80]
    candidate = base
    n = 2
    while (PROJECTS_ROOT / candidate).exists():
        suffix = f"_{n}"
        candidate = base[:80 - len(suffix)] + suffix
        n += 1
    return candidate


def _m1_row_key(row: dict) -> str:
    if row.get("hydraulic_domain_id") is not None:
        return str(row["hydraulic_domain_id"])
    return str(row.get("structure_class_id"))


def _m1_effective_models(template: dict) -> tuple[dict[str, str], dict[str, dict]]:
    """Map explicit M1 rows to solver labels and one K/phi tuple per label."""
    models: dict[str, str] = {}
    values: dict[str, dict] = {}
    scenario_map = {"solid": "IMPERMEABLE_SOLID", "resolved": "RESOLVED_VOID",
                    "high_k": "HIGH_K_POROUS", "low_k": "LOW_K_POROUS"}
    for row in template.get("material_assignments", []):
        cid = _m1_row_key(row)
        model = str(row.get("m1_flow_model", "UNCERTAIN"))
        if model == "UNCERTAIN":
            scenario = str(row.get("uncertain_scenario", "error"))
            if scenario not in scenario_map:
                raise ValueError(f"row {cid}: UNCERTAIN must resolve to solid/resolved/high_k/low_k")
            model = scenario_map[scenario]
        models[cid] = model
        if model in ("HIGH_K_POROUS", "LOW_K_POROUS"):
            values.setdefault(model, {
                "k_effective_m2": float(row["k_effective_m2"]),
                "phi": float(row["phi"]),
                "evidence": row.get("evidence", {}),
                "uncertainty": row.get("uncertainty", {}),
                "risk_flags": row.get("risk_flags", []),
            })
    return models, values


def create_m1_project(payload: dict) -> dict:
    """Create a new, independent M1 project and submit its first case.

    The source project's M0 assignment, labels, fields and results are never
    modified. The target project receives a fresh A package copy, fresh labels
    and a new assignment/case ID.
    """
    source = project_dir(str(payload.get("project_id", "")))
    receipt_path = source / "input" / "import_receipt.json"
    if not receipt_path.is_file():
        raise ValueError("M1 requires a source project with an A package receipt")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    active_path = source / "model" / "flow_assignment.json"
    if not active_path.is_file():
        raise ValueError("M1 requires an active reviewed M0 assignment to inherit fluid/boundary conditions")
    active = json.loads(active_path.read_text(encoding="utf-8"))
    template = payload.get("template")
    if template is None:
        template_path = _m1_template_path(source)
        if not template_path.is_file():
            raise ValueError("no M1 template has been saved")
        template = json.loads(template_path.read_text(encoding="utf-8"))
    validation = _m1_validation(template, source, receipt, active)
    if not validation.get("ready_to_submit"):
        raise ValueError("M1 template is not ready: " + "; ".join(validation.get("blocked_reasons", [])))
    if receipt.get("package_kind") != "structure_data_package":
        raise ValueError("M1 runner currently requires a structure_data_package source project")
    target_id = _m1_target_project_id(source.name, template, str(payload.get("target_project_id", "")).strip())
    source_pkg = source / "input" / "A_package"
    if not source_pkg.is_dir():
        raise ValueError("source project has no input/A_package")
    source_package_sha = sha256(source_pkg / "manifest.json") if (source_pkg / "manifest.json").is_file() else None

    created = create_project({"parent": str(PROJECTS_ROOT), "name": target_id})
    target = project_dir(target_id)
    try:
        imported = import_project_package({"project_id": target_id, "package": str(source_pkg)})
        target_receipt = imported["receipt"]
        audit = json.loads((target / "model" / "structure.json").read_text(encoding="utf-8"))
        models, material_values = _m1_effective_models(template)
        label_path = target / "model" / "flow_label.vti"
        geometry_path = target / "model" / "solver_geometry.vti"
        package_root = target / target_receipt.get("a_package_root", "input/A_package")
        hydraulic_mode = str(template.get("mapping_mode", "structure_class")) == "hydraulic_domain"
        if hydraulic_mode:
            generated = build_flow_labels_from_hydraulic(
                package_root, audit, label_path, geometry_path,
                {int(k): v for k, v in models.items()})
        else:
            generated = build_flow_labels(package_root, audit, models, label_path, geometry_path)
        high = material_values.get("HIGH_K_POROUS", {})
        low = material_values.get("LOW_K_POROUS", {})
        uncertain_used = any(str(r.get("m1_flow_model")) == "UNCERTAIN"
                             for r in template.get("material_assignments", []))
        assignment = {
            "schema_version": "ctpro-B-flow-assignment/2.0",
            "project_id": target_id,
            "generated_by": "B_M1_runner",
            "created_at": now(),
            "status": "active_reviewed_m1",
            "effective": True,
            "case_kind": receipt.get("case_kind") or active.get("case_kind") or target_receipt.get("case_kind", "not_classified"),
            "source_package_kind": "structure_data_package",
            "source_labels": str(label_path),
            "source_labels_sha256": generated["flow_labels_sha256"],
            "flow_label_counts": generated["flow_label_counts"],
            "porous_present": bool(generated["porous_present"]),
            "interpretation": {
                "mode": "M1_explicit_material_scenario",
                "analysis_mode": "m1_porous_medium",
                "mapping_mode": template.get("mapping_mode", "structure_class"),
                "class_models": models,
                "m1_flow_models": {_m1_row_key(r): r.get("m1_flow_model")
                                   for r in template.get("material_assignments", [])},
                "m1_uncertain_scenarios": {_m1_row_key(r): r.get("uncertain_scenario")
                                           for r in template.get("material_assignments", [])},
                "source_project": source.name,
                "notes": "M1 material values are explicit user inputs; they were not inferred from CT gray or A class names.",
            },
            "generated_geometry": str(geometry_path),
            "generated_flow_labels_sha256": generated["flow_labels_sha256"],
            "material_model": {
                "HIGH_K_POROUS": {
                    "k_effective_m2": float(high.get("k_effective_m2", 0.0)),
                    "phi": float(high.get("phi", 0.0)),
                    "evidence": "M1_" + str((high.get("evidence") or {}).get("status", "UNSET")),
                    "used": bool(generated["flow_label_counts"].get("HIGH_K_POROUS", 0)),
                },
                "LOW_K_POROUS": {
                    "k_effective_m2": float(low.get("k_effective_m2", 0.0)),
                    "phi": float(low.get("phi", 0.0)),
                    "evidence": "M1_" + str((low.get("evidence") or {}).get("status", "UNSET")),
                    "used": bool(generated["flow_label_counts"].get("LOW_K_POROUS", 0)),
                },
                "IMPERMEABLE_SOLID": "bounce_back",
                "RESOLVED_VOID": "explicit_bgk",
                "UNCERTAIN": {"scenario": "resolved" if uncertain_used else "error",
                               "source_count": 0},
                "structure_classes": models,
                "openlb_material_ids": {"10": 1, "20": 7, "30": 8, "40": 2},
                "k_mapping": "K_model_field = K_effective * phi",
            },
            "m1_scenario": {
                "scenario_id": template.get("scenario_id"),
                "scenario_name": template.get("scenario_name", ""),
                "source_project": source.name,
                "source_project_path": str(source),
                "source_package_manifest_sha256": source_package_sha,
                "template_hash": validation.get("template_hash"),
                "case_signature": validation.get("case_signature"),
                "material_values": material_values,
                "evidence_by_class": {_m1_row_key(r): r.get("evidence", {})
                                      for r in template.get("material_assignments", [])},
                "risk_and_uncertainty": template.get("risk_and_uncertainty", {}),
                "assumed_material_assignment": True,
                "execution_requested_by": "explicit_user_action",
            },
            "fluid": active.get("fluid", {}),
            "initial_conditions": active.get("initial_conditions", {}),
            "boundary_conditions": dict(active.get("boundary_conditions", {})),
            "numerics": dict(active.get("numerics", {})),
            "notes": "Independent M1 project. Source M0 assignment, labels and results were not modified.",
        }
        if not assignment["boundary_conditions"]:
            raise ValueError("source M0 assignment has no boundary conditions")
        # A new M1 case must never resume an old M0 solution.
        assignment["numerics"]["mpi_ranks"] = int(payload.get("mpi", assignment["numerics"].get("mpi_ranks", preferred_mpi_ranks())))
        validate_mpi_request(assignment["numerics"]["mpi_ranks"])
        assignment["numerics"]["max_steps"] = int(payload.get("max_steps", assignment["numerics"].get("max_steps", 12000)))
        assignment["numerics"]["sample_interval"] = int(payload.get("sample_interval", assignment["numerics"].get("sample_interval", 250)))
        (target / "model" / "flow_assignment.draft.json").write_text(
            json.dumps(assignment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (target / "model" / "flow_assignment.json").write_text(
            json.dumps(assignment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (target / "model" / "M1_scenario.used.json").write_text(
            json.dumps({"template": template, "effective_models": models,
                        "material_values": material_values,
                        "validation": validation}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        (target / "model" / "material_model.json").write_text(json.dumps({
            "project_id": target_id,
            "case_kind": assignment["case_kind"],
            "m1_source_project": source.name,
            "m1_template_hash": validation.get("template_hash"),
            "label_counts": generated["flow_label_counts"],
            "porous_present": generated["porous_present"],
            "mapping": assignment["material_model"],
            "material_values": material_values,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        project_json = json.loads((target / "project.json").read_text(encoding="utf-8"))
        project_json.update(
            assignment_status="ACTIVE_REVIEWED_M1",
            active_assignment="model/flow_assignment.json",
            active_assignment_sha256=sha256(target / "model" / "flow_assignment.json"),
            m1_scenario=template.get("scenario_name", "M1"),
            m1_source_project=source.name,
            m1_template_hash=validation.get("template_hash"),
            m1_case_signature=validation.get("case_signature"),
            notes="Independent M1 project created from an explicit template; M0 was not modified.",
        )
        (target / "project.json").write_text(json.dumps(project_json, indent=2) + "\n", encoding="utf-8")
        submit = bool(payload.get("submit", True))
        job = run_project({"project_id": target_id, "resume": False}) if submit else None
        return {"project_id": target_id, "project_path": str(target), "job": job,
                "submitted": submit,
                "validation": validation, "generated": generated,
                "M0_modified": False, "resume": False}
    except Exception:
        # Keep the target project for diagnosis, but never touch the source M0.
        raise


def basic_project_analysis(payload: dict) -> dict:
    project = project_dir(str(payload.get('project_id','')))
    if not ANALYSIS_PY.is_file():
        raise ValueError('scientific analysis environment is unavailable')
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    proc=subprocess.run([str(ANALYSIS_PY),'-B',str(ROOT/'tools/v190/basic_analysis.py'),
                         '--project',project.name,'--projects-root',str(PROJECTS_ROOT)],
                        cwd=ROOT,env=env,capture_output=True,text=True,timeout=180)
    if proc.returncode:
        raise ValueError('basic structural analysis failed: '+(proc.stderr or proc.stdout)[-2000:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def geometry_project_analysis(payload: dict) -> dict:
    project = project_dir(str(payload.get('project_id','')))
    source_run = str(payload.get('source_run_id') or '')
    if not source_run:
        raise ValueError('select a basic structural or regional graph run first')
    ProjectResultStore(PROJECTS_ROOT).read_manifest(project.name,source_run)
    rid='geometry_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    code=('import sys; from tools.v190.geometry_project import build; '
          'from project_results import ProjectResultStore; '
          'build(sys.argv[1],sys.argv[2],sys.argv[3],store=ProjectResultStore(sys.argv[4]))')
    # A 400^3 full-volume structural build routinely exceeds five minutes on
    # this workstation (porespy partition, region geometry, tortuosity and the
    # independent network reference).  The old fixed 300 s limit killed a
    # healthy calculation mid-way and left a RUNNING/partial run behind.
    timeout_s=int(os.environ.get("CTPRO_GEOMETRY_TIMEOUT", "1800"))
    try:
        proc=subprocess.run([str(ANALYSIS_PY),'-B','-c',code,project.name,rid,source_run,str(PROJECTS_ROOT)],
                            cwd=ROOT,env=env,capture_output=True,text=True,timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        try:
            ProjectResultStore(PROJECTS_ROOT).update_run(
                project.name, rid, status="PARTIAL_TIMEOUT",
                parameters={"timeout_s": timeout_s,
                            "note": "structural geometry exceeded the configured timeout; artifacts are partial"})
        except Exception:
            pass
        raise ValueError(
            f"structural geometry timed out after {timeout_s}s; the partial run is marked PARTIAL_TIMEOUT. "
            "400^3 full-volume geometry is heavy: retry with a larger CTPRO_GEOMETRY_TIMEOUT, "
            "or select a smaller reviewed ROI.") from exc
    if proc.returncode:
        raise ValueError('structural geometry analysis failed: '+(proc.stderr or proc.stdout)[-2000:])
    result=json.loads(proc.stdout.strip().splitlines()[-1]);result['run_id']=rid
    return result


def prepare_project_flow(payload: dict) -> dict:
    project=project_dir(str(payload.get('project_id','')))
    rid=str(payload.get('run_id') or '')
    manifest=ProjectResultStore(PROJECTS_ROOT).read_manifest(project.name,rid)
    if not manifest.get('solver_attempt_directory'):
        raise ValueError('该 run 是分析/结构结果，没有求解 attempt；请选择 flow_* 流动 run')
    if manifest.get('status') in ('RUNNING','QUEUED','QUEUED_WAITING_FOR_SLOT','CANCELLING'):
        raise ValueError('该流动 run 尚未结束，请等待任务完成后再准备流场')
    attempt=project/str(manifest.get('solver_attempt_directory'))
    if not (attempt/'summary.json').is_file():
        raise ValueError('该 flow run 没有 summary.json（任务未完成或已中断），请重新运行流动任务后再准备流场')
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    code=('import sys,json; from tools.v190.prepare_flow import prepare_run; '
          'from project_results import ProjectResultStore; '
          'result=prepare_run(sys.argv[1],sys.argv[2],store=ProjectResultStore(sys.argv[3]),make_flux=True); '
          'print(json.dumps(result))')
    proc=subprocess.run([str(ANALYSIS_PY),'-B','-c',code,project.name,rid,str(PROJECTS_ROOT)],
                        cwd=ROOT,env=env,capture_output=True,text=True,timeout=600)
    if proc.returncode:raise ValueError('flow-field preparation failed: '+(proc.stderr or proc.stdout)[-2000:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _actual_roi_face_area(project: Path, receipt: dict, axis: str) -> tuple[float,str]:
    shape=receipt.get('shape_zyx') or []
    spacing=receipt.get('spacing_m_xyz') or []
    root=project/str(receipt.get('a_package_root','input/A_package'))
    mask_path=root/'arrays/roi_mask.uint8.raw'
    if len(shape)==3 and len(spacing)==3 and mask_path.is_file():
        nz,ny,nx=map(int,shape);mask=mask_path.read_bytes()
        if len(mask)!=nz*ny*nx:raise ValueError('ROI mask byte count does not match shape')
        if axis=='x':count=sum(bool(mask[(z*ny+y)*nx]) for z in range(nz) for y in range(ny));area=spacing[1]*spacing[2]
        elif axis=='y':count=sum(bool(mask[z*ny*nx+x]) for z in range(nz) for x in range(nx));area=spacing[0]*spacing[2]
        else:count=sum(bool(v) for v in mask[:ny*nx]);area=spacing[0]*spacing[1]
        return float(count*area),'original_valid_ROI_face_not_pore_area'
    old=(receipt.get('structure') or {}).get('roi_face_area_m2',{}).get(axis,{})
    return float(old.get('low',0) or 0),'recorded_ROI_face_area' if old else 'bbox_fallback'


def runtime_preflight() -> None:
    """Fail with an actionable message instead of an MPI /tmp traceback."""
    for name in ("/tmp", "/var/tmp"):
        path = Path(name)
        if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
            raise ValueError(
                f"运行环境缺少可写目录 {name}；请以 root 执行 "
                f"mkdir -p {name} && chmod 1777 {name} 后重试")
    shm = Path("/dev/shm")
    if not shm.exists() or not os.access(shm, os.W_OK | os.X_OK):
        raise ValueError("运行环境缺少可写 /dev/shm；请检查 WSL /run/shm 挂载后重试")


def run_project(payload: dict) -> dict:
    runtime_preflight()
    project = project_dir(str(payload.get("project_id", "")))
    active_path = project / "model" / "flow_assignment.json"
    if not active_path.is_file():
        raise ValueError("project assignment is not reviewed/active")
    assignment = json.loads(active_path.read_text(encoding="utf-8"))
    if not assignment.get("effective"):
        raise ValueError("project assignment is a draft, not active")
    project_json = json.loads((project / "project.json").read_text(encoding="utf-8"))
    receipt_path = project / "input" / "import_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    flow_axis = assignment.get("boundary_conditions", {}).get("flow_axis", "x")
    structure_roi = receipt.get("structure", {})
    effective_area = float((structure_roi.get("roi_face_area_m2", {}).get(flow_axis, {}) or {}).get("low", 0.0) or 0.0)
    effective_area,effective_area_source=_actual_roi_face_area(project,receipt,flow_axis)
    solver_geometry = project / "model" / "solver_geometry.vti"
    source_geometry = project / "model" / "geometry.vti"
    if not source_geometry.is_file():
        receipt_path = project / "input" / "import_receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
        source_geometry = project / str(receipt.get("geometry", "input/A_package/geometry.vti"))
    material_model = assignment.get("material_model", {})
    porous = bool(assignment.get("porous_present"))
    high_k = float(material_model.get("HIGH_K_POROUS", {}).get("k_effective_m2", 0) or 0)
    high_phi = float(material_model.get("HIGH_K_POROUS", {}).get("phi", 0) or 0)
    low_k = float(material_model.get("LOW_K_POROUS", {}).get("k_effective_m2", 0) or 0)
    low_phi = float(material_model.get("LOW_K_POROUS", {}).get("phi", 0) or 0)
    # OpenLB requires positive porous flags even when the reviewed labels contain
    # no porous class. These neutral values are never applied to a cell and are
    # marked unused in the result context.
    if not porous:
        high_k, high_phi, low_k, low_phi = 1e-12, 1.0, 1e-12, 1.0
    job_payload = {
        "case_id": project.name,
        "geometry": str(solver_geometry if solver_geometry.is_file() else source_geometry),
        "source_geometry": str(source_geometry),
        "labels": str(project / "model" / "flow_label.vti"),
        "case_kind": assignment.get("case_kind") or project_json.get("case_kind") or "not_classified",
        "package_kind": assignment.get("source_package_kind") or project_json.get("package_kind") or "",
        "material_interpretation": assignment.get("interpretation"),
        "m1_scenario": {**(assignment.get("m1_scenario") or {}),
                        "scenario_model": project_json.get("scenario_model"),
                        "scenario_assumption": project_json.get("scenario_assumption"),
                        "derived_from": project_json.get("derived_from")},
        "scenario_model": project_json.get("scenario_model", ""),
        "scenario_test_only": bool(project_json.get("scenario_test_only", False)),
        "effective_area_m2": effective_area,
        "effective_area_source": effective_area_source,
        "material_evidence": {
            "HIGH_K_POROUS": {**material_model.get("HIGH_K_POROUS", {}), "used": bool(material_model.get("HIGH_K_POROUS", {}).get("used"))},
            "LOW_K_POROUS": {**material_model.get("LOW_K_POROUS", {}), "used": bool(material_model.get("LOW_K_POROUS", {}).get("used"))},
            "resolved_void": "explicit_bgk",
            "solid": "bounce_back",
            "uncertain": material_model.get("UNCERTAIN", {}),
        },
        "rho": assignment["fluid"]["density_kg_m3"],
        "mu": assignment["fluid"]["dynamic_viscosity_Pa_s"],
        "fluid_properties": assignment["fluid"].get("properties_metadata") or {},
        "delta_p": assignment["boundary_conditions"]["delta_p_Pa"],
        "initial_pressure": assignment["initial_conditions"]["pressure_gauge_Pa"],
        "initial_ux": assignment["initial_conditions"]["velocity_m_s"][0],
        "initial_uy": assignment["initial_conditions"]["velocity_m_s"][1],
        "initial_uz": assignment["initial_conditions"]["velocity_m_s"][2],
        "axis": assignment["boundary_conditions"]["flow_axis"],
        "inlet_type": "pressure", "outlet_type": "pressure",
        "tau": assignment["numerics"]["tau"],
        "high_k": high_k,
        "high_phi": high_phi,
        "low_k": low_k,
        "low_phi": low_phi,
        "uncertain_mode": assignment["material_model"]["UNCERTAIN"]["scenario"],
        "max_steps": assignment["numerics"]["max_steps"],
        "sample_interval": assignment["numerics"]["sample_interval"],
        "reservoir_layers": assignment["numerics"]["reservoir_layers"],
        "mpi": assignment["numerics"]["mpi_ranks"],
        "resume": bool(payload.get("resume", True)),
        "output_root": str(project / "results" / "flow"),
        "project_id": project.name,
        "geochemistry_selection": (
            json.loads((project / "model" / "geochemistry_selection.json").read_text(
                encoding="utf-8"))
            if (project / "model" / "geochemistry_selection.json").is_file() else {}),
    }
    overrides = {}
    if payload.get("mpi") is not None:
        mpi_override = parse_int(payload, "mpi", preferred_mpi_ranks(), 1, 64)
        validate_mpi_request(mpi_override)
        job_payload["mpi"] = mpi_override
        job_payload["resume"] = False
        overrides["mpi"] = mpi_override
    if payload.get("max_steps") is not None:
        steps_override = parse_int(payload, "max_steps", 12000, 1, 2_000_000)
        job_payload["max_steps"] = steps_override
        job_payload["resume"] = False
        overrides["max_steps"] = steps_override
    if payload.get('axis') is not None:
        axis=str(payload['axis']).lower()
        if axis not in ('x','y','z'):raise ValueError('axis must be x, y or z')
        job_payload['axis']=axis;overrides['axis']=axis
        area,area_source=_actual_roi_face_area(project,receipt,axis)
        job_payload['effective_area_m2']=area
        job_payload['effective_area_source']=area_source
    if payload.get('delta_p') is not None:
        job_payload['delta_p']=parse_float(payload,'delta_p',1.0,1e-15)
        overrides['delta_p']=job_payload['delta_p']
    for key in ('native_populations','checkpoint_interval','context','bbox_zyx','geometry_source_run_id'):
        if key in payload:job_payload[key]=payload[key]
    if payload.get('restart_from'):
        job_payload['restart_from']=payload['restart_from'];job_payload['resume']=False
    # enqueue hashes validated inputs and registers the project run before a
    # worker may see the job. A store failure is an error, never legacy fallback.
    result = enqueue(job_payload)
    project_json = json.loads((project / "project.json").read_text(encoding="utf-8"))
    project_json["last_job_id"] = result["id"]
    project_json["last_run_requested_at"] = now()
    project_json["last_run_overrides"] = overrides
    project_json["binary_no_span_policy"] = "not_used_for_effective_porous_cases"
    (project / "project.json").write_text(json.dumps(project_json, indent=2) + "\n", encoding="utf-8")
    return result


def normalize_job(payload: dict) -> dict:
    for key in ("permeability_tensor", "high_k_tensor", "low_k_tensor", "anisotropy"):
        if key in payload:
            raise ValueError("anisotropic tensor K is not implemented; refusing to average it silently")
    geometry = read_path(str(payload.get("geometry", "")))
    if geometry.suffix.lower() != ".vti":
        raise ValueError("geometry must be a .vti file")
    labels_raw = str(payload.get("labels", "")).strip()
    labels = read_path(labels_raw) if labels_raw else None
    shape = payload.get("shape_zyx")
    if shape is not None:
        shape = [int(v) for v in shape]
    material = bool(labels)
    axis = str(payload.get("axis", "x")).lower()
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be x, y or z")
    uncertain_mode = str(payload.get("uncertain_mode", "error"))
    if uncertain_mode not in ("error", "solid", "resolved", "high_k", "low_k"):
        raise ValueError("uncertain_mode must be error, solid, resolved, high_k or low_k")
    rho = parse_float(payload, "rho", 1000.0, 1e-12)
    mu = parse_float(payload, "mu", 1e-3, 1e-15)
    fluid_meta = _fluid_metadata(payload, rho, mu)
    dp = parse_float(payload, "delta_p", 1.0, 1e-15)
    initial_pressure = parse_float(payload, "initial_pressure", 0.0)
    initial_ux = parse_float(payload, "initial_ux", 0.0)
    initial_uy = parse_float(payload, "initial_uy", 0.0)
    initial_uz = parse_float(payload, "initial_uz", 0.0)
    inlet_type = str(payload.get("inlet_type", "pressure"))
    outlet_type = str(payload.get("outlet_type", "pressure"))
    if inlet_type != "pressure" or outlet_type != "pressure":
        raise ValueError("only pressure inlet/outlet boundary conditions are implemented")
    tau = parse_float(payload, "tau", 0.8, 0.5000001, 1.999)
    high_k = parse_float(payload, "high_k", 0.0, 0.0)
    high_phi = parse_float(payload, "high_phi", 0.0, 0.0, 1.0)
    low_k = parse_float(payload, "low_k", 0.0, 0.0)
    low_phi = parse_float(payload, "low_phi", 0.0, 0.0, 1.0)
    if material:
        if high_k <= 0 or low_k <= 0:
            raise ValueError("material mode requires positive high_k and low_k")
        if high_phi <= 0 or low_phi <= 0:
            raise ValueError("material mode requires 0 < high_phi/low_phi <= 1")
    max_steps = parse_int(payload, "max_steps", 12000, 1, 2_000_000)
    sample_interval = parse_int(payload, "sample_interval", 1000, 1, 1_000_000)
    reservoir_layers = parse_int(payload, "reservoir_layers", 3, 0, 20)
    mpi = parse_int(payload, "mpi", preferred_mpi_ranks(), 1, 64)
    validate_mpi_request(mpi)
    output_root = str(payload.get("output_root", "")).strip()
    if output_root:
        out = Path(output_root).expanduser().resolve()
        if not any(within(out, root) for root in (PROJECTS_ROOT, RUNS)):
            raise ValueError(f"output_root must be a project results directory or runs/gui: {out}")
        output_root = str(out)
    else:
        output_root = str(RUNS)
    project_id = str(payload.get("project_id", "")).strip()
    if project_id:
        project_dir(project_id)  # validate existence and containment
    case_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(payload.get("case_id", "gui_case")))[:80] or "gui_case"
    case_kind = str(payload.get("case_kind", "not_classified"))
    if case_kind not in ("real_CT", "synthetic", "not_classified"):
        raise ValueError("case_kind must be real_CT, synthetic or not_classified")
    interpretation = payload.get("material_interpretation")
    if interpretation is not None and not isinstance(interpretation, dict):
        raise ValueError("material_interpretation must be an object")
    evidence = payload.get("material_evidence")
    if evidence is not None and not isinstance(evidence, dict):
        raise ValueError("material_evidence must be an object")
    m1_scenario = payload.get("m1_scenario")
    if m1_scenario is not None and not isinstance(m1_scenario, dict):
        raise ValueError("m1_scenario must be an object")
    source_geometry = str(payload.get("source_geometry", "")).strip()
    if source_geometry:
        source_geometry = str(read_path(source_geometry))
    else:
        source_geometry = str(geometry)
    effective_area = parse_float(payload, "effective_area_m2", 0.0, 0.0)
    if not math.isfinite(effective_area):
        raise ValueError("effective_area_m2 must be finite")
    effective_area_source = str(payload.get("effective_area_source", "bbox_fallback"))
    restart = str(payload.get('restart_from') or '').strip()
    if restart:
        prefix = Path(restart).expanduser().resolve()
        allowed = project_dir(project_id) if project_id else RUNS.resolve()
        if not within(prefix,allowed) or not Path(str(prefix)+'.meta').is_file():
            raise ValueError('restart_from must name a project checkpoint prefix with .meta metadata')
        restart=str(prefix)
    native = payload.get('native_populations',False)
    if not isinstance(native,bool):raise ValueError('native_populations must be a JSON boolean')
    checkpoint_interval=parse_int(payload,'checkpoint_interval',5000,0,2_000_000)
    context=payload.get('context') or {}
    if not isinstance(context,dict):raise ValueError('context must be an object')
    context=dict(context)
    bbox=payload.get('bbox_zyx') or context.get('bbox_zyx')
    if bbox is not None:
        if len(bbox)!=6 or any(int(v)!=v for v in bbox):raise ValueError('bbox_zyx requires six integer half-open bounds')
        bbox=list(map(int,bbox))
        if any(bbox[i]<0 or bbox[i]>=bbox[i+1] for i in (0,2,4)):raise ValueError('invalid bbox_zyx bounds')
        if context.get('bbox_zyx') is not None and list(context['bbox_zyx'])!=bbox:raise ValueError('context and submission bbox disagree')
        context['bbox_zyx']=bbox
    return {
        'context':context,'bbox_zyx':bbox,'geometry_source_run_id':payload.get('geometry_source_run_id'),
        'restart_from':restart,'checkpoint_interval':checkpoint_interval,'native_populations':native,
        "case_id": case_name,
        "project_id": project_id,
        "output_root": output_root,
        "geometry": str(geometry),
        "geometry_sha256": sha256(geometry),
        "source_geometry": source_geometry,
        "source_geometry_sha256": sha256(Path(source_geometry)),
        "effective_area_m2": effective_area,
        "effective_area_source": effective_area_source,
        "labels": str(labels) if labels else "",
        "labels_sha256": sha256(labels) if labels else "",
        "shape_zyx": shape,
        "material_mode": material,
        "case_kind": case_kind,
        "package_kind": str(payload.get("package_kind", "")),
        "material_interpretation": interpretation or {},
        "material_evidence": evidence or {},
        "m1_scenario": m1_scenario or {},
        "scenario_model": str(payload.get("scenario_model", "")),
        "scenario_test_only": bool(payload.get("scenario_test_only", False)),
        "rho": rho, "mu": mu, "fluid_properties": fluid_meta,
        "delta_p": dp, "tau": tau,
        "initial_pressure": initial_pressure, "initial_ux": initial_ux,
        "initial_uy": initial_uy, "initial_uz": initial_uz,
        "inlet_type": inlet_type, "outlet_type": outlet_type,
        "high_k": high_k, "high_phi": high_phi, "low_k": low_k, "low_phi": low_phi,
        "uncertain_mode": uncertain_mode, "axis": axis,
        "max_steps": max_steps, "sample_interval": sample_interval,
        "reservoir_layers": reservoir_layers, "mpi": mpi,
        "resume": bool(payload.get("resume", True)),
        "geochemistry_selection": payload.get("geochemistry_selection") or {},
    }


def job_config_hash(job: dict) -> str:
    keys = (
        "geometry_sha256", "source_geometry_sha256", "labels_sha256", "shape_zyx", "material_mode",
        "case_kind", "package_kind", "material_interpretation", "material_evidence",
        "m1_scenario", "scenario_model", "scenario_test_only", "effective_area_m2", "effective_area_source",
        "rho", "mu", "fluid_properties", "delta_p", "tau", "initial_pressure", "initial_ux", "initial_uy", "initial_uz",
        "inlet_type", "outlet_type", "high_k", "high_phi", "low_k", "low_phi", "uncertain_mode",
        "axis", "max_steps", "sample_interval", "reservoir_layers", "mpi",
        "checkpoint_interval", "native_populations",
    )
    fields = {k: job.get(k, {} if k == "fluid_properties" else None) for k in keys}
    return hashlib.sha256(canonical(fields).encode("utf-8")).hexdigest()


def make_case_id(job: dict) -> tuple[str, str]:
    cfg_hash = job_config_hash(job)
    cid = "wb_" + hashlib.sha256((cfg_hash + solver_hash()).encode("utf-8")).hexdigest()[:16]
    return cid, cfg_hash


def materialize_labels(job: dict, case_dir: Path) -> Path | None:
    if not job["material_mode"]:
        return None
    src = Path(job["labels"])
    if src.suffix.lower() != ".raw":
        return src
    if not job.get("shape_zyx"):
        raise ValueError("raw labels need shape_zyx")
    geom = parse_vti(Path(job["geometry"]))["header"]
    out = case_dir / "input_labels.vti"
    case_dir.mkdir(parents=True, exist_ok=True)
    raw_labels_to_vti(src, job["shape_zyx"], out, geom["spacing"], geom["origin"])
    job["labels"] = str(out)
    job["labels_sha256"] = sha256(out)
    return out


def _project_job_refs(job: dict) -> dict:
    pid = job.get("project_id")
    if not pid:
        return {}
    try:
        project = project_dir(pid)
    except Exception:
        return {}
    refs = {}
    for key in ("geometry", "source_geometry", "labels", "output_root", "run_dir", "restart_from", "field", "flux"):
        if job.get(key):
            path = Path(job[key]).resolve()
            if within(path, project):
                refs[key] = path.relative_to(project).as_posix()
    return refs


def _restore_project_job_refs(job: dict) -> None:
    if not job.get("project_id") or not job.get("project_relative_paths"):
        return
    try:
        project = project_dir(job['project_id'])
    except Exception:
        # The project may have been deleted from the GUI while its historical
        # job record remains. Keep the history but skip path restoration.
        job["project_missing"] = True
        return
    for key, relative in job['project_relative_paths'].items():
        if key not in ("geometry", "source_geometry", "labels", "output_root", "run_dir", "restart_from", "field", "flux"):
            continue
        path = (project / relative).resolve()
        if not within(path, project):
            raise ValueError(f"job reference escapes project: {key}")
        job[key] = str(path)


def _sync_job_run(job: dict) -> None:
    """Persist execution separately from scientific validity; legacy is read-only."""
    if not job.get("project_id") or not job.get("run_id") or job.get('external_execution'):
        return
    if ProjectResultStore is None:
        raise RuntimeError("ProjectResultStore unavailable; cannot persist project job")
    # The chemistry engine owns its live manifest/checkpoints. Do not race its
    # read-modify-write loop with queue heartbeats; queue state stays durable in jobs.json.
    if job.get('kind')=='reactive_transport' and job.get('status') in ('RUNNING','CANCELLING'):
        return
    store = ProjectResultStore(PROJECTS_ROOT,software_version=JOB_STORE_VERSION)
    refs = _project_job_refs(job)
    if refs:
        job['project_relative_paths'] = refs
    execution = {key: job.get(key) for key in (
        'id','status','created_at','started_at','finished_at','pid','pgid','exit_code',
        'error','cancel_requested','cancel_reason','mpi_requested','mpi','heartbeat',
        'resources','recovered_at','resume','waiting_for_job') if key in job}
    execution['relative_paths'] = refs
    summary = job.get('summary') or {}
    execution['solver_summary_status'] = summary.get('status')
    signature = hashlib.sha256(canonical(execution).encode()).hexdigest()
    try:
        manifest = store.read_manifest(job['project_id'],job['run_id'])
    except Exception:
        # The run directory may have been deleted through the GUI while its
        # historical job record remains.  Keep the job record, but never let
        # this crash the whole workbench on startup.
        job['run_missing'] = True
        return
    if manifest.get('job_id') not in (None,job['id']) and job.get('status') not in ('QUEUED','QUEUED_WAITING_FOR_SLOT','RUNNING','CANCELLING'):
        return  # an older terminal queue entry cannot replay over a resumed run
    if manifest.get('execution_signature') == signature:
        return
    if (JOB_STORE_VERSION and manifest.get('job_id')==job['id']
            and manifest.get('status')==job.get('status') and manifest.get('execution')
            and job.get('status') not in ('REGISTERED','QUEUED','QUEUED_WAITING_FOR_SLOT','RUNNING','CANCELLING')):
        return  # candidate terminal records already contain the accepted execution and scientific state
    fields={'job_id':job['id'],'execution_signature':signature,
            'solver_attempt_directory':refs.get('run_dir')}
    if job.get('kind')=='reactive_transport':
        fields['queue_execution']=execution
        if not (job.get('status')=='RUNNING' and manifest.get('status') in ('CREATED','QUEUED')):
            fields['status']=job.get('status')
    else:
        fields.update(status=job.get('status'),execution=execution,
                      scientific_validity={'state':'NOT_EVALUATED',
                         'reason':'Program execution/CONVERGED is separate from geometry, measurement and scientific validation.'})
    store.update_run(job['project_id'],job['run_id'],**fields)



def _register_project_flow_run(job: dict, job_id: str, checkpoint_files=()) -> None:
    if not job.get('project_id'):
        return
    if ProjectResultStore is None:
        raise RuntimeError('ProjectResultStore unavailable; project submissions are disabled')
    project = project_dir(job['project_id'])
    receipt_path = project/'input/import_receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.is_file() else {}
    project_json = json.loads((project/'project.json').read_text(encoding='utf-8'))
    source = receipt.get('source_package') or project_json.get('source_package')
    package_hash = receipt.get('source_package_sha256')
    if not package_hash and source and Path(source).is_file():
        package_hash = sha256(Path(source))
    input_hashes = {key: job[key] for key in ('geometry_sha256','source_geometry_sha256','labels_sha256') if job.get(key)}
    assignment_path=project/'model/flow_assignment.json'
    if not JOB_STORE_VERSION and assignment_path.is_file():
        input_hashes['assignment_sha256']=sha256(assignment_path)
    if receipt_path.is_file():
        input_hashes['receipt_sha256']=sha256(receipt_path)
    params = {key:job.get(key) for key in ('mpi','max_steps','sample_interval','axis','rho','mu','delta_p','tau','reservoir_layers','scenario_model','scenario_test_only','fluid_properties','material_evidence')}
    job['solver_source_sha256'] = solver_hash()
    job['solver_binary_sha256'] = sha256(SOLVER) if SOLVER.is_file() else None
    job['solver_build_identity'] = build_identity(ROOT, SOLVER)
    params['solver_build_identity'] = job['solver_build_identity']
    params['solver_binary_sha256'] = job['solver_binary_sha256']
    params['config_sha256'] = job_config_hash(job)
    params['input_refs'] = _project_job_refs(job)
    params['bbox_zyx']=job.get('bbox_zyx')
    params['geometry_source_run_id']=job.get('geometry_source_run_id')
    if JOB_STORE_VERSION:
        params['source_run_id']=job.get('geometry_source_run_id')
        if checkpoint_files:
            params['source_run_id']=job['context']['checkpoint_restart']['source_run_id']
    store = ProjectResultStore(PROJECTS_ROOT,software_version=JOB_STORE_VERSION)
    manifest = store.create_run(project.name,
        scenario_id=job.get('scenario_model') or project_json.get('scenario_model') or 'reviewed_assignment',
        title=f"Flow {project.name}", run_type='flow', status='REGISTERED',
        source_package=source, source_package_sha256=package_hash,
        input_hashes=input_hashes, solver_version=solver_hash(), parameters=params)
    job['run_id'] = manifest['run_id']
    snapshot = store.run_dir(project.name,job['run_id'])/'metadata/input_snapshot'
    snapshot.mkdir(parents=True,exist_ok=False)
    try:
        for key,filename,hashkey in (('geometry','geometry.vti','geometry_sha256'),
                                     ('source_geometry','source_geometry.vti','source_geometry_sha256'),
                                     ('labels','labels.vti','labels_sha256')):
            if not job.get(key):continue
            source_path = Path(job[key]);target=snapshot/filename
            shutil.copyfile(source_path,target)
            if sha256(target)!=job[hashkey]:
                raise ValueError(f'input changed during submission: {key}')
            job[key]=str(target)
        for path in ((receipt_path,) if JOB_STORE_VERSION else (receipt_path,assignment_path)):
            if path.is_file():shutil.copyfile(path,snapshot/path.name)
        if checkpoint_files:
            checkpoint_dir=snapshot.parent/'checkpoint_snapshot'
            checkpoint_dir.mkdir()
            for input_path,digest in checkpoint_files:
                target=checkpoint_dir/input_path.name
                with target.open('xb') as out, input_path.open('rb') as inp:
                    shutil.copyfileobj(inp,out)
                if sha256(target)!=digest:
                    raise ValueError('checkpoint changed during submission')
                relative=target.relative_to(project).as_posix()
                input_hashes[relative]=digest
                store._record(project.name,job['run_id'],'metadata',target,'checkpoint_input')
            job['restart_from']=str(checkpoint_dir/'solver_checkpoint')
            job['checkpoint_input_hashes']={name:input_hashes[name] for name in input_hashes
                                            if name.startswith(checkpoint_dir.relative_to(project).as_posix()+'/')}
    except Exception as exc:
        store.update_run(project.name,job['run_id'],status='FAILED_SUBMISSION',submission_error=str(exc))
        raise
    job['output_root'] = str(store.run_dir(project.name,job['run_id'])/'solver')
    job['project_relative_paths'] = _project_job_refs(job)
    params['input_refs'] = job['project_relative_paths']
    store.update_run(project.name,job['run_id'],parameters=params,context=job.get('context') or {},
                     input_hashes=input_hashes,solver_binary_sha256=job['solver_binary_sha256'])
    store.save_diagnostic(project.name,job['run_id'],'submission.json',
        {'job_id':job_id,'config_sha256':params['config_sha256'],
         'input_hashes':input_hashes,'parameters':params,'relative_paths':job['project_relative_paths']})


def cleanup_solver_checkpoints(run_dir: str | Path) -> int:
    """Retain project results when invoked by an older caller."""
    return 0


def sweep_terminal_checkpoints() -> dict:
    """Report the disabled legacy sweep without touching project files."""
    return {"files": 0, "bytes": 0, "skipped": "automatic project checkpoint cleanup disabled"}


def _persist_jobs_locked() -> None:
    """Synchronize canonical run manifests before publishing the durable queue."""
    RUNS.mkdir(parents=True, exist_ok=True)
    records = [JOBS[j] for j in JOB_ORDER if j in JOBS]
    for job in records:
        _sync_job_run(job)
    document={'schema_version':'ctpro-jobs/1.1','updated_at':now(),'jobs':records}
    if JOB_STORE_VERSION:
        from project_results.store import _write_json
        _write_json(JOBS_FILE,document)
    else:
        tmp = JOBS_FILE.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(document,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        os.replace(tmp,JOBS_FILE)


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def _job_process_matches(job: dict,pid) -> bool:
    try:args=Path(f'/proc/{int(pid)}/cmdline').read_bytes().split(b'\0')
    except (OSError,ValueError):return False
    if job.get('kind')=='reactive_transport':
        try:cwd=Path(f'/proc/{int(pid)}/cwd').resolve()
        except OSError:return False
        script=ROOT/'tools/v190/reactive_transport.py'
        script_matches=any((Path(os.fsdecode(a)) if Path(os.fsdecode(a)).is_absolute() else cwd/Path(os.fsdecode(a))).resolve()==script.resolve() for a in args if a.endswith(b'.py'))
        return (script_matches and
                b'--run' in args and args[args.index(b'--run')+1]==job['run_id'].encode() and
                b'--project' in args and args[args.index(b'--project')+1]==job['project_id'].encode())
    return (str(SOLVER).encode() in args and b'--output' in args and
            args[args.index(b'--output')+1]==str(job.get('run_dir','')).encode())


def _recover_process_identity(job: dict) -> None:
    if not job.get('run_dir') or job.get('status') not in ('RUNNING','CANCELLING'):return
    if job.get('pid') and _pid_alive(job['pid']) and _job_process_matches(job,job['pid']):return
    groups={}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        pid=int(proc.name)
        if not _job_process_matches(job,pid):continue
        try:pgid=os.getpgid(pid)
        except ProcessLookupError:continue
        if pgid==pid:groups[pgid]=pid
    if len(groups)==1:
        pgid,pid=next(iter(groups.items()));job.update(pid=pid,pgid=pgid,recovered_process_identity='exact recorded output/project/run command')
    elif len(groups)>1:
        raise ValueError('multiple process groups match one job; automatic recovery refused')
    else:
        job.pop('pid', None);job.pop('pgid', None)
        job['recovered_process_identity']='no matching live process'


def _reactive_terminal_summary(job: dict) -> dict:
    if job.get('kind')!='reactive_transport' or not job.get('run_id'):return {}
    try:
        manifest=ProjectResultStore(PROJECTS_ROOT).read_manifest(job['project_id'],job['run_id'])
    except Exception:
        return {}
    status=manifest.get('status')
    if status not in ('QUEUED','CREATED','RUNNING','CANCELLING'):
        return {'status':status,'exit_code':(manifest.get('queue_execution') or {}).get('exit_code'),
                'scientific_validation':manifest.get('scientific_validation'),
                'validation_levels':manifest.get('validation_levels')}
    return {}


def _external_reactive_jobs() -> list[dict]:
    """Discover canonical CLI runs as read-only history; never submit them again."""
    found=[]
    if not PROJECTS_ROOT.is_dir():return found
    for project in PROJECTS_ROOT.iterdir():
        if not (project/'project.json').is_file():continue
        for path in (project/'results').glob('*/run_manifest.json'):
            try:manifest=json.loads(path.read_text())
            except (OSError,ValueError):continue
            if manifest.get('run_type')!='reactive_transport' or not manifest.get('pid'):continue
            if manifest.get('job_id') in JOBS and not JOBS[manifest['job_id']].get('external_execution'):continue
            rid=manifest.get('run_id') or path.parent.name
            source=manifest.get('source_context') or {};params=manifest.get('parameters') or {}
            record={'id':'external_'+hashlib.sha256((project.name+rid).encode()).hexdigest()[:16],
                    'kind':'reactive_transport','external_execution':True,'project_id':project.name,'run_id':rid,
                    'case_id':rid,'status':manifest.get('status') or 'UNKNOWN','created_at':manifest.get('creation_time'),
                    'pid':manifest['pid'],'run_dir':str(path.parent),'mpi':1,'chemistry_threads':1,
                    'database_id':params.get('database_id'),'scientific_validation':manifest.get('scientific_validation'),
                    'application_scope':manifest.get('application_scope'),
                    'validation_levels':manifest.get('validation_levels')}
            for key in ('field','flux'):
                if source.get(key):record[key]=str(project/source[key])
            record['project_relative_paths']=_project_job_refs(record)
            found.append(record)
    return found


def load_jobs(*, discover_legacy: bool = True, journal_validator=None) -> None:
    """Recover queue state from disk and reconcile dead RUNNING records."""
    records: list[dict] = []
    if journal_validator is not None and JOBS_FILE.exists():
        try:
            document = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        except (ValueError,OSError) as error:
            raise ValueError(f'cannot read candidate queue journal: {JOBS_FILE}') from error
        journal_validator(document)
        records = document['jobs']
    elif JOBS_FILE.is_file():
        try:
            records = json.loads(JOBS_FILE.read_text(encoding="utf-8")).get("jobs", [])
        except Exception:
            records = []
    # Bootstrap/append from solver attempt job.json files.  This keeps old
    # runs visible even when jobs.json was written before the attempt or was
    # partially cleaned; existing ids are deduplicated.
    seen_ids = {str(d.get("id")) for d in records if d.get("id")}
    for root in ((PROJECTS_ROOT, RUNS) if discover_legacy else ()):
        if not root.is_dir():
            continue
        for jf in root.rglob("attempt_*/job.json"):
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not d.get("id") or str(d["id"]) in seen_ids:
                continue
            d.setdefault("run_dir", str(jf.parent))
            d.setdefault("project_id", d.get("case_id", ""))
            summary_path = jf.parent / "summary.json"
            if summary_path.is_file():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    if d.get("status") in ("RUNNING", "QUEUED", "CANCELLING"):
                        d["status"] = summary.get("status", "INTERRUPTED_OR_STOPPED")
                    d.setdefault("summary", summary)
                except Exception:
                    pass
            records.append(d)
            seen_ids.add(str(d["id"]))
    known_runs={(d.get('project_id'),d.get('run_id')) for d in records if d.get('run_id')}
    if discover_legacy:
        records += [d for d in _external_reactive_jobs() if (d['project_id'],d['run_id']) not in known_runs]
    with JOB_LOCK:
        JOBS.clear(); JOB_ORDER.clear()
        for d in records:
            jid = str(d.get("id", ""))
            if not jid:
                continue
            d = dict(d)
            if d.get('project_id') and not d.get('run_id') and d.get('status') in ('QUEUED','QUEUED_WAITING_FOR_SLOT'):
                d.update(status='LEGACY_REQUIRES_RESTART',
                         error='Legacy queued path has no run manifest; explicitly restart into a new canonical run.')
            _restore_project_job_refs(d)
            _recover_process_identity(d)
            chemical_terminal=_reactive_terminal_summary(d)
            if chemical_terminal:
                d['status']=chemical_terminal['status'];d['summary']=chemical_terminal
            if d.get("summary") and d.get("exit_code") is None:
                d["exit_code"] = d["summary"].get("exit_code", "unknown")
            if d.get("status") == "INTERRUPTED_OR_STOPPED" and not d.get("error"):
                d["error"] = "solver process absent after WSL/host restart; rerun required"
            if d.get("status") in ("RUNNING", "CANCELLING") and not _pid_alive(d.get("pid")):
                summary = {}
                run_dir = d.get("run_dir")
                summary_path = Path(run_dir) / "summary.json" if run_dir else None
                if summary_path and summary_path.is_file():
                    try:
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    except Exception:
                        summary = {}
                if d.get("status") == "CANCELLING" or d.get("cancel_requested"):
                    d["status"] = "CANCELLED_BY_USER"
                    d.setdefault("cancel_result", "solver process absent after restart")
                elif summary.get("status"):
                    d["status"] = summary["status"]
                    d["summary"] = summary
                else:
                    d["status"] = "INTERRUPTED_OR_STOPPED"
                    d.setdefault("error", "solver process absent after WSL/host restart; "
                                          "no checkpoint was committed, rerun required")
                d["recovered_at"] = now()
            JOBS[jid] = d
            JOB_ORDER.append(jid)
        _persist_jobs_locked()


def cancel_job(job_id: str, reason: str = "cancelled by user") -> dict:
    """Cancel exactly one job; never use a global process-name kill."""
    job_id = str(job_id or "").strip()
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise ValueError(f"job not found: {job_id}")
        terminal=_reactive_terminal_summary(job)
        if terminal:
            job['status']=terminal['status'];job['summary']=terminal
        if job.get("status") not in ("RUNNING", "CANCELLING", "QUEUED", "QUEUED_WAITING_FOR_SLOT"):
            return {"id": job_id, "status": job.get("status"), "already_terminal": True}
        job["cancel_requested"] = True
        job["cancel_reason"] = reason
        job["cancel_requested_at"] = now()
        if job.get("status") in ("QUEUED", "QUEUED_WAITING_FOR_SLOT"):
            job.update(status="CANCELLED_BY_USER", finished_at=now())
            _persist_jobs_locked()
            return {"id": job_id, "status": "CANCELLED_BY_USER", "already_terminal": False}
        proc = ACTIVE_PROCESSES.get(job_id)
        pid = job.get("pid")
        pid_alive = bool(pid) and _pid_alive(pid)
        if proc is not None and proc.poll() is not None:
            pid_alive = False
        if not pid_alive:
            job.update(status="CANCELLED_BY_USER", finished_at=now(),
                       error="cancelled; solver process was already absent")
            ACTIVE_PROCESSES.pop(job_id, None)
            _persist_jobs_locked()
            return {"id": job_id, "status": "CANCELLED_BY_USER", "already_terminal": False}
        if job.get('external_execution'):
            if not _job_process_matches(job,pid):
                raise ValueError('external PID does not match the recorded chemistry run; refusing to signal')
            os.kill(int(pid),15)
            job.update(status='CANCELLING',termination_signal='SIGTERM',termination_scope='exact external Python PID only')
            _persist_jobs_locked()
            threading.Thread(target=_monitor_recovered_job,args=(job_id,),daemon=True).start()
            return {'id':job_id,'status':'CANCELLING','pid':pid,'scope':'external PID only'}
        # The solver was launched with start_new_session=True.  After a GUI
        # restart there is no live Popen object, so identify the old process
        # group from the recorded PGID and verify it against /proc before a kill.
        if proc is None and not _job_process_matches(job,pid):
            raise ValueError('recorded PID does not match this job; refusing to kill an unrelated process')
        actual_pgid = os.getpgid(int(pid))
        recorded_pgid = job.get("pgid")
        if recorded_pgid is not None and int(recorded_pgid) != actual_pgid:
            raise ValueError(f"job {job_id}: process-group identity changed; refusing to kill")
        os.killpg(actual_pgid, 15)
        job["status"] = "CANCELLING"
        job["pgid"] = actual_pgid
        job["termination_signal"] = "SIGTERM"
        _persist_jobs_locked()
        return {"id": job_id, "status": "CANCELLING", "pgid": actual_pgid,
                "pid": pid, "already_terminal": False,
                "attached_after_restart": proc is None}


def completed_attempt(case_dir: Path, cfg_hash: str, s_hash: str) -> dict | None:
    for summary in sorted(case_dir.glob("attempt_*/summary.json")):
        try:
            d = json.loads(summary.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("status") in ("CONVERGED", "NEAR_ZERO_FLOW", "NO_SPAN", "SKIPPED_NO_SPAN") and \
           d.get("conditions_sha256") == cfg_hash and d.get("solver_source_sha256") == s_hash:
            return d
    return None


def _other_live_solver(job_id: str) -> str | None:
    with JOB_LOCK:
        for other_id in JOB_ORDER:
            if other_id == job_id:
                continue
            other = JOBS.get(other_id, {})
            if other.get("status") in ("RUNNING", "CANCELLING") and \
               _pid_alive(other.get("pid")):
                return other_id
    return None


def _geochemistry_conditions(selection: dict | None) -> dict:
    """Database choice copied into every result; never implies coupling."""
    if not selection:
        return {"status": "no_database_selected",
                "execution": "not_coupled",
                "note": "No v1.8.1 database selection was recorded for this project."}
    return {
        "status": "database_selected_not_coupled",
        "execution": "not_coupled",
        "interface_schema": "ctpro-v181-geochemistry-selection/1.0",
        "database": {
            "database_id": selection.get("database_id"),
            "display_name": selection.get("display_name"),
            "sha256": selection.get("sha256"),
            "source_path": selection.get("source_path"),
            "model_type": selection.get("model_type"),
            "selected_utc": selection.get("selected_utc"),
        },
        "note": ("The database ID and SHA-256 are recorded with the flow result. "
                 "The flow solver does not run PhreeqcRM chemistry in this version."),
    }


def execute_job(job_id: str) -> None:
    # A GUI restart can leave a solver running while the persistent queue also
    # contains a QUEUED job.  Never launch a second large solver: wait for the
    # recovered job to finish before starting this one.
    while True:
        other = _other_live_solver(job_id)
        with JOB_LOCK:
            job = JOBS.get(job_id)
            if not job:
                return
            if job.get("cancel_requested") or job.get("status") == "CANCELLED_BY_USER":
                job.update(status="CANCELLED_BY_USER", finished_at=now())
                _persist_jobs_locked()
                return
            if not other:
                break
            job.update(status="QUEUED_WAITING_FOR_SLOT", waiting_for_job=other,
                       waiting_since=now())
            _persist_jobs_locked()
        time.sleep(2)
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
    if job.get('kind')=='reactive_transport':
        return execute_reactive_job(job_id)
    with JOB_LOCK:
        job.update(status="RUNNING", started_at=now(), error="")
        _persist_jobs_locked()
    try:
        if job.get('solver_source_sha256') and solver_hash()!=job['solver_source_sha256']:
            raise ValueError('solver source changed after submission; create a new run explicitly')
        if job.get('solver_binary_sha256') and sha256(SOLVER)!=job['solver_binary_sha256']:
            raise ValueError('solver binary changed after submission; create a new run explicitly')
        captured_build=job.get('solver_build_identity') or {}
        if captured_build.get('manifest_sha256') and build_identity(ROOT, SOLVER)!=captured_build:
            raise ValueError('solver build manifest changed after submission; create a new run explicitly')
        for key,hashkey in (('geometry','geometry_sha256'),('labels','labels_sha256')):
            if job.get(key) and sha256(Path(job[key]))!=job[hashkey]:
                raise ValueError(f'frozen input hash mismatch: {key}')
        if job.get('checkpoint_input_hashes'):
            project = project_dir(job['project_id'])
            for relative,digest in job['checkpoint_input_hashes'].items():
                if sha256(project/relative)!=digest:
                    raise ValueError('frozen native checkpoint input hash mismatch')
        cid, cfg_hash = make_case_id(job)
        case_dir = Path(job.get("output_root") or RUNS) / cid
        case_dir.mkdir(parents=True, exist_ok=True)
        labels = materialize_labels(job, case_dir)
        if job.get("resume"):
            done = completed_attempt(case_dir, cfg_hash, solver_hash())
            if done:
                with JOB_LOCK:
                    job.update(status="SKIPPED_RESUME", finished_at=now(), case_id=cid,
                               summary=done, run_dir=str(case_dir))
                    _persist_jobs_locked()
                return
        attempts = sorted(p for p in case_dir.glob("attempt_*") if p.is_dir())
        run_dir = case_dir / f"attempt_{len(attempts) + 1:03d}"
        run_dir.mkdir(parents=True, exist_ok=False)
        with JOB_LOCK:
            job['run_dir']=str(run_dir)
            _persist_jobs_locked()
        conditions = {
            "schema_version": "ctpro-workbench/1.9",
            "project_id": job.get("project_id"), "run_id": job.get("run_id"),
            "project_relative_paths": job.get("project_relative_paths", {}),
            "case_id": cid,
            "job_name": job["case_id"],
            "model": {"flow": "single_phase", "thermal": "isothermal", "fluid": "Newtonian",
                      "geometry_mode": "resolved_plus_porous" if job["material_mode"] else "resolved_void"},
            "case_kind": job.get("case_kind", "not_classified"),
            "package_kind": job.get("package_kind", ""),
            "material_interpretation": job.get("material_interpretation", {}),
            "material_evidence": job.get("material_evidence", {}),
            "m1_scenario": job.get("m1_scenario", {}),
            "scenario_model": job.get("scenario_model", ""),
            "scenario_test_only": job.get("scenario_test_only", False),
            "effective_area": {"m2": job.get("effective_area_m2", 0.0),
                               "source": job.get("effective_area_source", "bbox_fallback")},
            "fluid": {"density_kg_m3": job["rho"], "dynamic_viscosity_Pa_s": job["mu"],
                      "temperature_K": (job.get("fluid_properties") or {}).get("temperature_K"),
                      "evidence": ((job.get("fluid_properties") or {}).get("source")
                                   or "user_input"),
                      "properties_metadata": job.get("fluid_properties") or {}},
            "initial_conditions": {"pressure_gauge_Pa": job["initial_pressure"],
                                   "velocity_m_s": [job["initial_ux"], job["initial_uy"], job["initial_uz"]]},
            "geometry": {"path": job["geometry"], "sha256": job["geometry_sha256"],
                         "source_geometry": job.get("source_geometry"),
                         "source_geometry_sha256": job.get("source_geometry_sha256"),
                         "flow_labels": job["labels"], "flow_labels_sha256": job["labels_sha256"]},
            "materials": {
                "HIGH_K_POROUS": {"k_m2": job["high_k"], "phi": job["high_phi"],
                                   "evidence": (job.get("material_evidence", {}).get("HIGH_K_POROUS") or {}).get("evidence", "user_input"),
                                   "used": bool((job.get("material_evidence", {}).get("HIGH_K_POROUS") or {}).get("used"))},
                "LOW_K_POROUS": {"k_m2": job["low_k"], "phi": job["low_phi"],
                                  "evidence": (job.get("material_evidence", {}).get("LOW_K_POROUS") or {}).get("evidence", "user_input"),
                                  "used": bool((job.get("material_evidence", {}).get("LOW_K_POROUS") or {}).get("used"))},
                "IMPERMEABLE_SOLID": "bounce_back",
                "UNCERTAIN": job["uncertain_mode"]},
            "boundary_conditions": {"flow_axis": job["axis"], "inlet": job["inlet_type"],
                                    "outlet": job["outlet_type"],
                                    "delta_p_Pa": job["delta_p"], "lateral": "no_slip"},
            "numerics": {"descriptor": "D3Q19", "collision": "BGK/GuoZhao_validated",
                         "tau": job["tau"], "max_steps": job["max_steps"],
                         "sample_interval": job["sample_interval"],
                         "reservoir_layers": job["reservoir_layers"], "mpi_ranks": job["mpi"]},
            "geochemistry": _geochemistry_conditions(job.get("geochemistry_selection")),
            "workbench_config_sha256": cfg_hash,
        }
        (run_dir / "conditions.json").write_text(json.dumps(conditions, indent=2) + "\n", encoding="utf-8")
        (run_dir / "job.json").write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        cmd = [str(SOLVER), "--mesh", job["geometry"], "--array", "ctpro_pore",
               "--rho", f"{job['rho']:.17g}", "--mu", f"{job['mu']:.17g}",
               "--delta-p", f"{job['delta_p']:.17g}", "--axis", job["axis"],
               "--tau", f"{job['tau']:.17g}",
               "--initial-pressure", f"{job['initial_pressure']:.17g}",
               "--initial-velocity", f"{job['initial_ux']:.17g},{job['initial_uy']:.17g},{job['initial_uz']:.17g}",
               "--max-steps", str(job["max_steps"]),
               "--reservoir-layers", str(job["reservoir_layers"]),
               "--sample-interval", str(job["sample_interval"]),
               "--case-id", cid, "--mesh-id", job["case_id"],
               "--solver-source-sha256", solver_hash(),
               "--mesh-sha256", job["geometry_sha256"],
               "--conditions-sha256", cfg_hash,
               "--output", str(run_dir)]
        if labels:
            # Insert immediately before --rho so every option remains paired
            # with its value.
            idx = cmd.index("--rho")
            cmd[idx:idx] = ["--labels", str(labels), "--labels-array", "ctpro_flow_label",
                            "--labels-sha256", job["labels_sha256"],
                            "--effective-area-m2", f"{job['effective_area_m2']:.17g}",
                            "--effective-area-source", job["effective_area_source"],
                            "--high-k", f"{job['high_k']:.17g}", "--high-phi", f"{job['high_phi']:.17g}",
                            "--low-k", f"{job['low_k']:.17g}", "--low-phi", f"{job['low_phi']:.17g}",
                            "--uncertain-mode", job["uncertain_mode"]]
        cmd += ['--checkpoint-interval',str(job.get('checkpoint_interval',5000))]
        if job.get('restart_from'):cmd += ['--restart-from',job['restart_from']]
        if job.get('native_populations'):cmd += ['--native-populations']
        preflight = _mpi_preflight(job["mpi"])
        if job["mpi"] > 1:
            cmd = ["mpirun", "-np", str(job["mpi"]), "--map-by", "core", "--bind-to", "core"] + cmd
        with JOB_LOCK:
            job.update(run_dir=str(run_dir), command=cmd, mpi_requested=job["mpi"],
                       mpi_preflight=preflight, mpi_command=(cmd[0] if job["mpi"] > 1 else "direct_solver"))
            _persist_jobs_locked()
        with (run_dir / "stdout.log").open("w", encoding="utf-8") as out, \
             (run_dir / "stderr.log").open("w", encoding="utf-8") as err:
            proc = subprocess.Popen(cmd, cwd=run_dir, stdout=out, stderr=err,
                                    start_new_session=True)
            pgid = os.getpgid(proc.pid)
            with JOB_LOCK:
                job.update(pid=proc.pid, pgid=pgid)
                ACTIVE_PROCESSES[job_id] = proc
                _persist_jobs_locked()
            started = time.monotonic()
            launcher_peak_rss = 0
            while proc.poll() is None:
                try:
                    status_text = Path(f'/proc/{proc.pid}/status').read_text()
                    hit = re.search(r'^VmRSS:\s+(\d+)\s+kB',status_text,re.M)
                    rss = int(hit.group(1)) if hit else None
                    launcher_peak_rss = max(launcher_peak_rss,rss or 0)
                except OSError:
                    rss = None
                heartbeat={'utc':now(),'pid':proc.pid,'pgid':pgid,
                           'elapsed_s':time.monotonic()-started,'launcher_rss_kb':rss}
                hb = run_dir/'heartbeat.json'
                hb_tmp=hb.with_suffix('.json.tmp')
                hb_tmp.write_text(json.dumps(heartbeat)+'\n',encoding='utf-8');hb_tmp.replace(hb)
                with JOB_LOCK:
                    job['heartbeat']=heartbeat
                    _persist_jobs_locked()
                time.sleep(2)
            rc = proc.returncode
            job['resources']={'elapsed_s':time.monotonic()-started,
                              'launcher_peak_rss_kb':launcher_peak_rss,
                              'memory_scope':'mpirun launcher only; solver rank memory is not inferred'}
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        with JOB_LOCK:
            cancelled = bool(job.get("cancel_requested")) or rc in (-15, 143)
            job.update(status="CANCELLED_BY_USER" if cancelled else summary.get("status", "FAILED_NO_SUMMARY"),
                       exit_code=rc, finished_at=now(), summary=summary)
            if cancelled:
                job["cancel_result"] = "solver exited after SIGTERM; no convergence result claimed"
            ACTIVE_PROCESSES.pop(job_id, None)
            _persist_jobs_locked()
    except Exception as exc:
        with JOB_LOCK:
            job.update(status="FAILED", error=str(exc), finished_at=now())
            ACTIVE_PROCESSES.pop(job_id, None)
            _persist_jobs_locked()



_DOMAIN_CHEM_KEYS = ("Ca_mol_L", "C_mol_L", "Na_mol_L", "Cl_mol_L", "calcite_mol_per_L")


def domain_chemistry_path(project: Path) -> Path:
    return project / "model" / "domain_chemistry.json"


def get_domain_chemistry(project_id: str) -> dict:
    project = project_dir(project_id)
    try:
        audit = json.loads((project / "model" / "structure.json").read_text(encoding="utf-8"))
        domains = (audit.get("structure", {}).get("hydraulic_domain") or {}).get("domains") or []
    except Exception:
        domains = []
    domains = [d for d in domains if int(d.get("hydraulic_domain_id", 0) or 0) > 0]
    path = domain_chemistry_path(project)
    saved = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            saved = data.get("domains") or {}
        except Exception:
            saved = {}
    out = {}
    for d in domains:
        did = str(int(d["hydraulic_domain_id"]))
        row = {"hydraulic_domain_id": int(did), "domain_name": d.get("domain_name") or did,
               "voxel_count": int(d.get("voxel_count", 0) or 0)}
        base = {"Ca_mol_L": 1e-6, "C_mol_L": 1e-6, "Na_mol_L": 1e-4,
                "Cl_mol_L": 1e-4, "calcite_mol_per_L": 0.0}
        base.update({k: v for k, v in (saved.get(did) or {}).items() if k in _DOMAIN_CHEM_KEYS})
        row.update(base)
        out[did] = row
    return {"schema": "ctpro-domain-chemistry/1.0", "project_id": project.name,
            "domains": out,
            "note": "per-domain initial Ca/C/Na/Cl and Calcite inventory; pH is template 7 in this version"}


def save_domain_chemistry(payload: dict) -> dict:
    project = project_dir(str(payload.get("project_id", "")))
    incoming = payload.get("domains") or payload
    if not isinstance(incoming, dict):
        raise ValueError("domains must be an object keyed by hydraulic domain id")
    current = get_domain_chemistry(project.name)
    out = current["domains"]
    for key, values in incoming.items():
        if key in ("schema", "project_id", "domains", "note"):
            continue
        try:
            did = str(int(key))
        except Exception:
            raise ValueError(f"invalid hydraulic domain id: {key!r}")
        if did not in out:
            raise ValueError(f"hydraulic domain {did} is not present in this project")
        if not isinstance(values, dict):
            raise ValueError(f"domain {did} values must be an object")
        for name in _DOMAIN_CHEM_KEYS:
            if name not in values:
                continue
            value = float(values[name])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"domain {did} {name} must be finite and non-negative")
            out[did][name] = value
    data = {"schema": "ctpro-domain-chemistry/1.0", "project_id": project.name,
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "domains": out,
            "note": "per-domain initial Ca/C/Na/Cl and Calcite inventory; pH is template 7 in this version"}
    path = domain_chemistry_path(project); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)
    return data

def _database_queue_identity(database_id: str, run_dir: Path | None = None) -> dict:
    registry_path=ROOT/'geochemistry/runtime_assets/database_registry.json'
    registry=json.loads(registry_path.read_text())
    entries=[d for d in registry.get('databases',[]) if d.get('database_id')==database_id]
    if len(entries)!=1:raise ValueError('unknown or ambiguous database ID: '+database_id)
    db=entries[0]
    path=run_dir/'metadata/database'/db['filename'] if run_dir is not None else (registry_path.parent/db['asset_relative_path'] if db.get('asset_relative_path') else Path(db['asset_path']))
    if not path.is_file() or sha256(path)!=db['sha256']:
        raise ValueError('selected database file is missing or its registered hash changed')
    return {'database_id':database_id,'sha256':db['sha256'],'filename':db['filename'],'source_path':str(path)}


def enqueue_reactive(payload: dict) -> dict:
    project=project_dir(str(payload.get('project_id','')));store=ProjectResultStore(PROJECTS_ROOT)
    resume=bool(payload.get('resume'))
    database_id=str(payload.get('database_id') or '')
    if not database_id:raise ValueError('select an actual database ID for this new engine instance')
    database_identity=None
    saved_config={}
    target=parse_float(payload,'target_pv',1.2,1e-6,1000)
    step=parse_float(payload,'chemistry_step_pv',.05,1e-6,target)
    budget=parse_float(payload,'max_wall_s',3600,1,86400)
    chem_threads=parse_int(payload,'chemistry_threads',int(os.environ.get('CTPRO_CHEM_THREADS','1')),1,16)
    domain_chem_path = None
    if resume:
        candidate = store.run_dir(project.name, str(payload.get('run_id') or '')) / 'metadata' / 'domain_chemistry.json'
        if candidate.is_file():
            domain_chem_path = candidate
    if domain_chem_path is None:
        candidate = project / 'model' / 'domain_chemistry.json'
        if candidate.is_file():
            domain_chem_path = candidate
    if domain_chem_path is not None:
        try:
            dc = json.loads(domain_chem_path.read_text(encoding='utf-8'))
            if dc.get('schema') != 'ctpro-domain-chemistry/1.0':
                raise ValueError('unsupported domain chemistry schema')
        except Exception as exc:
            raise ValueError('domain chemistry configuration is invalid: '+str(exc))
    if resume:
        rid=str(payload.get('run_id') or '')
        manifest=store.read_manifest(project.name,rid)
        if manifest.get('run_type')!='reactive_transport':raise ValueError('selected run is not reactive transport')
        if not (store.run_dir(project.name,rid)/'checkpoint/HEAD.json').is_file():
            raise ValueError('no complete chemistry checkpoint exists; start a new run')
        config_path=store.run_dir(project.name,rid)/'metadata/chemistry_configuration.json'
        if config_path.is_file():
            saved_config=json.loads(config_path.read_text())
            if not saved_config.get('designated_inlet_face'):
                raise ValueError('legacy global-inflow chemistry is read-only here; use tools/v190/restart_legacy_reactive.py with its frozen runtime')
        params=manifest.get('parameters') or {}
        if params.get('database_id')!=database_id:raise ValueError('resuming with a different database is not allowed')
        database_identity=_database_queue_identity(database_id,store.run_dir(project.name,rid))
        source_run_id=params.get('source_run_id')
        if not source_run_id:
            relative=(manifest.get('source_context') or {}).get('field','')
            parts=Path(relative).parts
            source_run_id=parts[1] if len(parts)>2 and parts[0]=='results' else None
        if not source_run_id:raise ValueError('saved source-run context is missing')
    else:
        database_identity=_database_queue_identity(database_id)
        source_run_id=str(payload.get('source_run_id') or '')
        manifest=store.read_manifest(project.name,source_run_id)
    source=store.read_manifest(project.name,source_run_id)
    from project_results.dependencies import run_validity,artifact_validity
    validity=run_validity(project,source)
    if not validity['valid']:raise ValueError(validity['reason'])
    context=source.get('context') or {}
    if context.get('coordinate_valid') is not True or context.get('numerical_valid') is not True:
        raise ValueError('coordinate and native flow numerical gates must pass before reactive transport')
    if not all(k in context for k in ('flow_field','face_flux','bbox_zyx')):
        raise ValueError('prepare a coordinate-validated flow field and conservative flux before chemistry')
    refs={}
    for key,context_key in [('field','flow_field'),('flux','face_flux')]:
        relative=context[context_key]
        path=(project/relative if str(relative).startswith('results/') else store.run_dir(project.name,source_run_id)/relative).resolve()
        if not within(path,project) or not path.is_file():raise ValueError(f'missing project field reference: {context_key}')
        validity=artifact_validity(project,path)
        if not validity['valid']:raise ValueError(validity['reason'])
        refs[key]=str(path)
    axis=str(context.get('flow_axis') or (source.get('parameters') or {}).get('axis') or '')
    outlet=str(saved_config.get('designated_outlet_face') or context.get('outlet_face') or (axis+'_high' if axis in ('x','y','z') else ''))
    if outlet not in ('x_low','x_high','y_low','y_high','z_low','z_high'):raise ValueError('source context must declare the physical flow axis/outlet face')
    source_bbox=[int(x) for x in context['bbox_zyx']]
    if len(source_bbox)!=6:raise ValueError('invalid source window bbox contract')
    bbox=source_bbox
    requested=payload.get('bbox_zyx')
    if requested is not None:
        if not isinstance(requested,(list,tuple)) or len(requested)!=6:
            raise ValueError('chemistry bbox_zyx must contain six integers')
        try: requested=[int(x) for x in requested]
        except Exception: raise ValueError('chemistry bbox_zyx must contain six integers')
        if any(requested[i]<source_bbox[i] for i in range(0,6,2)) or any(requested[i]>source_bbox[i] for i in range(1,6,2)):
            raise ValueError('chemistry bbox must lie inside the source flow window')
        if any(requested[i+1]<=requested[i] for i in range(0,6,2)):
            raise ValueError('chemistry bbox has an empty axis')
        bbox=requested
    # The chemistry engine creates one PhreeqcRM cell per active voxel.  A
    # 300^3 M1 field has ~27M active cells and was OOM-killed at ~76 GB RSS;
    # refuse that before writing a run and let the user choose a smaller ROI.
    try:
        with np.load(refs['field'], allow_pickle=False) as _f:
            _active = np.asarray(_f['active_mask'], bool)
            _shape=tuple(source_bbox[i+1]-source_bbox[i] for i in (0,2,4))
            if _active.shape != _shape:
                raise ValueError('flow field shape differs from its source bbox')
            _sl = tuple(slice(bbox[i]-source_bbox[i],bbox[i+1]-source_bbox[i]) for i in (0,2,4))
            _count = int(_active[_sl].sum())
            if not _count:raise ValueError('chemistry ROI has no active cells')
        _limit=int(os.environ.get('CTPRO_CHEM_MAX_CELLS','500000'))
        if _count > _limit:
            raise ValueError(
                f"chemistry ROI contains {_count:,} active cells; configured limit is {_limit:,}. "
                "Current single-process PhreeqcRM cannot initialize a full CT volume. Select a "
                "smaller chemistry bbox (for example 32^3-64^3) before creating the run.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('cannot count chemistry active cells: '+str(exc))
    if not resume:
        receipt=json.loads((project/'input/import_receipt.json').read_text())
        m=store.create_run(project.name,scenario_id='CaC_TEST_ONLY_reactive_transport',
          title='3D reactive transport / conservative pair',run_type='reactive_transport',status='QUEUED',
          source_package=receipt.get('source_package'),source_package_sha256=receipt.get('source_package_sha256'),
          input_hashes={k:sha256(Path(v)) for k,v in refs.items()},
          solver_version='persistent PhreeqcRM + conservative FV',
          parameters={'database_id':database_id,'target_PV':target,'chemistry_step_PV':step,'source_run_id':source_run_id,'bbox_zyx':bbox,
                      'TEST_ONLY_mineral':'Calcite','threads':1,'max_wall_s':budget,
                      'transport_flux_model':context.get('flux_definition'),'database_sha256':database_identity['sha256'],
                      'transport_applicability':'TEST_ONLY raw volumetric face reconstruction; local and global checks required',
                      'domain_chemistry': ('metadata/domain_chemistry.json' if domain_chem_path else None),
                      'domain_chemistry_sha256': (sha256(domain_chem_path) if domain_chem_path else None)})
        rid=m['run_id']
    out_dir = store.run_dir(project.name, rid)
    if domain_chem_path is not None:
        meta = out_dir / 'metadata' / 'domain_chemistry.json'
        meta.parent.mkdir(parents=True, exist_ok=True)
        if not meta.exists():
            meta.write_text(domain_chem_path.read_text(encoding='utf-8'), encoding='utf-8')
        domain_chem_path = meta
    with JOB_LOCK:
        if any(j.get('project_id')==project.name and j.get('run_id')==rid and j.get('status') in ('RUNNING','QUEUED','QUEUED_WAITING_FOR_SLOT','CANCELLING') for j in JOBS.values()):
            raise ValueError('this chemistry run already has an active queue job')
    job_id='job_'+hashlib.sha256((project.name+rid+now()).encode()).hexdigest()[:12]
    job={'id':job_id,'project_id':project.name,'run_id':rid,'case_id':rid,'kind':'reactive_transport',
         'status':'QUEUED','created_at':now(),'mpi':1,'chemistry_threads':chem_threads,
         'database_id':database_id,'database_identity':database_identity,'target_pv':target,'chemistry_step_pv':step,'max_wall_s':budget,
         'resume':resume,'source_run_id':source_run_id,'bbox_zyx':bbox,'outlet_face':outlet,'inlet_face':saved_config.get('designated_inlet_face') or context.get('inlet_face') or (outlet.rsplit('_',1)[0]+('_low' if outlet.endswith('_high') else '_high')),
         'run_dir':str(store.run_dir(project.name,rid)),'domain_chemistry':str(domain_chem_path) if domain_chem_path else None,**refs}
    job['project_relative_paths']=_project_job_refs(job)
    store.save_diagnostic(project.name,rid,'queue_submission.json',job)
    with JOB_LOCK:
        JOBS[job_id]=job;JOB_ORDER.append(job_id);_persist_jobs_locked()
    ensure_worker();WORK_QUEUE.put(job_id)
    return {'id':job_id,'project_id':project.name,'run_id':rid,'status':'QUEUED','resources':{'chemistry_threads':chem_threads,'max_wall_s':budget},'scope':'TEST_ONLY Calcite; frozen M0 geometry/flow'}


def execute_reactive_job(job_id: str) -> None:
    with JOB_LOCK:
        job=JOBS[job_id];job.update(status='RUNNING',started_at=now(),error='');_persist_jobs_locked()
    store=ProjectResultStore(PROJECTS_ROOT);out=store.run_dir(job['project_id'],job['run_id'])
    command=[str(ANALYSIS_PY),'-B',str(ROOT/'tools/v190/reactive_transport.py'),
             '--project',job['project_id'],'--run',job['run_id'],'--field',job['field'],'--flux',job['flux'],
             '--bbox-zyx',','.join(map(str,job['bbox_zyx'])),'--database',job['database_id'],
             '--target-pv',str(job['target_pv']),'--chemistry-step-pv',str(job['chemistry_step_pv']),
             '--max-wall-s',str(job['max_wall_s']),'--threads',str(job.get('chemistry_threads',1)),'--outlet-face',job['outlet_face'],'--inlet-face',job.get('inlet_face') or job['outlet_face'].replace('_high','_low'),
             '--resume' if job.get('resume') else '--prepared-run']
    if job.get('domain_chemistry'):
        command += ['--domain-chemistry', job['domain_chemistry']]
    env=os.environ.copy();env.update(CTPRO_PROJECTS_ROOT=str(PROJECTS_ROOT),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        input_hashes=store.read_manifest(job['project_id'],job['run_id']).get('input_hashes') or {}
        for key in ('field','flux'):
            if input_hashes.get(key) and sha256(Path(job[key]))!=input_hashes[key]:
                raise ValueError('source field/flux changed after chemistry submission: '+key)
        identity=_database_queue_identity(job['database_id'],out if job.get('resume') else None)
        if identity['sha256']!=job['database_identity']['sha256']:
            raise ValueError('selected database identity changed while queued')
        with (out/'logs/queue_stdout.log').open('w') as stdout,(out/'logs/queue_stderr.log').open('w') as stderr:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
            with JOB_LOCK:
                job.update(pid=proc.pid,pgid=os.getpgid(proc.pid),command=command)
                ACTIVE_PROCESSES[job_id]=proc;_persist_jobs_locked()
            started=time.monotonic()
            while proc.poll() is None:
                heartbeat={'utc':now(),'pid':proc.pid,'pgid':job['pgid'],'elapsed_s':time.monotonic()-started,
                           'engine_heartbeat':'heartbeat.json'}
                with JOB_LOCK:job['heartbeat']=heartbeat;_persist_jobs_locked()
                time.sleep(2)
            rc=proc.returncode
        manifest=store.read_manifest(job['project_id'],job['run_id'])
        actual=manifest.get('status')
        cancelled=job.get('cancel_requested') or rc in (-15,143)
        status='CANCELLED_BY_USER' if cancelled else actual
        job_error=None
        if rc == -9:
            status='FAILED_OUT_OF_MEMORY'
            job_error='chemistry process was OOM-killed (-9); reduce the chemistry bbox or free memory'
        if status in ('RUNNING','QUEUED','CREATED','REGISTERED'):
            status='FAILED_INITIALIZATION'
        if rc not in (0,2) and not cancelled and not str(status).startswith('FAILED'):
            status='FAILED_RESUMABLE' if (out/'checkpoint/HEAD.json').exists() else 'FAILED_INITIALIZATION'
        with JOB_LOCK:
            job.update(status=status,exit_code=rc,finished_at=now(),
                       resources={'elapsed_s':time.monotonic()-started,'chemistry_threads':job.get('chemistry_threads',1)})
            if rc not in (0,2) and not cancelled:
                job['error']=job_error or (out/'logs/queue_stderr.log').read_text()[-2000:]
            ACTIVE_PROCESSES.pop(job_id,None);_persist_jobs_locked()
    except Exception as exc:
        with JOB_LOCK:
            job.update(status='FAILED',error=str(exc),finished_at=now())
            ACTIVE_PROCESSES.pop(job_id,None);_persist_jobs_locked()


def worker() -> None:
    while True:
        job_id = WORK_QUEUE.get()
        try:
            execute_job(job_id)
        finally:
            WORK_QUEUE.task_done()


def ensure_worker() -> None:
    global WORKER_STARTED
    if not WORKER_STARTED:
        t = threading.Thread(target=worker, daemon=True, name="ctpro-flow-worker")
        t.start()
        WORKER_STARTED = True


def _monitor_recovered_job(job_id: str) -> None:
    """Monitor a solver that survived a GUI restart; never launch a duplicate."""
    while True:
        with JOB_LOCK:
            job = JOBS.get(job_id)
            if not job:
                return
            pid = job.get("pid")
        if not pid or not _pid_alive(pid):
            break
        time.sleep(2)
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        summary = {}
        run_dir = Path(job.get("run_dir") or "")
        summary_path = run_dir / "summary.json" if job.get("run_dir") else None
        if summary_path and summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary = {}
        chemical_terminal=_reactive_terminal_summary(job)
        if chemical_terminal:summary=chemical_terminal
        cancelled = job.get("status") == "CANCELLING" or job.get("cancel_requested")
        job.update(
            status=("CANCELLED_BY_USER" if cancelled
                    else summary.get("status", "INTERRUPTED_OR_STOPPED")),
            finished_at=now(), summary=summary,
            exit_code=summary.get("exit_code", "unknown"),
            recovered_monitor=True,
            exit_code_status="from_summary_after_gui_restart")
        if cancelled:
            job["cancel_result"] = "solver process ended after SIGTERM; no convergence result claimed"
        if job.get('external_execution') and cancelled:
            ProjectResultStore(PROJECTS_ROOT).update_run(job['project_id'],job['run_id'],
                status='CANCELLED_BY_USER',cancel_reason=job.get('cancel_reason'),
                checkpoint_retained=(run_dir/'checkpoint/HEAD.json').is_file())
        ACTIVE_PROCESSES.pop(job_id, None)
        _persist_jobs_locked()


def recover_jobs() -> dict:
    """Resume queue records and attach monitors after a GUI restart."""
    with JOB_LOCK:
        queued = [jid for jid in JOB_ORDER
                  if JOBS.get(jid, {}).get("status") in ("QUEUED", "QUEUED_WAITING_FOR_SLOT")
                  and not JOBS.get(jid, {}).get("cancel_requested")]
        attached = [jid for jid in JOB_ORDER
                    if JOBS.get(jid, {}).get("status") in ("RUNNING", "CANCELLING")
                    and _pid_alive(JOBS.get(jid, {}).get("pid"))]
    if queued:
        ensure_worker()
        for jid in queued:
            WORK_QUEUE.put(jid)
    for jid in attached:
        threading.Thread(target=_monitor_recovered_job, args=(jid,), daemon=True,
                         name=f"ctpro-recover-{jid}").start()
    return {"requeued": queued, "attached_monitors": attached}


def enqueue(payload: dict, *, checkpoint_files=()) -> dict:
    job = normalize_job(payload)
    if job.get('restart_from'):
        values=Path(job['restart_from']+'.meta').read_text().split()
        if len(values) not in (5,6,7):raise ValueError('malformed solver checkpoint metadata')
        if len(values)>=6 and values[5] not in ('solver_checkpoint_slot0','solver_checkpoint_slot1'):
            raise ValueError('invalid checkpoint slot basename')
        if len(values)==7 and int(values[6])<1:
            raise ValueError('invalid saved pressure ramp duration')
        step,mesh_hash,config_hash,source_hash,ranks=values[:5]
        if (int(step)<0 or mesh_hash!=job['geometry_sha256'] or config_hash!=job_config_hash(job)
            or source_hash!=solver_hash() or int(ranks)!=job['mpi']):
            raise ValueError('checkpoint geometry/config/source/MPI differs from the requested run')
    job_id = "job_" + hashlib.sha256((canonical(job) + now()).encode("utf-8")).hexdigest()[:12]
    _register_project_flow_run(job,job_id,checkpoint_files)
    with JOB_LOCK:
        JOBS[job_id] = {"id": job_id, "status": "QUEUED", "created_at": now(), **job}
        JOB_ORDER.append(job_id)
        try:
            _persist_jobs_locked()
        except Exception:
            JOBS.pop(job_id,None);JOB_ORDER.remove(job_id)
            raise
    ensure_worker()
    WORK_QUEUE.put(job_id)
    return {"id": job_id, "status": "QUEUED", "run_id": job.get("run_id"),
            "project_id":job.get("project_id")}


def rerun_job(job_id: str, payload: dict | None = None) -> dict:
    payload = payload or {}
    with JOB_LOCK:
        source = JOBS.get(str(job_id))
        if not source:
            raise ValueError(f"job not found: {job_id}")
        if source.get("status") in ("RUNNING", "CANCELLING", "QUEUED", "QUEUED_WAITING_FOR_SLOT"):
            raise ValueError("an active job cannot be rerun; cancel it first")
        data = {key: source.get(key) for key in (
            "case_id", "geometry", "source_geometry", "labels", "case_kind",
            "package_kind", "material_interpretation", "m1_scenario",
            "effective_area_m2", "effective_area_source", "material_evidence",
            "rho", "mu", "fluid_properties", "delta_p", "initial_pressure", "initial_ux",
            "initial_uy", "initial_uz", "axis", "inlet_type", "outlet_type",
            "tau", "high_k", "high_phi", "low_k", "low_phi", "uncertain_mode",
            "max_steps", "sample_interval", "reservoir_layers", "output_root",
            "project_id", "shape_zyx", "checkpoint_interval", "native_populations", "context", "bbox_zyx", "geometry_source_run_id") if source.get(key) is not None}
    if payload.get("mpi") is not None:
        data["mpi"] = parse_int(payload, "mpi", preferred_mpi_ranks(), 1, 64)
        validate_mpi_request(data["mpi"])
    else:
        data["mpi"] = source.get("mpi") or source.get("mpi_requested")
    data["resume"] = bool(payload.get("resume", False))
    if payload.get('restart_from'):data['restart_from']=payload['restart_from']
    result = enqueue(data)
    return {**result, "source_job_id": job_id,
            "new_run_config": {"mpi": data["mpi"],
                               "max_steps": data.get("max_steps")}}


def job_list() -> list[dict]:
    external=_external_reactive_jobs()
    with JOB_LOCK:
        known={(j.get('project_id'),j.get('run_id')) for j in JOBS.values() if j.get('run_id')}
        for item in external:
            if item['id'] in JOBS and JOBS[item['id']].get('status')!='CANCELLING':
                JOBS[item['id']].update(item)
            elif (item['project_id'],item['run_id']) not in known:
                JOBS[item['id']]=item;JOB_ORDER.append(item['id'])
        out = []
        for job_id in JOB_ORDER:
            job = dict(JOBS.get(job_id, {}))
            summary = job.pop("summary", {}) or {}
            if job.get('external_execution'):
                current=next((r for r in external if r['id']==job_id),None)
                if current and job.get('status')!='CANCELLING':job.update(current)
            job["k_app_segment_m2"] = summary.get("k_app_segment_m2")
            job["Qmean_m3_s"] = summary.get("Qmean_m3_s")
            job["result_status"] = summary.get("status")
            job.pop("command", None)
            job["progress"] = _job_progress(job, summary)
            out.append(job)
        return out


def _job_progress(job: dict, summary: dict) -> dict:
    """Read a bounded convergence tail for active jobs; no result fabrication."""
    progress = {
        "status": job.get("status"),
        "max_steps": job.get("max_steps"),
        "mpi_requested": job.get("mpi_requested") or job.get("mpi"),
    }
    run_dir = job.get("run_dir")
    if not run_dir:
        return progress
    if job.get('kind')=='reactive_transport':
        heartbeat=Path(run_dir)/'heartbeat.json'
        if heartbeat.is_file():
            try:progress['chemistry']=json.loads(heartbeat.read_text())
            except (OSError,ValueError):pass
        progress['checkpoint_available']=(Path(run_dir)/'checkpoint/HEAD.json').is_file()
        progress['chemistry_threads']=job.get('chemistry_threads',1)
        return progress
    conv = Path(run_dir) / "convergence.csv"
    if conv.is_file():
        try:
            with conv.open("rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                header = b""
                f.seek(0)
                header = f.readline()
                f.seek(max(0, size - 32768))
                tail = f.read().decode("utf-8", errors="replace").splitlines()
            fields = header.decode("utf-8", errors="replace").strip().split(",")
            history = []
            for line in tail:
                parts = line.split(",")
                if len(parts) != len(fields):
                    continue
                row = dict(zip(fields, parts))
                try:
                    history.append({
                        "step": int(float(row.get("step", 0))),
                        "Qmean_m3_s": float(row["Qmean_m3_s"]),
                        "k_app_segment_m2": (float(row["k_app_segment_m2"])
                                             if row.get("k_app_segment_m2") else None),
                        "mass_imbalance": (float(row["mass_imbalance"])
                                           if row.get("mass_imbalance") else None),
                        "max_Mach": (float(row["max_Mach"])
                                     if row.get("max_Mach") else None),
                        "status": row.get("status"),
                    })
                except (TypeError, ValueError):
                    continue
            progress["history"] = history[-40:]
            if history:
                row = history[-1]
                progress.update(
                    iterations=row["step"],
                    percent=(100.0 * row["step"] / progress["max_steps"]
                             if progress.get("max_steps") else None),
                    Qmean_m3_s=row["Qmean_m3_s"],
                    k_app_segment_m2=row["k_app_segment_m2"],
                    mass_imbalance=row["mass_imbalance"],
                    max_Mach=row["max_Mach"],
                    convergence_status=row.get("status"))
        except Exception as exc:
            progress["convergence_read_error"] = str(exc)
    stdout = Path(run_dir) / "stdout.log"
    if stdout.is_file():
        try:
            with stdout.open("rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 8192))
                lines = f.read().decode("utf-8", errors="replace").splitlines()
            progress["log_tail"] = lines[-12:]
        except Exception:
            pass
    if summary:
        progress["summary_status"] = summary.get("status")
        progress["summary_full_roi_status"] = summary.get("k_app_roi_status")
    return progress


def _latest_result(project_id: str) -> dict | None:
    summary = project_summary(project_id)
    results = summary.get("results") or []
    if not results:
        return None
    result = dict(results[-1])
    summary_path = (ROOT / result["run"] / "summary.json").resolve()
    if (within(summary_path, ROOT) or within(summary_path, PROJECTS_ROOT)) and summary_path.is_file():
        result["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    conditions_path = summary_path.parent / "conditions.json"
    if conditions_path.is_file():
        result["conditions"] = json.loads(conditions_path.read_text(encoding="utf-8"))
    result["project_id"] = project_id
    result["project"] = summary.get("project", {})
    result["active"] = summary.get("active") or {}
    result["receipt"] = summary.get("receipt") or {}
    return result


def compare_scenarios(left_id: str, right_id: str) -> dict:
    left = _latest_result(left_id)
    right = _latest_result(right_id)
    if not left or not right:
        raise ValueError("both scenarios need at least one result to compare")
    reasons = []
    li = (left.get("receipt") or {}).get("identifiers", {})
    ri = (right.get("receipt") or {}).get("identifiers", {})
    if li.get("sample_id") and ri.get("sample_id") and li.get("sample_id") != ri.get("sample_id"):
        reasons.append("sample_id differs")
    if li.get("roi_id") and ri.get("roi_id") and li.get("roi_id") != ri.get("roi_id"):
        reasons.append("roi_id differs")
    lr = left.get("receipt") or {}
    rr = right.get("receipt") or {}
    if lr.get("shape_zyx") and rr.get("shape_zyx") and lr.get("shape_zyx") != rr.get("shape_zyx"):
        reasons.append("ROI shape differs")
    if lr.get("spacing_m_xyz") and rr.get("spacing_m_xyz") and lr.get("spacing_m_xyz") != rr.get("spacing_m_xyz"):
        reasons.append("voxel spacing differs")
    la = (left.get("active") or {}).get("boundary_conditions", {})
    ra = (right.get("active") or {}).get("boundary_conditions", {})
    if la.get("flow_axis") != ra.get("flow_axis"):
        reasons.append("flow axis differs")
    for key in ("delta_p_Pa",):
        if la.get(key) is None or ra.get(key) is None or abs(float(la[key]) - float(ra[key])) > 1e-12 * max(abs(float(la[key])), 1.0):
            reasons.append(f"{key} differs")
    lf = (left.get("active") or {}).get("fluid", {})
    rf = (right.get("active") or {}).get("fluid", {})
    for key in ("density_kg_m3", "dynamic_viscosity_Pa_s"):
        if lf.get(key) is None or rf.get(key) is None or abs(float(lf[key]) - float(rf[key])) > 1e-12 * max(abs(float(lf[key])), 1.0):
            reasons.append(f"fluid {key} differs")
    ls = left.get("summary", {})
    rs = right.get("summary", {})
    warnings = []
    lsteps = ls.get("iterations") or (left.get("active") or {}).get("numerics", {}).get("max_steps")
    rsteps = rs.get("iterations") or (right.get("active") or {}).get("numerics", {}).get("max_steps")
    if lsteps != rsteps:
        warnings.append(f"actual iterations differ: {lsteps} vs {rsteps}; compare flow direction and material connectivity, not a calibrated K equality")
    fields = ("k_app_segment_m2", "k_app_roi_m2", "k_app_roi_status",
              "Qmean_m3_s", "mass_imbalance", "max_Mach",
              "iterations", "mpi_ranks")
    table = {}
    for key in fields:
        lv = ls.get(key)
        rv = rs.get(key)
        rel = None
        if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
            denom = max(abs(lv), abs(rv), 1e-30)
            rel = (rv - lv) / denom
        table[key] = {"left": lv, "right": rv, "relative_difference": rel}
    physical_reasons = list(reasons)
    for side, data in (("left", ls), ("right", rs)):
        if data.get("status") != "CONVERGED":
            physical_reasons.append(f"{side} status is {data.get('status')}, not CONVERGED")
        mi = data.get("mass_imbalance")
        if not isinstance(mi, (int, float)) or mi > 1e-3:
            physical_reasons.append(f"{side} mass_imbalance is {mi}, above diagnostic threshold 1e-3")
        if data.get("k_app_roi_status") != "VERIFIED":
            physical_reasons.append(f"{side} full-ROI k_app is not VERIFIED")
    comparable_configuration = not reasons
    comparable_physical = not physical_reasons
    return {
        "schema": "ctpro-m0-m1-comparison/1.1",
        "comparable": comparable_physical,
        "comparable_configuration": comparable_configuration,
        "comparable_physical_result": comparable_physical,
        "ratio_allowed": comparable_physical,
        "reasons": reasons,
        "physical_reasons": physical_reasons,
        "warnings": warnings,
        "left": {"project_id": left_id, "run": left.get("run"),
                 "status": ls.get("status"), "model": left["project"].get("scenario_model"),
                 "assumption": left["project"].get("scenario_assumption"),
                 "labels": (left.get("active") or {}).get("flow_label_counts")},
        "right": {"project_id": right_id, "run": right.get("run"),
                  "status": rs.get("status"), "model": right["project"].get("scenario_model"),
                  "assumption": right["project"].get("scenario_assumption"),
                  "labels": (right.get("active") or {}).get("flow_label_counts")},
        "metrics": table,
        "rules": ["same sample and ROI", "same flow axis", "same delta_p and fluid",
                  "both results must include a valid summary", "assigned K is not LBM-derived K"],
    }


def scan_results() -> list[dict]:
    rows = []
    for root in (RUNS, BENCH_OUT, PROJECTS_ROOT):
        if not root.exists():
            continue
        for summary in sorted(root.rglob("summary.json")):
            try:
                d = json.loads(summary.read_text(encoding="utf-8"))
            except Exception:
                continue
            run_ref = str(summary.parent.relative_to(ROOT)) if within(summary.parent, ROOT) else str(summary.parent)
            ctx_path = summary.parent / "conditions.json"
            ctx = {}
            if ctx_path.is_file():
                try:
                    ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
                except Exception:
                    ctx = {}
            rows.append({
                "run": run_ref,
                "label": summary.parent.parent.name if summary.parent.name.startswith("attempt_") else summary.parent.name,
                "case_id": d.get("case_id"),
                "mesh_id": d.get("mesh_id"),
                "status": d.get("status"),
                "k_app_segment_m2": d.get("k_app_segment_m2"),
                "k_app_roi_m2": d.get("k_app_roi_m2"),
                "k_app_roi_status": d.get("k_app_roi_status"),
                "Qmean_m3_s": d.get("Qmean_m3_s"),
                "case_kind": ctx.get("case_kind", "not_classified"),
                "material_mode": d.get("material_mode"),
                "solver_source_sha256": d.get("solver_source_sha256"),
                "modified": summary.stat().st_mtime,
            })
    return sorted(rows, key=lambda r: r["modified"], reverse=True)


def result_path(raw: str) -> Path:
    p = Path(raw).expanduser().resolve()
    if not any(within(p, root) for root in (RUNS, BENCH_OUT, PROJECTS_ROOT)):
        raise ValueError(f"result path outside workbench roots: {p}")
    if not p.is_dir():
        raise ValueError(f"result directory not found: {p}")
    return p


def read_result(run: str) -> dict:
    d = result_path(run)
    summary_path = d / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    context = {}
    conditions_path = d / "conditions.json"
    if conditions_path.is_file():
        try:
            context = json.loads(conditions_path.read_text(encoding="utf-8"))
        except Exception:
            context = {}
    conv = []
    for name in ("convergence.csv",):
        p = d / name
        if p.is_file():
            with p.open(newline="", encoding="utf-8") as f:
                conv = list(csv.DictReader(f))
    fields = []
    fields_root = d / "tmp" / "vtkData" / "data"
    field_files = sorted(fields_root.glob("*.vti")) if fields_root.is_dir() else []
    for p in field_files:
        try:
            header = parse_vti(p)["header"]
            fields.append({"file": str(p.relative_to(d)), "arrays": header["arrays"],
                           "shape_xyz": header["shape_xyz"]})
        except Exception:
            continue
    return {"run": run, "summary": summary, "context": context,
            "convergence": conv, "fields": fields[:40]}


def field_slice(run: str, file_rel: str, name: str, component: int, z_index: int, stride: int) -> dict:
    d = result_path(run)
    file_path = (d / file_rel).resolve()
    data_root = (d / "tmp" / "vtkData" / "data").resolve()
    if not within(file_path, data_root) or file_path.suffix.lower() != ".vti":
        raise ValueError("field file must be a .vti under the run's vtkData/data directory")
    parsed = parse_vti(file_path)
    return {"run": run, "file": file_rel, **array_slice(parsed, name, component, z_index, stride)}


def docs_file_path(name: str) -> Path:
    base = unquote(str(name or "")).strip()
    if not base or Path(base).name != base:
        raise ValueError("invalid document name")
    if not base.lower().endswith((".md", ".pdf", ".png", ".jpg", ".jpeg", ".html")):
        raise ValueError("document must be .md, .pdf, .png, .jpg or .html")
    p = (DOCS / base).resolve()
    if not within(p, DOCS) or not p.is_file():
        raise ValueError(f"document not found: {base}")
    return p


def save_doc_base64(payload: dict) -> dict:
    import base64
    name = str(payload.get("name", "")).strip()
    if Path(name).name != name or not name.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
        raise ValueError("generated document name must be a bare .pdf/.png/.jpg filename")
    raw = str(payload.get("data_base64", ""))
    if "," in raw:
        raw = raw.split(",", 1)[1]
    raw = "".join(raw.split())
    raw += "=" * ((4 - len(raw) % 4) % 4)
    data = base64.b64decode(raw, validate=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    out = (DOCS / name).resolve()
    if not within(out, DOCS):
        raise ValueError("document path escapes docs")
    if out.exists() and not bool(payload.get("overwrite")):
        raise ValueError(f"document already exists: {name}")
    out.write_bytes(data)
    return {"status": "saved", "path": str(out.relative_to(ROOT)), "bytes": len(data)}


def project_preview_bytes(project_id: str, name: str, rotation: int = 0,
                          transpose: bool = False) -> bytes:
    """Return a display-rotated preview; the stored A-package PNG is untouched."""
    from PIL import Image
    import io
    path = project_preview_path(project_id, name)
    im = Image.open(path)
    if transpose:
        im = im.transpose(Image.Transpose.TRANSPOSE)
    if rotation % 360:
        im = im.rotate(-int(rotation) % 360, expand=True)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return buf.getvalue()


def project_preview_path(project_id: str, name: str) -> Path:
    project = project_dir(project_id)
    receipt_path = project / "input" / "import_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    allowed = {Path(p).name: Path(p) for p in receipt.get("previews", [])}
    base = Path(str(name or "")).name
    if base not in allowed:
        raise ValueError("preview is not listed in the A import receipt")
    p = (project / allowed[base]).resolve()
    if not within(p, project / "input" / "A_package") or p.suffix.lower() != ".png" or not p.is_file():
        raise ValueError("preview path is invalid")
    return p


def project_list() -> list[dict]:
    out = []
    if PROJECTS_ROOT.is_dir():
        for p in sorted(PROJECTS_ROOT.iterdir()):
            if not p.is_dir() or not (p / "project.json").is_file():
                continue
            try:
                d = json.loads((p / "project.json").read_text(encoding="utf-8"))
            except Exception:
                continue
            out.append({"project_id": d.get("project_id", p.name), "name": d.get("name", p.name),
                        "path": d.get("path", str(p)), "import_status": d.get("import_status"),
                        "assignment_status": d.get("assignment_status"),
                        "porous_present": d.get("porous_present"),
                        "scenario_model": d.get("scenario_model"),
                        "derived_from": d.get("derived_from"),
                        "is_synthetic": bool(d.get("synthetic")) or bool(
                            re.search(r"acceptance|runner|synthetic|selftest|test_only",
                                      p.name, re.IGNORECASE)),
                        "last_job_id": d.get("last_job_id")})
    return out


# ---------------------------------------------------------------------------
# v1.6 paper-figure API helpers

V16_ROOT = ROOT / "reports" / "flow_v1_6"
V16_LOCK = threading.Lock()
PNM_ROOT = ROOT / "reports" / "flow_v1_6_1"


def v16_validate(run: str) -> dict:
    ctx = _run_context(run)
    if V16FigureData is None or figures_v16 is None:
        raise ValueError("v1.6 figure package could not be imported")
    data = V16FigureData(ctx["run_dir"])
    validation = data.validate_full()
    return {"status": validation["status"], "validation": validation,
            "scientific_status": data.scientific_status,
            "run": str(ctx["run_dir"]), "timestep": data.timestep}


def v16_generate(payload: dict) -> dict:
    if figures_v16 is None:
        raise ValueError("v1.6 figure package could not be imported")
    run = str(payload.get("run", ""))
    ctx = _run_context(run)
    raw_figures = payload.get("figures") or [1, 2, 7, 10, 13]
    if isinstance(raw_figures, str):
        raw_figures = [int(x) for x in raw_figures.split(",") if x.strip()]
    figures = [int(v) for v in raw_figures]
    bad = [v for v in figures if v not in (1, 2, 7, 10, 13)]
    if bad:
        raise ValueError(f"only figures 1,2,7,10,13 are supported for generation: {bad}")
    dpi = int(payload.get("dpi", 300))
    if dpi not in (300, 600):
        raise ValueError("dpi must be 300 or 600")
    with V16_LOCK:
        result = figures_v16.run(ctx["run_dir"], V16_ROOT / "figures", figures,
                                 dpi=dpi, no_3d=bool(payload.get("no_3d", False)),
                                 validate_only=False)
    display = []
    out_root = Path(result["output"])
    for fig, rec in (result.get("results") or {}).items():
        for p in rec.get("outputs", []):
            try:
                rel = Path(p).resolve().relative_to(V16_ROOT.resolve())
                display.append({"figure": fig, "path": str(rel), "name": Path(p).name})
            except Exception:
                continue
    result["display_files"] = display
    result["relative_output"] = str(out_root.relative_to(V16_ROOT.resolve()))
    result.pop("matrix", None)
    return result


def v16_file_path(rel: str) -> Path:
    p = (V16_ROOT / str(rel or "")).resolve()
    if not within(p, V16_ROOT.resolve()) or not p.is_file():
        raise ValueError("v1.6 artifact not found")
    if p.suffix.lower() not in (".png", ".svg", ".pdf", ".csv", ".json", ".md", ".txt"):
        raise ValueError("unsupported v1.6 artifact type")
    return p


def v16_manifests() -> list[dict]:
    rows = []
    if V16_ROOT.is_dir():
        for mp in sorted(V16_ROOT.glob("figures*/figures_manifest_v1_6.json")):
            try:
                d = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            rows.append({"manifest": str(mp.relative_to(V16_ROOT)),
                         "output": str(mp.parent.relative_to(V16_ROOT)),
                         "run": d.get("run"), "status": d.get("status"),
                         "validation_status": d.get("validation_status"),
                         "figures": d.get("figures")})
    return rows


def _pnm_json(rel: str, default=None):
    p = (PNM_ROOT / rel).resolve()
    if not within(p, PNM_ROOT) or not p.is_file():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _v162_job_start(job_kind: str, func, **kwargs) -> dict:
    job_id = f"v162_{job_kind}_{time.time_ns()}"
    with V162_JOBS_LOCK:
        V162_JOBS[job_id] = {"job_id": job_id, "kind": job_kind, "status": "QUEUED",
                             "created_at": now(), "result": None, "error": None}

    def runner() -> None:
        with V162_JOBS_LOCK:
            V162_JOBS[job_id]["status"] = "RUNNING"
            V162_JOBS[job_id]["started_at"] = now()
        try:
            result = func(**kwargs)
            with V162_JOBS_LOCK:
                V162_JOBS[job_id].update(status="COMPLETED", result=result,
                                         completed_at=now())
        except Exception as exc:
            with V162_JOBS_LOCK:
                V162_JOBS[job_id].update(status="FAILED", error=repr(exc),
                                         completed_at=now())

    threading.Thread(target=runner, name=job_id, daemon=True).start()
    return {"job_id": job_id, "status": "QUEUED"}


def v162_project_list() -> dict:
    projects = []
    seen = set()
    for root in (V162_PROJECTS, PROJECTS_ROOT):
        if not root.is_dir():
            continue
        for pj in sorted(root.glob("*/project.json")):
            try:
                d = json.loads(pj.read_text(encoding="utf-8"))
            except Exception:
                continue
            if d.get("schema") != "ctpro-v162-project/1.0":
                continue
            key = str(pj.parent.resolve())
            if key in seen:
                continue
            seen.add(key)
            projects.append({"path": key, "name": d.get("name"),
                             "project_id": d.get("project_id"),
                             "mode": d.get("mode"),
                             "source_package_id": d.get("source_package_id"),
                             "portable_status": d.get("portable_status")})
    return {"projects": projects, "roots": [str(V162_PROJECTS), str(PROJECTS_ROOT)]}


def v162_analysis_env() -> dict:
    smoke = V162_ROOT / "env_smoke_v162_egl/environment_check.json"
    report = json.loads(smoke.read_text(encoding="utf-8")) if smoke.is_file() else None
    item = {"path": str(ANALYSIS_PY), "exists": ANALYSIS_PY.is_file(),
            "interpreter": "isolated .analysis_env/venv",
            "pip_check": report.get("pip_check_returncode") if report else None,
            "worker_returncode": report.get("worker_returncode") if report else None,
            "backend": (report or {}).get("worker_report", {}).get("render_window_class"),
            "backend_note": (report or {}).get("worker_report", {}).get("backend_note"),
            "solver": str(SOLVER), "solver_present": SOLVER.is_file(),
            "solver_source_sha256": solver_hash(),
            "mpi_launcher": (system_resources() or {}).get("mpirun"),
            "mpi_version": (system_resources() or {}).get("mpi_version"),
            "scientific_validation": "NOT_PERFORMED"}
    if ANALYSIS_PY.is_file():
        try:
            p = subprocess.run([str(ANALYSIS_PY), "-B", "-c",
                                "import sys,vtk,pyvista;print(sys.executable);"
                                "print(vtk.vtkVersion.GetVTKVersion());"
                                "print(pyvista.__version__)"],
                               capture_output=True, text=True, timeout=20)
            item["probe_returncode"] = p.returncode
            item["probe_stdout"] = p.stdout.strip().splitlines()
            item["probe_stderr"] = p.stderr.strip()[-1000:]
        except Exception as exc:
            item["probe_returncode"] = None
            item["probe_error"] = repr(exc)
    return item


def v162_local_k_status() -> dict:
    rows = []
    root = V162_ROOT / "local_k"
    if root.is_dir():
        for plan_path in sorted(root.glob("*/window_plan.json")):
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            attempts = []
            for rec in sorted(plan_path.parent.glob("*/run_record.json")):
                try:
                    r = json.loads(rec.read_text(encoding="utf-8"))
                    s = r.get("summary") or {}
                    attempts.append({
                        "attempt": rec.parent.name,
                        "exit_code": r.get("exit_code"),
                        "status": s.get("status"),
                        "converged": s.get("converged"),
                        "iterations": s.get("iterations"),
                        "mass_imbalance": s.get("mass_imbalance"),
                        "k_app_segment_m2": s.get("k_app_segment_m2"),
                        "qmean_m3_s": s.get("Qmean_m3_s"),
                    })
                except Exception:
                    continue
            gate = None
            gp = plan_path.parent / "numerical_gate.json"
            if gp.is_file():
                try:
                    gate = json.loads(gp.read_text(encoding="utf-8"))
                except Exception:
                    gate = None
            mpi = None
            mp = plan_path.parent / "mpi_consistency.json"
            if mp.is_file():
                try:
                    mpi = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    mpi = None
            rows.append({"window": plan_path.parent.name,
                         "mpi_consistency": ({k: mpi.get(k) for k in
                                               ("status", "max_relative_K_difference")}
                                              if mpi else None),
                         "bbox_zyx_half_open": plan.get("window_bbox_zyx_half_open"),
                         "size_vox": plan.get("size_vox"),
                         "gross_area_m2": plan.get("gross_area_m2"),
                         "numerical_gate": ({k: gate.get(k) for k in
                                             ("status", "scientific_status", "linear_response")}
                                            if gate else None),
                         "attempts": attempts})
    return {"schema": "ctpro-v162-local-k-status/1.0", "windows": rows,
            "scientific_boundary": "finite-window pilot; not REV or core K"}


def v162_streamline_status() -> dict:
    rows = []
    root = V162_ROOT / "streamlines"
    if root.is_dir():
        for p in sorted(root.glob("*/streamline_stats.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                rows.append({"name": p.parent.name, "status": d.get("status"),
                             "seed_count": d.get("seed_count"),
                             "trace_count": d.get("trace_count"),
                             "wall_crossing_seeds": d.get("wall_crossing_seeds"),
                             "termination_code_counts": d.get("termination_code_counts"),
                             "png": str(p.parent / "streamlines.png"),
                             "vtp": str(p.parent / "streamlines.vtp")})
            except Exception:
                continue
    return {"streamlines": rows}


def workspace_fs(raw: str | None = None) -> dict:
    """Directory browser for path inputs; file or folder selection."""
    text = unquote(str(raw or "")).strip()
    if re.match(r"^[A-Za-z]:[\\/]", text):
        text = "/mnt/" + text[0].lower() + "/" + text[2:].lstrip("\\/")
    p = Path(text or str(ROOT)).expanduser().resolve()
    roots = [ROOT, Path("."), PROJECTS_ROOT, Path("/mnt")]
    if not any(within(p, root) for root in roots):
        raise ValueError("目录不在允许的根目录内")
    if not p.is_dir():
        raise ValueError("不是目录")
    entries = []
    for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:600]:
        try:
            st = child.stat()
            entries.append({"name": child.name, "path": str(child),
                            "is_dir": child.is_dir(), "bytes": st.st_size,
                            "selectable": child.is_dir() or child.suffix.lower() == ".zip"})
        except OSError:
            continue
    return {"path": str(p), "parent": str(p.parent),
            "entries": entries,
            "roots": [{"label": "项目根", "path": str(PROJECTS_ROOT)},
                      {"label": "inbox", "path": str(ROOT / "inbox")},
                      {"label": "FRLBM", "path": str(ROOT.parent)},
                      {"label": "software", "path": "."},
                      {"label": "mnt", "path": "/mnt"}]}


def _force_remove_path(path: str | Path) -> None:
    """Remove a file/directory permanently, clearing read-only bits if needed."""
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        try:
            path.chmod(0o700)
        except OSError:
            pass
        path.unlink(missing_ok=True)
        return
    def _onerror(func, target, exc):
        try:
            os.chmod(target, 0o700)
            func(target)
        except Exception:
            raise
    shutil.rmtree(path, onerror=_onerror)


def _wait_job_stopped(job_id: str, timeout_s: float = 30.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with JOB_LOCK:
            job = JOBS.get(job_id)
        if not job:
            return True
        if job.get('status') not in ('RUNNING', 'QUEUED', 'CANCELLING', 'QUEUED_WAITING_FOR_SLOT'):
            pid = job.get('pid')
            return not (pid and _pid_alive(pid))
        pid = job.get('pid')
        if not pid or not _pid_alive(pid):
            return True
        time.sleep(0.25)
    return False


def delete_job(job_id: str) -> dict:
    """Permanently remove a job record and its project run/attempt files.

    Active solvers are stopped first. Nothing is moved to a trash folder; the
    point of this operation is to avoid a visible deletion that leaves files.
    """
    job_id = str(job_id or '').strip()
    with JOB_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise ValueError(f"job not found: {job_id}")
    errors = []
    if job.get("status") in ("RUNNING", "QUEUED", "CANCELLING", "QUEUED_WAITING_FOR_SLOT"):
        cancel_job(job_id, "permanently deleted from GUI")
        if not _wait_job_stopped(job_id, 30.0):
            with JOB_LOCK:
                pgid = job.get("pgid")
            if pgid:
                try:
                    os.killpg(int(pgid), 9)
                except Exception as exc:
                    errors.append(f"killpg: {exc}")
            _wait_job_stopped(job_id, 5.0)
    deleted_paths = []
    pid = job.get("project_id")
    rid = job.get("run_id")
    if pid and rid and not job.get("external_execution"):
        try:
            result = ProjectResultStore(PROJECTS_ROOT).delete_run(pid, rid)
            deleted_paths.append(result.get("deleted_path"))
        except Exception as exc:
            # A run may already be absent; that is not a reason to keep a ghost
            # job row.  Other failures are reported and the row is retained.
            try:
                ProjectResultStore(PROJECTS_ROOT).run_dir(pid, rid)
                errors.append(str(exc))
            except Exception:
                pass
    elif job.get("run_dir") and not job.get("external_execution"):
        try:
            p = Path(job["run_dir"]).resolve()
            if within(p, PROJECTS_ROOT) and p.name.startswith("attempt_"):
                _force_remove_path(p)
                deleted_paths.append(str(p))
        except Exception as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("job files were not fully deleted: " + "; ".join(errors))
    with JOB_LOCK:
        JOBS.pop(job_id, None)
        if job_id in JOB_ORDER:
            JOB_ORDER.remove(job_id)
        _persist_jobs_locked()
    return {"deleted": job_id, "deleted_paths": [p for p in deleted_paths if p],
            "permanent": True}


def v162_fs_list(raw: str) -> dict:
    text = unquote(str(raw or "")).strip()
    if re.match(r"^[A-Za-z]:[\\/]", text):
        drive = text[0].lower()
        text = "/mnt/" + drive + "/" + text[2:].lstrip("\\/")
    p = Path(text or str(ROOT)).expanduser().resolve()
    allowed = [ROOT, Path("."), PROJECTS_ROOT, V162_ROOT,
               Path("/mnt")]
    if not any(within(p, root) for root in allowed):
        raise ValueError("directory is outside authorized roots")
    if not p.is_dir():
        raise ValueError("not a directory")
    entries = []
    for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:500]:
        try:
            st = child.stat()
            entries.append({"name": child.name, "path": str(child),
                            "is_dir": child.is_dir(), "bytes": st.st_size,
                            "wsl_path": str(child),
                            "windows_path": ("D:\\" + str(child)[len("/mnt/d/"):].replace("/", "\\")
                                             if str(child).startswith("/mnt/d/") else None)})
        except OSError:
            continue
    return {"path": str(p), "parent": str(p.parent), "entries": entries}


def v162_file_path(raw: str) -> Path:
    text = unquote(str(raw or "")).strip()
    p = Path(text)
    if not p.is_absolute():
        p = V162_ROOT / p
    p = p.resolve()
    allowed = [V162_ROOT, V162_PROJECTS, PROJECTS_ROOT, ROOT / "docs"]
    if not any(within(p, root) for root in allowed) or not p.is_file():
        raise ValueError("v1.6.2 artifact not found or outside authorized roots")
    if p.suffix.lower() not in (".png", ".svg", ".pdf", ".csv", ".json", ".html",
                                ".txt", ".md", ".vtp", ".vti", ".vtm", ".pvd", ".log"):
        raise ValueError("unsupported v1.6.2 artifact type")
    return p


def _v17_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except Exception:
        return str(path)


def _v17_versions() -> dict:
    if not CHEM_PY.is_file():
        return {"available": False, "error": f"missing {CHEM_PY}"}
    code = (
        "import json, sys, importlib.metadata as md\n"
        "d={'python': sys.version.split()[0], 'executable': sys.executable}\n"
        "for p in ('numpy','phreeqcrm','scipy'):\n"
        "    try: d[p]=md.version(p)\n"
        "    except Exception: d[p]=None\n"
        "print(json.dumps(d))\n"
    )
    try:
        raw = subprocess.check_output([str(CHEM_PY), "-B", "-c", code],
                                      text=True, timeout=30)
        d = json.loads(raw.strip().splitlines()[-1])
        d["available"] = True
        d["path"] = str(CHEM_PY)
        return d
    except Exception as exc:
        return {"available": False, "path": str(CHEM_PY),
                "error": f"{type(exc).__name__}: {exc}"}


def _v17_database() -> dict:
    base = V17_ROOT / "geochemistry/assets/databases/phreeqc.dat"
    if not base.is_dir():
        return {"registered": False, "root": _v17_rel(base)}
    for child in sorted(base.iterdir()):
        m = child / "ASSET_MANIFEST.json"
        f = child / "phreeqc.dat"
        if child.is_dir() and m.is_file() and f.is_file():
            try:
                meta = json.loads(m.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            return {
                "registered": True,
                "name": "phreeqc.dat",
                "sha256": child.name,
                "size_bytes": f.stat().st_size,
                "path": _v17_rel(f),
                "manifest": _v17_rel(m),
                "license": meta.get("license_note"),
                "source_path": meta.get("source_path"),
            }
    return {"registered": False, "root": _v17_rel(base)}


def v17_status() -> dict:
    matrix = {}
    sm = V17_ROOT / "status_matrix.json"
    if sm.is_file():
        try:
            matrix = json.loads(sm.read_text(encoding="utf-8"))
        except Exception:
            matrix = {}
    evidence = []
    for p in sorted(V17_ROOT.rglob("*.json")):
        if p.name.endswith(("ACCEPTANCE.json", "SMOKE.json", "TRANSPORT.json",
                            "RT.json")) or p.name in {
                            "G0_ENGINE_SMOKE.json", "G1_ADAPTER_ACCEPTANCE.json",
                            "G2_CONSERVATIVE_TRANSPORT.json",
                            "G3_SYNTHETIC_3D_RT.json", "G4_REAL_64_RT.json",
                            "SR_LEDGER_ACCEPTANCE.json"}:
            evidence.append({"path": _v17_rel(p), "bytes": p.stat().st_size})
    project = {}
    geo = V17_CHEM_PROJECT / "B_processing/geochemistry"
    for name in ("cases", "mappings", "runs"):
        d = geo / name
        project[name] = {
            "path": _v17_rel(d) if d.exists() else str(d),
            "exists": d.is_dir(),
            "files": [x.name for x in sorted(d.glob("*")) if x.is_file()] if d.is_dir() else [],
        }
    return {
        "schema": "ctpro-v17-gui-status/1.0",
        "root": _v17_rel(V17_ROOT),
        "status_matrix": matrix,
        "database": _v17_database(),
        "chemistry_env": _v17_versions(),
        "analysis_python": {"path": str(ANALYSIS_PY), "exists": ANALYSIS_PY.is_file()},
        "project": {"path": _v17_rel(V17_CHEM_PROJECT), **project},
        "evidence": evidence,
        "jobs": v17_jobs(),
        "limitations": matrix.get("LIMITS", []) + [
            "Engine version is not exposed by phreeqcrm 0.0.20.",
            "G4 uses a 1 s closed sub-domain run; it is not a field prediction.",
        ],
    }


def v17_file_path(raw: str) -> Path:
    text = unquote(str(raw or "")).strip()
    p = Path(text)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    allowed = [V17_ROOT, V17_CHEM_PROJECT, ROOT / "docs", ROOT / "tools"]
    if not any(within(p, r) for r in allowed) or not p.is_file():
        raise ValueError("v1.7 artifact not found or outside authorized roots")
    if p.suffix.lower() not in (".png", ".svg", ".pdf", ".csv", ".json", ".html",
                                ".txt", ".md", ".npz", ".vti", ".vtp", ".log",
                                ".dat", ".py", ".yaml", ".yml"):
        raise ValueError("unsupported v1.7 artifact type")
    return p


_V17_STAGES = {
    "g0": (CHEM_PY, "tools/v17/engine_smoke.py",
           ["--threads", "1,2,4"]),
    "g1": (CHEM_PY, "tools/v17/g1_adapter_acceptance.py", []),
    "g2": (ANALYSIS_PY, "tools/v17/g2_transport_acceptance.py", []),
    "g3": (CHEM_PY, "tools/v17/g3_synthetic_rt.py",
           ["--dt-s", "600", "--total-time-s", "1800"]),
    "g4": (CHEM_PY, "tools/v17/g4_real_64_rt.py", []),
    "sr": (CHEM_PY, "tools/v17/sr_ledger_acceptance.py", []),
}


def v17_run(payload: dict) -> dict:
    stage = str(payload.get("stage", "")).lower()
    if stage not in _V17_STAGES:
        raise ValueError(f"unknown v1.7 stage {stage!r}")
    py, script, extra = _V17_STAGES[stage]
    if not Path(py).is_file():
        raise ValueError(f"interpreter missing: {py}")
    run_id = f"gui_{stage}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    log = V17_ROOT / "logs" / f"{run_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(py), "-B", script, "--run-id", run_id, *extra]
    fh = log.open("ab")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    fh.close()
    jid = run_id
    with V17_JOBS_LOCK:
        V17_JOBS[jid] = {
            "id": jid, "stage": stage, "pid": proc.pid, "process": proc,
            "command": cmd, "log": _v17_rel(log),
            "started_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "status": "RUNNING",
        }
    return v17_job(jid)


def v17_jobs() -> list[dict]:
    out = []
    with V17_JOBS_LOCK:
        ids = list(V17_JOBS)
    for jid in ids:
        try:
            out.append(v17_job(jid))
        except KeyError:
            pass
    return out


def v17_job(jid: str) -> dict:
    with V17_JOBS_LOCK:
        job = dict(V17_JOBS.get(jid) or {})
    if not job:
        raise KeyError(jid)
    proc = job.pop("process", None)
    rc = proc.poll() if proc is not None else None
    job["exit_code"] = rc
    job["running"] = rc is None
    job["status"] = "RUNNING" if rc is None else ("PASS" if rc == 0 else "FAIL")
    try:
        lines = Path(ROOT / job["log"]).read_text(encoding="utf-8",
                                                  errors="replace").splitlines()
        job["log_tail"] = lines[-60:]
    except Exception:
        job["log_tail"] = []
    return job


def pnm_status() -> dict:
    audit = _pnm_json("mask_audit/mask_audit.json")
    block = _pnm_json("block_audit/block_phi_max_audit.json", {})
    if not audit:
        return {"status": "NOT_GENERATED",
                "message": "v1.6.1 PNM outputs are absent. Run tools/run_pnm_v161.py in the isolated environment.",
                "root": str(PNM_ROOT)}
    networks = []
    for method in ("snow2", "magnet"):
        d = _pnm_json(f"networks/resolved_void/{method}/network_stats.json")
        if d:
            networks.append({"method": method, **d.get("stats", {}),
                             "manifest": f"networks/resolved_void/{method}/network_stats.json",
                             "status": d.get("status")})
    sens = _pnm_json("networks/snow2_parameter_sensitivity.json")
    krows = []
    for method in ("snow2", "magnet"):
        k = _pnm_json(f"network_k/network_k_{method}.json")
        if k:
            for row in k.get("rows", []):
                row = dict(row)
                row["method"] = method
                krows.append(row)
    kpayload = {"rows": krows,
                "lbm_comparison": {"status": "BLOCKED_NO_CONVERGED_LBM_K"}}
    figures3d = []
    r3 = _pnm_json("figures3d/render_manifest.json", {})
    for key, value in (r3.get("views") or {}).items():
        items = value if isinstance(value, list) else [value]
        for item in items:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            p = Path(item["path"]).resolve()
            try:
                rel = str(p.relative_to(PNM_ROOT.resolve()))
            except Exception:
                continue
            figures3d.append({"key": key, "path": rel, "name": p.name})
    figures_pnm = []
    pnmf = _pnm_json("figures_pnm/pnm_figure_manifest.json", {})
    for key, value in (pnmf.get("views") or {}).items():
        if not isinstance(value, dict) or not value.get("path"):
            continue
        p = Path(value["path"]).resolve()
        try:
            rel = str(p.relative_to(PNM_ROOT.resolve()))
        except Exception:
            continue
        figures_pnm.append({"key": key, "path": rel, "name": p.name})
    viewer = None
    if (PNM_ROOT / "figures_pnm/pnm_viewer_data.json").is_file():
        viewer = "/pnm_viewer.html"
    volume_viewer = None
    if (PNM_ROOT / "figures3d/volume_viewer_data.json").is_file():
        volume_viewer = "/volume_viewer.html"
    return {"status": "READY", "root": str(PNM_ROOT), "mask": audit,
            "block_audit": block, "networks": networks, "sensitivity": sens,
            "network_k": kpayload, "figures3d": figures3d,
            "figures_pnm": figures_pnm, "viewer": viewer,
            "volume_viewer": volume_viewer}


def pnm_file_path(rel: str) -> Path:
    p = (PNM_ROOT / str(rel or "")).resolve()
    if not within(p, PNM_ROOT.resolve()) or not p.is_file():
        raise ValueError("v1.6.1 PNM artifact not found")
    if p.suffix.lower() not in (".png", ".svg", ".pdf", ".csv", ".json",
                                ".html", ".txt", ".md", ".vtp", ".vti"):
        raise ValueError("unsupported v1.6.1 artifact type")
    return p


def pnm_viewer_data() -> Path:
    p = PNM_ROOT / "figures_pnm/pnm_viewer_data.json"
    if not p.is_file():
        raise ValueError("PNM viewer data not generated")
    return p


# ---------------------------------------------------------------------------
# v1.5 scientific analysis API helpers


def _run_context(run: str) -> dict:
    run_dir = result_path(run)
    conditions_path = run_dir / "conditions.json"
    conditions = {}
    if conditions_path.is_file():
        try:
            conditions = json.loads(conditions_path.read_text(encoding="utf-8"))
        except Exception:
            conditions = {}
    geometry_path = Path(str((conditions.get("geometry") or {}).get("path") or ""))
    labels_path = Path(str((conditions.get("geometry") or {}).get("flow_labels") or ""))
    shape_xyz = None
    spacing = None
    origin = None
    if geometry_path.is_file():
        h = parse_vti(geometry_path)["header"]
        shape_xyz = h["shape_xyz"]
        spacing = h["spacing"]
        origin = h["origin"]
    return {"run": run, "run_dir": run_dir, "conditions": conditions,
            "geometry": geometry_path if geometry_path.is_file() else None,
            "labels": labels_path if labels_path.is_file() else None,
            "shape_xyz": shape_xyz, "spacing_m": spacing, "origin_m": origin}


def _viewer_dirs(run_dir: Path) -> list[Path]:
    root = run_dir / "analysis"
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("viewer_"))


def list_viewers(run: str) -> list[dict]:
    ctx = _run_context(run)
    out = []
    for p in _viewer_dirs(ctx["run_dir"]):
        mp = p / "manifest.json"
        if not mp.is_file():
            continue
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        valid = (bool(m.get("grid_index_range")) and bool(m.get("direction_status"))
                 and bool(m.get("geometry_sha256")) and bool(m.get("case_id"))
                 and "ctpro_flow_label" in (m.get("arrays") or [])
                 and m.get("validation", {}).get("origin_consistency") == "PASS")
        out.append({"viewer": p.name, "manifest": m, "valid": valid,
                    "validity_status": ("VALID_COMPLETE_ROI_PACKAGE" if valid else
                                        "SUPERSEDED_INCOMPLETE_METADATA"),
                    "relative_viewer": str(p.relative_to(ctx["run_dir"]))})
    return out


def build_viewer(payload: dict) -> dict:
    run = str(payload.get("run", ""))
    ctx = _run_context(run)
    if not ctx["shape_xyz"] or not ctx["spacing_m"]:
        raise ValueError("run has no readable geometry VTI; cannot establish ROI shape/spacing")
    timestep = str(payload.get("timestep", "") or "").strip()
    data = ctx["run_dir"] / "tmp" / "vtkData" / "data"
    if not data.is_dir():
        raise ValueError("run has no OpenLB field directory")
    if timestep:
        if not re.fullmatch(r"\d+", timestep):
            raise ValueError("timestep must be digits")
    else:
        steps = []
        for p in data.glob("ctpro_fields_iT*.vti"):
            m = re.search(r"iT(\d+)", p.name)
            if m:
                steps.append(m.group(1))
        if not steps:
            raise ValueError("no OpenLB field timestep is available")
        timestep = max(steps)
    analysis_root = (ctx["run_dir"] / "analysis").resolve()
    base_name = f"viewer_iT{timestep}"
    viewer = ctx["run_dir"] / "analysis" / base_name
    version = 2
    while viewer.exists():
        mp = viewer / "manifest.json"
        if mp.is_file():
            m = json.loads(mp.read_text(encoding="utf-8"))
            # Packages written before the physical-origin fix lack the grid
            # index range and must never be presented as complete-ROI data.
            if (m.get("grid_index_range") and m.get("direction_status")
                    and m.get("geometry_sha256") and m.get("case_id")
                    and "ctpro_flow_label" in (m.get("arrays") or [])
                    and m.get("validation", {}).get("origin_consistency") == "PASS"):
                m["reused_existing_package"] = True
                return m
        viewer = ctx["run_dir"] / "analysis" / f"{base_name}_v{version}"
        version += 1
    if not within(viewer.resolve(), analysis_root) or not within(viewer.resolve(), ctx["run_dir"]):
        raise ValueError("viewer output escaped the run directory")
    axis = str((ctx["conditions"].get("boundary_conditions") or {}).get("flow_axis")
               or (ctx["conditions"].get("numerics") or {}).get("axis") or "x").lower()
    res = int((ctx["conditions"].get("numerics") or {}).get("reservoir_layers") or 0)
    manifest = analysis15.merge_mpi_fields(
        ctx["run_dir"], ctx["shape_xyz"], ctx["spacing_m"], viewer,
        declared_origin=ctx["origin_m"], timestep=timestep,
        labels_path=ctx["labels"], axis=axis, reservoir_layers=res)
    manifest["relative_full_roi_vti"] = str(Path(manifest["full_roi_vti"]).relative_to(ctx["run_dir"]))
    manifest["relative_previews"] = {
        name: str(Path(info["path"]).relative_to(ctx["run_dir"]))
        for name, info in (manifest.get("previews") or {}).items()
    }
    (viewer / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def viewer_preview_path(run: str, viewer: str, name: str) -> Path:
    ctx = _run_context(run)
    base = Path(str(viewer or "")).name
    if not base.startswith("viewer_"):
        raise ValueError("invalid viewer package name")
    root = (ctx["run_dir"] / "analysis" / base).resolve()
    if not within(root, ctx["run_dir"]) or not root.is_dir():
        raise ValueError("viewer package not found")
    file_name = Path(str(name or "")).name
    if not file_name.lower().endswith(".png"):
        raise ValueError("only viewer PNG previews may be served")
    p = (root / file_name).resolve()
    if not within(p, root) or not p.is_file():
        raise ValueError("preview not found")
    return p


def analysis_file_path(run: str, rel: str) -> Path:
    ctx = _run_context(run)
    root = (ctx["run_dir"] / "analysis").resolve()
    raw = str(rel or "").replace("\\", "/").lstrip("/")
    if raw.startswith("analysis/"):
        raw = raw[len("analysis/"):]
    p = (root / raw).resolve()
    if not within(p, root) or not p.is_file():
        raise ValueError("analysis artifact not found")
    if p.suffix.lower() not in (".png", ".svg", ".csv", ".json", ".pdf", ".md", ".txt"):
        raise ValueError("unsupported analysis artifact type")
    return p


def run_diagnosis(payload: dict) -> dict:
    ctx = _run_context(str(payload.get("run", "")))
    result = analysis15.diagnose_run(ctx["run_dir"])
    if payload.get("connectivity"):
        if not ctx["labels"]:
            raise ValueError("run has no retained flow-label VTI for a connectivity probe")
        target = str(payload.get("connectivity_target", "resolved"))
        modes = payload.get("modes") or [6, 18, 26]
        modes = tuple(int(v) for v in modes)
        result["connectivity"] = analysis15.connectivity_probe(ctx["labels"], target, modes)
    return result


def run_rev(payload: dict) -> dict:
    ctx = _run_context(str(payload.get("run", "")))
    if not ctx["labels"]:
        raise ValueError("run has no retained flow-label VTI")
    phi_high = float(payload.get("phi_high", 0.0) or 0.0)
    phi_low = float(payload.get("phi_low", 0.0) or 0.0)
    if not (0.0 <= phi_high <= 1.0 and 0.0 <= phi_low <= 1.0):
        raise ValueError("phi_high/phi_low must be between 0 and 1")
    sizes = payload.get("sizes")
    if sizes is not None:
        if not isinstance(sizes, list):
            raise ValueError("sizes must be an array")
        sizes = sorted({int(v) for v in sizes if 8 <= int(v) <= 512})
        if not sizes:
            raise ValueError("sizes must contain at least one value between 8 and 512")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ctx["run_dir"] / "analysis" / f"rev_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    report = analysis15.rev_analysis(
        ctx["labels"], ctx["spacing_m"], phi_high, phi_low, sizes,
        compute_spanning=bool(payload.get("compute_spanning", True)))
    report["run"] = ctx["run"]
    report["source_summary"] = (json.loads((ctx["run_dir"] / "summary.json").read_text(encoding="utf-8"))
                                if (ctx["run_dir"] / "summary.json").is_file() else {})
    report["scientific_status"] = analysis15.classify_scientific_status(
        report["source_summary"], ctx["conditions"])["label"]
    (out / "rev_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "rev_windows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["size_vox", "size_mm", "x0", "x1", "y0", "y1", "z0", "z1",
                    "phi_resolved", "phi_model_total_M1", "phi_spanning_x",
                    "phi_spanning_y", "phi_spanning_z", "spanning_axes", "k_status"])
        for row in report["windows"]:
            b = row["bbox_xyz_half_open"]
            w.writerow([row["size_vox"], row["size_mm"], *b, row["phi_resolved"],
                        row["phi_model_total_M1"], row["phi_spanning_x"],
                        row["phi_spanning_y"], row["phi_spanning_z"],
                        ";".join(row["phi_spanning_axes"] or []), row["k_status"]])
    report["output"] = str(out)
    report["output_relative"] = str(out.relative_to(ctx["run_dir"]))
    return report


def run_figures(payload: dict) -> dict:
    ctx = _run_context(str(payload.get("run", "")))
    if not ctx["labels"]:
        raise ValueError("run has no retained flow-label VTI")
    viewers = list_viewers(ctx["run"])
    manifest = viewers[-1]["manifest"] if viewers else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ctx["run_dir"] / "analysis" / f"figures_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    result = analysis15.generate_static_figures(
        ctx["labels"], out, manifest,
        phi_high=float(payload.get("phi_high", 0.0) or 0.0),
        phi_low=float(payload.get("phi_low", 0.0) or 0.0))
    result["run"] = ctx["run"]
    result["viewer_package"] = viewers[-1]["viewer"] if viewers else None
    result["scientific_status"] = (analysis15.classify_scientific_status(
        json.loads((ctx["run_dir"] / "summary.json").read_text(encoding="utf-8"))
        if (ctx["run_dir"] / "summary.json").is_file() else {}, ctx["conditions"])["label"])
    result["output_relative"] = str(out.relative_to(ctx["run_dir"]))
    result["artifact_paths"] = [f"{result['output_relative']}/{name}"
                                for name in ("figures_manifest.json", "run_figures_result.json")]
    (out / "run_figures_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def list_analysis_artifacts(run: str) -> dict:
    ctx = _run_context(run)
    root = ctx["run_dir"] / "analysis"
    rows = []
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rows.append({"path": str(p.relative_to(ctx["run_dir"])),
                             "bytes": p.stat().st_size,
                             "modified": p.stat().st_mtime})
    return {"run": run, "artifacts": rows}


def _rc3_enabled():
    return os.environ.get("CTPRO_RC3_SCENARIO") == "1"


def _rc3_local(handler):
    host = urlparse("http://" + handler.headers.get("Host", "")).hostname
    return _rc3_enabled() and handler.client_address[0] in ("127.0.0.1", "::1") and host in ("localhost", "127.0.0.1", "::1")


class Handler(BaseHTTPRequestHandler):
    server_version = "CTProFlowWorkbench/" + VERSION

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _json(self, code: int, obj) -> None:
        data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _binary(self, data: bytes, content_type: str, filename: str | None = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if filename:
            self.send_header("Content-Disposition", f'inline; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        try:
            if parsed.path.startswith("/api/rc3/"):
                if not _rc3_local(self):
                    return self._json(404, {"error": "not found"})
                import rc3_routes
                if parsed.path == "/api/rc3/artifact":
                    data, name, mime = rc3_routes.artifact(qs)
                    return self._binary(data,mime,name)
                return self._json(200, rc3_routes.read(parsed.path.removeprefix("/api/rc3/"), qs))
            if parsed.path == "/geochemistry/scenario-builder":
                if not _rc3_local(self):
                    return self._json(404, {"error": "not found"})
                return self._static("/rc3.html")
            if parsed.path == "/api/health":
                return self._json(200, {"status": "ok", "version": VERSION,
                                        "solver": str(SOLVER.relative_to(ROOT)),
                                        "solver_present": SOLVER.is_file(),
                                        "solver_source_sha256": solver_hash(),
                                        "legacy_source_fingerprint_sha256": solver_hash(),
                                        "solver_build_identity": build_identity(ROOT, SOLVER),
                                        "model_scope": "single_phase_isothermal_newtonian",
                                        "preferred_mpi_ranks": preferred_mpi_ranks(),
                                        "analysis": ["full_roi_viewer", "diagnostics", "connectivity_6_18_26",
                                                     "isothermal_property_provenance", "rev_window_plan",
                                                     "figure_capability_matrix",
                                                     "paper_figures_v1_6",
                                                     "vtk_3d_render", "snow2_magnet_pnm",
                                                     "network_flow_estimate",
                                                     "phreeqcrm_ideal_cell_G0",
                                                     "phreeqcrm_adapter_G1",
                                                     "conservative_transport_G2",
                                                     "synthetic_3d_rt_G3",
                                                     "real_64_cubed_rt_G4",
                                                     "sr_inventory_ledger",
                                                     "v18_verified_m0_field",
                                                     "v18_conservative_transport",
                                                     "v18_finite_inventory",
                                                     "v18_sr_isotope_scope_limited",
                                                     "v18_database_capability_audit",
                                                     "v181_database_registry",
                                                     "v181_guided_workbench",
                                                     "sem_ct_registration"],
                                        "validated_status_auto_emitted": False,
                                        "unimplemented": ["anisotropic_tensor_K", "multiphase",
                                                          "relative_permeability", "capillary_pressure",
                                                          "DEM", "field_scale_reactive_transport",
                                                          "non_isothermal_energy_equation",
                                                          "isotope_specific_3d_transport"]})
            if parsed.path == "/api/settings":
                return self._json(200, {"settings": load_user_settings(),
                                        "resources": system_resources(),
                                        "path": str(USER_SETTINGS)})
            if parsed.path == "/api/resources":
                return self._json(200, system_resources())
            if parsed.path == "/api/jobs":
                return self._json(200, {"jobs": job_list()})
            if parsed.path == "/api/projects":
                return self._json(200, {"projects": project_list(), "root": str(PROJECTS_ROOT)})
            if parsed.path == "/api/project":
                return self._json(200, project_summary(qs.get("project_id", [""])[0]))
            if parsed.path == "/api/project/plane-preview":
                try:
                    from sem_ct.preview import plane_png, zone_png
                    pid = qs.get("project_id", [""])[0]
                    project = project_dir(pid)
                    plane = qs.get("plane", ["XY"])[0]
                    idx = qs.get("index", [None])[0]
                    idx = None if idx in (None, "", "null") else int(idx)
                    rot = int(qs.get("rotation", ["0"])[0] or 0)
                    trans = qs.get("transpose", ["false"])[0].lower() in ("1", "true", "yes")
                    kind = qs.get("kind", ["zones"])[0]
                    fn = zone_png if kind == "zones" else plane_png
                    data, info = fn(project, plane, idx, rot, trans)
                    return self._binary(data, "image/png")
                except Exception as exc:
                    return self._json(400, {"error": str(exc)})
            if parsed.path == "/api/project/preview":
                pid = qs.get("project_id", [""])[0]
                name = qs.get("name", [""])[0]
                try:
                    rotation = int(qs.get("rotation", ["0"])[0] or 0)
                except ValueError:
                    rotation = 0
                transpose = qs.get("transpose", ["false"])[0].lower() in ("1", "true", "yes")
                if rotation % 360 or transpose:
                    return self._binary(project_preview_bytes(pid, name, rotation, transpose), "image/png")
                return self._file(project_preview_path(pid, name))
            if parsed.path.startswith("/docs/"):
                return self._file(docs_file_path(parsed.path[len("/docs/"):]))
            if parsed.path == "/api/projects/m1_template":
                return self._json(200, get_m1_template(qs.get("project_id", [""])[0]))
            if parsed.path == "/api/simulations":
                return self._json(200, {"scenarios": [s for s in project_list()
                                                    if s.get("scenario_model")]})
            if parsed.path == "/api/compare":
                return self._json(200, compare_scenarios(
                    qs.get("left", [""])[0], qs.get("right", [""])[0]))
            if parsed.path == "/api/results":
                return self._json(200, {"results": scan_results()})
            if parsed.path == "/api/v16/matrix":
                # v1.6 project figures are retired; never regenerate them into
                # reports/.  Serve the v1.8.2 catalog instead.
                cat = ROOT / "reports/flow_v1_8_2/figure_catalog.json"
                if cat.is_file():
                    return self._json(200, json.loads(cat.read_text(encoding="utf-8")))
                return self._json(200, {"retired": True, "figures": []})
            if parsed.path == "/api/v16/figures":
                return self._json(200, {"manifests": [], "retired": True})
            if parsed.path == "/api/v16/file":
                return self._file(v16_file_path(qs.get("path", [""])[0]))
            if parsed.path == "/api/v162/analysis-env":
                return self._json(200, v162_analysis_env())
            if parsed.path == "/api/v162/projects":
                return self._json(200, v162_project_list())
            if parsed.path == "/api/v162/project":
                if v162_projects_mod is None:
                    return self._json(400, {"error": "project_manager unavailable"})
                return self._json(200, v162_projects_mod.open_project(
                    Path(qs.get("path", [""])[0])))
            if parsed.path == "/api/v162/local-k":
                return self._json(200, v162_local_k_status())
            if parsed.path == "/api/v162/streamlines":
                return self._json(200, v162_streamline_status())
            if parsed.path == "/api/v162/fs":
                return self._json(200, v162_fs_list(qs.get("path", [str(ROOT)])[0]))
            if parsed.path == "/api/v162/file":
                return self._file(v162_file_path(qs.get("path", [""])[0]))
            if parsed.path == "/api/v162/job":
                jid = qs.get("id", [""])[0]
                with V162_JOBS_LOCK:
                    job = V162_JOBS.get(jid)
                return self._json(200 if job else 404, job or {"error": "job not found"})
            if parsed.path == "/api/v17/status":
                return self._json(200, v17_status())
            if parsed.path == "/api/v17/file":
                return self._file(v17_file_path(qs.get("path", [""])[0]))
            if parsed.path == "/api/v17/job":
                try:
                    return self._json(200, v17_job(qs.get("id", [""])[0]))
                except KeyError:
                    return self._json(404, {"error": "job not found"})
            if parsed.path == "/api/v18/status":
                if v18_routes_mod is None:
                    return self._json(400, {"error": "v1.8 routes unavailable"})
                return self._json(200, v18_routes_mod.v18_status())
            if parsed.path == "/api/v18/file":
                if v18_routes_mod is None:
                    return self._json(400, {"error": "v1.8 routes unavailable"})
                return self._file(v18_routes_mod.v18_file_path(qs.get("path", [""])[0]))
            if parsed.path == "/api/v18/job":
                if v18_routes_mod is None:
                    return self._json(400, {"error": "v1.8 routes unavailable"})
                try:
                    return self._json(200, v18_routes_mod.v18_job(qs.get("id", [""])[0]))
                except KeyError:
                    return self._json(404, {"error": "job not found"})
            if parsed.path == "/api/v181/overview":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                return self._json(200, v181_routes_mod.overview())
            if parsed.path == "/api/v181/packages":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                roots = qs.get("root", [])
                return self._json(200, v181_routes_mod.scan_packages({"roots": roots}))
            if parsed.path == "/api/v181/package":
                return self._json(200, v181_routes_mod.inspect_package(
                    {"path": qs.get("path", [""])[0]}))
            if parsed.path == "/api/v181/project":
                return self._json(200, v181_routes_mod.project_detail(
                    qs.get("project_id", [""])[0]))
            if parsed.path == "/api/v181/databases":
                return self._json(200, v181_routes_mod.databases())
            if parsed.path == "/api/v181/database-sources":
                return self._json(200, v181_routes_mod.database_sources(
                    {"dir": qs.get("dir", [""])[0]}))
            if parsed.path == "/api/v181/matrix":
                return self._json(200, v181_routes_mod.matrix({
                    "database_id": qs.get("database_id", [""])[0],
                    "category": qs.get("category", [""])[0]}))
            if parsed.path == "/api/v181/selection":
                return self._json(200, v181_routes_mod.selection(
                    qs.get("project_id", [""])[0]))
            if parsed.path == "/api/v181/jobs":
                return self._json(200, v181_routes_mod.jobs())
            if parsed.path == "/api/v181/fs":
                return self._json(200, workspace_fs(qs.get("path", [""])[0]))
            if sem_routes_mod is not None and parsed.path == "/api/sem/session":
                return self._json(200, sem_routes_mod.session_get(qs.get("project_id", [""])[0]))
            if sem_routes_mod is not None and parsed.path == "/api/sem/images":
                return self._json(200, sem_routes_mod.images(qs.get("project_id", [""])[0]))
            if sem_routes_mod is not None and parsed.path == "/api/sem/ct-volumes":
                return self._json(200, sem_routes_mod.ct_volumes())
            if sem_routes_mod is not None and parsed.path == "/api/sem/bse":
                return self._binary(sem_routes_mod.bse_png(qs.get("project_id", [""])[0]), "image/png")
            if sem_routes_mod is not None and parsed.path == "/api/sem/eds":
                return self._binary(sem_routes_mod.eds_png(qs.get("project_id", [""])[0], qs.get("name", [""])[0]), "image/png")
            if sem_routes_mod is not None and parsed.path == "/api/sem/slice":
                return self._json(200, sem_routes_mod.slice_data(
                    qs.get("project_id", [""])[0], qs.get("axis", ["XY"])[0],
                    qs.get("index", [None])[0], qs.get("tilt_u_deg", [0])[0],
                    qs.get("tilt_v_deg", [0])[0]))
            if sem_routes_mod is not None and parsed.path == "/api/sem/metrics":
                return self._json(200, sem_routes_mod.metrics(qs.get("project_id", [""])[0]))
            if sem_routes_mod is not None and parsed.path == "/api/sem/file":
                return self._binary(sem_routes_mod.session_file(qs.get("project_id", [""])[0], qs.get("name", [""])[0]),
                                    "application/octet-stream")
            if sem_routes_mod is not None and parsed.path == "/api/sem/export":
                return self._binary(sem_routes_mod.export_zip(qs.get("project_id", [""])[0]),
                                    "application/zip", "sem_session.zip")
            if parsed.path == "/api/v182/projects":
                return self._json(200, v182_routes_mod.projects())
            if parsed.path == "/api/v182/runs":
                return self._json(200, v182_routes_mod.runs(qs.get("project_id", [""])[0]))
            if parsed.path == "/api/v182/catalog":
                return self._json(200, v182_routes_mod.catalog(qs.get("project_id", [None])[0], qs.get("run_id", [None])[0]))
            if parsed.path == "/api/v182/fonts":
                return self._json(200, v182_routes_mod.fonts())
            if parsed.path == "/api/v182/style":
                return self._json(200, v182_routes_mod.style_get(qs.get("project_id", [""])[0]))
            if parsed.path == "/api/v182/figure-record":
                return self._json(200, v182_routes_mod.figure_record(
                    qs.get("project_id", [""])[0], qs.get("run_id", [""])[0],
                    qs.get("figure_id", [""])[0]))
            if parsed.path == "/api/v182/file":
                return self._file(v182_routes_mod.figure_file(
                    qs.get("project_id", [""])[0], qs.get("run_id", [""])[0],
                    qs.get("figure_id", [""])[0], qs.get("format", ["png"])[0]))
            if parsed.path == "/api/v182/project-file":
                store = v182_routes_mod._store()
                pth = (store.project_dir(qs.get("project_id", [""])[0]) /
                       qs.get("path", [""])[0]).resolve()
                if store.project_dir(qs.get("project_id", [""])[0]) not in pth.parents:
                    return self._json(400, {"error": "file not allowed"})
                return self._file(pth)
            if parsed.path == "/api/v182/qa":
                return self._json(200, v182_routes_mod.qa(
                    qs.get("project_id", [""])[0], qs.get("run_id", [""])[0]))
            if parsed.path == "/api/v181/project-file":
                f = v181_routes_mod.project_file(
                    qs.get("project_id", [""])[0], qs.get("path", [""])[0])
                return self._file(f)
            if parsed.path == "/api/v181/file":
                raw = qs.get("path", [""])[0]
                f = (ROOT / raw).resolve()
                if not within(f, ROOT) or not f.is_file() or \
                        f.suffix.lower() not in {".json", ".md", ".csv", ".pdf",
                                                 ".png", ".txt", ".html"}:
                    return self._json(400, {"error": "file not allowed"})
                return self._file(f)
            if parsed.path == "/api/v161/status":
                return self._json(200, pnm_status())
            if parsed.path == "/api/v161/file":
                return self._file(pnm_file_path(qs.get("path", [""])[0]))
            if parsed.path == "/api/v161/viewer-data":
                return self._file(pnm_viewer_data())
            if parsed.path == "/api/v161/volume-viewer-data":
                return self._file(PNM_ROOT / "figures3d/volume_viewer_data.json")
            if parsed.path == "/api/analysis/matrix":
                return self._json(200, analysis15.figure_matrix())
            if parsed.path == "/api/analysis/viewers":
                return self._json(200, {"viewers": list_viewers(qs.get("run", [""])[0])})
            if parsed.path == "/api/analysis/artifacts":
                return self._json(200, list_analysis_artifacts(qs.get("run", [""])[0]))
            if parsed.path == "/api/analysis/file":
                return self._file(analysis_file_path(qs.get("run", [""])[0],
                                                     qs.get("path", [""])[0]))
            if parsed.path == "/api/analysis/preview":
                p = viewer_preview_path(qs.get("run", [""])[0],
                                        qs.get("viewer", [""])[0],
                                        qs.get("name", [""])[0])
                return self._file(p)
            if parsed.path == "/api/result":
                return self._json(200, read_result(qs.get("run", [""])[0]))
            if parsed.path == "/api/field":
                return self._json(200, field_slice(
                    qs.get("run", [""])[0], qs.get("file", [""])[0],
                    qs.get("name", ["physPressure"])[0],
                    int(qs.get("component", ["0"])[0]), int(qs.get("z", ["0"])[0]),
                    int(qs.get("stride", ["4"])[0])))
            if parsed.path == "/api/v190/domain-chemistry":
                return self._json(200, get_domain_chemistry(qs.get("project_id", [""])[0]))
            if parsed.path == "/api/geochem/v1_3":
                data = json.loads(GEOCHEM_V13.read_text(encoding="utf-8")) if GEOCHEM_V13.is_file() else {
                    "schema_version": "ctpro-geochemistry-interface/1.3",
                    "status": "interface_reserved_no_solver_coupling",
                    "execution": {"allowed": False, "solver_called": False,
                                  "reason": "PhreeqcRM coupling is not implemented"},
                }
                return self._json(200, data)
            if parsed.path == "/api/geochem":
                data = json.loads(GEOCHEM.read_text(encoding="utf-8")) if GEOCHEM.is_file() else {
                    "schema_version": "ctpro-geochemistry-reserved/1.1",
                    "status": "reserved_not_implemented",
                    "mineral_formula": "", "reactive_surface_area_m2_m3": None,
                    "kinetic_model": "", "rate_constant": None, "activation_energy_J_mol": None,
                    "aqueous_species": [], "pH": None, "salinity": None, "redox": None,
                    "region_to_chemistry": [],
                }
                return self._json(200, data)
            return self._static(parsed.path)
        except Exception as exc:
            return self._json(400, {"error": str(exc)})

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path.startswith("/api/rc3/"):
                if not _rc3_local(self):
                    return self._json(404, {"error": "not found"})
                host = self.headers.get("Host", "")
                origin = self.headers.get("Origin")
                if urlparse("http://"+host).hostname not in ("localhost", "127.0.0.1", "::1") or origin and origin not in ("http://"+host, "https://"+host):
                    return self._json(403, {"error": "local same-origin requests only"})
                if self.headers.get_content_type() != "application/json" or not (0 < int(self.headers.get("Content-Length", "0")) <= 2_000_000):
                    return self._json(400, {"error": "invalid RC3 request body"})
                import rc3_routes
                return self._json(200, rc3_routes.write(parsed.path.removeprefix("/api/rc3/"), self._body()))
            body = self._body()
            if parsed.path == "/api/v162/project/inspect":
                if v162_projects_mod is None:
                    return self._json(400, {"error": "project_manager unavailable"})
                return self._json(200, v162_projects_mod.inspect(Path(body["source"])))
            if parsed.path == "/api/v162/project/import":
                if v162_projects_mod is None:
                    return self._json(400, {"error": "project_manager unavailable"})
                job = _v162_job_start(
                    "import", v162_projects_mod.create,
                    source=Path(body["source"]), parent=Path(body.get("parent") or V162_PROJECTS),
                    name=body.get("name"), mode=body.get("mode", "standalone"),
                    external=bool(body.get("external", False)))
                return self._json(200, job)
            if parsed.path == "/api/v162/export":
                if v162_projects_mod is None:
                    return self._json(400, {"error": "project_manager unavailable"})
                job = _v162_job_start(
                    "export", v162_projects_mod.export,
                    project_path=Path(body["project"]), output=Path(body["out"]),
                    kind=body.get("kind", "figures"))
                return self._json(200, job)
            if parsed.path in ("/api/v17/run", "/api/v18/run"):
                return self._json(410, {"error": "Legacy production execution retired; use the current project chemistry/results workflow. Historical files remain read-only.",
                                        "next": "/#chemistry", "results": "/#results"})
            if parsed.path == "/api/v182/validate-four":
                return self._json(200, v182_routes_mod.validate_four(body))
            if parsed.path == "/api/v182/generate":
                return self._json(200, v182_routes_mod.generate(body))
            if parsed.path == "/api/v182/generate-all":
                return self._json(200, v182_routes_mod.generate_all(body))
            if parsed.path == "/api/v182/style":
                return self._json(200, v182_routes_mod.style_save(body))
            if parsed.path == "/api/v182/contact-sheet":
                return self._json(200, v182_routes_mod.contact_sheet(body))
            if parsed.path == "/api/v182/export":
                return self._json(200, v182_routes_mod.export(body))
            if parsed.path == "/api/v181/import":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                return self._json(200, v181_routes_mod.import_package(body))
            if parsed.path == "/api/v181/projects/delete":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                return self._json(200, v181_routes_mod.delete_projects(
                    list(body.get("project_ids") or [])))
            if parsed.path == "/api/v181/runs/delete":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                return self._json(200, v181_routes_mod.delete_runs(
                    str(body.get("project_id", "")),
                    list(body.get("run_ids") or [])))
            if parsed.path == "/api/v181/jobs/delete":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                return self._json(200, v181_routes_mod.delete_jobs(
                    list(body.get("job_ids") or [])))
            if parsed.path == "/api/v181/select-database":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                return self._json(200, v181_routes_mod.select_database(body))
            if parsed.path == "/api/v181/database-import":
                return self._json(200, v181_routes_mod.import_database(body))
            if parsed.path == "/api/v181/database-remove":
                return self._json(200, v181_routes_mod.remove_database(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/session":
                return self._json(200, sem_routes_mod.session_create(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/set-bse":
                return self._json(200, sem_routes_mod.set_bse(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/plane":
                return self._json(200, sem_routes_mod.plane_set(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/landmark":
                return self._json(200, sem_routes_mod.landmark_add(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/landmark/delete":
                return self._json(200, sem_routes_mod.landmark_delete(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/register":
                return self._json(200, sem_routes_mod.register(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/confirm":
                return self._json(200, sem_routes_mod.confirm(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/auto":
                return self._json(200, sem_routes_mod.auto(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/accept-auto":
                return self._json(200, sem_routes_mod.accept_auto(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/assign-ct":
                return self._json(200, sem_routes_mod.assign_ct(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/annotations":
                return self._json(200, sem_routes_mod.annotations(body))
            if sem_routes_mod is not None and parsed.path == "/api/sem/figures":
                return self._json(200, sem_routes_mod.figures(body))
            if parsed.path == "/api/v181/scenario":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                return self._json(200, v181_routes_mod.scenario(body))
            if parsed.path == "/api/v190/prepare-flow":
                return self._json(200,prepare_project_flow(body))
            if parsed.path == "/api/v190/domain-chemistry":
                return self._json(200, save_domain_chemistry(body))
            if parsed.path == "/api/v190/reactive-run":
                return self._json(200,enqueue_reactive(body))
            if parsed.path == "/api/v190/geometry":
                return self._json(200,geometry_project_analysis(body))
            if parsed.path == "/api/v190/basic-analysis":
                return self._json(200,basic_project_analysis(body))
            if parsed.path == "/api/v181/run":
                if v181_routes_mod is None:
                    return self._json(400, {"error": "v1.8.1 routes unavailable"})
                return self._json(200, v181_routes_mod.run(body))
            if parsed.path == "/api/inspect":
                return self._json(200, inspect_payload(body))
            if parsed.path == "/api/projects":
                return self._json(200, create_project(body))
            if parsed.path == "/api/projects/import":
                return self._json(200, import_project_package(body))
            if parsed.path == "/api/projects/assign":
                return self._json(200, save_project_assignment(body))
            if parsed.path == "/api/projects/m1_template":
                return self._json(200, save_m1_template(body))
            if parsed.path == "/api/projects/m1_run":
                return self._json(200, create_m1_project(body))
            if parsed.path == "/api/simulations/create":
                return self._json(200, create_simulation_scenario(body))
            if parsed.path == "/api/projects/run":
                return self._json(200, run_project(body))
            if parsed.path == "/api/jobs":
                return self._json(200, enqueue(body))
            if parsed.path == "/api/jobs/delete":
                return self._json(200, delete_job(str(body.get("job_id", ""))))
            if parsed.path == "/api/jobs/cancel":
                return self._json(200, cancel_job(str(body.get("job_id", "")),
                                                   str(body.get("reason", "cancelled by user"))))
            if parsed.path == "/api/jobs/rerun":
                return self._json(200, rerun_job(str(body.get("job_id", "")), body))
            if parsed.path == "/api/v16/validate":
                return self._json(410, {"error": "v1.6 figure route retired; project results live in project/results"})
            if parsed.path == "/api/v16/generate":
                return self._json(410, {"error": "v1.6 figure route retired; use /figures_v182.html"})
            if parsed.path == "/api/analysis/viewer/build":
                return self._json(200, build_viewer(body))
            if parsed.path == "/api/analysis/diagnose":
                return self._json(200, run_diagnosis(body))
            if parsed.path == "/api/analysis/rev":
                return self._json(200, run_rev(body))
            if parsed.path == "/api/analysis/figures":
                return self._json(200, run_figures(body))
            if parsed.path == "/api/properties/resolve":
                return self._json(200, analysis15.resolve_isothermal_properties(body))
            if parsed.path == "/api/settings":
                return self._json(200, save_user_settings(body))
            if parsed.path == "/api/v190/domain-chemistry":
                return self._json(200, get_domain_chemistry(qs.get("project_id", [""])[0]))
            if parsed.path == "/api/geochem/v1_3":
                body["status"] = "interface_reserved_no_solver_coupling"
                body["execution"] = {"allowed": False, "solver_called": False,
                                      "reason": "PhreeqcRM coupling is not implemented"}
                GEOCHEM_V13.parent.mkdir(parents=True, exist_ok=True)
                GEOCHEM_V13.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
                return self._json(200, {"status": "saved", "path": str(GEOCHEM_V13.relative_to(ROOT)),
                                        "execution": "interface_only"})
            if parsed.path == "/api/geochem":
                body["status"] = "reserved_not_implemented"
                GEOCHEM.parent.mkdir(parents=True, exist_ok=True)
                GEOCHEM.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
                return self._json(200, {"status": "saved", "path": str(GEOCHEM.relative_to(ROOT)),
                                        "execution": "not_implemented"})
            if parsed.path == "/api/docs/save":
                return self._json(200, save_doc_base64(body))
            if parsed.path == "/api/screenshot":
                import base64
                raw = str(body.get("image_base64", ""))
                if "," in raw:
                    raw = raw.split(",", 1)[1]
                raw = "".join(raw.split())
                raw += "=" * ((4 - len(raw) % 4) % 4)
                name = Path(str(body.get("name", "gui_results.png"))).name
                if not name.endswith(".png"):
                    name += ".png"
                out = ROOT / "reports" / "flow_v1_1" / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(base64.b64decode(raw))
                return self._json(200, {"status": "saved", "path": str(out.relative_to(ROOT))})
            return self._json(404, {"error": "unknown endpoint"})
        except Exception as exc:
            return self._json(400, {"error": str(exc)})

    def _file(self, p: Path) -> None:
        data = p.read_bytes()
        if rel == "v181.html":
            if _rc3_local(self):
                data = data.replace(b'<div class="spacer"></div>', b'<a class="btn small" href="/geochemistry/scenario-builder">Scenario Builder (RC3)</a><div class="spacer"></div>', 1)
            display_version = f"v{VERSION}".encode("ascii")
            data = data.replace(b"CTPro B v1.9.0</title>", b"CTPro B " + display_version + b"</title>", 1)
            data = data.replace(b'class="ver">v1.9.0</span>', b'class="ver">' + display_version + b'</span>', 1)
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _static(self, path: str):
        rel = "v181.html" if path in ("", "/") else path.lstrip("/")
        p = (STATIC / rel).resolve()
        if not within(p, STATIC) or not p.is_file():
            return self._json(404, {"error": "not found"})
        data = p.read_bytes()
        if rel == "v181.html":
            if _rc3_local(self):
                data = data.replace(b'<div class="spacer"></div>', b'<a class="btn small" href="/geochemistry/scenario-builder">Scenario Builder (RC3)</a><div class="spacer"></div>', 1)
            display_version = f"v{VERSION}".encode("ascii")
            data = data.replace(b"CTPro B v1.9.0</title>", b"CTPro B " + display_version + b"</title>", 1)
            data = data.replace(b'class="ver">v1.9.0</span>', b'class="ver">' + display_version + b'</span>', 1)
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


if v182_routes_mod is not None:
    v182_routes_mod.configure({"ROOT": ROOT, "PROJECTS_ROOT": PROJECTS_ROOT})
if v181_routes_mod is not None:
    v181_routes_mod.configure({
        "ROOT": ROOT, "PROJECTS_ROOT": PROJECTS_ROOT, "RUNS": RUNS,
        "V181": V18_ROOT.parent / "flow_v1_8_1",
        "project_dir": project_dir, "project_list": project_list,
        "project_summary": project_summary, "create_project": create_project,
        "import_project_package": import_project_package,
        "create_simulation_scenario": create_simulation_scenario,
        "run_project": run_project, "job_list": job_list,
        "read_path": read_path, "within": within, "READ_ROOTS": READ_ROOTS,
        "workspace_fs": workspace_fs, "delete_job": delete_job, "cancel_job": cancel_job,
        "PROJECTS_ROOT": PROJECTS_ROOT,
        "preferred_mpi_ranks": preferred_mpi_ranks,
    })
    if sem_routes_mod is not None:
        sem_routes_mod.configure({"ROOT": ROOT, "PROJECTS_ROOT": PROJECTS_ROOT,
                                  "project_dir": project_dir,
                                  "read_path": read_path, "within": within})


def reconcile_geometry_runs() -> dict:
    """Mark geometry runs left RUNNING by a GUI/server restart as interrupted.

    Geometry builds are one-shot subprocesses; a RUNNING manifest with no live
    request after startup is stale, not a computation in progress.
    """
    changed = []
    for mf in PROJECTS_ROOT.glob("*/results/geometry_*/run_manifest.json"):
        try:
            import json as _json
            m = _json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if m.get("status") != "RUNNING":
            continue
        try:
            ProjectResultStore(PROJECTS_ROOT).update_run(
                m.get("project_id"), m.get("run_id"), status="INTERRUPTED_OR_STOPPED",
                parameters={**(m.get("parameters") or {}),
                            "note": "geometry build was not running when the GUI restarted; artifacts are partial"})
            changed.append(mf.parent.name)
        except Exception:
            pass
    return {"marked": changed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    load_jobs()
    recovered = recover_jobs()
    if recovered["requeued"] or recovered["attached_monitors"]:
        print(f"job recovery: requeued={recovered['requeued']} "
              f"attached={recovered['attached_monitors']}", flush=True)
    try:
        stale = reconcile_geometry_runs()
        if stale["marked"]:
            print(f"stale geometry runs marked interrupted: {len(stale['marked'])}", flush=True)
    except Exception as exc:
        print(f"geometry reconciliation skipped: {exc}", file=sys.stderr)
    if not SOLVER.is_file():
        print(f"warning: solver not built: {SOLVER}", file=sys.stderr)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"CTPro Flow Workbench: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

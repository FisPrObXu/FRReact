#!/usr/bin/env python3
"""CTPro sequential OpenLB batch runner.

Standard library only. The scheduler validates bundles/conditions and launches
the compiled C++ OpenLB solver one case at a time. It does not implement LBM in
Python.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASK = ROOT / "task_package" / "CTPro_AB_OpenLB_FirstRun"
DEFAULT_CONDITIONS = TASK / "03_fluid_conditions.example.json"
ACTIVE_CONDITIONS = ROOT / "conditions.active.json"
PROBE = ROOT.parent / "var/runtime/native-build" / "bin" / "ctpro_vti_probe"
from ctpro_version import SOLVER_RELATIVE
from solver_build_identity import build_identity, select_solver
SOLVER = select_solver(ROOT, SOLVER_RELATIVE)
RUNS = ROOT.parent / "research/runs"
REPORTS = ROOT.parent / "research/reports"
INBOX = ROOT.parent / "research/observations"
TMP = ROOT / ".tmp"
CLEANUP_TOOL = ROOT / "tools" / "cleanup_temp.py"
RUN_CLEANUP_STATUS = REPORTS / "run_cleanup_status.jsonl"

RESULTS_COLUMNS = [
    "mesh_id", "case_id", "attempt", "tier", "source_kind", "axis", "axis_reason", "rho", "mu", "nu",
    "delta_p_applied", "delta_p_segment", "delta_p_roi", "L_segment", "L", "A_bulk", "Qin", "Qout",
    "k_app_segment", "k_app_roi", "k_app", "max_Mach", "mass_imbalance", "iterations", "elapsed",
    "exit_code", "case_status", "solver_status", "Qmean", "k_fluid", "A_fluid",
    "segment_x_min_m", "segment_x_max_m", "segment_length_m",
    "status_reason", "run_dir", "mesh_sha256", "solver_sha256",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")


def safe_task_id(value: str) -> str:
    if value in {".", ".."} or not value or not all(c.isalnum() or c in "._-" for c in value):
        raise ValueError("task id must contain only letters, digits, dot, underscore or hyphen")
    return value


def is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def receipt_path(path: Path, task_tmp: Path) -> str:
    """Mask disposable extraction paths in formal receipts.

    The source ZIP remains in inbox/; only the temporary extraction copy is
    removed. A logical marker avoids a dangling absolute path in the receipt.
    """
    if is_under(path, task_tmp):
        return "TEMPORARY_EXTRACTION/" + path.resolve().relative_to(task_tmp.resolve()).as_posix()
    return str(path)


def sanitize_probe_result(result: dict, task_tmp: Path) -> dict:
    out = dict(result)
    for key in ("vti", "probe_json"):
        value = out.get(key)
        if isinstance(value, str):
            out[key] = receipt_path(Path(value), task_tmp)
    return out


def cleanup_task_temp(task_id: str, task_tmp: Path) -> dict:
    """Invoke the project cleanup entry for this task's temporary tree.

    The cleanup exit code is deliberately returned separately from any solver
    exit codes and is never allowed to overwrite the calculation result.
    """
    status = {
        "task_id": task_id,
        "task_tmp": str(task_tmp.relative_to(ROOT)),
        "manifest": "",
        "cleanup_exit_code": None,
        "cleanup_summary": None,
        "error": "",
    }
    if not task_tmp.exists():
        status["cleanup_exit_code"] = 0
        status["cleanup_summary"] = {"status": "NOT_PRESENT"}
        return status
    manifest = task_tmp / "cleanup_candidates.json"
    rel = task_tmp.relative_to(ROOT).as_posix()
    write_json(manifest, {
        "task_id": task_id,
        "created_at": now_iso(),
        "candidates": [{
            "path": rel,
            "category": "run_task_temp",
            "reason": "batch task temporary probes/extracts; formal results are under runs/ and reports/",
        }],
    })
    status["manifest"] = manifest.relative_to(ROOT).as_posix()
    proc = subprocess.run(
        [sys.executable, str(CLEANUP_TOOL), "--manifest", str(manifest), "--apply"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    status["cleanup_exit_code"] = proc.returncode
    try:
        parsed = json.loads(proc.stdout)
        status["cleanup_summary"] = parsed.get("summary")
    except Exception:
        status["error"] = (proc.stderr or proc.stdout or "cleanup output was not JSON")[-2000:]
    return status


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def is_safe_rel(p: str) -> bool:
    if not p or p.startswith("/") or p.startswith("\\") or "\\" in p:
        return False
    parts = Path(p).parts
    return ".." not in parts and not Path(p).is_absolute()


def validate_conditions(path: Path) -> dict:
    c = load_json(path)
    required = ["schema_version", "model", "fluid_profiles", "boundary_defaults", "numerics"]
    for k in required:
        if k not in c:
            raise ValueError(f"conditions missing {k}")
    if c["model"] != "single_phase_isothermal_newtonian_saturated":
        raise ValueError(f"unsupported model: {c['model']}")
    b = c["boundary_defaults"]
    if b.get("driving") != "pressure_difference":
        raise ValueError("only pressure_difference driving is supported")
    if b.get("transverse") != "sealed_no_slip":
        raise ValueError("only sealed_no_slip transverse boundaries are supported")
    if any(bool(v) for v in b.get("periodic", [False, False, False])):
        raise ValueError("periodic boundaries are not allowed")
    if any(float(v) != 0.0 for v in b.get("gravity_m_s2_xyz", [0, 0, 0])):
        raise ValueError("gravity is not supported in this version")
    for name, p in c["fluid_profiles"].items():
        for key in ("density_kg_m3", "dynamic_viscosity_Pa_s"):
            if float(p[key]) <= 0:
                raise ValueError(f"fluid {name}: {key} must be positive")
        p["nu_m2_s"] = float(p["dynamic_viscosity_Pa_s"]) / float(p["density_kg_m3"])
    n = c["numerics"]
    for key in ("initial_tau", "max_Mach", "max_relative_density_change",
                "relative_flux_stability_tolerance", "mass_imbalance_tolerance",
                "sample_interval_steps", "process_tree_memory_cap_GiB",
                "available_memory_fraction_cap"):
        if key not in n:
            raise ValueError(f"numerics missing {key}")
    if not (0.5 < float(n["initial_tau"]) < 2.0):
        raise ValueError("initial_tau out of supported range")
    return c


def validate_manifest(bundle: Path) -> dict:
    mpath = bundle / "mesh_manifest.json"
    if not mpath.is_file():
        raise ValueError(f"missing manifest: {mpath}")
    manifest = load_json(mpath)
    for k in ("schema_version", "bundle_id", "meshes", "files"):
        if k not in manifest:
            raise ValueError(f"manifest missing {k}")
    files = manifest["files"]
    listed = {}
    for item in files:
        rel = item["path"]
        if not is_safe_rel(rel):
            raise ValueError(f"unsafe manifest path: {rel}")
        p = bundle / rel
        if not p.is_file():
            raise ValueError(f"manifest file missing: {rel}")
        if p.stat().st_size != int(item["bytes"]):
            raise ValueError(f"size mismatch: {rel}")
        if sha256_file(p) != item["sha256"]:
            raise ValueError(f"sha256 mismatch: {rel}")
        listed[rel] = item
    for mesh in manifest["meshes"]:
        for key in ("mesh_id", "source_kind", "tier", "geometry", "raw", "metadata",
                    "shape_zyx", "spacing_m_xyz", "fluid_points"):
            if key not in mesh:
                raise ValueError(f"mesh missing {key}: {mesh.get('mesh_id')}")
        for key in ("geometry", "raw", "metadata"):
            if not is_safe_rel(mesh[key]) or mesh[key] not in listed:
                raise ValueError(f"mesh {mesh['mesh_id']} file not in manifest: {mesh[key]}")
    return manifest


def run_json(cmd: list[str], log_path: Path, timeout: int) -> tuple[int, dict | None]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    try:
        return p.returncode, load_json(log_path)
    except Exception:
        return p.returncode, None


def probe_mesh(bundle: Path, manifest: dict, mesh: dict, force: bool = False,
               probe_dir: Path | None = None) -> dict:
    out_dir = probe_dir or REPORTS
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"probe_{mesh['mesh_id']}.json"
    if out.is_file() and not force:
        try:
            d = load_json(out)
            if d.get("status") == "PASS" and d.get("fluid_points") == int(mesh["fluid_points"]):
                return d
        except Exception:
            pass
    cmd = [
        str(PROBE), "--vti", str(bundle / mesh["geometry"]),
        "--array", "ctpro_pore", "--raw", str(bundle / mesh["raw"]),
        "--expect-fluid-points", str(int(mesh["fluid_points"])),
        "--json-out", str(out),
    ]
    rc, _ = run_json(cmd, out_dir / f"probe_{mesh['mesh_id']}.log", 300)
    try:
        d = load_json(out)
    except Exception:
        d = None
    if rc != 0 or not d or d.get("status") != "PASS":
        return {"status": "FAIL", "mesh_id": mesh["mesh_id"], "exit_code": rc,
                "error": (d or {}).get("error", "probe failed"), "probe_json": str(out)}
    d["status"] = "PASS"
    d["mesh_id"] = mesh["mesh_id"]
    return d


def probe_axis(bundle: Path, manifest: dict, force: bool = False,
               probe_dir: Path | None = None) -> dict:
    if not manifest.get("probes"):
        return {"status": "NOT_PRESENT"}
    pr = manifest["probes"][0]
    out_dir = probe_dir or REPORTS
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "probe_axis.json"
    if out.is_file() and not force:
        try:
            d = load_json(out)
            if d.get("status") == "PASS" and d.get("axis_formula_match"):
                return d
        except Exception:
            pass
    cmd = [str(PROBE), "--vti", str(bundle / pr["geometry"]),
           "--array", "ctpro_axis_probe", "--expect-axis-formula",
           "--json-out", str(out)]
    rc, _ = run_json(cmd, out_dir / "probe_axis.log", 120)
    try:
        d = load_json(out)
    except Exception:
        d = None
    if rc != 0 or not d or d.get("status") != "PASS":
        return {"status": "FAIL", "exit_code": rc, "error": (d or {}).get("error", "axis probe failed")}
    return d


def choose_axis(bundle: Path, mesh: dict) -> tuple[str | None, str]:
    try:
        meta = load_json(bundle / mesh["metadata"])
    except Exception:
        meta = {}
    for key in ("spanning_6", "spanning_18", "spanning_26"):
        span = meta.get(key)
        if isinstance(span, dict):
            for ax in ("x", "y", "z"):
                if span.get(ax):
                    reason = "spanning_6" if key == "spanning_6" else (
                        "DIAGONAL_ONLY_PATH" if key in ("spanning_18", "spanning_26") else key)
                    return ax, reason
    rec = meta.get("recommended_axes") or []
    if rec:
        return str(rec[0]), "AXIS_ASSUMED_FROM_RECOMMENDED"
    return None, "NO_SPAN"


def make_cases(bundle: Path, manifest: dict, conditions: dict, tier: str) -> tuple[list[dict], str]:
    by_id = {m["mesh_id"]: m for m in manifest["meshes"]}
    cases = []
    if tier == "smoke":
        for i, seq in enumerate(conditions.get("reference_case_sequence", [])):
            mid = seq["mesh_id"]
            if mid not in by_id:
                raise ValueError(f"reference mesh missing: {mid}")
            prof = conditions["fluid_profiles"][seq["fluid_profile"]]
            cases.append({
                "mesh": by_id[mid], "tier": "smoke", "sequence": i + 1,
                "axis": seq["axis"], "axis_reason": "reference_case_sequence",
                "rho": float(prof["density_kg_m3"]),
                "mu": float(prof["dynamic_viscosity_Pa_s"]),
                "dp": float(seq["pressure_drop_Pa"]),
                "fluid_profile": seq["fluid_profile"],
            })
        return cases, "OK"

    real = [m for m in manifest["meshes"] if m.get("tier") == tier]
    if not real:
        return [], "WAITING_INPUT"

    def size_key(m):
        mid = str(m.get("mesh_id", "")).lower()
        if "4mm" in mid or "4_mm" in mid:
            return (0, mid)
        if "5mm" in mid or "5_mm" in mid:
            return (1, mid)
        try:
            extent = max(float(a) * float(b) for a, b in zip(m.get("shape_zyx", [0, 0, 0]), m.get("spacing_m_xyz", [0, 0, 0])))
        except Exception:
            extent = 0.0
        return (2, extent, mid)

    real = sorted(real, key=size_key)
    defaults = conditions.get("real_mesh_defaults", {})
    prof_name = defaults.get("fluid_profile", "demo_A")
    prof = conditions["fluid_profiles"][prof_name]
    dp = float(defaults.get("pressure_drop_Pa", 1.0))
    for mid, mesh in enumerate(real):
        axis, reason = choose_axis(bundle, mesh)
        if axis is None:
            cases.append({
                "mesh": mesh, "tier": tier, "sequence": mid + 1,
                "axis": None, "axis_reason": reason,
                "rho": float(prof["density_kg_m3"]),
                "mu": float(prof["dynamic_viscosity_Pa_s"]),
                "dp": dp, "fluid_profile": prof_name,
                "pre_status": "NO_SPAN",
            })
        else:
            cases.append({
                "mesh": mesh, "tier": tier, "sequence": mid + 1,
                "axis": axis, "axis_reason": reason,
                "rho": float(prof["density_kg_m3"]),
                "mu": float(prof["dynamic_viscosity_Pa_s"]),
                "dp": dp, "fluid_profile": prof_name,
                "pre_status": "DIAGONAL_ONLY_PATH" if reason == "DIAGONAL_ONLY_PATH" else None,
            })
    return cases, "OK"


def solver_hash() -> str:
    parts = []
    for name in ("ctpro_rock3d.cpp", "Makefile", "ctpro_vti_probe.cpp"):
        p = ROOT / "source" / name
        if p.is_file():
            parts.append(f"{name}:{sha256_file(p)}")
    return sha256_text("\n".join(parts))


def make_case_id(case: dict, conditions: dict, s_hash: str) -> tuple[str, dict]:
    mesh = case["mesh"]
    numerics = conditions["numerics"]
    sig = {
        "mesh_id": mesh["mesh_id"],
        "mesh_sha256": mesh.get("geometry_sha256") or mesh.get("sha256") or "",
        "tier": case["tier"],
        "axis": case["axis"],
        "rho": case["rho"], "mu": case["mu"], "delta_p": case["dp"],
        "fluid_profile": case["fluid_profile"],
        "solver_sha256": s_hash,
        "numerics_sha256": sha256_text(canonical(numerics)),
        "model": conditions["model"],
    }
    # The geometry hash may only be present in manifest.files.
    if not sig["mesh_sha256"]:
        for f in mesh.get("_files", []):
            sig["mesh_sha256"] = f.get("sha256", "")
            break
    cid = "case_" + sha256_text(canonical(sig))[:16]
    return cid, sig


def available_memory_gib() -> float:
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def preexec_memory_cap(cap_bytes: int):
    def _set():
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            new = cap_bytes if hard == resource.RLIM_INFINITY else min(cap_bytes, hard)
            resource.setrlimit(resource.RLIMIT_AS, (new, hard))
        except Exception:
            pass
    return _set


def results_rows(tier: str | None = None) -> list[dict]:
    rows = []
    pattern = RUNS.rglob("attempt_*/summary.json") if tier is None else RUNS.joinpath(tier).glob("*/attempt_*/summary.json")
    for sp in sorted(pattern):
        try:
            s = load_json(sp)
        except Exception:
            continue
        run_dir = sp.parent
        try:
            attempt = int(run_dir.name.split("_")[-1])
        except Exception:
            attempt = 0
        proc = {}
        pp = run_dir / "process.json"
        if pp.is_file():
            try:
                proc = load_json(pp)
            except Exception:
                proc = {}
        rows.append({
            "mesh_id": s.get("mesh_id"),
            "case_id": s.get("case_id"),
            "attempt": attempt,
            "tier": Path(run_dir).parent.parent.name,
            "source_kind": s.get("source_kind", "synthetic" if "synthetic" in str(s.get("mesh_id", "")) else "real_CT"),
            "axis": s.get("axis"),
            "axis_reason": s.get("axis_reason", ""),
            "rho": s.get("rho_kg_m3"),
            "mu": s.get("mu_Pa_s"),
            "nu": s.get("nu_m2_s"),
            "delta_p_applied": s.get("delta_p_applied_Pa"),
            "delta_p_segment": s.get("delta_p_segment_Pa"),
            "delta_p_roi": s.get("delta_p_roi_Pa"),
            "L_segment": s.get("L_segment_m"),
            "L": s.get("L_m"),
            "A_bulk": s.get("A_bulk_m2"),
            "Qin": s.get("Qin_m3_s"),
            "Qout": s.get("Qout_m3_s"),
            "k_app_segment": s.get("k_app_segment_m2"),
            "k_app_roi": s.get("k_app_roi_m2"),
            "k_app": s.get("k_app_m2"),
            "segment_x_min_m": s.get("k_app_segment_x_min_m"),
            "segment_x_max_m": s.get("k_app_segment_x_max_m"),
            "segment_length_m": s.get("k_app_segment_length_m"),
            "max_Mach": s.get("max_Mach"),
            "mass_imbalance": s.get("mass_imbalance"),
            "iterations": s.get("iterations"),
            "elapsed": s.get("elapsed_s"),
            "exit_code": proc.get("exit_code", s.get("exit_code")),
            "case_status": s.get("status"),
            "solver_status": s.get("solver_status"),
            "Qmean": s.get("Qmean_m3_s"),
            "k_fluid": s.get("k_fluid_m2"),
            "A_fluid": s.get("A_fluid_plane_m2"),
            "status_reason": s.get("reason"),
            "run_dir": str(run_dir),
            "mesh_sha256": s.get("mesh_sha256"),
            "solver_sha256": s.get("solver_source_sha256"),
        })
    latest = {}
    for row in rows:
        key = (row["mesh_id"], row["case_id"])
        if key not in latest or (row.get("attempt") or 0) > (latest[key].get("attempt") or 0):
            latest[key] = row
    return sorted(latest.values(), key=lambda r: (str(r["mesh_id"]), str(r["case_id"])))


def write_results_csv() -> None:
    rows_all = results_rows()
    current = solver_hash()
    rows = [r for r in rows_all if r.get("solver_sha256") == current]
    for name, subset in (
        ("results.csv", rows),
        ("results_synthetic.csv", [r for r in rows if r["source_kind"] == "synthetic"]),
        ("results_real.csv", [r for r in rows if r["source_kind"] != "synthetic"]),
        ("results_real_pilot.csv", [r for r in rows if r["source_kind"] != "synthetic" and r.get("tier") == "pilot"]),
        ("results_full_geometry.csv", [r for r in rows if r["source_kind"] != "synthetic" and r.get("tier") == "full"]),
        ("results_history.csv", rows_all),
    ):
        p = ROOT / name
        tmp = p.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS, extrasaction="ignore")
            w.writeheader()
            for row in subset:
                w.writerow(row)
        os.replace(tmp, p)


def completed_summary(case_dir: Path, case_id: str) -> dict | None:
    for sp in sorted(case_dir.glob("attempt_*/summary.json")):
        try:
            s = load_json(sp)
        except Exception:
            continue
        if s.get("case_id") == case_id and s.get("status") in ("CONVERGED", "NO_SPAN", "SKIPPED_NO_SPAN"):
            return s
    return None


def finalize_convergence(run_dir: Path, status: str) -> None:
    p = run_dir / "convergence.csv"
    if not p.is_file():
        return
    try:
        rows = list(csv.reader(p.open("r", encoding="utf-8")))
        if len(rows) >= 2 and rows[-1] and rows[-1][-1] == "RUNNING":
            rows[-1][-1] = status
            tmp = p.with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
            os.replace(tmp, p)
    except Exception:
        pass


def write_no_run_summary(run_dir: Path, case: dict, cid: str, status: str, reason: str,
                         s_hash: str, conditions_sha256: str, solver_status: str) -> None:
    mesh = case["mesh"]
    s = {
        "case_id": cid, "mesh_id": mesh["mesh_id"], "status": status,
        "reason": reason, "solver_completed": False, "converged": False,
        "exit_code": None, "iterations": 0, "elapsed_s": 0.0,
        "source_kind": mesh.get("source_kind", "synthetic" if "synthetic" in mesh["mesh_id"] else "real_CT"),
        "solver_source_sha256": s_hash, "conditions_sha256": conditions_sha256,
        "axis": case["axis"], "rho_kg_m3": case["rho"], "mu_Pa_s": case["mu"],
        "nu_m2_s": case["mu"] / case["rho"], "delta_p_applied_Pa": case["dp"],
        "delta_p_segment_Pa": None, "delta_p_roi_Pa": None,
        "L_segment_m": None, "L_m": None, "A_bulk_m2": None,
        "Qin_m3_s": None, "Qout_m3_s": None, "Qmean_m3_s": None,
        "k_app_segment_m2": None, "k_app_roi_m2": None, "k_app_m2": None,
        "k_app_segment_x_min_m": None, "k_app_segment_x_max_m": None,
        "k_app_segment_length_m": None,
        "k_app_roi_status": "NOT_VERIFIED",
        "max_Mach": None, "mass_imbalance": None,
        "solver_status": solver_status,
        "mesh_sha256": next((f["sha256"] for f in mesh.get("_files", [])), ""),
        "notes": "geometry/axis precondition did not permit a flow solve; no exit=0 or k=0 is implied",
    }
    write_json(run_dir / "summary.json", s)


def run_case(case: dict, bundle: Path, conditions: dict, conditions_path: Path,
             tier: str, mpi: int, resume: bool, s_hash: str) -> dict:
    mesh = case["mesh"]
    cid, sig = make_case_id(case, conditions, s_hash)
    case_dir = RUNS / tier / cid
    if resume:
        done = completed_summary(case_dir, cid)
        if done:
            print(f"SKIP {cid} status={done.get('status')}")
            return {"case_id": cid, "status": "SKIPPED_RESUME"}
    case_dir.mkdir(parents=True, exist_ok=True)
    attempts = sorted([p.name for p in case_dir.glob("attempt_*") if p.is_dir()])
    attempt = len(attempts) + 1
    run_dir = case_dir / f"attempt_{attempt:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(conditions_path, run_dir / "conditions.json")
    write_json(run_dir / "case.json", {"case": case, "case_id": cid, "signature": sig})

    if case.get("pre_status") == "NO_SPAN":
        write_no_run_summary(run_dir, case, cid, "SKIPPED_NO_SPAN",
                             "no 6/18/26-neighbour spanning path reported by metadata",
                             s_hash, sha256_file(conditions_path), "SKIPPED_NO_SPAN")
        write_results_csv()
        return {"case_id": cid, "status": "SKIPPED_NO_SPAN", "exit_code": None}

    cmd = []
    if mpi > 1:
        cmd += ["mpirun", "-np", str(mpi)]
    cmd += [
        str(SOLVER), "--mesh", str(bundle / mesh["geometry"]), "--array", "ctpro_pore",
        "--rho", f"{case['rho']:.17g}", "--mu", f"{case['mu']:.17g}",
        "--delta-p", f"{case['dp']:.17g}", "--axis", str(case["axis"]),
        "--max-steps", str(int(conditions["numerics"]["tiers"][tier]["max_steps"])),
        "--reservoir-layers", str(int(conditions["boundary_defaults"]["reservoir_layers_each_end"])),
        "--sample-interval", str(int(conditions["numerics"]["sample_interval_steps"])),
        "--case-id", cid, "--mesh-id", mesh["mesh_id"],
        "--solver-source-sha256", s_hash,
        "--mesh-sha256", sig["mesh_sha256"],
        "--conditions-sha256", sha256_file(conditions_path),
        "--output", str(run_dir),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(int(conditions["numerics"]["omp_threads_per_rank"]))
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    mem_available = available_memory_gib()
    cap = min(float(conditions["numerics"]["process_tree_memory_cap_GiB"]),
              mem_available * float(conditions["numerics"]["available_memory_fraction_cap"]))
    per_rank_bytes = max(1, int(cap * 1024**3 / max(1, mpi)))
    wall = int(conditions["numerics"]["tiers"][tier]["walltime_limit_s"])

    start = time.time()
    with (run_dir / "stdout.log").open("w") as out, (run_dir / "stderr.log").open("w") as err:
        proc = subprocess.Popen(cmd, cwd=run_dir, env=env, stdout=out, stderr=err,
                                start_new_session=True, preexec_fn=preexec_memory_cap(per_rank_bytes))
        timed_out = False
        try:
            proc.wait(timeout=wall)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
    elapsed = time.time() - start
    exit_code = proc.returncode
    process = {
        "pid": proc.pid, "started_at": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "finished_at": now_iso(), "elapsed_s": elapsed, "exit_code": exit_code,
        "timed_out": timed_out, "memory_cap_bytes_per_rank": per_rank_bytes,
        "memory_cap_total_bytes": per_rank_bytes * mpi, "mpi_ranks": mpi,
        "command": cmd,
    }
    write_json(run_dir / "process.json", process)

    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        try:
            s = load_json(summary_path)
        except Exception:
            s = {}
    else:
        s = {}
    if timed_out:
        s["status"] = "TIMEOUT"
        s["reason"] = f"walltime limit {wall}s exceeded"
    elif not s:
        s["status"] = "FAILED_NO_SUMMARY"
        s["reason"] = f"solver exit code {exit_code}, no summary.json"
    s.setdefault("case_id", cid)
    s.setdefault("mesh_id", mesh["mesh_id"])
    s["exit_code"] = exit_code
    s["elapsed_s"] = elapsed
    s["source_kind"] = mesh.get("source_kind", "synthetic" if "synthetic" in mesh["mesh_id"] else "real_CT")
    s["mesh_sha256"] = sig["mesh_sha256"]
    s["solver_source_sha256"] = s_hash  # legacy multi-file fingerprint
    s["solver_build_identity"] = build_identity(ROOT, SOLVER)
    s.setdefault("axis", case["axis"])
    s["axis_reason"] = case.get("axis_reason", "")
    s["diagnostic_only"] = bool(case.get("pre_status") == "DIAGONAL_ONLY_PATH")
    s.setdefault("rho_kg_m3", case["rho"])
    s.setdefault("mu_Pa_s", case["mu"])
    s.setdefault("nu_m2_s", case["mu"] / case["rho"])
    s.setdefault("delta_p_applied_Pa", case["dp"])
    write_json(summary_path, s)
    finalize_convergence(run_dir, str(s.get("status", "UNKNOWN")))
    write_results_csv()
    print(f"DONE {cid} status={s.get('status')} exit={exit_code} elapsed={elapsed:.1f}s")
    return {"case_id": cid, "status": s.get("status"), "exit_code": exit_code, "run_dir": str(run_dir)}


def attach_file_hashes(manifest: dict) -> None:
    listed = {f["path"]: f for f in manifest["files"]}
    for mesh in manifest["meshes"]:
        mesh["_files"] = [listed[mesh[k]] for k in ("geometry", "raw", "metadata") if mesh[k] in listed]


def ingest_inbox(extract_root: Path | None = None) -> list[Path]:
    """Safely extract verified inbox ZIPs and return bundle directories.

    A ZIP is accepted only if a sidecar <zip>.sha256 exists and matches.
    Extracted copies go under the current task temp tree, never into reports
    or an ad-hoc folder under runs/.
    """
    INBOX.mkdir(parents=True, exist_ok=True)
    root = extract_root or (TMP / "inbox")
    root.mkdir(parents=True, exist_ok=True)
    bundles = []
    for z in sorted(INBOX.glob("*.zip")):
        side = z.with_suffix(z.suffix + ".sha256")
        if not side.is_file():
            print(f"WAITING_HASH {z.name}: sidecar {side.name} not found")
            continue
        expected = side.read_text(encoding="utf-8").split()[0].strip().lower()
        actual = sha256_file(z)
        if expected != actual:
            print(f"REJECT {z.name}: sha256 mismatch")
            continue
        dest = root / f"{z.stem}_{actual[:8]}"
        if dest.exists():
            print(f"REUSE {dest}")
        else:
            dest.mkdir(parents=True, exist_ok=False)
            with zipfile.ZipFile(z) as zf:
                if zf.testzip() is not None:
                    print(f"REJECT {z.name}: CRC failure")
                    continue
                for n in zf.namelist():
                    if not is_safe_rel(n):
                        raise ValueError(f"unsafe zip path: {n}")
                    target = (dest / n).resolve()
                    if not str(target).startswith(str(dest.resolve()) + os.sep):
                        raise ValueError(f"zip escape: {n}")
                zf.extractall(dest)
        found = list(dest.rglob("mesh_manifest.json"))
        if found:
            bundles.append(found[0].parent)
    return bundles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--conditions", type=Path, default=ACTIVE_CONDITIONS)
    ap.add_argument("--tier", choices=["smoke", "pilot", "full"], default="smoke")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mpi", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-probe", action="store_true")
    ap.add_argument("--ingest-inbox", action="store_true")
    ap.add_argument("--task-id", default=None,
                    help="task temporary directory name under .tmp/; default is run_<UTC timestamp>_<pid>")
    ap.add_argument("--keep-task-tmp", action="store_true",
                    help="do not auto-clean .tmp/<task_id> at exit (use for debugging)")
    args = ap.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True)

    try:
        task_id = safe_task_id(args.task_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}")
    except ValueError as exc:
        print(f"invalid --task-id: {exc}", file=sys.stderr)
        return 2
    task_tmp = TMP / task_id
    try:
        task_tmp.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"task temp already exists: {task_tmp}; choose a new --task-id", file=sys.stderr)
        return 2
    probe_dir = task_tmp / "probes"
    run_state = {"task_id": task_id, "task_tmp": task_tmp, "return_code": None,
                 "case_results": [], "dry_run": bool(args.dry_run), "keep": bool(args.keep_task_tmp)}

    def finalize_task() -> None:
        if run_state["keep"]:
            cleanup = {"task_id": task_id, "task_tmp": str(task_tmp.relative_to(ROOT)),
                       "manifest": "", "cleanup_exit_code": None,
                       "cleanup_summary": {"status": "KEPT_BY_FLAG"}, "error": ""}
        else:
            try:
                cleanup = cleanup_task_temp(task_id, task_tmp)
            except Exception as exc:
                cleanup = {"task_id": task_id, "task_tmp": str(task_tmp.relative_to(ROOT)),
                           "manifest": "", "cleanup_exit_code": None,
                           "cleanup_summary": None, "error": f"cleanup exception: {exc}"}
        status = {
            "timestamp": now_iso(),
            "task_id": task_id,
            "task_tmp": str(task_tmp.relative_to(ROOT)),
            "return_code": run_state["return_code"],
            "dry_run": run_state["dry_run"],
            "solver_exit_codes": run_state["case_results"],
            "cleanup": cleanup,
        }
        try:
            append_jsonl(RUN_CLEANUP_STATUS, status)
        except Exception as exc:
            print(f"failed to append cleanup status: {exc}", file=sys.stderr)

    atexit.register(finalize_task)

    if not ACTIVE_CONDITIONS.is_file():
        if not DEFAULT_CONDITIONS.is_file():
            print("missing conditions example", file=sys.stderr)
            run_state["return_code"] = 2
            return 2
        shutil.copy2(DEFAULT_CONDITIONS, ACTIVE_CONDITIONS)
        print(f"created {ACTIVE_CONDITIONS} from example")

    conditions_path = args.conditions.resolve()
    conditions = validate_conditions(conditions_path)

    bundles = []
    if args.ingest_inbox:
        bundles = ingest_inbox(task_tmp / "inbox")
    if args.bundle:
        bundles.append(args.bundle.resolve())
    if not bundles:
        print("no bundle supplied; use --bundle or --ingest-inbox", file=sys.stderr)
        run_state["return_code"] = 2
        return 2

    s_hash = solver_hash()
    for bundle in bundles:
        try:
            manifest = validate_manifest(bundle)
            attach_file_hashes(manifest)
        except Exception as e:
            print(f"BUNDLE_INVALID {bundle}: {e}", file=sys.stderr)
            run_state["return_code"] = 2
            return 2

        axis_probe = sanitize_probe_result(
            probe_axis(bundle, manifest, force=args.force_probe, probe_dir=probe_dir), task_tmp)
        mesh_probes = {}
        for mesh in manifest["meshes"]:
            p = sanitize_probe_result(
                probe_mesh(bundle, manifest, mesh, force=args.force_probe, probe_dir=probe_dir), task_tmp)
            mesh_probes[mesh["mesh_id"]] = p
            if p.get("status") != "PASS":
                print(f"IMPORT_FAILED {mesh['mesh_id']}: {p.get('error')}", file=sys.stderr)
        receipt = {
            "bundle_id": manifest["bundle_id"],
            "bundle_path": receipt_path(bundle, task_tmp),
            "checked_at": now_iso(),
            "axis_probe": axis_probe,
            "meshes": mesh_probes,
            "all_mesh_probes_passed": all(p.get("status") == "PASS" for p in mesh_probes.values()),
        }
        write_json(ROOT / f"receipt_{manifest['bundle_id']}.json", receipt)

        cases, why = make_cases(bundle, manifest, conditions, args.tier)
        if why == "WAITING_INPUT":
            write_json(REPORTS / f"queue_{args.tier}.json", {
                "status": "WAITING_INPUT", "tier": args.tier,
                "bundle_id": manifest["bundle_id"], "checked_at": now_iso(),
                "message": "bundle contains no meshes for this tier; place A fast/full ZIP in inbox",
            })
            print(f"WAITING_INPUT tier={args.tier} bundle={manifest['bundle_id']}")
            continue

        queue = []
        for case in cases:
            cid, sig = make_case_id(case, conditions, s_hash)
            queue.append({"case_id": cid, "mesh_id": case["mesh"]["mesh_id"],
                          "axis": case["axis"], "axis_reason": case["axis_reason"],
                          "rho": case["rho"], "mu": case["mu"], "delta_p": case["dp"],
                          "tier": case["tier"], "pre_status": case.get("pre_status")})
        write_json(REPORTS / f"queue_{args.tier}.json", {
            "status": "READY", "tier": args.tier, "bundle_id": manifest["bundle_id"],
            "created_at": now_iso(), "cases": queue,
        })
        print(f"QUEUE tier={args.tier} cases={len(cases)}")
        if args.dry_run:
            for q in queue:
                print("  ", q)
            continue

        for case in cases:
            if mesh_probes.get(case["mesh"]["mesh_id"], {}).get("status") != "PASS":
                cid, _ = make_case_id(case, conditions, s_hash)
                case_dir = RUNS / case["tier"] / cid
                case_dir.mkdir(parents=True, exist_ok=True)
                run_dir = case_dir / f"attempt_{len(list(case_dir.glob('attempt_*'))) + 1:03d}"
                run_dir.mkdir(parents=True, exist_ok=False)
                write_no_run_summary(run_dir, case, cid, "IMPORT_FAILED",
                                     "actual OpenLB VTI probe did not pass",
                                     s_hash, sha256_file(conditions_path), "NOT_RUN_IMPORT_FAILED")
                write_results_csv()
                run_state["case_results"].append({"case_id": cid, "status": "IMPORT_FAILED", "exit_code": None})
                continue
            result = run_case(case, bundle, conditions, conditions_path, args.tier, args.mpi,
                              args.resume, s_hash)
            run_state["case_results"].append(result)

    write_results_csv()
    run_state["return_code"] = 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

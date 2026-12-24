"""v1.8 status and run helpers.

This module is imported by flow_workbench.py.  It deliberately exposes only
fixed stage commands and rejects arbitrary command or path input.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
V18_ROOT = ROOT / "reports" / "flow_v1_8"
V18_M0_DEFAULT = V18_ROOT / "m0_flow" / "m0_64_attempt_002_v006"
ANALYSIS_PY = ROOT / ".analysis_env" / "venv" / "bin" / "python"
CHEM_PY = ROOT / ".chem_env" / "venv" / "bin" / "python"
V18_JOBS: dict[str, dict] = {}
_RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)


def _latest_run(stage: Path) -> dict[str, Any] | None:
    if not stage.is_dir():
        return None
    dirs = [p for p in stage.iterdir() if p.is_dir()]
    if not dirs:
        return None
    p = max(dirs, key=lambda x: x.stat().st_mtime)
    reports = sorted(p.glob("*.json"))
    return {"path": _rel(p), "name": p.name,
            "reports": [{"name": x.name, "path": _rel(x),
                         "bytes": x.stat().st_size} for x in reports],
            "mtime": p.stat().st_mtime}


def v18_status() -> dict[str, Any]:
    matrix = {}
    sm = V18_ROOT / "status_matrix.json"
    if sm.is_file():
        try:
            matrix = json.loads(sm.read_text(encoding="utf-8"))
        except Exception:
            matrix = {}
    evidence = []
    for p in sorted(V18_ROOT.rglob("*.json")):
        if p.name in {"M0_FIELD.json", "M0_FACE_FLUX.json",
                      "P1_TRANSPORT.json", "P2_INVENTORY.json",
                      "P3_SR.json", "DATABASE_AUDIT.json",
                      "v18_acceptance.json", "status_matrix.json",
                      "checkpoint.json"}:
            evidence.append({"path": _rel(p), "bytes": p.stat().st_size})
    return {
        "schema": "ctpro-v18-gui-status/1.0",
        "root": _rel(V18_ROOT),
        "status_matrix": matrix,
        "m0": _latest_run(V18_ROOT / "m0_flow"),
        "p1": _latest_run(V18_ROOT / "transport" / "p1_m0_transport"),
        "p2": _latest_run(V18_ROOT / "geochemistry" / "p2_inventory"),
        "p3": _latest_run(V18_ROOT / "geochemistry" / "p3_sr"),
        "p4": _latest_run(V18_ROOT / "database"),
        "figures": _latest_run(V18_ROOT / "figures"),
        "evidence": evidence,
        "jobs": v18_jobs(),
        "scope": {
            "full_64_reactive_isotope": "NOT_RUN",
            "note": "v1.8 is layered; see status_matrix and acceptance report.",
        },
    }


def v18_file_path(raw: str) -> Path:
    from urllib.parse import unquote
    text = unquote(str(raw or "")).strip()
    p = Path(text)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    allowed = [V18_ROOT.resolve(), (ROOT / "docs").resolve(), (ROOT / "tools" / "v18").resolve()]
    if not any(p == a or a in p.parents for a in allowed) or not p.is_file():
        raise ValueError("v1.8 artifact not found or outside authorized roots")
    if p.suffix.lower() not in (".png", ".svg", ".pdf", ".csv", ".json", ".html",
                                ".txt", ".md", ".npz", ".vti", ".vtp", ".log", ".yaml", ".yml"):
        raise ValueError("unsupported v1.8 artifact type")
    return p


def _job_dict(jid: str, stage: str, proc: subprocess.Popen, cmd: list[str],
              log: Path) -> dict[str, Any]:
    return {"id": jid, "stage": stage, "pid": proc.pid,
            "process": proc, "command": cmd, "log": _rel(log),
            "started_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "status": "RUNNING"}


def v18_run(payload: dict[str, Any]) -> dict[str, Any]:
    stage = str(payload.get("stage", "")).lower()
    if stage not in {"p0", "p1", "p2", "p3", "p4"}:
        raise ValueError("unknown v1.8 stage")
    m0 = payload.get("m0") or str(V18_M0_DEFAULT)
    m0p = Path(str(m0))
    if not m0p.is_absolute():
        m0p = ROOT / m0p
    m0p = m0p.resolve()
    if not (V18_ROOT.resolve() == m0p or V18_ROOT.resolve() in m0p.parents):
        raise ValueError("m0 must be under reports/flow_v1_8")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_id = f"gui_{stage}_{stamp}"
    log = V18_ROOT / "logs" / f"{run_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if stage == "p0":
        py, script, extra = ANALYSIS_PY, ROOT / "tools/v18/prepare_m0.py", []
    elif stage == "p1":
        py, script = ANALYSIS_PY, ROOT / "tools/v18/p1_transport.py"
        extra = ["--m0", str(m0p)]
    elif stage == "p2":
        py, script = CHEM_PY, ROOT / "tools/v18/p2_inventory.py"
        extra = ["--m0", str(m0p)]
    elif stage == "p3":
        py, script = CHEM_PY, ROOT / "tools/v18/p3_sr.py"
        extra = ["--m0", str(m0p)]
    else:
        py, script, extra = CHEM_PY, ROOT / "tools/v18/database_audit.py", []
    if not Path(py).is_file() or not script.is_file():
        raise ValueError("interpreter or v1.8 script missing")
    cmd = [str(py), "-B", _rel(script), "--run-id", run_id, *extra]
    fh = log.open("ab")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    fh.close()
    with _V18_LOCK:
        V18_JOBS[run_id] = _job_dict(run_id, stage, proc, cmd, log)
    return v18_job(run_id)


def v18_jobs() -> list[dict[str, Any]]:
    return [v18_job(j) for j in list(V18_JOBS)]


def v18_job(jid: str) -> dict[str, Any]:
    with _V18_LOCK:
        job = dict(V18_JOBS.get(jid) or {})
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
        job["log_tail"] = lines[-80:]
    except Exception:
        job["log_tail"] = []
    return job


import threading
_V18_LOCK = threading.RLock()

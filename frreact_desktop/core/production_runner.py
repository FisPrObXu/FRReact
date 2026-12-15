"""Real native reaction-transport windows submitted from the desktop application.

The desktop UI previously produced ``execute=false`` operator plans.  This module
closes that gap without duplicating the scientific solver: it drives the existing
native adaptive-continuation engine (``adaptive.py``) for a
bounded window on a registered package, monitors the accepted ledger, writes the
state back into the SQLite catalog, and supports a graceful pause / resume cycle.

The production research queue is never modified: every desktop window runs in its
own isolated workspace under ``research/_runtime/qt-acceptance`` (or another
registered runtime location) and links to the project by identity only.
"""
from __future__ import annotations

import json
import os
import signal
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from frreact_core.geochemistry.v250.runtime_checkpoint import RollingStore

from ..paths import RUNTIME_HOME
from .accepted_fields import package_database, register_accepted_fields, verified_package
from .catalog import Catalog
from .object_model import (Artifact, Checkpoint, FieldSet, Run, sha256_file,
                           stable_id, utc_now, VariableDescriptor)

ROOT = RUNTIME_HOME
ADAPTER = ROOT / "frreact_core" / "transport_runtime" / "adaptive.py"
DRIVER_DIR = ADAPTER.parent
RUNTIME_PARTS = (ROOT / "frreact_core", DRIVER_DIR,
                 ROOT / "var/runtime/native-build/v192rc3/phreeqcrm_runtime")
ALLOWED_WORKSPACE_ROOTS = (ROOT / "ctpro_projects" / "runtime",
                           ROOT / "research" / "_runtime", ROOT / "research" / "studies")
ACCEPTANCE_ROOT = ROOT / "research" / "_runtime" / "qt-acceptance"


def project_registration(project) -> dict:
    if project is None or not project["store_path"]:
        return {}
    path = Path(project["store_path"]) / "project.json"
    return json.loads(path.read_bytes()) if path.is_file() else {}


def current_package(structure: dict) -> Path:
    """Only expose an A0 package after the registered build has passed cold readback."""
    path = ROOT / structure["native_package"]
    try:
        build = json.loads((path.parent / "build-receipt.json").read_bytes())
        progress = json.loads((path.parent / "progress.json").read_bytes())
    except FileNotFoundError as exc:
        raise ValueError("当前 CT 分组的原生 A0 尚未就绪。") from exc
    if progress.get("state") != "cold-verified":
        raise ValueError("当前 CT 分组的原生 A0 尚未完成冷读回。")

    index = json.loads((path / "package.json").read_bytes())
    state = index["stages"][-1]
    readback_path = path.parent / "reopened-native.json"
    readback = json.loads(readback_path.read_bytes())
    label_hash = structure["label_sha256"]
    if (index["model"]["ct_mask_sha256"] != label_hash
            or build["labels_sha256"] != label_hash
            or build["package_head"] != state
            or progress["checkpoint"] != state["id"]
            or readback["checkpoint"] != state["id"]
            or readback["clock_s"] != state["clock_s"]
            or build["cold_readback_sha256"] != sha256_file(readback_path)):
        raise ValueError("当前 CT 分组与原生 A0 的分类或检查点校验不一致。")
    return path.resolve()


@dataclass
class NativeWindowSpec:
    project_id: str
    package: Path
    duration_s: float
    max_step_s: float
    run_id: str = ""
    stop_after_accepted: int = 1
    initial_step_s: float = 0.8
    min_step_s: float = 0.1
    acceptance_mode: str = "research_exploration"
    coupling_strategy: str = "strict_iterative"
    target_inlet_m3_s: float | None = None
    workspace: Path | None = None
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class NativeWindowRunner:
    """Submit, monitor, pause and resume one real native window."""

    def __init__(self, catalog: Catalog, *, python: str | None = None,
                 acceptance_root: Path | None = None):
        self.catalog = catalog
        self.python = python or str(ROOT / "var/runtime/analysis/venv/bin/python")
        self.acceptance_root = Path(acceptance_root or ACCEPTANCE_ROOT)
        self._process: subprocess.Popen | None = None
        self._run_id = ""

    # ------------------------------------------------------------------ helpers
    def environment(self) -> dict[str, str]:
        env = dict(os.environ)
        parts = [str(part) for part in RUNTIME_PARTS] + [str(ROOT)]
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(parts + ([existing] if existing else []))
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")
        env["FRREACT_NATIVE_WINDOW"] = "1"
        return env

    @staticmethod
    def probe_environment() -> dict[str, Any]:
        """Report the four environment layers separately (UI/analysis/geochem/MPI)."""
        import shutil
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 0
        geochem = False
        error = ""
        try:
            probe = subprocess.run(
                [str(ROOT / "var/runtime/analysis/venv/bin/python"), "-c",
                 "import phreeqcrm, mpi4py; print('ok')"],
                capture_output=True, text=True, timeout=60, cwd=str(ROOT),
                env=dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in RUNTIME_PARTS)))
            geochem = probe.returncode == 0
            error = (probe.stderr or "").strip().splitlines()[-1] if not geochem else ""
        except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001
            error = str(exc)
        return {
            "mpi_launcher": shutil.which("mpiexec") or "",
            "assigned_cores": cores,
            "native_ranks": 30,
            "geochemistry": geochem,
            "geochemistry_error": error,
            "adapter": str(ADAPTER) if ADAPTER.is_file() else "",
            "adapter_present": ADAPTER.is_file(),
            "ready": bool(shutil.which("mpiexec")) and cores >= 30 and geochem and ADAPTER.is_file(),
        }

    def validate(self, spec: NativeWindowSpec) -> list[str]:
        problems: list[str] = []
        package = Path(spec.package)
        if not (package / "package.json").is_file():
            problems.append(f"native package is missing: {package}")
        else:
            try:
                model = json.loads((package / "model.json").read_bytes())
                chemistry = model["config"]["chemistry"]
                if (not chemistry["mineral_order"]
                        or set(chemistry["equilibrium_phases"]) != set(chemistry["mineral_order"])
                        or chemistry.get("dissolve_only_phases") or chemistry.get("kinetic_phases")):
                    problems.append("原生包的模型矿相未全部参加双向平衡，请重新构建 A0。")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                problems.append(f"无法确认原生包的矿相策略：{exc}")
        if not ADAPTER.is_file():
            problems.append(f"native adapter is missing: {ADAPTER}")
        if spec.duration_s <= 0 or spec.max_step_s <= 0:
            problems.append("duration and maximum step must be positive")
        if not (spec.min_step_s <= spec.initial_step_s <= spec.max_step_s):
            problems.append("initial step must lie within the registered bounds")
        if spec.stop_after_accepted < 1:
            problems.append("stop-after-accepted must be at least one step")
        if spec.workspace is not None:
            workspace = Path(spec.workspace).resolve()
            if not any(workspace.is_relative_to(root) for root in ALLOWED_WORKSPACE_ROOTS):
                problems.append("workspace must live in a registered runtime location")
        if spec.project_id:
            project = self.catalog.get_project(spec.project_id)
            if project is None:
                problems.append(f"project is not registered: {spec.project_id}")
            else:
                try:
                    self._revision_id(spec)
                except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                    problems.append(str(exc))
        probe = NativeWindowRunner.probe_environment()
        if not probe["ready"]:
            problems.append("native environment is not ready: " + json.dumps(
                {k: probe[k] for k in ("mpi_launcher", "assigned_cores", "geochemistry_error")},
                ensure_ascii=False))
        return problems

    # ------------------------------------------------------------------ command
    def command(self, spec: NativeWindowSpec, workspace: Path) -> list[str]:
        command = [self.python, "-B", str(ADAPTER), "run",
                   str(Path(spec.package)), str(workspace),
                   "--duration-s", f"{spec.duration_s:.17g}",
                   "--max-step-s", f"{spec.max_step_s:.17g}",
                   "--initial-step-s", f"{spec.initial_step_s:.17g}",
                   "--min-step-s", f"{spec.min_step_s:.17g}",
                   "--acceptance-mode", spec.acceptance_mode,
                   "--coupling-strategy", spec.coupling_strategy,
                   "--stop-after-accepted", str(spec.stop_after_accepted)]
        if spec.target_inlet_m3_s is not None:
            command += ["--target-inlet-m3-s", f"{spec.target_inlet_m3_s:.17g}"]
        return command

    def _revision_id(self, spec: NativeWindowSpec) -> str:
        project_id = spec.project_id
        project = project_registration(self.catalog.get_project(project_id))
        structure = (project.get("storage") or {}).get("current_structure")
        if structure:
            if current_package(structure) != Path(spec.package).resolve():
                raise ValueError("所选原生包与当前 CT 灰度分组不一致，请使用当前分组的 A0 包。")
            rows = self.catalog.query(
                "SELECT r.id FROM model_revisions r JOIN models m ON m.id=r.model_id"
                " WHERE m.project_id=? AND r.id=?"
                " AND json_extract(r.spec_json, '$.ct_source.label_file_sha256')=?",
                (project_id, structure["revision"], structure["label_sha256"]))
            if not rows:
                raise ValueError("当前 CT 分组的模型版本与 Qt 项目登记不一致。")
            return str(rows[0]["id"])

        rows = self.catalog.query(
            "SELECT rv.id FROM model_revisions rv JOIN models m ON m.id=rv.model_id"
            " WHERE m.project_id=? ORDER BY rv.revision DESC LIMIT 1", (project_id,))
        return str(rows[0]["id"]) if rows else ""

    def _register_run(self, spec: NativeWindowSpec, workspace: Path) -> str:
        package = Path(spec.package)
        package_sha = sha256_file(package/"package.json")
        database_id, database_sha = package_database(package, json.loads((package/"package.json").read_bytes()))
        revision = self._revision_id(spec)
        sample = self.catalog.scalar("SELECT m.sample_id FROM models m JOIN model_revisions r ON r.model_id=m.id"
                                     " WHERE r.id=?", (revision,), "")
        existing = self.catalog.get_run(spec.run_id) if spec.run_id else None
        if existing is None:
            found = self.catalog.query("SELECT * FROM runs WHERE output_dir=? AND kind='native-window' ORDER BY created LIMIT 1",
                                       (str(workspace),))
            existing = found[0] if found else None
        if existing:
            earlier = json.loads(existing["params_json"] or "{}")
            if (Path(existing["output_dir"]).resolve() != workspace.resolve() or
                    (earlier.get("package_sha256") and earlier["package_sha256"] != package_sha) or
                    (spec.run_id and existing["id"] != spec.run_id)):
                raise ValueError("恢复窗口与已登记的运行身份或冻结包不匹配")
            self.catalog.execute("UPDATE runs SET database_id=?,database_sha256=? WHERE id=?",
                                 (database_id,database_sha,existing["id"]))
            return str(existing["id"])
        project = spec.project_id or self.catalog.temporary_project()
        run_id = spec.run_id or stable_id("run", project, str(workspace), utc_now())
        run = Run(
            id=run_id, name=run_id,
            title=spec.title or f"原生窗口 · {spec.project_id} · {spec.duration_s:g} s",
            project_id=project, model_revision_id=revision, sample_id=sample,
            database_id=database_id, database_sha256=database_sha,
            kind="native-window", status="QUEUED", source="desktop",
            solver="FRReact native adaptive (SNIA/strict)",
            software_version="frreact-desktop/native-window",
            grid="native-25", output_dir=str(workspace),
            manifest_path=str(workspace / "adaptive-plan.json"),
            params={"package": str(spec.package),
                    "package_sha256": package_sha,
                    "duration_s": spec.duration_s, "max_step_s": spec.max_step_s,
                    "initial_step_s": spec.initial_step_s, "min_step_s": spec.min_step_s,
                    "acceptance_mode": spec.acceptance_mode,
                    "coupling_strategy": spec.coupling_strategy,
                    "target_inlet_m3_s": spec.target_inlet_m3_s,
                    "stop_after_accepted": spec.stop_after_accepted},
            meta=dict(spec.meta, acceptance=True,
                      note="Qt 提交的隔离原生验收窗口；不进入正式科研队列"),
        )
        self.catalog.upsert_run(run)
        self.catalog.upsert_run_stage(run_id, 0, {"name": "acceptance-window",
            "fluid": "package-origin", "duration_s": spec.duration_s,
            "accepted_s": 0.0})
        return run_id

    # ------------------------------------------------------------------- submit
    def submit(self, spec: NativeWindowSpec, *, detach: bool = False,
               publish: bool = False) -> dict[str, Any]:
        problems = self.validate(spec)
        if problems:
            return {"ok": False, "problems": problems}
        workspace = Path(spec.workspace or self.acceptance_root /
                         (spec.run_id or f"a0-window-{int(time.time())}")).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        spec.workspace = workspace
        run_id = self._register_run(spec, workspace)
        self._run_id = run_id
        command = self.command(spec, workspace)
        log_path = workspace / "desktop-submit.log"
        log = log_path.open("ab")
        try:
            process = subprocess.Popen(
                command, cwd=str(ROOT), env=self.environment(),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            log.close()
        self._process = process
        self._update(run_id, status="RUNNING", started=True,
                     extra={"pid": process.pid, "workspace": str(workspace),
                            "command": command})
        (workspace / "desktop-launch.json").write_text(json.dumps({
            "schema": "frreact.desktop-native-window/1", "run_id": run_id,
            "project_id": spec.project_id, "package": str(spec.package),
            "workspace": str(workspace), "command": command,
            "pid": process.pid, "created": utc_now(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        if detach:
            return {"ok": True, "run_id": run_id, "pid": process.pid,
                    "workspace": str(workspace), "detached": True}
        result = self.wait(process, workspace, spec)
        result.update(run_id=run_id, workspace=str(workspace), command=command)
        if publish and result.get("ok"):
            result["publish"] = self.publish(workspace, run_id=run_id)
        return result

    def wait(self, process: subprocess.Popen, workspace: Path,
             spec: NativeWindowSpec, *, timeout: float | None = None) -> dict[str, Any]:
        started = time.monotonic()
        last_state = ""
        while process.poll() is None:
            if timeout is not None and time.monotonic() - started > timeout:
                self.pause()
                return {"ok": False, "problems": ["native window exceeded its timeout"]}
            state = self.read_progress(workspace)
            if state.get("state") != last_state:
                last_state = state.get("state", "")
                self._update(self._run_id, status=self._catalog_status(last_state),
                             accepted_s=state.get("accepted_clock_s"), extra={"progress": state})
            time.sleep(2.0)
        state = self.read_progress(workspace)
        log_tail = ""
        log_path = workspace / "desktop-submit.log"
        if log_path.is_file():
            log_tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-20:])
        ok = process.returncode == 0 and state.get("state") in ("paused_at_checkpoint", "completed")
        self._update(self._run_id,
                     status="PAUSED" if state.get("state") == "paused_at_checkpoint"
                     else ("COMPLETED" if ok else "FAILED"),
                     accepted_s=state.get("accepted_clock_s"), finished=True,
                     extra={"progress": state, "returncode": process.returncode,
                            "log_tail": log_tail})
        return {"ok": ok, "returncode": process.returncode, "progress": state,
                "accepted_s": state.get("accepted_clock_s"), "log_tail": log_tail}

    # ------------------------------------------------------------------ control
    def pause(self) -> dict[str, Any]:
        if self._process is None or self._process.poll() is not None:
            return {"ok": False, "problems": ["no native window is running"]}
        os.killpg(self._process.pid, signal.SIGINT)
        try:
            self._process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(self._process.pid, signal.SIGTERM)
            self._process.wait(timeout=60)
        state = self.read_progress(self._process_workspace())
        self._update(self._run_id, status="PAUSED",
                     accepted_s=state.get("accepted_clock_s"))
        return {"ok": True, "progress": state}

    def _process_workspace(self) -> Path:
        row = self.catalog.get_run(self._run_id) if self._run_id else None
        return Path(row["output_dir"]) if row else Path("")

    def resume(self, spec: NativeWindowSpec) -> dict[str, Any]:
        """Relaunch the same registered plan; the engine continues from its native head."""
        return self.submit(spec)

    # ---------------------------------------------------------------- read/write
    @staticmethod
    def read_progress(workspace: Path) -> dict[str, Any]:
        path = Path(workspace) / "progress.json"
        if not path.is_file():
            return {"state": "starting"}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"state": "starting"}

    def read_summary(self, workspace: Path) -> dict[str, Any]:
        workspace = Path(workspace)
        steps = []
        ledger = workspace / "steps.jsonl"
        if ledger.is_file():
            for line in ledger.read_text(errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("event") == "accepted":
                    steps.append({"clock_s": row.get("clock_s"), "dt_s": row.get("dt_s"),
                                  "stage": row.get("stage")})
        head = ""
        heads = workspace / "checkpoints" / "HEAD.json"
        if heads.is_file():
            try:
                payload = json.loads(heads.read_text(encoding="utf-8"))
                head = payload[0]["id"] if isinstance(payload, list) and payload else ""
            except (OSError, ValueError):
                head = ""
        return {"progress": self.read_progress(workspace),
                "accepted_steps": len(steps), "last_steps": steps[-5:],
                "checkpoint": head, "workspace": str(workspace)}

    # ---------------------------------------------------------------- publish
    #: native array -> (label, unit, domain) used by the results browser
    EXPORT_LABELS = {
        "applied_porosity_total": ("总孔隙率", "1", "porosity"),
        "applied_porosity_modeled_through_connected": ("连通可反应孔隙率", "1", "porosity"),
        "applied_through_connected_cell": ("连通可反应标记", "1", "mask"),
        "applied_pore_pressure_Pa": ("孔隙压力", "Pa", "hydraulic"),
        "applied_qx": ("达西流量 qx", "m3/s", "hydraulic"),
        "applied_qy": ("达西流量 qy", "m3/s", "hydraulic"),
        "applied_qz": ("达西流量 qz", "m3/s", "hydraulic"),
        "applied_conductance_qx_m3_s_Pa": ("导流系数 qx", "m3/(s·Pa)", "hydraulic"),
        "applied_conductance_qy_m3_s_Pa": ("导流系数 qy", "m3/(s·Pa)", "hydraulic"),
        "applied_conductance_qz_m3_s_Pa": ("导流系数 qz", "m3/(s·Pa)", "hydraulic"),
        "class_pore_change_m3": ("矿相孔容变化", "m3", "pore"),
        "class_pore_loss_precipitation_m3": ("沉淀孔容损失", "m3", "pore"),
        "class_pore_gain_dissolution_m3": ("溶解孔容增加", "m3", "pore"),
        "class_K_change_m2": ("渗透率变化", "m2", "hydraulic"),
        "class_precipitated_mol": ("矿物沉淀量", "mol", "mineral"),
        "class_dissolved_mol": ("矿物溶解量", "mol", "mineral"),
        "applied_wetted_interface_area_m2": ("润湿界面面积", "m2", "interface"),
    }
    METADATA_ARRAYS = {"axis_order", "shape_zyx", "origin_xyz_m", "low_corner_xyz_m",
                       "spacing_xyz_m", "direction_xyz", "class_ids", "mineral_names",
                       "component_names"}

    def publish(self, workspace: str | Path, *, run_id: str = "",
                destination: str | Path | None = None) -> dict[str, Any]:
        """Publish a finished native window as a catalog field set for analysis."""
        import numpy as np

        workspace = Path(workspace).resolve()
        run = None
        if run_id:
            run = self.catalog.get_run(run_id)
        if run is None:
            rows = self.catalog.query("SELECT * FROM runs WHERE output_dir=?", (str(workspace),))
            run = rows[0] if rows else None
        if run and Path(run["output_dir"]).resolve() != workspace:
            return {"ok": False, "error": "运行与指定的结果目录不匹配"}
        target = Path(destination) if destination else workspace.parent / f"{workspace.name}-export"
        if target.exists():
            target = workspace.parent / f"{workspace.name}-export-{int(time.time())}"
        if not (workspace/"adaptive-plan.json").is_file() or not (workspace/"checkpoints/HEAD.json").is_file():
            return {"ok": False, "error": "该窗口尚无可发布的已接受原生提交"}
        plan = json.loads((workspace/"adaptive-plan.json").read_bytes())
        registered = Path(plan["package"])
        if not registered.is_absolute():
            for base in (workspace,workspace.parent):
                candidate = base/registered
                if (candidate/"package.json").is_file() and sha256_file(candidate/"package.json") == plan["package_sha256"]:
                    plan = dict(plan,package=str(candidate))
                    break
        package = verified_package(plan)
        head_dir = workspace/"checkpoints"
        refs = json.loads((head_dir/"HEAD.json").read_bytes())
        ref = refs[0]
        checkpoint = RollingStore(head_dir)._open(ref)
        elapsed = checkpoint.manifest["clock_s"]
        backend = checkpoint.manifest["metadata"].get("checks",{}).get("adaptive",{}).get("effective_backend")
        if run is None:
            launch_path = workspace/"desktop-launch.json"
            launch = json.loads(launch_path.read_bytes()) if launch_path.is_file() else {}
            owner = str(launch.get("project_id") or "")
            if not self.catalog.get_project(owner):
                owner = self.catalog.temporary_project()
            run_id = stable_id("run", "imported-native-window", str(workspace))
            self.catalog.upsert_run(Run(id=run_id, name=workspace.name, title=workspace.name,
                project_id=owner, source="imported", kind="native-window",
                status=self._catalog_status(self.read_progress(workspace).get("state", "")),
                solver=backend or "",output_dir=str(workspace), manifest_path=str(workspace/"adaptive-plan.json"),
                accepted_s=elapsed, database_id=package["database_id"], database_sha256=package["database_sha256"]))
        else:
            run_id = str(run["id"])
            self.catalog.execute("UPDATE runs SET database_id=?,database_sha256=?,"
                " accepted_s=CASE WHEN accepted_s IS NULL OR accepted_s<? THEN ? ELSE accepted_s END WHERE id=?",
                (package["database_id"],package["database_sha256"],elapsed,elapsed,run_id))
        accepted_id = register_accepted_fields(self.catalog,run_id,plan,package,head_dir,ref,elapsed)
        if backend == "PETSc":
            return self._publish_petsc_checkpoint(accepted_id, ref, elapsed, target if destination else None, head_dir)
        command = [self.python, "-B", str(ADAPTER), "export", str(workspace), str(target)]
        completed = subprocess.run(command, cwd=str(ROOT), env=self.environment(),
                                   capture_output=True, text=True, timeout=1800)
        if completed.returncode != 0:
            return {"ok": False, "error": (completed.stderr or completed.stdout)[-2000:]}
        result = json.loads((target / "result.json").read_text(encoding="utf-8"))
        fields = target / "fields.npz"
        if not fields.is_file():
            return {"ok": False, "error": f"export did not produce {fields}"}
        with np.load(fields, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        shape = tuple(int(v) for v in arrays.get("shape_zyx", result.get("grid_shape_zyx", ())))
        origin = tuple(float(v) for v in np.ravel(arrays.get("origin_xyz_m", (0.0, 0.0, 0.0)))) or None
        spacing = tuple(float(v) for v in np.ravel(arrays.get("spacing_xyz_m", (0.0, 0.0, 0.0)))) or None
        interval = result.get("interval_s") or [None, None]
        field_id = stable_id("fld", run_id or str(workspace), str(target))
        key = self._field_key(str(target))
        field_set = FieldSet(
            id=field_id, run_id=run_id, name=key,
            title=f"原生接受步结果 · {interval[1]:g} s" if interval[1] is not None else "原生接受步结果",
            path=str(fields), format="npz", stage="native-window",
            time_s=float(interval[1]) if interval[1] is not None else None,
            shape=shape or None, origin=origin if origin and any(origin) else None,
            spacing=spacing if spacing and any(spacing) else None,
            variables=sorted(name for name in arrays if name not in self.METADATA_ARRAYS),
            meta={"axis_order": str(arrays.get("axis_order", "ZYX")),
                  "direction": [float(v) for v in np.ravel(arrays.get("direction_xyz", (0, 0, 1)))][:3],
                  "sha256": sha256_file(fields),
                  "schema": result.get("schema", ""),
                  "interval_s": interval,
                  "checkpoints": result.get("checkpoints", []),
                  "source_workspace": str(workspace)})
        with self.catalog.transaction():
            self.catalog.upsert_field_set(field_set)
            for name in field_set.variables:
                label, unit, domain = self.EXPORT_LABELS.get(
                    name, (name, "", "native"))
                array = arrays[name]
                self.catalog.upsert_variable(VariableDescriptor(
                    key=name, label=label, unit=unit, domain=domain,
                    dtype=str(array.dtype), shape=tuple(array.shape), native=True,
                    field_set_id=field_id, source=f"{fields}::{name}"), run_id=run_id)
            self.catalog.upsert_artifact(Artifact(
                id=stable_id("art", run_id or field_id, str(target / "result.json")),
                run_id=run_id, name="result.json", title="原生接受步结果清单",
                path=str(target / "result.json"), role="native",
                size_bytes=(target / "result.json").stat().st_size))
        return {"ok": True, "field_set_id": field_id, "path": str(fields),
                "variables": len(field_set.variables), "destination": str(target),
                "sha256": field_set.meta["sha256"], "time_s": field_set.time_s}

    def _publish_petsc_checkpoint(self, accepted_id, ref, elapsed, target, head_dir):
        # A PETSc state carries its own pressures and inventories. Publish that
        # signed state directly, including the coordinate and component descriptors.
        field = self.catalog.get_field_set(accepted_id)
        meta = json.loads(field["meta_json"])
        result = dict(schema="frreact.accepted-checkpoint-fields/1",backend="PETSc",
            accepted_s=elapsed,checkpoint=ref,fields_sha256=meta["sha256"],field=meta,
            shape_xyz=json.loads(field["shape_json"]),origin_xyz_m=json.loads(field["origin_json"]),
            spacing_xyz_m=json.loads(field["spacing_json"]))
        exported = Path(field["path"])
        if target is not None:
            if target.resolve().is_relative_to(head_dir.resolve()):
                raise ValueError("空间结果需保存至原生检查点目录之外")
            target.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as temp:
                stage = Path(temp)/"result"
                stage.mkdir()
                shutil.copyfile(exported,stage/"fields.npz")
                (stage/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
                stage.rename(target)
            exported=target/"fields.npz"
        return dict(ok=True,field_set_id=accepted_id,path=str(exported),variables=len(meta["npz_views"]),
                    destination=str(exported.parent),sha256=meta["sha256"],time_s=elapsed,checkpoint=ref["id"])

    @staticmethod
    def _field_key(path: str) -> str:
        from pathlib import Path as _Path
        return _Path(path).parent.name if _Path(path).name == "fields.npz" else _Path(path).name

    @staticmethod
    def _catalog_status(state: str) -> str:
        return {"accepted": "RUNNING", "paused_at_checkpoint": "PAUSED",
                "completed": "COMPLETED"}.get(state, "RUNNING")

    def _update(self, run_id: str, *, status: str, accepted_s: float | None = None,
                started: bool = False, finished: bool = False,
                extra: dict[str, Any] | None = None) -> None:
        if not run_id:
            return
        row = self.catalog.get_run(run_id)
        if not row:
            return
        meta = json.loads(row["meta_json"] or "{}")
        meta.update(extra or {})
        params = json.loads(row["params_json"] or "{}")
        run = Run(
            id=row["id"], name=row["name"], title=row["title"] or "",
            project_id=row["project_id"] or "", sample_id=row["sample_id"] or "",
            model_revision_id=row["model_revision_id"] or "",
            scenario_id=row["scenario_id"] or "", experiment_id=row["experiment_id"] or "",
            kind=row["kind"] or "native-window", status=status,
            purpose=row["purpose"] or "", solver=row["solver"] or "",
            software_version=row["software_version"] or "",
            database_id=row["database_id"] or "", database_sha256=row["database_sha256"] or "",
            grid=row["grid"] or "", output_dir=row["output_dir"] or "",
            source=row["source"] or "desktop", identity_hash=row["identity_hash"] or "",
            parent_run_id=row["parent_run_id"] or "",
            parent_checkpoint=row["parent_checkpoint"] or "",
            accepted_s=accepted_s if accepted_s is not None else row["accepted_s"],
            error=row["error"] or "",
            started_at=utc_now() if started else (row["started_at"] or ""),
            finished_at=utc_now() if finished else (row["finished_at"] or ""),
            manifest_path=row["manifest_path"] or "",
            params=params, meta=meta)
        self.catalog.upsert_run(run)
        if "progress" in meta:
            checkpoint = self.read_summary(Path(run.output_dir)).get("checkpoint", "")
            progress = meta["progress"]
            if checkpoint:
                self.catalog.upsert_checkpoint(Checkpoint(
                    id=stable_id("ckpt", run_id, checkpoint), run_id=run_id,
                    name=checkpoint, title=f"原生头 {checkpoint[:12]}",
                    path=str(Path(run.output_dir) / "checkpoints"),
                    time_s=progress.get("accepted_clock_s"), kind="native"))


def _parse_spec(args) -> NativeWindowSpec:
    return NativeWindowSpec(
        project_id=args.project, package=Path(args.package),
        duration_s=args.duration_s, max_step_s=args.max_step_s,
        run_id=args.run_id or "", stop_after_accepted=args.stop_after_accepted,
        initial_step_s=args.initial_step_s, min_step_s=args.min_step_s,
        acceptance_mode=args.acceptance_mode, coupling_strategy=args.coupling_strategy,
        target_inlet_m3_s=args.target_inlet, workspace=Path(args.workspace) if args.workspace else None,
        title=args.title or "")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="report the four runtime environment layers")
    run = sub.add_parser("run", help="submit one native window and wait for its result")
    run.add_argument("--project", required=True)
    run.add_argument("--package", required=True)
    run.add_argument("--workspace")
    run.add_argument("--run-id", default="")
    run.add_argument("--title", default="")
    run.add_argument("--duration-s", type=float, required=True)
    run.add_argument("--max-step-s", type=float, required=True)
    run.add_argument("--min-step-s", type=float, default=0.1)
    run.add_argument("--initial-step-s", type=float, default=0.8)
    run.add_argument("--stop-after-accepted", type=int, default=1)
    run.add_argument("--acceptance-mode", default="research_exploration",
                     choices=("research_exploration", "precision_verification"))
    run.add_argument("--coupling-strategy", default="strict_iterative",
                     choices=("strict_iterative", "sequential_snia"))
    run.add_argument("--target-inlet", type=float)
    run.add_argument("--timeout", type=float, default=1800)
    status = sub.add_parser("status", help="read the accepted ledger of a workspace")
    status.add_argument("workspace")
    publish = sub.add_parser("publish", help="export a finished window as a catalog field set")
    publish.add_argument("workspace")
    publish.add_argument("--run-id", default="")
    publish.add_argument("--destination")
    arguments = parser.parse_args(argv)
    if arguments.command == "probe":
        print(json.dumps(NativeWindowRunner.probe_environment(), ensure_ascii=False, indent=2))
        return 0
    catalog = Catalog(str(ROOT / "var/catalog/frreact_catalog.sqlite"))
    runner = NativeWindowRunner(catalog)
    if arguments.command == "status":
        print(json.dumps(runner.read_summary(Path(arguments.workspace)),
                         ensure_ascii=False, indent=2))
        return 0
    if arguments.command == "publish":
        result = runner.publish(Path(arguments.workspace), run_id=arguments.run_id,
                                destination=arguments.destination)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("ok") else 1
    spec = _parse_spec(arguments)
    result = runner.submit(spec)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

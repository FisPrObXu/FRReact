"""Compute governance: identity, preflight, reuse, budget, permissions, states.

This is the module that prevents the failure mode the research group actually
suffered from: expensive calculations being started again because a result was
hard to find.  Every formal run must pass through :class:`ComputeService`.

Design rules
------------
* **One scientific identity.**  A canonical hash over model revision, database
  SHA-256, scenario, grid, boundary, temperature history, stages, solver and
  parent checkpoint decides whether a computation already exists.
* **Reuse before compute.**  If a COMPLETED run has the same identity, a new
  submission is refused with the existing run offered instead.
* **No silent overwrite.**  A changed database, boundary or physical parameter
  produces a new identity and therefore a new run record; history is immutable.
* **Budget awareness.**  The day-shift campaign may be running; the service
  detects it and refuses to schedule more work than the declared budget.
* **Explicit execution.**  Only synthetic runs execute inside the desktop.
  Reviewed CT experiments may be handed to the external production service
  with explicit confirmation. Imported runs keep their source records.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import Catalog
from .object_model import (
    Run, RunKind, RunStatus, can_transition, run_identity_payload, scientific_hash,
    stable_id, utc_now,
)

DEFAULT_SOLVER = "PhreeqcRM + native G1 transport"
DEFAULT_SOFTWARE = "FRReact desktop preview"


@dataclass
class RunRequest:
    project_id: str = ""
    model_revision_id: str = ""
    scenario_id: str = ""
    experiment_id: str = ""
    sample_id: str = ""
    database_id: str = ""
    purpose: str = ""
    title: str = ""
    kind: str = RunKind.PRODUCTION.value
    grid: int = 25
    boundary: dict[str, Any] = field(default_factory=lambda: {
        "inlet": "x-", "outlet": "x+", "mode": "discharge"})
    temperature_C: float | None = None
    stages: list[dict[str, Any]] = field(default_factory=list)
    fluid_sequence: list[str] = field(default_factory=list)
    solver: str = DEFAULT_SOLVER
    software_version: str = DEFAULT_SOFTWARE
    parent_run_id: str = ""
    parent_checkpoint: str = ""
    physics: dict[str, Any] = field(default_factory=dict)
    requested_cores: int = 1
    requested_memory_gb: float | None = None  # legacy requests only
    spec: dict[str, Any] = field(default_factory=dict)
    mpi_ranks: int | None = None
    component_groups: int = 1

    def resources(self):
        resources = dict(mpi_ranks=self.mpi_ranks, requested_cores=self.requested_cores,
                         component_groups=self.component_groups)
        if self.requested_memory_gb is not None:
            resources["requested_memory_gb"] = self.requested_memory_gb
        return resources

    def as_identity_payload(self, revision_hash: str, database_sha: str) -> dict[str, Any]:
        return run_identity_payload(
            model_revision_hash=revision_hash,
            database_sha256=database_sha,
            scenario_spec=self.spec or {"scenario_id": self.scenario_id},
            grid=str(self.grid),
            boundary=self.boundary,
            temperature=self.temperature_C,
            stages=self.stages or [s for s in self.fluid_sequence],
            solver=self.solver,
            software_version=self.software_version,
            parent_checkpoint=self.parent_checkpoint,
            physics=self.physics,
        )


@dataclass
class Check:
    key: str
    label: str
    status: str           # ok | warn | fail
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status != "fail"


@dataclass
class PreflightReport:
    identity_hash: str
    checks: list[Check] = field(default_factory=list)
    reusable_run_id: str = ""
    reuse_label: str = ""
    estimated_seconds: float | None = None
    estimated_cores: int = 1
    dependency_parents: list[str] = field(default_factory=list)
    approved: bool = False
    duplicate: bool = False
    blocked_reason: str = ""

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.status == "warn"]


@dataclass
class SubmissionResult:
    accepted: bool
    run_id: str = ""
    identity_hash: str = ""
    reason: str = ""
    reusable_run_id: str = ""
    preflight: PreflightReport | None = None


@dataclass
class Budget:
    cores_total: int
    cores_available: int
    memory_total_gb: float
    memory_available_gb: float
    load_1m: float
    campaign_active: bool = False
    campaign_note: str = ""
    reserved_cores: int = 0
    reserved_memory_gb: float = 0.0

    @property
    def available_for_mpi(self):
        return min(self.cores_available, max(0, self.cores_total - self.reserved_cores))


def read_campaign_queue(path: Path) -> dict:
    """Read either a desktop campaign or the native twelve-history queue."""
    queue = json.loads(path.read_bytes())
    if "cases" not in queue or "active" not in queue:
        return queue
    from frreact_core.locations import coordinator_dir, study_root
    if queue.get("policy")=="run_to_target":
        from frreact_core.completion_status import snapshot
        state=snapshot()
        if state and Path(state["queue_path"]).resolve()==path.resolve():
            key=state["active"] or state["shared_fault"]
            job=state["queue"].get(key)
            return dict(queue,branch=key or "",state=job["state"] if job else state["state"],
                accepted_s={key:job["accepted_clock_s"]} if job else {},configured_ranks=state["configured_ranks"],
                current_task=job,running_tasks=state["running_tasks"])
        return queue
    if queue.get("role")=="petsc_production":
        from frreact_core.petsc_study import production_snapshot
        snapshot=production_snapshot()
        if snapshot is None or Path(snapshot["queue_path"]).resolve()!=path.resolve():
            return queue
        active=next((row for row in snapshot["jobs"] if row["id"]==snapshot["active"]),None)
        if active:
            head=active["recovery_head"] or {"id":active["a0"]}
            return dict(queue,state=active["state"],branch=active["id"],accepted_s={active["id"]:active["accepted_clock_s"]},
                        configured_ranks=snapshot["configured_ranks"],last_checkpoint=head["id"])
        states=set(snapshot["counts"])
        state="SUPERSEDED" if "SUPERSEDED" in states else "COMPLETED" if states=={"COMPLETED"} else "PAUSED" if (path.parent/"pause-after-commit").exists() else "IDLE"
        return dict(queue,state=state,configured_ranks=0)
    study = study_root()
    if path.resolve() != coordinator_dir(study)/"queue.json":
        return queue
    from .native_history import branch_progress, read_json
    active = queue["active"]
    if not active:
        states = {job['state'] for job in queue['cases'].values()}
        state = "COMPLETED" if states == {"COMPLETED"} else "FROZEN" if "FROZEN" in states else "IDLE"
        return dict(queue, state=state, configured_ranks=0)
    job = queue["cases"][active]
    sample, branch = active.split("/")
    run = study/sample/branch
    campaign = read_json(run.parent/"campaign.json")
    live = branch_progress(run, campaign, job["state"]=="RUNNING")
    configured = read_json(study/"study.json")["MPI_ranks"]
    return dict(queue, state=job["state"], branch=active,
                last_checkpoint=live["recovery_head"]["id"],
                accepted_s={active:live["accepted_clock_s"]}, configured_ranks=configured)


class ResourceProbe:
    """Resource and production-campaign probe (read-only)."""

    def __init__(self, campaign_paths: list[Path] | None = None):
        from .. import paths

        self.campaign_paths = campaign_paths if campaign_paths is not None else paths.campaign_roots()

    def budget(self) -> Budget:
        cores = os.cpu_count() or 1
        memory_total = memory_available = load = 0.0
        if os.name == "nt":
            try:
                import psutil
                ram = psutil.virtual_memory()
                memory_total, memory_available = ram.total / 2**30, ram.available / 2**30
                load = psutil.getloadavg()[0]
            except (ImportError, OSError):
                pass
        else:
            try:
                load = float(Path("/proc/loadavg").read_text().split()[0])
            except (OSError, ValueError, IndexError):
                pass
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemTotal:"):
                        memory_total = float(line.split()[1]) / 1024 / 1024
                    elif line.startswith("MemAvailable:"):
                        memory_available = float(line.split()[1]) / 1024 / 1024
            except OSError:
                pass
        cores_available = max(0, int(cores - round(load)))
        campaign_active = False
        note = ""
        reserved_cores = 0
        reserved_memory = 0.0
        for root in self.campaign_paths:
            if not root:
                continue
            try:
                for queue_path in root.glob("*/queue.json"):
                    try:
                        queue = read_campaign_queue(queue_path)
                    except (OSError, ValueError):
                        continue
                    if str(queue.get("state", "")).upper() in ("RUNNING", "QUEUED", "PAUSED"):
                        campaign_active = True
                        sample = queue.get("sample") or {}
                        ranks = queue.get("configured_ranks", len(sample.get("mpi_ranks") or []))
                        reserved_cores = max(reserved_cores, ranks)
                        reserved_memory = max(reserved_memory,
                                              float(sample.get("rss_sum_bytes") or 0) / 2**30)
                        note = f"{queue_path.parent.name} ({queue.get('state')}, {ranks} MPI ranks)"
            except OSError:
                continue
        return Budget(
            cores_total=cores, cores_available=cores_available,
            memory_total_gb=memory_total, memory_available_gb=memory_available,
            load_1m=load, campaign_active=campaign_active, campaign_note=note,
            reserved_cores=reserved_cores, reserved_memory_gb=reserved_memory,
        )


class ComputeService:
    def __init__(self, catalog: Catalog, probe: ResourceProbe | None = None):
        self.catalog = catalog
        self.probe = probe or ResourceProbe()
        from .. import paths
        self.request_dir = paths.VAR_DIR / "requests"
        self.request_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ identity
    def revision(self, revision_id: str) -> dict[str, Any] | None:
        rows = self.catalog.query("SELECT * FROM model_revisions WHERE id=?", (revision_id,))
        if not rows:
            return None
        row = dict(rows[0])
        from .ct_archive import current_ct_spec
        row["spec"] = current_ct_spec(self.catalog, json.loads(row.get("spec_json") or "{}"))
        return row

    def database(self, database_id: str) -> dict[str, Any] | None:
        rows = self.catalog.query("SELECT * FROM databases WHERE id=?", (database_id,))
        if not rows:
            return None
        row = dict(rows[0])
        for key in ("elements", "minerals", "species"):
            row[key] = json.loads(row.get(f"{key}_json") or "[]")
        return row

    def identity(self, request: RunRequest) -> tuple[str, str, str]:
        revision = self.revision(request.model_revision_id) or {}
        database = self.database(request.database_id) or {}
        payload = request.as_identity_payload(
            str(revision.get("content_hash") or ""),
            str(database.get("sha256") or ""),
        )
        return scientific_hash(payload), str(revision.get("content_hash") or ""), str(
            database.get("sha256") or "")

    # ----------------------------------------------------------------- preflight
    def preflight(self, request: RunRequest) -> PreflightReport:
        identity, revision_hash, database_sha = self.identity(request)
        report = PreflightReport(identity_hash=identity)
        checks = report.checks

        revision = self.revision(request.model_revision_id)
        project = self.catalog.get_project(request.project_id)
        model_project = (self.catalog.scalar("SELECT project_id FROM models WHERE id=?",
                                             (revision["model_id"],)) if revision else None)
        if revision:
            if model_project != request.project_id:
                checks.append(Check("model", "模型版本", "fail", "模型版本不属于所选项目"))
            else:
                checks.append(Check("model", "模型版本", "ok", f"{revision.get('name')} · r{revision.get('revision')}"))
        else:
            checks.append(Check("model", "模型版本", "fail", "所选模型版本不存在"))

        spec = (revision or {}).get("spec") or {}
        from .chemistry import PHREEQC, engine
        try:
            if engine(spec) != engine(spec | request.spec):
                raise ValueError("切换引擎必须另存模型版本")
            if engine(spec) != PHREEQC:
                from . import gem_queue
                if not spec.get("gem_ct") or request.solver != gem_queue.SOLVER:
                    raise ValueError("请在实验设计器绑定 GEMS3K 原生体系与 CT 工单")
                if request.parent_checkpoint or request.parent_run_id or request.database_id or request.grid!=25:
                    raise ValueError("GEMS3K 须从本修订独立 A0 出发")
                if request.spec and request.spec!=spec or request.stages and request.stages!=spec["stages"]:
                    raise ValueError("请先保存新的模型修订")
                doc = gem_queue.prepare(self.catalog,request.model_revision_id,request.purpose or "history")
                report.identity_hash = gem_queue.fingerprint(doc)
                report.reusable_run_id = gem_queue.existing_run(self.catalog,doc)
                report.duplicate = bool(report.reusable_run_id)
                report.estimated_cores = 30
                report.approved = not report.failures and not report.duplicate
                checks.append(Check("chemistry_engine","化学引擎","ok",gem_queue.SOLVER))
                return report
        except ValueError as exc:
            checks.append(Check("chemistry_engine", "化学引擎", "fail", str(exc)))
            return report
        if project and project["kind"] == "research" and spec.get("authoring_mode") == "ct-conditioned":
            from .model_inputs import review_model_inputs

            from .ct_archive import current_ct_spec
            actual = current_ct_spec(self.catalog, spec | request.spec)
            if actual.get("ct_source") != spec.get("ct_source"):
                checks.append(Check("ct_source", "CT 数据与模型身份", "fail", "实验方案的 CT 来源与所选模型版本不符"))
            for item in review_model_inputs(actual):
                checks.append(Check(item.key, "新样品物理模型", "fail", item.message))
            ct = actual.get("ct_source") or {}
            if request.sample_id and ct.get("sample_id") != request.sample_id:
                checks.append(Check("sample", "样品", "fail", "样品与 CT 绑定不一致"))
            from .experiment_queue import spatial_experiment
            if spatial_experiment(actual) and not report.failures:
                from zipfile import BadZipFile
                from ..tools.ct_experiment import preflight_capacity
                try:
                    field = self.catalog.get_field_set(ct["field_set_id"])
                    if not field:
                        raise ValueError("缺少绑定的 CT 标签场")
                    message = preflight_capacity(actual, json.loads(field["meta_json"]))
                except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile) as exc:
                    checks.append(Check("ct_capacity", "逐格共享孔容", "fail", str(exc)))
                else:
                    checks.append(Check("ct_capacity", "逐格共享孔容", "ok", message))
            if "solutions" in actual:
                from copy import deepcopy
                from .authoring import derive
                resolved = deepcopy(actual)
                derive(resolved)
                if (any(actual.get(k) != resolved.get(k) for k in
                        ("minerals", "class_inventory_mol", "porosity", "pore_volume_m3"))
                        or request.stages != actual.get("stages")
                        or request.database_id != actual.get("database_id")
                        or request.boundary != actual.get("boundary")
                        or request.grid != actual.get("grid", {}).get("nx")):
                    checks.append(Check("resolved", "实验输入", "fail", "库存、边界、网格、配方或数据库与方案不一致"))
        from .authoring import phase_names
        minerals = phase_names(spec | request.spec)
        stages = request.stages or spec.get("stages") or []
        if minerals and all(minerals):
            checks.append(Check("completeness", "模型完整性", "ok",
                                f"{len(minerals)} 个矿物相，{len(stages)} 个流体阶段"))
        elif not minerals and spec.get("authoring_mode") != "ct-conditioned":
            checks.append(Check("completeness", "模型完整性", "warn",
                                "模型未列出矿物相（导入模型），沿用历史配置"))
        if not stages:
            checks.append(Check("stages", "流体历史", "fail", "未定义任何流体阶段"))
        else:
            checks.append(Check("stages", "流体历史", "ok",
                                " → ".join(str(s.get("fluid", "?")) for s in stages)))

        from .databases import requires_ht_adapter
        database = self.database(request.database_id)
        if not database:
            checks.append(Check("database", "热力学数据库", "fail", "未选择或未登记数据库"))
        elif requires_ht_adapter(request.database_id):
            checks.append(Check("database", "热力学数据库", "fail",
                                "请在数据库管理器的连续温压库中生成高温输入"))
        else:
            checks.append(Check("database", "热力学数据库", "ok",
                                f"{database.get('name')} · SHA-256 {str(database.get('sha256'))[:12]}…"))
            from .databases import compatibility_for

            compat = compatibility_for(database, minerals)
            if compat.missing:
                checks.append(Check("db_compat", "数据库相容性", "fail",
                                    "数据库缺少矿物相：" + "、".join(compat.missing[:8])))
            elif compat.substituted:
                checks.append(Check("db_compat", "数据库相容性", "warn",
                                    "数据库使用不同名称/定义（需科研确认）："
                                    + "；".join(compat.substituted[:4])))
            elif minerals:
                checks.append(Check("db_compat", "数据库相容性", "ok",
                                    "模型矿物相均可在所选数据库中找到"))

        if int(request.grid or 0) <= 0:
            checks.append(Check("grid", "网格分辨率", "fail", "网格分辨率无效"))
        else:
            checks.append(Check("grid", "网格分辨率", "ok", f"{request.grid}³ 原生计算网格"))

        existing = self.catalog.find_reusable(identity)
        if existing:
            report.duplicate = True
            report.reusable_run_id = existing["id"]
            report.reuse_label = f"{existing['title'] or existing['name']}"
            checks.append(Check("duplicate", "重复计算识别", "warn",
                                f"已有合格结果可复用：{report.reuse_label}"))
        else:
            same_identity = self.catalog.find_identity_any(identity)
            if same_identity:
                checks.append(Check("duplicate", "重复计算识别", "warn",
                                    "相同科学条件已有记录，请核对是否需要另行登记"))
            else:
                checks.append(Check("duplicate", "重复计算识别", "ok",
                                    "未发现相同科学条件的已完成结果"))

        parent = request.parent_run_id or ""
        if parent:
            parent_row = self.catalog.get_run(parent)
            if parent_row:
                report.dependency_parents.append(parent)
                checks.append(Check("parent", "父运行/检查点", "ok",
                                    f"继承自 {parent_row['title'] or parent_row['name']}"))
            else:
                checks.append(Check("parent", "父运行/检查点", "warn", "父运行记录不存在"))
        elif request.parent_checkpoint:
            checks.append(Check("parent", "父运行/检查点", "ok",
                                f"从检查点 {request.parent_checkpoint} 继续"))

        budget = self.probe.budget()
        if request.mpi_ranks is not None:
            ranks = request.mpi_ranks
            if (type(ranks) is not int or not 1 <= ranks <= budget.cores_total
                    or request.requested_cores != ranks):
                checks.append(Check("mpi", "MPI 进程数", "fail",
                                    f"每进程申请 1 核，本机共 {budget.cores_total} 核"))
            elif (type(request.component_groups) is not int or request.component_groups < 1
                  or ranks % request.component_groups):
                checks.append(Check("mpi", "组分分组", "fail", "分组数须为 MPI 进程数的正整数因数"))
            else:
                checks.append(Check("mpi", "申请资源", "ok",
                                    f"{ranks} MPI 进程 · {request.component_groups} 组"))
            if request.requested_memory_gb is not None and (not request.requested_memory_gb > 0
                    or (budget.memory_total_gb > 0 and request.requested_memory_gb > budget.memory_total_gb)):
                checks.append(Check("memory", "总内存", "fail",
                                    f"申请内存须大于零且不超过本机 {budget.memory_total_gb:g} GB"))
        report.estimated_cores = max(1, int(request.requested_cores))
        report.estimated_seconds = self.estimate_seconds(request)
        if request.requested_cores > budget.available_for_mpi and budget.campaign_active:
            deferred = bool(project and project["kind"] == "research" and request.mpi_ranks
                            and request.requested_cores <= budget.cores_total)
            checks.append(Check("waiting" if deferred else "budget", "资源预算", "warn" if deferred else "fail",
                                ("可登记，等待资源。" if deferred else "") +
                                f"申请 {request.requested_cores} 核，"
                                f"生产任务预留 {budget.reserved_cores} 核，按系统负载估计可用 "
                                f"{budget.available_for_mpi} 核"))
        elif budget.campaign_active:
            checks.append(Check("budget", "资源预算", "warn",
                                f"生产任务正在运行（{budget.campaign_note}），"
                                f"可用 {budget.cores_available} 核 / "
                                f"{budget.memory_available_gb:.0f} GB"))
        else:
            checks.append(Check("budget", "资源预算", "ok",
                                f"可用 {budget.cores_available} 核 / "
                                f"{budget.memory_available_gb:.0f} GB"))

        allowed = bool(project) and (project["kind"] in ("synthetic", "sandbox"))
        if allowed:
            checks.append(Check("permission", "运行权限", "ok",
                                "合成/沙盒项目，允许在本机执行演示求解器"))
        else:
            checks.append(Check("permission", "运行权限", "warn",
                                "正式科研计算需由生产调度器执行；桌面端仅登记与预检"))
        report.approved = not report.failures and not report.duplicate
        if report.failures:
            report.blocked_reason = report.failures[0].message
        elif report.duplicate:
            report.blocked_reason = "已有相同科学条件的合格结果，请直接复用"
        return report

    def estimate_seconds(self, request: RunRequest) -> float | None:
        """Order-of-magnitude solve-time estimate for planning only.

        ``accepted_s`` in imported manifests is *simulated* time, not compute
        time, so it must never be used as a cost estimate.  The estimate is a
        transparent cell-step heuristic; the production scheduler remains the
        authority for real costs.
        """
        grid = max(2, int(request.grid or 2))
        stages = request.stages or request.fluid_sequence or [1]
        steps = 0
        for stage in stages:
            if isinstance(stage, dict):
                steps += int(stage.get("transport_steps") or 17)
            else:
                steps += 17
        steps = max(1, steps)
        # 0.0002 s per active cell-step is a deliberately conservative planning
        # constant (native G1 windows are much more expensive than pure numpy).
        seconds = 0.0002 * (grid ** 3) * steps
        return float(round(seconds, 3))

    # ------------------------------------------------------------------ submit
    def create_draft(self, request: RunRequest) -> str:
        identity, _, database_sha = self.identity(request)
        run_id = stable_id("run", request.project_id, identity, str(time.time_ns()))
        sample_id = request.sample_id
        if not sample_id:
            samples = self.catalog.query(
                "SELECT id FROM samples WHERE project_id=? ORDER BY created LIMIT 2",
                (request.project_id,))
            if len(samples) == 1:
                sample_id = str(samples[0]["id"])
        run = Run(
            id=run_id, project_id=request.project_id, sample_id=sample_id,
            model_revision_id=request.model_revision_id,
            scenario_id=request.scenario_id, experiment_id=request.experiment_id,
            name=request.title or f"run-{run_id[-6:]}",
            title=request.title or "未命名计算", kind=request.kind,
            status=RunStatus.DRAFT.value, purpose=request.purpose,
            solver=request.solver, software_version=request.software_version,
            database_id=request.database_id, database_sha256=database_sha,
            grid=str(request.grid), output_dir="", source="desktop",
            identity_hash=identity, parent_run_id=request.parent_run_id,
            parent_checkpoint=request.parent_checkpoint,
            params={"request": _request_dict(request), "identity": identity},
        )
        self.catalog.upsert_run(run)
        self.catalog.audit("draft", "run", run_id, {"identity": identity})
        return run_id

    def archive_input(self, request: RunRequest) -> Path:
        """Persist the effective scientific input, independent of run IDs and queue time."""
        import hashlib
        import tempfile

        identity, revision_hash, database_sha = self.identity(request)
        report = self.preflight(request)
        if report.failures:
            raise ValueError("；".join(c.message for c in report.failures))
        revision = self.revision(request.model_revision_id)
        from .ct_archive import current_ct_spec
        model = current_ct_spec(self.catalog, revision["spec"] | request.spec)
        if request.stages:
            model["stages"] = request.stages
        model["boundary"] = request.boundary
        model["database_id"] = request.database_id
        from .version import APP_VERSION
        payload = dict(schema="frreact.experiment-input/1", identity=identity, desktop_version=APP_VERSION,
                       project_id=request.project_id, model_revision_id=request.model_revision_id,
                       revision_sha256=revision_hash, database_sha256=database_sha,
                       sample_id=request.sample_id, solver=request.solver,
                       software_version=request.software_version, parent_checkpoint=request.parent_checkpoint,
                       physics=request.physics, grid=request.grid, model=model,
                       resources=request.resources())
        ct = model.get("ct_source") or {}
        if ct.get("field_set_id"):
            field = self.catalog.get_field_set(ct["field_set_id"])
            if field:
                meta = json.loads(field["meta_json"])
                payload["ct_labels"] = {"container": meta.get("container"),
                    "array": meta.get("arrays", {}).get("rock_phase_labels")}
        blob = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                + "\n").encode()
        directory = self.request_dir / "inputs"
        directory.mkdir(exist_ok=True, parents=True)
        target = directory / (hashlib.sha256(blob).hexdigest() + ".json")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(blob)
        try:
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                if target.read_bytes() != blob:
                    raise ValueError("存档输入校验失败：" + str(target))
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return target

    def submit(self, request: RunRequest, *, execute: bool = False) -> SubmissionResult:
        report = self.preflight(request)
        if report.duplicate and not request.spec.get("force_new"):
            return SubmissionResult(False, identity_hash=report.identity_hash,
                                    reason="已有相同科学条件的合格结果，未提交新计算",
                                    reusable_run_id=report.reusable_run_id,
                                    preflight=report)
        if report.failures:
            return SubmissionResult(False, identity_hash=report.identity_hash,
                                    reason="预检未通过：" + "；".join(
                                        c.label + " " + c.message for c in report.failures),
                                    preflight=report)
        from . import gem_queue
        if request.solver==gem_queue.SOLVER:
            run_id=gem_queue.submit(self.catalog,request.model_revision_id,request.purpose or "history")
            if execute:
                gem_queue.wake()
            return SubmissionResult(True,run_id=run_id,identity_hash=report.identity_hash,preflight=report)
        try:
            archived = self.archive_input(request)
        except (OSError, ValueError) as error:
            return SubmissionResult(False, identity_hash=report.identity_hash,
                                    reason=str(error), preflight=report)
        run_id = self.create_draft(request)
        self._transition(run_id, RunStatus.PREFLIGHT)
        request_payload = {
            "schema": "frreact-desktop-run-request/1",
            "title": request.title, "resources": request.resources(),
            "input": {"path": str(archived), "sha256": archived.stem},
            "run_id": run_id, "identity": report.identity_hash,
            "project_id": request.project_id,
            "model_revision_id": request.model_revision_id,
            "database_id": request.database_id,
            "purpose": request.purpose,
            "stages": request.stages,
            "grid": request.grid,
            "boundary": request.boundary,
            "created": utc_now(),
            "preflight": [{"key": c.key, "status": c.status, "message": c.message}
                          for c in report.checks],
        }
        (self.request_dir / f"{run_id}.json").write_text(
            json.dumps(request_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._transition(run_id, RunStatus.QUEUED)
        self.catalog.execute("UPDATE runs SET params_json=? WHERE id=?", (
            json.dumps({"request": _request_dict(request), "identity": report.identity_hash,
                        "input": request_payload["input"],
                        "preflight_report": [c.__dict__ for c in report.checks]},
                       ensure_ascii=False), run_id))
        self.catalog.audit("submit", "run", run_id,
                           {"execute": execute, "identity": report.identity_hash})
        return SubmissionResult(True, run_id=run_id, identity_hash=report.identity_hash,
                                preflight=report)

    # ------------------------------------------------------------------ states
    def _transition(self, run_id: str, target: RunStatus) -> None:
        row = self.catalog.get_run(run_id)
        if not row:
            raise KeyError(run_id)
        current = str(row["status"])
        if not can_transition(current, target):
            raise ValueError(f"illegal transition {current} -> {target.value}")
        self.catalog.execute("UPDATE runs SET status=?, updated=? WHERE id=?",
                             (target.value, utc_now(), run_id))

    def transition(self, run_id: str, target: str | RunStatus, note: str = "") -> bool:
        row = self.catalog.get_run(run_id)
        if not row:
            return False
        if ((self.catalog.run_params(run_id) or {}).get("dispatch") or {}).get("kind") == "native-ct":
            return False
        if row["source"] == "imported":
            # imported runs are immutable; archive/favourite is an overlay only
            if str(target) == RunStatus.ARCHIVED.value:
                self.catalog.set_overlay(run_id, archived=True, note=note)
                self.catalog.audit("archive_imported", "run", run_id, {"note": note})
                return True
            return False
        try:
            self._transition(run_id, RunStatus(str(target)))
        except ValueError:
            return False
        self.catalog.audit("transition", "run", run_id,
                           {"to": str(target), "note": note})
        return True

    # ------------------------------------------------------------- dependencies
    def dependency_graph(self, project_id: str = "") -> dict[str, list[str]]:
        rows = self.catalog.list_runs(project_id=project_id or None, limit=5000)
        graph: dict[str, list[str]] = {}
        for row in rows:
            parents: list[str] = []
            if row["parent_run_id"]:
                parents.append(row["parent_run_id"])
            if row["parent_checkpoint"]:
                candidates = self.catalog.query(
                    "SELECT id FROM runs WHERE id=? OR id=?", (
                        row["parent_checkpoint"], row["parent_checkpoint"]))
                parents.extend(c["id"] for c in candidates)
            graph[row["id"]] = parents
        return graph

    def children(self, run_id: str) -> list[str]:
        rows = self.catalog.query(
            "SELECT id FROM runs WHERE parent_run_id=? OR parent_checkpoint=?", (run_id, run_id))
        return [r["id"] for r in rows]


def _request_dict(request: RunRequest) -> dict[str, Any]:
    return {
        "project_id": request.project_id, "model_revision_id": request.model_revision_id,
        "sample_id": request.sample_id,
        "scenario_id": request.scenario_id, "experiment_id": request.experiment_id,
        "database_id": request.database_id, "purpose": request.purpose,
        "title": request.title, "kind": request.kind, "grid": request.grid,
        "boundary": request.boundary, "temperature_C": request.temperature_C,
        "stages": request.stages, "fluid_sequence": request.fluid_sequence,
        "solver": request.solver, "software_version": request.software_version,
        "parent_run_id": request.parent_run_id,
        "parent_checkpoint": request.parent_checkpoint,
        "physics": request.physics, "spec": request.spec,
        **request.resources(),
    }


def _norm_mineral(name: str) -> str:
    text = str(name).lower().replace(" ", "")
    text = text.replace("(low)", "").replace("(alpha)", "").replace("(natur)", "")
    return text

"""Bridge between the desktop compute governance and the production scheduler.

This adapter validates requests and can create manual outbox tickets.
For reviewed CT experiments, experiment_queue shares its validation and
hands the frozen input to the sequential production service instead.

A ticket is refused when:

* the run is imported (historical research records are immutable),
* the project is synthetic/sandbox (demo data must not reach production),
* the run is not in QUEUED state or lacks a complete preflight,
* identity / model revision / database fingerprint / boundary / stages are
  missing from the registry,
* another ticket for the same identity already exists.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import Catalog
from .governance import ResourceProbe, read_campaign_queue
from .object_model import RunKind, RunStatus, stable_id, utc_now

TICKET_SCHEMA = "frreact.desktop-dispatch-ticket/1"


@dataclass
class DispatchDecision:
    allowed: bool
    reason: str = ""
    ticket_path: str = ""
    existing_identity_ticket: str = ""
    waiting: bool = False


@dataclass
class CampaignStatus:
    name: str
    state: str
    branch: str = ""
    accepted_s: float | None = None
    last_checkpoint: str = ""
    mpi_ranks: int = 0
    path: str = ""
    error: str = ""
    configured_ranks: int | None = None

    current_task: dict | None = None
    running_tasks: int = 0

    def as_text(self) -> str:
        if self.current_task:
            r=self.current_task
            trial=f" · 试算至 {r['attempted_end_s']/86400:g} 天" if r.get('attempted_end_s') else ""
            return (f"任务 {r['order']} · {self.branch} · {r['execution']} · {r['fluid']} · "
                    f"已接受 {self.accepted_s/86400:g}/{r['target_s']/86400:g} 天{trial} · "
                    f"运行 {self.running_tasks} 项 · 任务内 {self.configured_ranks} MPI 进程"
                    + (f" · {r['reason']}" if r.get('reason') else ""))
        if self.error:
            return f"{self.name}: {self.state} ({self.error})"
        if self.state == "WAIT_INPUT":
            return f"{self.name} · 等待地史输入 · 运行 {self.running_tasks} 项 · {self.configured_ranks or 0} MPI 进程"
        if self.configured_ranks is not None:
            if self.accepted_s is None:
                return f"{self.name} · {self.state}"
            return (f"{self.name} · {self.state} · {self.branch} · 已接受 "
                    f"{self.accepted_s/31557600:.6f} 年 · 配置 {self.configured_ranks} MPI ranks")
        years = (self.accepted_s or 0.0) / 31557600.0
        return (f"{self.name}: {self.state} · 分支 {self.branch} · "
                f"{years:.1f} yr · {self.mpi_ranks} MPI ranks")


class ProductionAdapter:
    def __init__(self, catalog: Catalog, outbox_dir: str | Path | None = None,
                 campaign_roots: list[str | Path] | None = None):
        from .. import paths

        self.catalog = catalog
        self.outbox_dir = Path(outbox_dir or paths.VAR_DIR / "outbox")
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self.campaign_roots = ([Path(p) for p in campaign_roots]
                               if campaign_roots is not None
                               else paths.campaign_roots())
        self.probe = ResourceProbe(self.campaign_roots)

    # ------------------------------------------------------------------ read
    def campaign_status(self) -> list[CampaignStatus]:
        statuses: list[CampaignStatus] = []
        for root in self.campaign_roots:
            if not root or not Path(root).is_dir():
                continue
            for queue_path in sorted(Path(root).glob("*/queue.json")):
                try:
                    queue = read_campaign_queue(queue_path)
                except (OSError, ValueError) as exc:
                    statuses.append(CampaignStatus(name=queue_path.parent.name,
                                                   state="UNREADABLE", path=str(queue_path),
                                                   error=str(exc)))
                    continue
                branch = str(queue.get("branch") or "")
                accepted_map = queue.get("accepted_s") or {}
                if not branch and accepted_map:
                    branch = "多分支"
                accepted = (accepted_map.get(branch)
                            if branch and branch != "多分支" else
                            (max(accepted_map.values()) if accepted_map else None))
                sample = queue.get("sample") or {}
                statuses.append(CampaignStatus(
                    name=queue_path.parent.name,
                    state=str(queue.get("state") or "UNKNOWN"),
                    branch=branch,
                    accepted_s=float(accepted) if accepted is not None else None,
                    last_checkpoint=str(queue.get("last_checkpoint") or ""),
                    mpi_ranks=len(sample.get("mpi_ranks") or []),
                    current_task=queue.get("current_task"), running_tasks=queue.get("running_tasks",0),
                    configured_ranks=queue.get("configured_ranks"),
                    path=str(queue_path),
                ))
        return statuses

    def campaign_summary_text(self) -> str:
        statuses = self.campaign_status()
        if not statuses:
            return "未发现生产实验计划（campaign）目录"
        budget = self.probe.budget()
        lines = [status.as_text() for status in statuses]
        lines.append("")
        lines.append(f"本机资源：{budget.cores_available}/{budget.cores_total} 核空闲 · "
                     f"{budget.memory_available_gb:.0f} GB 可用"
                     + ("（生产任务运行中，桌面端只读）" if budget.campaign_active else ""))
        return "\n".join(lines)

    # ---------------------------------------------------------------- tickets
    def tickets_for(self, run_id: str) -> list[Path]:
        return sorted(self.outbox_dir.glob(f"{run_id}*.json"))

    def tickets_for_identity(self, identity: str) -> list[Path]:
        found: list[Path] = []
        for path in sorted(self.outbox_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if payload.get("identity_hash") == identity:
                found.append(path)
        return found

    def can_dispatch(self, run_id: str) -> DispatchDecision:
        run = self.catalog.get_run(run_id)
        if not run:
            return DispatchDecision(False, "运行不存在")
        if run["source"] != "desktop":
            return DispatchDecision(False, "导入的历史运行不可再提交（只读）")
        if run["status"] != RunStatus.QUEUED.value:
            return DispatchDecision(False, f"运行状态为 {run['status']}，只有 QUEUED 可生成工单")
        if run["kind"] == RunKind.SYNTHETIC.value:
            return DispatchDecision(False, "合成演示运行不得进入生产调度")
        project = self.catalog.get_project(run["project_id"])
        if not project:
            return DispatchDecision(False, "项目不存在")
        if project["kind"] not in ("research",):
            return DispatchDecision(False, f"项目类型 {project['kind']} 不允许正式调度")
        if not run["identity_hash"]:
            return DispatchDecision(False, "缺少科学身份哈希")
        if not run["database_sha256"]:
            return DispatchDecision(False, "缺少数据库指纹")
        if not run["model_revision_id"]:
            return DispatchDecision(False, "缺少模型版本")
        params = self.catalog.run_params(run_id)
        if ((params or {}).get("dispatch") or {}).get("kind") == "native-ct":
            return DispatchDecision(False, "已交由研究队列处理")
        ref = (params or {}).get("input")
        if ref:
            import hashlib
            try:
                blob = Path(ref["path"]).read_bytes()
                saved = json.loads(blob)
                request = params["request"]
                if (hashlib.sha256(blob).hexdigest() != ref["sha256"]
                        or saved["identity"] != run["identity_hash"]
                        or saved["database_sha256"] != run["database_sha256"]
                        or saved["project_id"] != run["project_id"]
                        or saved["model_revision_id"] != run["model_revision_id"]
                        or any(request.get(k) != v for k, v in saved.get("resources", {}).items())
                        or (request.get("spec", {}).get("authoring_mode") == "ct-conditioned"
                            and saved["model"] != request["spec"])):
                    raise ValueError("与已登记条件不符")
            except (KeyError, TypeError, ValueError, OSError) as exc:
                return DispatchDecision(False, f"实验输入校验失败 · {exc}")
        preflight = (params or {}).get("preflight_report")
        if not preflight:
            return DispatchDecision(False, "缺少预检记录，请先执行预检")
        failures = [check for check in preflight if check.get("status") == "fail"]
        if failures:
            return DispatchDecision(False, "预检存在失败项：" + "；".join(
                f"{check.get('label')}: {check.get('message')}" for check in failures[:3]))
        existing = self.tickets_for_identity(str(run["identity_hash"]))
        if existing:
            return DispatchDecision(
                False, "相同科学身份已有调度工单，禁止重复提交",
                existing_identity_ticket=str(existing[0]))
        ranks = (params.get("request") or {}).get("mpi_ranks")
        if ranks:
            budget = self.probe.budget()
            available = budget.available_for_mpi
            if ranks > budget.cores_total:
                return DispatchDecision(False, f"申请 {ranks} 个 MPI 进程，超过本机 {budget.cores_total} 核。")
            if budget.campaign_active and ranks > available:
                return DispatchDecision(False, f"等待资源。申请 {ranks} 个 MPI 进程，可用 {available} 核。", waiting=True)
        return DispatchDecision(True)

    def create_ticket(self, run_id: str, note: str = "") -> DispatchDecision:
        with self.catalog.transaction():
            # Serialize ticket creation with edits and withdrawals of queued requests.
            self.catalog.execute("UPDATE runs SET id=id WHERE 0")
            return self._create_ticket(run_id, note)

    def _create_ticket(self, run_id: str, note: str) -> DispatchDecision:
        decision = self.can_dispatch(run_id)
        if not decision.allowed:
            return decision
        run = self.catalog.get_run(run_id)
        params = self.catalog.run_params(run_id)
        request = (params or {}).get("request") or {}
        import hashlib

        created = utc_now()
        ticket_id = stable_id("ticket", run_id, str(run["identity_hash"]), created)
        identity = str(run["identity_hash"])
        payload = {
            "schema": TICKET_SCHEMA,
            "ticket_id": ticket_id,
            "created": created,
            "run_id": run_id,
            "identity_hash": identity,
            "project_id": run["project_id"],
            "sample_id": run["sample_id"],
            "model_revision_id": run["model_revision_id"],
            "scenario_id": run["scenario_id"],
            "experiment_id": run["experiment_id"],
            "database_id": run["database_id"],
            "database_sha256": run["database_sha256"],
            "grid": run["grid"],
            "title": run["title"],
            "purpose": run["purpose"],
            "kind": run["kind"],
            "solver": run["solver"],
            "software_version": run["software_version"],
            "request": request,
            "input": params.get("input"),
            "resources": {
                "mpi_ranks": request.get("mpi_ranks"),
                "requested_cores": request.get("requested_cores"),
                **{k: request[k] for k in ("component_groups", "requested_memory_gb") if k in request},
                "host_at_ticket": self._host_snapshot(),
            },
            "preflight": (params or {}).get("preflight_report") or [],
            "execution_policy": "operator-only",
            "instructions": (
                "此工单只登记科学条件与资源请求，不包含任何自动执行逻辑。"
                "正式提交必须由生产调度器/值班人员在生产目录内完成；"
                "桌面端不会启动 MPI/PETSc/PhreeqcRM。"),
            "note": note,
            "payload_hash": hashlib.sha256(json.dumps(
                {"identity": identity, "request": request, "created": created},
                sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
        }
        path = self.outbox_dir / f"{run_id}__{identity[:12]}.json"
        tmp = path.with_suffix(".json.part")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        try:
            os.chmod(path, 0o640)
        except OSError:
            pass
        self.catalog.execute(
            "UPDATE runs SET params_json=? WHERE id=?",
            (json.dumps({**params, "dispatch": {
                "ticket": str(path), "ticket_id": ticket_id,
                "created": payload["created"], "policy": "operator-only"}},
                ensure_ascii=False), run_id))
        self.catalog.audit("dispatch_ticket", "run", run_id,
                           {"ticket": str(path), "identity": identity, "note": note})
        return DispatchDecision(True, "已生成调度工单（人工/生产侧提交）", str(path))

    def _host_snapshot(self) -> dict[str, Any]:
        try:
            budget = self.probe.budget()
            return {
                "cores_total": budget.cores_total,
                "cores_available": budget.cores_available,
                "memory_available_gb": round(budget.memory_available_gb, 1),
                "load_1m": budget.load_1m,
                "campaign_active": budget.campaign_active,
                "campaign_note": budget.campaign_note,
            }
        except Exception:  # noqa: BLE001
            return {}

    # ----------------------------------------------------------- ticket views
    def list_tickets(self) -> list[dict[str, Any]]:
        items = []
        for path in sorted(self.outbox_dir.glob("*.json"), reverse=True):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            items.append({"path": str(path), **payload})
        return items

"""Validate desktop dispatch tickets and build operator execution plans.

This is the production-side *consumer contract* in the desktop application.  It
never launches a scheduler or solver.  It verifies a ticket's integrity and
scientific identity, then writes a human-readable execution plan that an
operator (or a future production-side runner) can follow.  Every plan carries
``"execute": false`` and ``"operator_only": true``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import Catalog
from .object_model import utc_now


@dataclass
class TicketValidation:
    ticket_path: str
    run_id: str = ""
    identity_hash: str = ""
    ok: bool = False
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        if self.ok:
            text = f"有效：{self.run_id}（身份 {self.identity_hash[:12]}…）"
        else:
            text = "无效：" + "；".join(self.reasons[:3])
        if self.warnings:
            text += " · 警告：" + "；".join(self.warnings[:2])
        return text


class ProductionConsumer:
    def __init__(self, catalog: Catalog, outbox_dir: str | Path | None = None,
                 plans_dir: str | Path | None = None):
        from .. import paths

        self.catalog = catalog
        self.outbox_dir = Path(outbox_dir or paths.VAR_DIR / "outbox")
        self.plans_dir = Path(plans_dir or paths.VAR_DIR / "dispatch_plans")
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self.plans_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ tickets
    def list_tickets(self) -> list[Path]:
        return sorted(self.outbox_dir.glob("*.json"), reverse=True)

    def _expected_hash(self, payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(
            {"identity": payload.get("identity_hash"),
             "request": payload.get("request"),
             "created": payload.get("created")},
            sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def validate(self, ticket_path: str | Path) -> TicketValidation:
        path = Path(ticket_path)
        result = TicketValidation(ticket_path=str(path))
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            result.reasons.append(f"无法读取工单：{exc}")
            return result
        result.payload = payload
        result.run_id = str(payload.get("run_id") or "")
        result.identity_hash = str(payload.get("identity_hash") or "")
        if payload.get("schema") != "frreact.desktop-dispatch-ticket/1":
            result.reasons.append("工单 schema 不匹配")
        if payload.get("execution_policy") != "operator-only":
            result.reasons.append("工单不是 operator-only 策略")
        expected = self._expected_hash(payload)
        if payload.get("payload_hash") != expected:
            result.reasons.append("工单内容哈希不匹配（可能被篡改或损坏）")
        run = self.catalog.get_run(result.run_id) if result.run_id else None
        if not run:
            result.reasons.append("运行登记不存在")
            return result
        params = self.catalog.run_params(result.run_id) or {}
        ref = params.get("input")
        if ref != payload.get("input"):
            result.reasons.append("工单与存档输入引用不符")
        elif ref:
            try:
                blob = Path(ref["path"]).read_bytes()
                saved = json.loads(blob)
                for key, value in saved.get("resources", {}).items():
                    if (value != (payload.get("resources") or {}).get(key)
                            or value != (payload.get("request") or {}).get(key)):
                        result.reasons.append("资源申请与输入不一致")
                        break
                if (hashlib.sha256(blob).hexdigest() != ref["sha256"]
                        or saved["identity"] != result.identity_hash
                        or payload.get("request") != params.get("request")):
                    result.reasons.append("存档输入与工单不一致")
            except (OSError, ValueError, KeyError, TypeError):
                result.reasons.append("无法读取已登记的实验输入")
        if str(run["identity_hash"] or "") != result.identity_hash:
            result.reasons.append("工单身份与运行登记不一致")
        if str(run["database_sha256"] or "") != str(payload.get("database_sha256") or ""):
            result.reasons.append("数据库指纹不一致")
        if str(run["model_revision_id"] or "") != str(payload.get("model_revision_id") or ""):
            result.reasons.append("模型版本不一致")
        if run["source"] != "desktop":
            result.reasons.append("运行不是桌面创建（导入历史不可提交）")
        if run["kind"] == "synthetic":
            result.reasons.append("合成运行不得进入生产")
        project = self.catalog.get_project(run["project_id"])
        if not project or project["kind"] != "research":
            result.reasons.append("项目类型不允许生产调度")
        if run["status"] in ("COMPLETED", "FAILED", "REJECTED", "ARCHIVED", "SUPERSEDED"):
            result.warnings.append(f"运行当前状态为 {run['status']}，执行计划仅作历史核对")
        preflight = payload.get("preflight") or []
        failures = [check for check in preflight if check.get("status") == "fail"]
        if failures:
            result.reasons.append("工单预检包含失败项")
        if not preflight:
            result.warnings.append("工单未附带预检记录")
        result.ok = not result.reasons
        return result

    # -------------------------------------------------------------------- plans
    def build_plan(self, ticket_path: str | Path) -> tuple[bool, str, dict[str, Any]]:
        validation = self.validate(ticket_path)
        payload = validation.payload
        plan = {
            "schema": "frreact.dispatch-plan/1",
            "ticket": str(ticket_path),
            "created": utc_now(),
            "execute": False,
            "operator_only": True,
            "validation": {
                "ok": validation.ok,
                "reasons": validation.reasons,
                "warnings": validation.warnings,
            },
            "run_id": validation.run_id,
            "identity_hash": validation.identity_hash,
            "steps": [
                "核对工单中的科学条件、数据库 SHA-256 与模型版本；",
                "在生产目录内由生产调度器/值班人员创建运行目录；",
                "调用现有 campaign scheduler 提交该请求（桌面端不执行）；",
                "将 RUNNING/COMPLETED/FAILED 状态与输出目录回写桌面登记；",
                "对结果执行差异核验（网格/阶段/数据库与登记一致）。",
            ],
            "input": payload.get("input"),
            "request": payload.get("request") or {},
            "resources": payload.get("resources") or {},
            "campaign_hint": {
                "note": "production submission must go through the existing campaign scheduler",
                "no_auto_run": True,
            },
        }
        target = self.plans_dir / f"plan_{Path(ticket_path).stem}.json"
        target.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        if not validation.ok:
            return False, str(target), plan
        return True, str(target), plan

    # ------------------------------------------------------------ shadow mode
    def shadow_consume(self, plan_path: str | Path,
                       receipts_dir: str | Path | None = None) -> dict[str, Any]:
        """Consume an execution plan in shadow mode.

        Reads an operator plan, re-validates its ticket/run, and appends a
        receipt.  It never calls a scheduler, never creates a run directory and
        never changes the run status.  This is the safe first integration step
        before a production runner is allowed to execute plans.
        """
        from .object_model import utc_now

        path = Path(plan_path)
        receipt_dir = Path(receipts_dir or self.plans_dir / "shadow_receipts")
        receipt_dir.mkdir(parents=True, exist_ok=True)
        reasons: list[str] = []
        try:
            plan = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            receipt = {
                "schema": "frreact.shadow-receipt/1", "created": utc_now(),
                "plan": str(path), "ticket": "", "run_id": "",
                "identity_hash": "", "shadow": True, "execute": False,
                "decision": "blocked", "reasons": [f"无法读取计划：{exc}"],
                "warnings": [], "run_status": "", "output_dir": "",
            }
            self._append_receipt(receipt_dir, receipt)
            return receipt
        if plan.get("schema") != "frreact.dispatch-plan/1":
            reasons.append("计划 schema 不匹配")
        if plan.get("execute") is not False:
            reasons.append("计划 execute 必须为 false")
        if plan.get("operator_only") is not True:
            reasons.append("计划必须标记 operator-only")
        ticket_path = str(plan.get("ticket") or "")
        validation = self.validate(ticket_path) if ticket_path else None
        if validation is None:
            reasons.append("计划缺少 ticket")
        else:
            if not validation.ok:
                reasons.extend(validation.reasons)
            if str(plan.get("run_id") or "") not in ("", validation.run_id):
                reasons.append("计划 run_id 与工单不一致")
            if str(plan.get("identity_hash") or "") not in ("", validation.identity_hash):
                reasons.append("计划身份与工单不一致")
        run = self.catalog.get_run(validation.run_id) if validation else None
        if validation and not run:
            reasons.append("运行登记不存在")
        receipt = {
            "schema": "frreact.shadow-receipt/1",
            "created": utc_now(),
            "plan": str(path),
            "ticket": ticket_path,
            "run_id": validation.run_id if validation else "",
            "identity_hash": validation.identity_hash if validation else "",
            "shadow": True,
            "execute": False,
            "decision": "blocked" if reasons else "ready",
            "reasons": reasons,
            "warnings": validation.warnings if validation else [],
            "run_status": str(run["status"]) if run else "",
            "output_dir": str(run["output_dir"] or "") if run else "",
            "request": plan.get("request") or {},
        }
        self._append_receipt(receipt_dir, receipt)
        self.catalog.audit("production_shadow_consume", "run",
                           receipt["run_id"] or path.stem,
                           {"decision": receipt["decision"], "plan": str(path),
                            "reasons": reasons})
        return receipt

    def _append_receipt(self, receipt_dir: Path, receipt: dict[str, Any]) -> None:
        target = Path(receipt_dir) / "shadow_receipts.jsonl"
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(receipt, ensure_ascii=False) + "\n")

    def shadow_summary(self, receipts_dir: str | Path | None = None) -> dict[str, Any]:
        receipt_dir = Path(receipts_dir or self.plans_dir / "shadow_receipts")
        target = receipt_dir / "shadow_receipts.jsonl"
        if not target.is_file():
            return {"receipts": 0, "ready": 0, "blocked": 0, "last": None}
        receipts: list[dict[str, Any]] = []
        for line in target.read_text(encoding="utf-8").splitlines():
            try:
                receipts.append(json.loads(line))
            except ValueError:
                continue
        return {
            "receipts": len(receipts),
            "ready": sum(1 for item in receipts if item.get("decision") == "ready"),
            "blocked": sum(1 for item in receipts if item.get("decision") == "blocked"),
            "last": receipts[-1] if receipts else None,
        }

    # ------------------------------------------------------- status write-back
    def record_status(self, ticket_path: str | Path, status: str, *,
                      output_dir: str = "", error: str = "",
                      evidence: str = "") -> tuple[bool, str]:
        """Production-side status write-back contract (operator/runner only).

        This method is intentionally not exposed in the desktop UI.  It lets a
        production runner that actually executed a plan record QUEUED→RUNNING→
        COMPLETED/FAILED without the desktop ever launching compute.  A COMPLETED
        transition requires a non-empty output directory.
        """
        from .object_model import RunStatus, can_transition

        validation = self.validate(ticket_path)
        if not validation.ok:
            return False, "工单无效：" + "；".join(validation.reasons[:4])
        run = self.catalog.get_run(validation.run_id)
        if not run:
            return False, "运行登记不存在"
        try:
            target = RunStatus(str(status))
        except ValueError:
            return False, f"未知状态：{status}"
        if target == RunStatus.COMPLETED:
            candidate = Path(output_dir or run["output_dir"] or "")
            if not candidate.is_dir():
                return False, "COMPLETED 回写必须提供已存在的输出目录"
            if not any(candidate.iterdir()):
                return False, "COMPLETED 回写时输出目录为空"
            output_dir = str(candidate)
        if not can_transition(run["status"], target):
            return False, f"非法状态迁移：{run['status']} → {target.value}"
        now = utc_now()
        fields = ["status=?", "updated=?"]
        params: list[Any] = [target.value, now]
        if output_dir:
            fields.append("output_dir=?")
            params.append(output_dir)
        if error:
            fields.append("error=?")
            params.append(error)
        if target in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.REJECTED):
            fields.append("finished_at=?")
            params.append(now)
        if target == RunStatus.RUNNING:
            fields.append("started_at=?")
            params.append(now)
        params.append(validation.run_id)
        self.catalog.execute(f"UPDATE runs SET {', '.join(fields)} WHERE id=?", tuple(params))
        self.catalog.audit("production_status_writeback", "run", validation.run_id,
                           {"to": target.value, "evidence": evidence,
                            "output_dir": output_dir, "error": error})
        return True, f"{validation.run_id} → {target.value}"

    def summary(self) -> dict[str, Any]:
        tickets = self.list_tickets()
        valid = 0
        for path in tickets:
            if self.validate(path).ok:
                valid += 1
        return {"tickets": len(tickets), "valid": valid,
                "invalid": len(tickets) - valid,
                "plans": len(list(self.plans_dir.glob("*.json")))}

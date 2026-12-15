#!/usr/bin/env python3
"""Operator-side production consumer for desktop dispatch plans.

Default mode is SHADOW: validate plans, re-check tickets/runs, append a receipt,
and never execute a solver or change a run status.  A production runner may use
``write-status`` after it has actually executed a plan; that command requires an
explicit operator approval flag and only updates the desktop registry.

Safety:
* no scheduler, MPI, PETSc, PhreeqcRM or production file is touched here;
* shadow receipts live under the desktop ``var/`` directory;
* ``write-status`` never creates output; it requires an existing non-empty
  output directory for COMPLETED.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frreact_desktop.core.catalog import Catalog  # noqa: E402
from frreact_desktop.core.production_adapter import ProductionAdapter  # noqa: E402
from frreact_desktop.core.production_consumer import ProductionConsumer  # noqa: E402


def _services(args):
    if args.catalog:
        os.environ["FRREACT_DESKTOP_CATALOG"] = args.catalog
    catalog = Catalog()
    consumer = ProductionConsumer(catalog, outbox_dir=args.outbox,
                                  plans_dir=args.plans)
    adapter = ProductionAdapter(catalog, outbox_dir=args.outbox)
    return catalog, consumer, adapter


def command_status(args) -> int:
    catalog, consumer, adapter = _services(args)
    tickets = []
    for path in consumer.list_tickets():
        validation = consumer.validate(path)
        tickets.append({
            "path": str(path), "run_id": validation.run_id,
            "valid": validation.ok, "reasons": validation.reasons,
            "warnings": validation.warnings,
        })
    plans = sorted(consumer.plans_dir.glob("plan_*.json"))
    result = {
        "catalog": str(catalog.path),
        "tickets_total": len(tickets),
        "tickets_valid": sum(1 for item in tickets if item["valid"]),
        "plans": len(plans),
        "plan_files": [str(path) for path in plans],
        "tickets": tickets,
        "shadow": consumer.shadow_summary(),
        "campaigns": [status.__dict__ for status in adapter.campaign_status()],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def command_shadow(args) -> int:
    catalog, consumer, _adapter = _services(args)
    plan_paths = [Path(path) for path in (args.plan or [])]
    if not plan_paths:
        plan_paths = sorted(consumer.plans_dir.glob("plan_*.json"))
    if not plan_paths:
        print("没有可消费的执行计划（var/dispatch_plans/plan_*.json 为空）。")
        return 0
    blocked = 0
    receipts = []
    for path in plan_paths:
        receipt = consumer.shadow_consume(path, receipts_dir=args.receipts)
        receipts.append({
            "plan": str(path), "run_id": receipt["run_id"],
            "decision": receipt["decision"], "reasons": receipt["reasons"],
        })
        blocked += 1 if receipt["decision"] != "ready" else 0
    print(json.dumps({
        "mode": "shadow", "execute": False, "plans": len(plan_paths),
        "ready": len(plan_paths) - blocked, "blocked": blocked,
        "receipts": str(Path(args.receipts or consumer.plans_dir / "shadow_receipts") /
                        "shadow_receipts.jsonl"),
        "items": receipts,
    }, ensure_ascii=False, indent=2))
    return 0


def command_write_status(args) -> int:
    if not args.approve_writeback:
        print("拒绝：必须显式传入 --approve-writeback（生产侧运维确认）。", file=sys.stderr)
        return 2
    if not args.operator.strip():
        print("拒绝：必须传入 --operator。", file=sys.stderr)
        return 2
    _catalog, consumer, _adapter = _services(args)
    ok, reason = consumer.record_status(
        args.ticket, args.status, output_dir=args.output_dir,
        error=args.error, evidence=f"{args.operator}: {args.evidence or 'operator write-back'}")
    print(json.dumps({"ok": ok, "reason": reason, "ticket": args.ticket,
                      "status": args.status, "operator": args.operator},
                     ensure_ascii=False, indent=2))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="FRReact production consumer (shadow first)")
    parser.add_argument("--catalog", help="覆盖桌面 SQLite 目录")
    parser.add_argument("--outbox", default=str(ROOT / "var" / "outbox"))
    parser.add_argument("--plans", default=str(ROOT / "var" / "dispatch_plans"))
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="只读查看工单/计划/影子回执/生产 campaign")
    status.set_defaults(func=command_status)

    shadow = sub.add_parser("shadow", help="影子消费计划（不执行、不改运行状态）")
    shadow.add_argument("--plan", action="append", help="指定 plan 文件，可重复；默认全部")
    shadow.add_argument("--receipts", help="回执目录（默认 plans/shadow_receipts）")
    shadow.set_defaults(func=command_shadow)

    write = sub.add_parser("write-status", help="生产执行后回写桌面状态（运维显式确认）")
    write.add_argument("--ticket", required=True)
    write.add_argument("--status", required=True,
                       choices=["QUEUED", "RUNNING", "PAUSED", "COMPLETED", "FAILED"])
    write.add_argument("--output-dir", default="")
    write.add_argument("--error", default="")
    write.add_argument("--operator", default="")
    write.add_argument("--evidence", default="")
    write.add_argument("--approve-writeback", action="store_true")
    write.set_defaults(func=command_write_status)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

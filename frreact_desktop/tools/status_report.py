#!/usr/bin/env python3
"""Report the desktop catalog and registered production campaigns."""
from __future__ import annotations

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from frreact_desktop import paths
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.diagnostics import failure_summary
from frreact_desktop.core.production_adapter import CampaignStatus, ProductionAdapter
from frreact_desktop.core.version import APP_VERSION, CATALOG_SCHEMA_VERSION


def main() -> int:
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--campaign-snapshot", type=Path,
                     help="Use this published all-phase cutoff for its matching production queue.")
    args = cli.parse_args()
    catalog = Catalog()
    summary = catalog.summaries()
    from collections import Counter
    from frreact_desktop.core.result_labels import missing_database
    database_counts = dict(Counter(row["database_id"] or missing_database(row)[0]
                                   for row in catalog.query("SELECT * FROM runs")))
    adapter = ProductionAdapter(catalog)
    statuses = adapter.campaign_status()
    snapshot = None
    if args.campaign_snapshot:
        state = json.loads(args.campaign_snapshot.read_bytes())
        if state.get("schema") not in ("frreact.active-jobs/1", "frreact.active-jobs/2"):
            raise ValueError("Unknown study snapshot")
        for campaign in (state, state.get("scipy_reference")):
            if campaign is None:
                continue
            match, = (i for i, s in enumerate(statuses) if Path(s.path).resolve()==Path(campaign["queue_path"]).resolve())
            active=campaign["active"]
            job=campaign["queue"].get(active)
            if job:
                status=job["state"]
                clock=job["accepted_clock_s"] if "accepted_clock_s" in job else job["runtime"]["clock_s"]
            else:
                counts=campaign["counts"]
                status=("FROZEN" if campaign.get("frozen_at") else "COMPLETED" if set(counts)=={"COMPLETED"}
                        else "FAILED" if "FAILED" in counts and "QUEUED" not in counts else "IDLE")
                clock=None
            if campaign.get("campaign_role")=="verification_geohistory" and not job:
                status=campaign["state"]
            statuses[match]=CampaignStatus(name=statuses[match].name,path=campaign["queue_path"],state=status,
                branch=active or "",accepted_s=clock,configured_ranks=campaign["configured_ranks"],
                current_task=job if campaign.get("campaign_role")=="verification_geohistory" else None,
                running_tasks=campaign.get("running_tasks",0))
        snapshot = {k:state.get(k) for k in ("updated_at", "active", "counts", "queue", "verified_stage_count",
                                              "state", "geology", "geological_stage_count", "preparation_status",
                "pending_dispatch", "pause_requested", "order", "next", "shared_fault",
                "queued_ct", "formal_sample_count", "queues", "running_tasks", "configured_ranks",
                "phase_review", "stage_responses", "stage_inheritance", "observation_comparison", "benchmark_composition",
                                              "paired_publications", "throughput", "campaign_role", "petsc_production")}
        if reference:=state.get("scipy_reference"):
            snapshot["scipy_reference"]={k:reference[k] for k in ("frozen_at","counts","verified_stage_count")}
    campaigns = [status.as_text() for status in statuses]
    failures = failure_summary(catalog)
    shadow_receipts = paths.VAR_DIR / "dispatch_plans" / "shadow_receipts" / "shadow_receipts.jsonl"
    shadow_count = 0
    shadow_ready = 0
    if shadow_receipts.is_file():
        import json as _json
        for _line in shadow_receipts.read_text(encoding="utf-8").splitlines():
            try:
                _item = _json.loads(_line)
            except ValueError:
                continue
            shadow_count += 1
            shadow_ready += 1 if _item.get("decision") == "ready" else 0
    cursors = [(row["key"], row["value"]) for row in catalog.query(
        "SELECT key,value FROM settings WHERE key LIKE 'scan_cursor:%'")]
    outbox = Path(paths.VAR_DIR) / "outbox"
    plans = Path(paths.VAR_DIR) / "dispatch_plans"
    releases = sorted((paths.DESKTOP_HOME / "dist/releases").glob("frreact-desktop-*.tar.gz"),
                      key=lambda archive:archive.stat().st_mtime_ns)
    release = None
    if releases:
        latest = releases[-1]
        sha_file = latest.with_name(latest.name + ".sha256")
        sha = sha_file.read_text().split()[0] if sha_file.is_file() else ""
        release = {"file": latest.name, "size_mb": round(latest.stat().st_size / 1e6, 1),
                   "sha256": sha}
    report = {
        "app_version": APP_VERSION,
        "catalog_schema_expected": CATALOG_SCHEMA_VERSION,
        "catalog": str(getattr(catalog, "path", "")),
        "counts": summary,
        "database_counts": database_counts,
        "campaigns": campaigns,
        "failure_counts": failures["counts"],
        "failure_total": failures["failed_total"],
        "scan_cursors": cursors,
        "wslg": Path("/mnt/wslg").exists(),
        "display": os.environ.get("DISPLAY", ""),
        "outbox_tickets": len(list(outbox.glob("*.json"))) if outbox.is_dir() else 0,
        "dispatch_plans": len(list(plans.glob("*.json"))) if plans.is_dir() else 0,
        "shadow_receipts": shadow_count,
        "shadow_ready": shadow_ready,
        "release": release,
        "generated_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(timespec="seconds"),
    }
    target_dir = Path(paths.VAR_DIR) / "status"
    target_dir.mkdir(parents=True, exist_ok=True)
    if snapshot:
        report["campaign_snapshot"] = snapshot
    (target_dir / "latest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = report["counts"]
    lines = [
        "# FRReact Desktop 状态报告（自动生成，只读）",
        "",
        f"- 生成时间：{report['generated_utc']}",
        f"- 版本：{APP_VERSION}；目录 schema：程序期望 {CATALOG_SCHEMA_VERSION}",
        f"- 目录：`{report['catalog']}`",
        f"- WSLg：{'可用' if report['wslg'] else '不可用（X11/Xvfb 回退）'}；"
        f"DISPLAY={report['display'] or '未设置'}",
        "",
        "## 科研索引",
        "",
        f"- 项目/样品/模型/版本：{counts['projects']}/{counts['samples']}/"
        f"{counts['models']}/{counts['revisions']}",
        f"- 运行：{counts['runs']}（完成 {counts['completed']}，"
        f"失败 {counts['by_status'].get('FAILED', 0)}，"
        f"排队 {counts['by_status'].get('QUEUED', 0)}，"
        f"运行中 {counts['by_status'].get('RUNNING', 0)}，"
        f"暂停 {counts['by_status'].get('PAUSED', 0)}，被替代 {counts['by_status'].get('SUPERSEDED',0)}）",
        f"- 场数据集/变量：{counts['field_sets']}/{counts['variables']}",
        f"- 数据库关联：{report['database_counts']}",
        f"- 失败/拒收：{report['failure_total']} 条 · {report['failure_counts']}",
        "",
        "## 生产安全",
        "",
        f"- 工单队列：{report['outbox_tickets']} 个；执行计划：{report['dispatch_plans']} 个；"
        f"影子回执：{report['shadow_receipts']} 个（ready {report['shadow_ready']}）",
    ]
    for campaign in campaigns:
        lines.append(f"- {campaign}")
    if snapshot:
        rate = snapshot["throughput"] or {}
        role="SciPy 参考历史" if snapshot.get("campaign_role")=="scipy_reference" else "正式历史"
        if snapshot.get("campaign_role")=="verification_geohistory":
            total=snapshot["counts"].get("COMPLETED",0)
            waiting=sum(s["state"]=="WAIT_INPUT" for s in snapshot["geology"])
            histories=sum(s.get("kind")=="geohistory" for s in snapshot["geology"])
            queued=snapshot.get("queued_ct",[])
            formal=snapshot.get("formal_sample_count",4)
            note=", ".join(q["sample"]+" "+q["execution"] for q in queued) or "无"
            lines.extend(["",f"软件基准完成 {total}/6，冷读回 {snapshot['verified_stage_count']}/12 个端点。"
                             f"地史正式样品 {histories+len(queued)}/{formal}，等待输入 {waiting} 项，独立原生队列 {len(queued)} 项（{note}）。"])
            for text in (snapshot.get("preparation_status"), (snapshot.get("phase_review") or {}).get("note")):
                if text:
                    lines.extend(["", text])
        if campaign:=snapshot.get("petsc_production"):
            lines.extend(["",f"PETSc 正式历史 {len(campaign['jobs'])} 条，当前 {campaign['active'] or '空闲'}，可恢复阶段端点 {campaign['verified_stage_count']}/36。"])
        if reference:=snapshot.get("scipy_reference"):
            lines.extend(["",f"本次正式队列数据截止 {snapshot['updated_at']}。SciPy 参考冻结于 {reference['frozen_at']}，"
                          f"已冷读回 {reference['verified_stage_count']} 个参考阶段端点。"])
        else:
            lines.extend(["", f"{role}数据截止 {snapshot['updated_at']}，已冷读回 {snapshot['verified_stage_count']} 个阶段端点。"])
        if "wall_s" in rate:
            first, last = rate["observations"][0], rate["observations"][-1]
            eta = rate["conditional_hours_to_target"]
            estimate = f"{eta:.2f} 小时" if eta is not None else "此窗尚无推进，待估"
            lines.append(f"从 {first['at']} 到 {last['at']}，有效速率 {rate['accepted_years_per_wall_hour']:.3f} "
                         f"研究年/墙钟小时。从窗末到本分支 {rate['target_year']} 年的条件估计为 {estimate}。")
    if report["scan_cursors"]:
        lines.append("")
        lines.append("## 外部扫描游标")
        for key, value in report["scan_cursors"]:
            lines.append(f"- `{key}` → `{value}`")
    lines.extend([
        "",
        "## 发布",
        "",
        (f"- {release['file']} · {release['size_mb']} MB · SHA-256 `{release['sha256']}`"
         if release else "- 暂无发布包"),
        "",
        "查看计算管理器中的阶段收据。",
    ])
    target = target_dir / "latest.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(target)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    catalog.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

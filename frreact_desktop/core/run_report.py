"""Read-only run report and filtered result-list export."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from .catalog import Catalog


def _one(catalog: Catalog, sql: str, params: tuple[Any, ...]) -> dict[str, Any] | None:
    rows = catalog.query(sql, params)
    return dict(rows[0]) if rows else None


def build_run_report(catalog: Catalog, run_id: str) -> dict[str, Any]:
    run = catalog.get_run(run_id)
    if not run:
        raise KeyError(run_id)
    run = dict(run)
    project = catalog.get_project(run["project_id"])
    sample_rows = (catalog.query("SELECT * FROM samples WHERE id=?", (run["sample_id"],))
                   if run["sample_id"] else [])
    revision_rows = (catalog.query("SELECT * FROM model_revisions WHERE id=?",
                                   (run["model_revision_id"],))
                     if run["model_revision_id"] else [])
    database = (_one(catalog, "SELECT * FROM databases WHERE id=?",
                     (run["database_id"],)) if run["database_id"] else None)
    scenario = (_one(catalog, "SELECT * FROM scenarios WHERE id=?",
                     (run["scenario_id"],)) if run["scenario_id"] else None)
    stages = [dict(row) for row in catalog.query(
        "SELECT * FROM run_stages WHERE run_id=? ORDER BY seq", (run_id,))]
    checkpoints = [dict(row) for row in catalog.query(
        "SELECT * FROM checkpoints WHERE run_id=? ORDER BY time_s", (run_id,))]
    fields = [dict(row) for row in catalog.field_sets(run_id)]
    for field in fields:
        field["variable_count"] = int(catalog.scalar(
            "SELECT COUNT(*) FROM variables WHERE field_set_id=?",
            (field["id"],)) or 0)
    artifacts = [dict(row) for row in catalog.artifacts(run_id)]
    params = {}
    try:
        params = json.loads(run.get("params_json") or "{}")
    except ValueError:
        pass
    children = [row["id"] for row in catalog.query(
        "SELECT id FROM runs WHERE parent_run_id=?", (run_id,))]
    overlay_rows = catalog.query("SELECT * FROM run_overlays WHERE run_id=?", (run_id,))
    overlay = dict(overlay_rows[0]) if overlay_rows else {}
    return {
        "generated_by": "FRReact Desktop",
        "run": run,
        "project": dict(project) if project else None,
        "sample": dict(sample_rows[0]) if sample_rows else None,
        "revision": dict(revision_rows[0]) if revision_rows else None,
        "database": database,
        "scenario": scenario,
        "stages": stages,
        "checkpoints": checkpoints,
        "field_sets": fields,
        "artifacts": artifacts,
        "children": children,
        "overlay": overlay,
        "params": params,
        "preflight": params.get("preflight_report") or params.get("preflight") or [],
    }


def report_markdown(report: dict[str, Any]) -> str:
    run = report["run"]
    lines = [f"# 运行报告 · {run['title'] or run['name']}", ""]
    lines += [
        f"- 运行 ID：`{run['id']}`",
        f"- 状态：{run['status']}",
        f"- 类型：{run['kind']} · 来源：{run['source']}",
        f"- 科学目的：{run['purpose'] or '—'}",
        f"- 项目：{(report['project'] or {}).get('title', '—')}",
        f"- 样品：{(report['sample'] or {}).get('title', '—')}",
        f"- 模型版本：{(report['revision'] or {}).get('name', '—')} "
        f"(hash {(report['revision'] or {}).get('content_hash', '')[:16]}…)",
        f"- 数据库：{(report['database'] or {}).get('name', '—')} "
        f"SHA {(run['database_sha256'] or '')[:16]}…",
        f"- 网格：{run['grid'] or '—'} · 求解器：{run['solver'] or '—'}",
        f"- 科学身份：`{run['identity_hash'] or '—'}`",
        f"- 输出目录：`{run['output_dir'] or '—'}`",
        f"- 创建/开始/结束：{run['created']} / {run['started_at'] or '—'} / "
        f"{run['finished_at'] or '—'}",
    ]
    if run.get("error"):
        lines.append(f"- 失败原因：{run['error']}")
    if (report.get("overlay") or {}).get("note"):
        lines.append(f"- 研究者备注：{report['overlay']['note']}")
    plan = run.get("parent_run_id") or run.get("parent_checkpoint")
    if plan:
        lines.append(f"- 父运行/检查点：{plan}")
    lines += ["", "## 流体阶段", ""]
    if report["stages"]:
        lines.append("| # | 名称 | 流体 | 温度 °C | 时长 s | 检查点 |")
        lines.append("|---|---|---|---|---|---|")
        for stage in report["stages"]:
            lines.append(
                f"| {stage['seq']} | {stage['name']} | {stage['fluid']} | "
                f"{stage['temperature_C']} | {stage['duration_s']} | "
                f"{stage['checkpoint'] or '—'} |")
    else:
        lines.append("（无阶段登记）")
    lines += ["", "## 场数据集与变量", ""]
    for field in report["field_sets"]:
        lines.append(
            f"- `{field['stage'] or field['name']}` · {field['format']} · "
            f"形状 {field['shape_json']} · 变量 {field['variable_count']} · "
            f"`{field['path']}`")
    if not report["field_sets"]:
        lines.append("（无场数据）")
    lines += ["", "## 检查点", ""]
    for checkpoint in report["checkpoints"]:
        lines.append(f"- {checkpoint['kind']} · t={checkpoint['time_s']} · "
                     f"`{checkpoint['path']}` · SHA {checkpoint['sha256'][:16]}…")
    if not report["checkpoints"]:
        lines.append("（无检查点）")
    lines += ["", "## 资产（文件摘要）", ""]
    for artifact in report["artifacts"]:
        lines.append(f"- {artifact['name']} · {artifact['role'] or artifact['kind']} · "
                     f"{artifact['size_bytes']} B · SHA {artifact['sha256'][:24]}… · "
                     f"`{artifact['path']}`")
    if not report["artifacts"]:
        lines.append("（无资产）")
    lines += ["", "## 预检记录", ""]
    for check in report["preflight"]:
        lines.append(f"- {check.get('status', '?')} · {check.get('label', '')}："
                     f"{check.get('message', '')}")
    if not report["preflight"]:
        lines.append("（无预检记录）")
    lines += ["", "## 关联运行", ""]
    lines.append(f"子运行：{', '.join(report['children']) or '—'}")
    lines += ["", "---", "本报告只读生成，不修改任何科研文件。"]
    return "\n".join(lines) + "\n"


def runs_csv(rows: list[Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["run_id", "title", "status", "kind", "project_id", "sample_id",
                     "scenario_id", "grid", "database_id", "accepted_s",
                     "field_sets", "created", "source"])
    for row in rows:
        writer.writerow([
            row["id"], row["title"] or row["name"], row["status"], row["kind"], row["project_id"],
            row["sample_id"], row["scenario_id"], row["grid"], row["database_id"],
            row["accepted_s"], row["field_set_count"], row["created"], row["source"],
        ])
    return buffer.getvalue()

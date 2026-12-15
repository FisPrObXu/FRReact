"""Read-only health checks for the desktop research index.

The catalog is an index over scientific files, never the files themselves.  This
module reports inconsistencies (orphan rows, duplicate scientific identities,
missing paths, invalid statuses) without modifying anything.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .catalog import Catalog
from .object_model import RUN_TRANSITIONS, RunStatus


def health_report(catalog: Catalog, *, deep_paths: bool = False,
                  path_limit: int = 5000) -> dict[str, Any]:
    counts = {
        table: int(catalog.scalar(f"SELECT COUNT(*) FROM {table}") or 0)
        for table in ("projects", "samples", "models", "model_revisions",
                      "databases", "experiments", "scenarios", "runs",
                      "run_stages", "checkpoints", "artifacts", "field_sets",
                      "variables", "analyses", "templates")
    }
    issues: list[str] = []
    warnings: list[str] = []

    orphan_checks = (
        ("samples", "project_id", "projects"),
        ("models", "project_id", "projects"),
        ("model_revisions", "model_id", "models"),
        ("runs", "project_id", "projects"),
        ("field_sets", "run_id", "runs"),
        ("variables", "field_set_id", "field_sets"),
        ("artifacts", "run_id", "runs"),
        ("checkpoints", "run_id", "runs"),
    )
    orphan_counts: dict[str, int] = {}
    for table, column, parent in orphan_checks:
        value = int(catalog.scalar(
            f"SELECT COUNT(*) FROM {table} t WHERE {column}<>'' AND NOT EXISTS"
            f" (SELECT 1 FROM {parent} p WHERE p.id=t.{column})") or 0)
        orphan_counts[table] = value
        if value:
            issues.append(f"{table}: {value} 条孤儿记录（{column} 指向不存在的 {parent}）")

    invalid_status = [dict(row) for row in catalog.query(
        "SELECT status, COUNT(*) AS n FROM runs GROUP BY status")]
    allowed = {status.value for status in RunStatus}
    bad_status = [row for row in invalid_status if row["status"] not in allowed]
    if bad_status:
        issues.append(f"运行状态非法：{bad_status}")

    duplicates = [dict(row) for row in catalog.query(
        "SELECT identity_hash, COUNT(*) AS n FROM runs"
        " WHERE identity_hash<>'' GROUP BY identity_hash HAVING n>1"
        " ORDER BY n DESC LIMIT 20")]
    if duplicates:
        warnings.append(
            f"科学身份重复组 {len(duplicates)} 个（历史重算/中断重试可能合法，"
            f"最大重复 {duplicates[0]['n']} 次）")

    missing: dict[str, int] = {}
    missing_samples: list[str] = []
    if deep_paths:
        for row in catalog.query(
                "SELECT id, path FROM field_sets LIMIT ?", (path_limit,)):
            path = str(row["path"] or "")
            source = path.split("::")[0] if "::" in path else path
            if source and not Path(source).is_file() and not Path(source).is_dir():
                missing["field_sets"] = missing.get("field_sets", 0) + 1
                if len(missing_samples) < 8:
                    missing_samples.append(source)
        for row in catalog.query(
                "SELECT id, output_dir FROM runs LIMIT ?", (path_limit,)):
            path = str(row["output_dir"] or "")
            if path and not Path(path).exists():
                missing["runs"] = missing.get("runs", 0) + 1
        if missing:
            issues.append(f"路径缺失：{missing}")
        if missing_samples:
            warnings.append("缺失样例：" + "；".join(missing_samples))

    by_status = Counter()
    for row in catalog.query("SELECT status, COUNT(*) n FROM runs GROUP BY status"):
        by_status[str(row["status"])] = int(row["n"])
    by_format = Counter()
    for row in catalog.query("SELECT format, COUNT(*) n FROM field_sets GROUP BY format"):
        by_format[str(row["format"])] = int(row["n"])
    production = catalog.query(
        "SELECT COUNT(*) n FROM runs WHERE kind IN ('production','candidate')")
    imported_runs = catalog.scalar("SELECT COUNT(*) FROM runs WHERE source='imported'")
    return {
        "counts": counts,
        "orphans": orphan_counts,
        "by_status": dict(by_status),
        "by_format": dict(by_format),
        "production_runs": int(production[0]["n"] if production else 0),
        "imported_runs": int(imported_runs or 0),
        "duplicate_identities": duplicates,
        "issues": issues,
        "warnings": warnings,
        "deep_paths": deep_paths,
    }


def repair_run_output_dirs(catalog: Catalog, *, limit: int = 5000) -> dict[str, Any]:
    """Index-only repair: point stale run output_dir values at their manifest dir.

    Scientific files are never moved or rewritten; only the catalog path column is
    updated, and every change is audited.
    """
    repaired = 0
    skipped = 0
    for row in catalog.query(
            "SELECT id, output_dir, manifest_path FROM runs"
            " WHERE output_dir<>'' AND manifest_path<>'' LIMIT ?", (limit,)):
        current = Path(str(row["output_dir"]))
        if current.exists():
            continue
        manifest = Path(str(row["manifest_path"]).split("::")[0])
        parent = manifest.parent
        if not parent.is_dir() or not manifest.is_file():
            skipped += 1
            continue
        catalog.execute("UPDATE runs SET output_dir=? WHERE id=?",
                        (str(parent), row["id"]))
        catalog.audit("repair_output_dir", "run", row["id"],
                      {"from": str(current), "to": str(parent),
                       "reason": "manifest location is authoritative"})
        repaired += 1
    return {"repaired": repaired, "skipped": skipped}


def report_text(report: dict[str, Any]) -> str:
    counts = report["counts"]
    lines = [
        "FRReact Desktop 科研索引健康检查（只读）",
        "",
        f"项目 {counts['projects']} · 样品 {counts['samples']} · "
        f"模型 {counts['models']} · 版本 {counts['model_revisions']} · "
        f"数据库 {counts['databases']}",
        f"运行 {counts['runs']}（正式/候选 {report['production_runs']}，"
        f"导入 {report['imported_runs']}）· 检查点 {counts['checkpoints']}",
        f"场数据集 {counts['field_sets']} · 动态变量 {counts['variables']} · "
        f"资产 {counts['artifacts']} · 分析方案 {counts['analyses']} · "
        f"模板 {counts['templates']}",
        f"状态：{report['by_status']}",
        f"场格式：{report['by_format']}",
        "",
        "问题：" + ("无" if not report["issues"] else ""),
    ]
    lines.extend(f"  ✗ {item}" for item in report["issues"])
    lines.append("警告：" + ("无" if not report["warnings"] else ""))
    lines.extend(f"  ! {item}" for item in report["warnings"])
    if not report["deep_paths"]:
        lines.append("")
        lines.append("（浅检查：未逐文件验证路径；使用 --deep 可检查文件存在性）")
        lines.append("索引路径修复：scripts/check_catalog.py --deep --fix-paths")
    return "\n".join(lines)

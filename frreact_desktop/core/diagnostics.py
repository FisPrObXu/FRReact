"""Failure-result management: categorize failed runs and surface diagnostics."""
from __future__ import annotations

from collections import Counter
from typing import Any

from .catalog import Catalog

CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("数据库/矿物相", ("数据库", "矿物", "database", "mineral", "phase")),
    ("输入/冻结参数", ("冻结", "输入", "frozen", "input", "identity")),
    ("MPI/外部求解器", ("mpiexec", "mpi ", "mpi_", "phreeqcrm", "runcells", "run_cells",
                          "command '")),
    ("收敛/求解器", ("收敛", "convergence", "solver", "迭代", "diverg")),
    ("耦合平衡/质量守恒", ("balance", "coupled", "mass", "solvent", "守恒", "平衡")),
    ("压力域/水力", ("pressure domain", "liquid pressure", "压力", "hydraulic")),
    ("执行环境/文件", ("unc lock", "file", "文件", "artifact", "draft registration")),
    ("检查点/恢复", ("checkpoint", "检查点", "restore", "resume")),
    ("资源/磁盘", ("内存", "磁盘", "memory", "disk", "资源", "budget")),
    ("权限/调度", ("权限", "permission", "scheduler", "mpi")),
    ("数值/网格", ("网格", "grid", "nan", "overflow", "数值")),
]

HINTS = {
    "数据库/矿物相": "检查数据库相容性（缺失矿物相/组分基不同）；必要时更换数据库并新建模型版本。",
    "输入/冻结参数": "核对模型版本、数据库 SHA 与冻结输入；科学条件变化应建立新的运行身份。",
    "收敛/求解器": "检查时间步/网格/温压边界，先降网格或缩短阶段做诊断运行。",
    "检查点/恢复": "确认检查点文件可读、时间与父运行一致；不要删除生产检查点。",
    "资源/磁盘": "检查资源预算与磁盘；降低并行/网格后重新预检。",
    "权限/调度": "检查运行目录权限与调度账号；正式提交须由生产侧执行。",
    "数值/网格": "检查网格与边界几何；关注 NaN/越界单元。",
    "MPI/外部求解器": "检查 mpiexec/PETSc/PhreeqcRM 环境与并行资源；不要改动生产 MPI 配置。",
    "耦合平衡/质量守恒": "检查耦合步质量守恒与边界通量；可缩短阶段做诊断运行。",
    "压力域/水力": "检查初始/边界压力与水力反馈参数，确认液相压力在允许域内。",
    "执行环境/文件": "检查输入文件/目录锁与权限；Windows UNC 锁问题应在生产侧处理。",
    "其他/未知": "查看日志尾部与预检记录；必要时生成调度工单由值班人员核对。",
}


def categorize_error(error: str) -> str:
    text = (error or "").lower()
    for category, keywords in CATEGORY_RULES:
        if any(keyword.lower() in text for keyword in keywords):
            return category
    return "其他/未知"


def failure_summary(catalog: Catalog, project_id: str | None = None,
                    limit: int = 500) -> dict[str, Any]:
    params: list[Any] = []
    where = "r.status IN ('FAILED','REJECTED')"
    if project_id:
        where += " AND r.project_id=?"
        params.append(project_id)
    rows = catalog.query(
        f"SELECT r.* FROM runs r WHERE {where} ORDER BY r.updated DESC LIMIT ?",
        tuple(params + [limit]))
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        item = dict(row)
        category = categorize_error(str(item.get("error") or ""))
        item["category"] = category
        groups.setdefault(category, []).append(item)
    counts = {category: len(items) for category, items in groups.items()}
    return {
        "failed_total": len(rows),
        "counts": dict(sorted(counts.items(), key=lambda pair: -pair[1])),
        "groups": groups,
        "hints": {category: HINTS[category] for category in groups},
        "limit": limit,
    }


def summary_text(summary: dict[str, Any]) -> str:
    lines = [f"失败/拒收运行：{summary['failed_total']} 条"]
    if not summary["counts"]:
        lines.append("没有失败运行。")
        return "\n".join(lines)
    lines.append("")
    for category, count in summary["counts"].items():
        lines.append(f"- {category}：{count} 条")
        lines.append(f"  建议：{summary['hints'].get(category, '')}")
    return "\n".join(lines)

"""Side-by-side scientific parameter comparison of two runs."""
from __future__ import annotations

import json
from typing import Any

from .catalog import Catalog


def _params(run: dict[str, Any]) -> dict[str, Any]:
    try:
        return json.loads(run.get("params_json") or "{}")
    except ValueError:
        return {}


def _project(catalog: Catalog, project_id: str) -> str:
    rows = catalog.query("SELECT title,name FROM projects WHERE id=?", (project_id,))
    return (rows[0]["title"] or rows[0]["name"]) if rows else project_id


def compare_runs(catalog: Catalog, run_a: str, run_b: str) -> dict[str, Any]:
    first = catalog.get_run(run_a)
    second = catalog.get_run(run_b)
    if not first or not second:
        raise KeyError("run not found")
    a, b = dict(first), dict(second)
    pa, pb = _params(a), _params(b)
    stages_a = pa.get("stages") or pa.get("request", {}).get("stages") or []
    stages_b = pb.get("stages") or pb.get("request", {}).get("stages") or []
    rows: list[dict[str, Any]] = []

    def add(label: str, va: Any, vb: Any, group: str = "") -> None:
        rows.append({"group": group, "label": label,
                     "a": "" if va is None else str(va),
                     "b": "" if vb is None else str(vb),
                     "same": va == vb})

    add("标题", a["title"], b["title"], "运行")
    add("状态", a["status"], b["status"], "运行")
    add("类型", a["kind"], b["kind"], "运行")
    add("项目", _project(catalog, a["project_id"]),
        _project(catalog, b["project_id"]), "运行")
    add("科学身份", a["identity_hash"], b["identity_hash"], "身份")
    add("模型版本", a["model_revision_id"], b["model_revision_id"], "身份")
    add("数据库", a["database_id"], b["database_id"], "身份")
    add("数据库 SHA-256", a["database_sha256"], b["database_sha256"], "身份")
    add("父运行", a["parent_run_id"], b["parent_run_id"], "身份")
    add("求解器", a["solver"], b["solver"], "计算")
    add("软件版本", a["software_version"], b["software_version"], "计算")
    add("网格", a["grid"], b["grid"], "计算")
    add("模拟时间 s", a["accepted_s"], b["accepted_s"], "计算")
    for key in ("inlet", "outlet", "mode", "inlet_flow_m3_s",
                "temperature_C", "pressure_Pa", "hydraulic_feedback",
                "porosity", "permeability_m2"):
        va = pa.get(key)
        vb = pb.get(key)
        if va is None and isinstance(pa.get("request"), dict):
            va = pa["request"].get(key)
        if vb is None and isinstance(pb.get("request"), dict):
            vb = pb["request"].get(key)
        add(key, va, vb, "物理条件")
    add("流体阶段数", len(stages_a), len(stages_b), "阶段")
    count = max(len(stages_a), len(stages_b))
    for index in range(count):
        sa = stages_a[index] if index < len(stages_a) else {}
        sb = stages_b[index] if index < len(stages_b) else {}
        add(f"阶段 {index + 1} 流体", sa.get("fluid"), sb.get("fluid"), "阶段")
        add(f"阶段 {index + 1} 温度 °C", sa.get("temperature_C"),
            sb.get("temperature_C"), "阶段")
        add(f"阶段 {index + 1} 时长 s", sa.get("duration_s"),
            sb.get("duration_s"), "阶段")
    different = [row for row in rows if not row["same"]]
    return {
        "a": {"id": a["id"], "title": a["title"]},
        "b": {"id": b["id"], "title": b["title"]},
        "rows": rows,
        "different": different,
        "same_identity": a["identity_hash"] == b["identity_hash"] and bool(a["identity_hash"]),
    }


def summary_text(result: dict[str, Any]) -> str:
    if result["same_identity"]:
        return "两次运行的科学研究身份相同（同输入/同条件）。"
    return (f"共 {len(result['rows'])} 项参数，差异 {len(result['different'])} 项；"
            "红色行为不同参数。")

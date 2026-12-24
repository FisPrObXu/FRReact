"""Experiment Designer: factor definitions, matrix generation and preflight preview.

No experiment matrix may be silently expanded: the designer caps the number of
variants and the preview shows, before submission, exactly how many calculations
would run, which results can be reused and which databases/solvers are involved.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from typing import Any

from .governance import ComputeService, RunRequest, PreflightReport
from .object_model import scientific_hash
from .databases import requires_ht_adapter
from .authoring import derive, detach, recipes, resolve_stages

MAX_VARIANTS = 200


@dataclass
class Factor:
    key: str
    label: str
    description: str
    values: list[str]

    def __post_init__(self) -> None:
        self.values = [str(value).strip() for value in self.values if str(value).strip()]


#: Relative mineral-inventory presets for multi-rock comparison experiments.
#: Values are multipliers applied to the model's existing initial inventory;
#: they are deliberately generic experiment presets, not calibrated rock data.
ROCK_PRESETS: dict[str, dict[str, float]] = {
    "花岗质（相对）": {"Quartz": 1.4, "K-feldspar": 1.2, "Albite": 1.0,
                    "Muscovite": 0.8, "Calcite": 0.2, "Pyrite": 0.10},
    "玄武质（相对）": {"Quartz": 0.2, "Albite": 1.2, "Pyroxene": 1.0,
                    "Calcite": 0.3, "Pyrite": 0.20},
    "碳酸盐质（相对）": {"Quartz": 0.1, "Calcite": 2.0, "Dolomite": 1.5,
                     "Muscovite": 0.2, "Pyrite": 0.05},
    "泥质（相对）": {"Quartz": 0.8, "Muscovite": 1.4, "Kaolinite": 1.5,
                  "Calcite": 0.4, "Pyrite": 0.20},
}


def _base_mineral(name: str) -> str:
    return str(name or "").split("(")[0].strip()


def factor_catalog(databases: list[dict[str, Any]] | None = None) -> dict[str, Factor]:
    database_values = [str(db["id"]) for db in (databases or [])
                       if db.get("id") and not requires_ht_adapter(db["id"])]
    return {
        "grid": Factor("grid", "网格分辨率", "原生计算网格的分辨率（不是可视化插值）",
                       ["25", "50", "75"]),
        "temperature": Factor("temperature", "温度历史",
                              "每个流体阶段的温度，逗号分隔；按阶段顺序应用",
                              ["280,265,300", "300,300,300", "250,250,250"]),
        "pressure": Factor("pressure", "压力条件",
                           "系统压力 Pa；用于不同温压历史对照",
                           ["19000000", "15000000", "25000000"]),
        "duration": Factor("duration", "阶段时长倍率",
                           "对全部流体阶段时长统一缩放（时间演化/敏感性）",
                           ["1.0", "0.5", "2.0"]),
        "fluids": Factor("fluids", "流体顺序",
                         "流体阶段名称序列，逗号分隔", ["A,MIX2,B", "B,MIX1,A", "A,B"]),
        "flow": Factor("flow", "定流量 m³/s", "入口体积流量", []),
        "boundary": Factor("boundary", "边界条件",
                           "inlet/outlet 与驱动模式", ["discharge", "pressure"]),
        "feedback": Factor("feedback", "水力反馈模式",
                           "反应-水力耦合方式", ["dynamic", "fixed-discharge"]),
        "inventory": Factor("inventory", "矿物库存倍率",
                            "对模型初始矿物库存整体缩放（有限库存）", ["1.0", "0.5", "2.0"]),
        "database": Factor("database", "热力学数据库",
                           "在不同数据库之间对照（必须已登记）", database_values),
        "rock": Factor("rock", "原岩组合（相对库存预设）",
                       "对已有矿物库存应用相对倍率；用于对照，不代表实测岩相",
                       list(ROCK_PRESETS)),
    }


@dataclass
class Variant:
    label: str
    spec: dict[str, Any]
    grid: int
    database_id: str
    identity_hash: str = ""
    mpi_ranks: int | None = None
    component_groups: int = 1

    def as_text(self) -> str:
        return self.label


def _apply_factor(spec: dict[str, Any], key: str, value: str | list[str]) -> dict[str, Any]:
    spec = copy.deepcopy(spec)
    if key in ("rock", "inventory") and spec.get("ct_source"):
        raise ValueError("请在模型中逐区调整固相比例和孔隙率")
    if key == "grid":
        size = int(value)
        spec["grid"] = {"nx": size, "ny": size, "nz": size}
    elif key == "temperature":
        temps = [float(v) for v in (value if isinstance(value, list) else value.split(","))]
        stages = spec.get("stages") or []
        if len(temps) != len(stages):
            raise ValueError("每个阶段应各有一个温度")
        for stage, temp in zip(stages, temps):
            stage["temperature_C"] = temp
    elif key == "pressure":
        spec["pressure_Pa"] = float(value)
    elif key == "duration":
        scale = float(value)
        for stage in spec.get("stages") or []:
            if stage.get("duration_s") is not None:
                stage["duration_s"] = float(stage["duration_s"]) * scale
    elif key == "fluids":
        fluids = value if isinstance(value, list) else [v.strip() for v in value.split(",")]
        stages = spec.get("stages") or []
        if len(fluids) != len(stages):
            raise ValueError("每个阶段应各有一个配方")
        for stage, fluid in zip(stages, fluids):
            stage["fluid"] = fluid
    elif key == "flow":
        spec["boundary"].pop("darcy_m_s", None)
        spec["boundary"].update(mode="discharge", inlet_flow_m3_s=float(value))
    elif key == "boundary":
        boundary = spec.get("boundary") or {}
        if value != "discharge":
            boundary.pop("darcy_m_s", None)
        boundary["mode"] = value
        spec["boundary"] = boundary
    elif key == "feedback":
        spec["hydraulic_feedback"] = value
    elif key == "inventory":
        scale = float(value)
        for mineral in spec.get("minerals", []):
            if mineral.get("inventory_mol") is not None:
                mineral["inventory_mol"] = round(float(mineral["inventory_mol"]) * scale, 6)
    elif key == "rock":
        profile = ROCK_PRESETS.get(value) or {}
        for mineral in spec.get("minerals", []):
            factor = profile.get(_base_mineral(mineral.get("name", "")))
            if factor is not None and mineral.get("inventory_mol") is not None:
                mineral["inventory_mol"] = round(
                    float(mineral["inventory_mol"]) * float(factor), 6)
        spec.setdefault("rock", {})["name"] = value
        spec["rock"]["preset"] = value
        spec["rock"]["preset_note"] = "相对库存倍率预设，仅用于多原岩对照实验"
    return spec


def build_variants(base_spec: dict[str, Any], factors: dict[str, list],
                   databases: list[dict[str, Any]] | None = None,
                   max_variants: int = MAX_VARIANTS) -> list[Variant]:
    """Cartesian product of selected factors, capped and labelled.

    ``factors`` maps factor key -> selected values.  A factor with zero or one
    value contributes no branching (one-factor-at-a-time experiments are simply
    a single selected factor).
    """
    active = {key: values for key, values in factors.items() if values}
    if "flow" in active and "pressure" in active.get("boundary", []):
        raise ValueError("入口定流量与定压差不能用于同一方案")
    keys = [key for key in active if key != "database"]
    value_lists = [active[key] for key in keys]
    database_values = active.get("database") or [_database_of(base_spec, databases)]
    total = 1
    for values in value_lists:
        total *= max(1, len(values))
    total *= max(1, len(database_values))
    if total > max_variants:
        raise ValueError(
            f"实验矩阵包含 {total} 个方案，超过上限 {max_variants}；"
            "请减少因子取值或拆分实验")
    variants: list[Variant] = []
    for combination in itertools.product(*value_lists) if value_lists else [()]:
        spec = copy.deepcopy(base_spec)
        labels: list[str] = []
        for key, value in zip(keys, combination):
            spec = _apply_factor(spec, key, value)
            shown = " → ".join(map(str, value)) if isinstance(value, list) else str(value)
            labels.append(f"{key}={shown}")
        for database_id in database_values:
            variant_spec = copy.deepcopy(spec)
            if database_id:
                variant_spec["database_id"] = database_id
            if variant_spec.get("authoring_mode") == "ct-conditioned":
                variant_spec["solutions"] = recipes(variant_spec)
                detach(variant_spec)
                derive(variant_spec)
                resolve_stages(variant_spec)
            label = " · ".join(labels + ([f"db={database_id}"] if len(database_values) > 1 else []))
            variants.append(Variant(
                label=label or "基准方案",
                spec=variant_spec,
                grid=int((variant_spec.get("grid") or {}).get("nx") or 25),
                database_id=database_id or "",
                identity_hash=scientific_hash(variant_spec),
            ))
    return variants


def _database_of(spec: dict[str, Any], databases: list[dict[str, Any]] | None) -> str:
    if spec.get("database_id"):
        return str(spec["database_id"])
    if spec.get("authoring_mode") == "ct-conditioned":
        return ""
    for db in databases or []:
        if db.get("id") and not requires_ht_adapter(db["id"]):
            return str(db["id"])
    return ""


def request_from_variant(project_id: str, revision_id: str, variant: Variant,
                         *, purpose: str = "", kind: str = "candidate",
                         parent_run_id: str = "", parent_checkpoint: str = "") -> RunRequest:
    spec = variant.spec
    stages = [dict(stage) for stage in spec.get("stages") or []]
    return RunRequest(
        project_id=project_id, model_revision_id=revision_id,
        database_id=variant.database_id or str(spec.get("database_id") or ""),
        title=variant.label, purpose=purpose or "实验矩阵方案",
        kind=kind, grid=variant.grid,
        mpi_ranks=variant.mpi_ranks, requested_cores=variant.mpi_ranks or 1,
        component_groups=variant.component_groups,
        boundary=dict(spec.get("boundary") or {}),
        temperature_C=stages[0].get("temperature_C") if stages else None,
        sample_id=(spec.get("ct_source") or {}).get("sample_id", ""),
        stages=stages,
        fluid_sequence=[str(stage.get("fluid")) for stage in stages],
        physics={"hydraulic_feedback": spec.get("hydraulic_feedback"),
                 "porosity": spec.get("porosity"),
                 "permeability_m2": spec.get("permeability_m2")},
        parent_run_id=parent_run_id, parent_checkpoint=parent_checkpoint,
        spec=spec,
    )


@dataclass
class PreviewRow:
    label: str
    database: str
    grid: int
    fluids: str
    identity: str
    approved: bool
    duplicate: bool
    reusable_run_id: str
    estimated_seconds: float | None
    warnings: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    preflight: PreflightReport | None = None


@dataclass
class Preview:
    rows: list[PreviewRow] = field(default_factory=list)
    total: int = 0
    runnable: int = 0
    reusable: int = 0
    blocked: int = 0
    estimated_seconds: float = 0.0

    def summary_text(self) -> str:
        return (f"共 {self.total} 个方案：需执行 {self.runnable}，可复用 {self.reusable}，"
                f"受阻 {self.blocked}；预计求解时间 {self.estimated_seconds / 60:.1f} 分钟")


def preview(compute: ComputeService, project_id: str, revision_id: str,
            variants: list[Variant], *, kind: str = "candidate") -> Preview:
    result = Preview(total=len(variants))
    for variant in variants:
        request = request_from_variant(project_id, revision_id, variant, kind=kind)
        report = compute.preflight(request)
        row = PreviewRow(
            label=variant.label,
            database=request.database_id,
            grid=request.grid,
            fluids=" → ".join(request.fluid_sequence),
            identity=report.identity_hash,
            approved=report.approved,
            duplicate=report.duplicate,
            reusable_run_id=report.reusable_run_id,
            estimated_seconds=report.estimated_seconds,
            warnings=[f"{c.label}: {c.message}" for c in report.warnings],
            failures=[f"{c.label}: {c.message}" for c in report.failures],
            preflight=report,
        )
        result.rows.append(row)
        if row.duplicate:
            result.reusable += 1
        elif row.approved:
            result.runnable += 1
            result.estimated_seconds += row.estimated_seconds or 0.0
        else:
            result.blocked += 1
    return result

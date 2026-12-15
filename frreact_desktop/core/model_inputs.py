"""Material and initial-state checks shared by Model Builder and preflight."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ModelIssue:
    key: str
    kind: str
    message: str


def finite_between(value, lower, upper) -> bool:
    return type(value) in (int, float) and isfinite(value) and lower <= value <= upper


def review_model_inputs(spec: dict) -> list[ModelIssue]:
    """Check provided physical values and expose unassigned CT model properties."""
    issues = []

    def issue(key, kind, message):
        issues.append(ModelIssue(key, kind, message))

    ct = spec.get("ct_source") or {}
    if not ct:
        issue("ct_source", "missing", "尚未绑定已登记的 A 端 CT 结构")
    elif ct.get("structure_status") != "verified":
        issue("ct_source", "missing", "A 端结构包仍有完整性或坐标缺项")

    if spec.get("apertures"):
        from .authoring import aperture_key
        if spec["apertures"]["dependencies"] != aperture_key(spec):
            issue("apertures", "inconsistent", "网格、轴向或孔隙分区已变，请按目标 CT 重算孔喉")
    assignments = spec.get("materials") or []
    class_ids = [str(row.get("label", "")) for row in assignments]
    expected = set(ct.get("class_voxel_counts", {}))
    if ct and not expected:
        issue("materials", "missing", "缺少 ROI 内的分类标签")
    if expected-set(class_ids):
        issue("materials", "missing", "尚未赋值的 CT 类别：" + "、".join(sorted(expected-set(class_ids))))
    if len(class_ids) != len(set(class_ids)) or set(class_ids)-expected:
        issue("materials", "inconsistent", "存在重复类别或类别不在绑定的 CT 标签中")
    minerals = {row.get("name"): row for row in spec.get("minerals", [])}
    if len(minerals) != len(spec.get("minerals", [])) or not all(minerals):
        issue("mineral_inventory", "inconsistent", "矿相名为空或重复")
    if "solutions" in spec:
        from .authoring import phase_names
        if len(set(phase_names(spec))) != len(minerals):
            issue("minerals", "inconsistent", "多个矿相指向同一数据库相")
        if not spec.get("class_inventory_mol"):
            issue("mineral_inventory", "missing", "请核对体素尺寸、灰度区孔隙率和固相分数和")
        if any(m.get("finite") is not True for m in minerals.values()):
            issue("mineral_inventory", "missing", "CT 模型需要有限库存")
    restricted = set()
    for row in assignments:
        label = row.get("label")
        initial = row.get("initial_state")
        interpretation = row.get("interpretation", "")
        if row.get("material_kind") == "pore" and initial != "observed_void":
            issue("materials", "inconsistent", f"类别 {label} 孔隙应选择观测孔隙")
        if "solutions" in spec and label is not None:
            from .material_rules import check_rules
            try:
                check_rules(row, minerals)
            except ValueError as exc:
                issue("materials", "inconsistent", str(exc))
        if initial in ("reopened", "observed_void") and not row.get("flow_enabled", True):
            issue("materials", "inconsistent", f"类别 {label} 完全孔隙应开启导流")
        if "solutions" in spec and row.get("material_kind") in ("rock", "dense") and (
                initial != "retained" or row.get("porosity") == 1):
            issue("materials", "inconsistent", f"类别 {label} 需保留固体并核对孔隙率")
        bulk = row.get("porosity")
        throat = row.get("throat_fraction")
        k = row.get("permeability_m2")
        mineral = row.get("solid_mineral_fractions") or {}
        if (not row.get("name") or not interpretation or not row.get("hydraulic_domain")
                or initial not in ("retained", "partial_removal", "reopened", "observed_void")):
            issue("materials", "missing", f"类别 {label} 缺少名称、物理解释、条件初态或化学接触设置")
        missing = [name for value, name in ((bulk, "孔隙率"), (throat, "孔喉容量"),
                                            (k, "渗透率")) if value is None]
        if missing:
            issue("material_physics", "missing",
                  f"类别 {label} 尚需" + "、".join(missing))
        elif (not finite_between(bulk, 0., 1.) or not finite_between(throat, 0., bulk)
              or not finite_between(k, 0., float("inf"))):
            issue("material_physics", "physical", f"类别 {label} 的孔隙率、孔喉容量或渗透率不合法")
        if finite_between(bulk, 0., 1.) and bulk < 1. and not mineral:
            issue("mineral_inventory", "missing", f"类别 {label} 仍含固体，需提供矿物组成")
        if mineral:
            if (any(name not in minerals or not finite_between(value, 0., 1.)
                    for name, value in mineral.items())):
                issue("mineral_inventory", "physical", f"类别 {label} 存在未知矿相或非法体积分数")
            elif abs(sum(mineral.values())-1.) > 1e-8:
                issue("mineral_inventory", "physical", f"类别 {label} 的固体内部体积分数之和须为 1")
        if initial in ("reopened", "observed_void") and bulk is not None and (bulk != 1. or mineral):
            issue("material_physics", "physical", f"类别 {label} 的完全孔隙初态需为零固体、孔隙率 1")
        exponent = row.get("permeability_exponent")
        if exponent is not None and (not finite_between(exponent, 0., float("inf")) or not exponent):
            issue("local_feedback", "physical", f"类别 {label} 的渗透率反馈指数须为正有限数")
        local = row.get("restricted_precipitation_phases", [])
        for name in local:
            if name in restricted or minerals.get(name, {}).get("permission") not in ("equilibrium", "precipitate_only"):
                issue("local_feedback", "inconsistent", f"{name} 需要唯一限域类别和可沉淀的反应权限")
            restricted.add(name)
        if local and (not exponent or not finite_between(bulk, 0., 1.) or not bulk):
            issue("local_feedback", "missing", f"类别 {label} 的限域沉淀需要正孔隙率及渗透率反馈指数")
        if local and row.get("hydraulic_domain") == "不可达":
            issue("local_feedback", "inconsistent", f"类别 {label} 不可达，不能指定为沉淀区")
        if local and spec.get("hydraulic_feedback") == "off":
            issue("local_feedback", "inconsistent", f"类别 {label} 已登记限域沉淀，但全局水力反馈为关闭")

    for mineral in spec.get("minerals", []):
        name = mineral.get("name", "")
        if not finite_between(mineral.get("inventory_mol"), 0., float("inf")):
            issue("mineral_inventory", "physical", f"{name} 的有限库存需为非负有限量")
        if not finite_between(mineral.get("molar_volume_m3_mol"), 0., float("inf")) or not mineral.get("molar_volume_m3_mol"):
            issue("mineral_inventory", "missing", f"{name} 缺少有效的摩尔体积")
        if mineral.get("permission") not in ("fixed", "equilibrium", "dissolve_only", "precipitate_only"):
            issue("mineral_inventory", "missing", f"{name} 缺少反应权限")

    grid = spec.get("grid") or {}
    xyz = [grid.get(axis) for axis in ("nx","ny","nz")]
    native = ct.get("native_shape_zyx")
    if any(type(n) is not int or n <= 0 for n in xyz):
        issue("ct_grid", "missing", "需明确三个轴的反应网格数")
    elif native and any(size % n for size,n in zip(native[::-1],xyz,strict=True)):
        issue("ct_grid", "inconsistent", "原生 CT 与反应网格无法用当前整数嵌套映射")
    for key, label, low in (("temperature_C","初始温度",-273.15),("pressure_Pa","初始绝对压力",0.)):
        if not finite_between(spec.get(key), low, float("inf")) or spec[key] == low:
            issue("initial_state", "physical", f"{label}缺失或超出物理范围")
    composition = (spec.get("fluid") or {}).get("composition") or {}
    if "solutions" in spec and not (spec.get("fluid") or {}).get("unit"):
        issue("water_chemistry", "missing", "初始流体缺少浓度单位")
    if not composition or any(not key or not finite_between(value, 0., float("inf"))
                              for key, value in composition.items()):
        issue("water_chemistry", "missing", "初始流体需提供有单位的非负有限组分")
    boundary = spec.get("boundary") or {}
    mode = boundary.get("mode")
    if "darcy_m_s" in boundary:
        from .authoring import inlet_area
        area = inlet_area(spec)
        if (not area or not finite_between(boundary["darcy_m_s"], 0., float("inf"))
                or boundary["darcy_m_s"] * area != boundary.get("inlet_flow_m3_s") or mode != "discharge"):
            issue("boundary", "inconsistent", "请核对 Darcy 通量、入口面积与体积流量")
    if mode not in ("discharge", "pressure"):
        issue("boundary", "missing", "选择定流量或定压差的驱动方式")
    else:
        key, label = (("inlet_flow_m3_s", "入口流量") if mode == "discharge"
                      else ("pressure_drop_Pa", "压差"))
        if not finite_between(boundary.get(key), 0., float("inf")) or not boundary[key]:
            issue("boundary", "missing", f"{label}须为正有限值")
    if not boundary.get("inlet") or not boundary.get("outlet") or boundary["inlet"] == boundary["outlet"]:
        issue("boundary", "missing", "需明确不同的入口和出口")
    for index, stage in enumerate(spec.get("stages") or [], start=1):
        if "solutions" in spec:
            recipe = spec["solutions"].get(stage.get("fluid")) or {}
            if not recipe.get("unit") or not recipe.get("composition") or any(
                    not k or not finite_between(v, 0., float("inf")) for k, v in recipe.get("composition", {}).items()):
                issue("stages", "missing", f"阶段 {index} 缺少有效配方及单位")
        if stage.get("transport_steps") is not None and (
                type(stage["transport_steps"]) is not int or stage["transport_steps"] <= 0):
            issue("stages", "physical", f"阶段 {index} 输运步数须为正整数或留空")
        duration = stage.get("duration_s")
        if not finite_between(duration, 0., float("inf")) or not duration:
            issue("stages", "missing", f"阶段 {index} {stage.get('fluid', '')} 需给定正的历时 (s)")
        temperature = stage.get("temperature_C")
        if not finite_between(temperature, -273.15, float("inf")) or temperature == -273.15:
            issue("stages", "physical", f"阶段 {index} {stage.get('fluid', '')} 需给定有效温度 (°C)")
    return issues

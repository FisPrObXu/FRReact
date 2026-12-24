"""Shared chemistry configuration for Model Builder, Experiment Designer and CLI."""
from copy import deepcopy
from frreact_core.geochemistry.v250.gem_mapping import mineral_names, resolve, validate
from frreact_core.geochemistry.v250.gem_system import (
    GEMS, PHREEQC, check_tp, engine, fingerprint, require, verified,
)

LEGACY = "frreact.chemistry-review/1"
SCHEMA = "frreact.chemistry-review/2"


def check_transfer(source, target, groups, allowed):
    """Geometric parameters can move between systems. Chemical bindings cannot."""
    # Older parameter-only templates have no engine field or model schema.
    src = engine(source, legacy=not source.get("schema"))
    dst = engine(target, legacy=not target.get("schema"))
    if src == dst == PHREEQC or set(groups) <= set(allowed):
        return
    left, right = source.get("gem_system") or {}, target.get("gem_system") or {}
    require(src == dst and left.get("sha256") and left["sha256"] == right.get("sha256"),
            "引擎或体系不同，请仅迁移几何、分区物性、网格、边界或 MPI 设置，在目标体系重建化学配方")


def summary(spec):
    kind = engine(spec)
    if kind == PHREEQC:
        return f"{PHREEQC}  ·  {spec.get('database_id') or '待选择数据库'}"
    binding = spec.get("gem_system") or {}
    system = binding.get("system")
    if not system:
        return "GEMS3K  ·  待选择体系"
    return (f"GEMS3K  ·  {system['name']}  ·  {len(system['components'])} 组分  ·  "
            f"{len(system['species'])} 物种  ·  {len(system['phases'])} 相  ·  "
            f"{binding['mode']}  ·  {binding['sha256'][:12]}")


def _stage_system(spec, system, stage):
    """Use the verified native point axes for a non-initial stage when present."""
    plan = spec.get("gem_ct")
    if not isinstance(plan, dict) or not isinstance(plan.get("points"), dict):
        return system
    t = stage.get("temperature_C", spec.get("temperature_C"))
    p = stage.get("pressure_Pa", spec.get("pressure_Pa"))
    if (t, p) == (spec.get("temperature_C"), spec.get("pressure_Pa")):
        return system
    try:
        from frreact_core.geochemistry.v250 import gem_conditions
        key = gem_conditions.point_key(plan, float(t), float(p))
    except (ValueError, TypeError, KeyError, OSError, AttributeError):
        return system
    point = plan["points"].get(key)
    if not isinstance(point, dict):
        return system
    binding = (point.get("template") or {}).get("binding") or {}
    candidate = binding.get("system")
    if not isinstance(candidate, dict) or not candidate.get("temperature_C") or not candidate.get("pressure_Pa"):
        return system
    try:
        return candidate if fingerprint(candidate) == binding.get("sha256") else system
    except (TypeError, ValueError):
        return system


def warnings(spec, system, mapping=None):
    """A phase name and a solution endmember are different identifiers."""
    notes = ["相同端元与标准能量 · " + " / ".join(pair) for pair in system["duplicate_solutions"]]
    grouped = {}
    for name, stage in [("初态", spec)] + [(f"阶段 {i}", row)
            for i, row in enumerate(spec.get("stages", []), 1)]:
        try:
            check_tp(_stage_system(spec, system, stage),
                     stage.get("temperature_C"), stage.get("pressure_Pa", spec.get("pressure_Pa")))
        except ValueError as exc:
            grouped.setdefault(str(exc), []).append(name)
    notes.extend("、".join(names) + " · " + error for error, names in grouped.items())
    unmatched = mapping["unresolved"] if mapping is not None else mineral_names(spec)
    if unmatched:
        notes.append("待映射矿物或固溶体端元 · " + "、".join(unmatched))
    return notes


def review(spec, *, revision=""):
    """Portable description, never a restart or a production authorization."""
    kind = engine(spec)
    result = dict(schema=SCHEMA, chemistry_engine=kind, revision=revision,
                  transport_backend=spec.get("transport_backend"), model_sha256=fingerprint(spec),
                  temperature_C=spec.get("temperature_C"), pressure_Pa=spec.get("pressure_Pa"),
                  stages=[{k:v for k,v in stage.items() if k in
                           ("fluid", "temperature_C", "pressure_Pa", "duration", "duration_s",
                            "duration_years", "unit", "transport_steps")} for stage in spec.get("stages", [])],
                  boundary=deepcopy(spec.get("boundary")), scope="configuration_only")
    if kind == GEMS:
        require(not any(spec.get(k) for k in ("a0", "parent_checkpoint", "checkpoint",
                                               "frozen_native", "pre_equilibrium", "database_id")),
                "GEMS3K 不可接续其他引擎的原生状态")
        binding = spec.get("gem_system")
        system, _ = verified(binding)
        result["gem_system"] = deepcopy(binding)
        mapping = resolve(binding, mineral_names(spec), spec.get("gem_phase_map"))
        result["resolved_phases"] = mapping
        result["warnings"] = warnings(spec, system, mapping)
    else:
        require(bool(spec.get("database_id")), "请先选择 PHREEQC 数据库")
        result["database_id"] = spec["database_id"]
        result["warnings"] = []
    return dict(review=result, sha256=fingerprint(result))


def check_review(record):
    result = record.get("review")
    require(isinstance(result, dict) and result.get("schema") in (LEGACY, SCHEMA)
            and result.get("scope") == "configuration_only"
            and record.get("sha256") == fingerprint(result), "配置文件版本或摘要不符")
    require("chemistry_engine" in result, "缺少化学引擎标识")
    if engine(result) == GEMS:
        verified(result.get("gem_system"))
        if result["schema"] == SCHEMA or "resolved_phases" in result:
            require("resolved_phases" in result, "新版配置缺少矿物映射表")
            validate(result["gem_system"], result["resolved_phases"])
    else:
        require(bool(result.get("database_id")), "缺少 PHREEQC 数据库")
    return result

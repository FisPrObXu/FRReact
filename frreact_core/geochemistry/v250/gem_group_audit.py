"""Enumerate applicable CT partition groups, report exact gaps, and verify isolated exports.

The audit is read-only for the supplied spec. Missing groups can be compiled into
an isolated directory with the model's real IC/DC/permissions and cold-read back.
It never attaches packages to a plan or writes formal A0/revisions/work orders.
"""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from . import gem_design, gem_conditions
from .capacity_extension import ReactionOwners
from .gem_ct_batch import Audit
from .gem_decisions import native_ipm_activity, verify_model_activity
from .gem_node import GemNode
from .gem_production import Grid
from .gem_system import check_tp, fingerprint, parse as parse_ipm, require, verified


def _ranges(ids):
    ids = sorted(set(int(x) for x in ids))
    if not ids:
        return []
    out = []
    start = prev = ids[0]
    for value in ids[1:]:
        if value == prev + 1:
            prev = value
            continue
        out.append([start, prev])
        start = prev = value
    out.append([start, prev])
    return out


def _cells_info(ids, include_ids=False):
    values = sorted(set(int(x) for x in ids))
    payload = json.dumps(values, separators=(",", ":")).encode()
    info = dict(cell_count=len(values), cell_first=(values[0] if values else None),
                cell_last=(values[-1] if values else None),
                cell_ranges=_ranges(values),
                cell_sha256=sha256(payload).hexdigest())
    if include_ids:
        info["cell_ids"] = values
    return info


def _row_to_cell(row, layout):
    row = int(row)
    if row < int(layout.n_mobile):
        return row
    return int(layout.cells[row - int(layout.n_mobile)])


def _cell_ids(rows, layout):
    return [_row_to_cell(r, layout) for r in rows]


def _sample_name(spec, plan):
    initial = plan.get("initial") or {}
    model = plan.get("model") or {}
    return str(initial.get("sample") or model.get("sample") or spec.get("name")
               or spec.get("id") or "unknown")


def _stage_tp(spec, stage):
    base_t = spec.get("temperature_C")
    base_p = spec.get("pressure_Pa")
    if base_t is None or base_p is None:
        table = ((spec.get("gem_ct") or {}).get("table") or {})
        if base_t is None and table.get("T_K") is not None:
            base_t = table["T_K"] - 273.15
        if base_p is None:
            base_p = table.get("P_Pa")
    t = stage.get("temperature_C", base_t)
    p = stage.get("pressure_Pa", base_p)
    return base_t, base_p, t, p


def _verify_binding(plan, binding, *, elements=None, phases=None, mode=None,
                    background=None, package_kind="native"):
    """Cold-verify hashes, identity, IPM activity, T/P and Audit construction."""
    model = plan.get("model") or {}
    table = plan.get("table") or {}
    contract = verify_model_activity(model) if model else None
    effective = contract["effective"] if contract else None
    mode = mode if mode is not None else (effective["mode"] if effective else "SIA")
    background = (background if background is not None
                  else (effective["background"] if effective else "NaCl"))
    record = dict(ok=False, errors=[], package_kind=package_kind,
                  binding_sha256=binding.get("sha256"),
                  entry=binding.get("entry"))
    try:
        system, payload = verified(binding)
        record["verified_hashes"] = True
        if elements is not None:
            comps = set(system.get("components") or [])
            require(comps - {"Zz"} == set(elements),
                    "原生组分轴与分组元素不一致")
            record["components"] = sorted(comps - {"Zz"})
        native = native_ipm_activity(parse_ipm(payload["ipm"], "ipm")[1])
        require(native.get("background") == background
                and binding.get("mode", "SIA") == mode
                and (effective is None or native.get("code") == effective["code"]),
                "原生分区活度模型/背景与模型决策不符")
        if effective is not None:
            require(max(abs(float(a)-float(b)) for a,b in
                        zip(native["PMc"][:5], effective["params"])) <= 1e-4,
                    "原生分区活度参数与模型决策不符")
        record["background"] = native.get("background")
        record["mode"] = binding.get("mode", "SIA")
        record["activity_code"] = native.get("code")
        record["native_activity"] = dict(
            code=native.get("code"), name=native.get("name"),
            raw_sMod=native.get("raw_sMod"))
        check_tp(system, table["T_K"] - 273.15, table["P_Pa"])
        record["temperature_C"] = table["T_K"] - 273.15
        record["pressure_Pa"] = table["P_Pa"]
        with GemNode(binding) as node:
            record["identity"] = dict(node.identity)
            dump = node.dump()
            Audit(binding, dump, table)
        record["native_open_dump"] = True
        record["audit_constructed"] = True
        record["ok"] = True
    except Exception as exc:  # report exact failure, never hide it
        record["errors"].append(str(exc))
    return record


def _verify_package(plan, pkg, *, elements, phases, package_kind):
    binding = pkg.get("binding") if isinstance(pkg, dict) else None
    if not isinstance(binding, dict):
        return dict(ok=False, package_kind=package_kind, errors=["缺少原生绑定"],
                    binding_sha256=None, entry=None)
    rec = _verify_binding(plan, binding, elements=elements,
                          phases=phases, package_kind=package_kind)
    ident = pkg.get("identity") if isinstance(pkg, dict) else None
    if isinstance(ident, dict) and rec.get("identity"):
        for field in ("engine_version", "engine_sha256", "bridge_sha256",
                      "chemistry_engine", "mode"):
            if field in ident and rec["identity"].get(field) != ident.get(field):
                rec["ok"] = False
                rec["errors"].append("记录身份 %s 与冷读回不一致" % field)
    rec["recorded_identity_matches"] = bool(
        isinstance(ident, dict) and rec.get("identity")
        and ident.get("system_sha256") == binding.get("sha256"))
    if isinstance(ident, dict) and ident.get("system_sha256") != binding.get("sha256"):
        rec["ok"] = False
        rec["errors"].append("记录身份 system_sha256 与绑定摘要不一致")
    return rec


def _enumerate_phase_variation(material, layout, shared, initial, table, axes):
    phases = [str(p) for p in material.phases]
    atoms = {str(r["key"]): set(str(a) for a in r["atoms"]) - {"O"}
             for r in table["species"]}
    film_allowed = {str(p) for p in (initial.get("film_phases") or [])}
    n_phases = len(phases)
    n_mobile = int(layout.n_mobile)
    sigs = defaultdict(list)
    for j in range(shared.stock.shape[0]):
        if j >= n_mobile:
            domain = "film"
            allowed = tuple(i for i, p in enumerate(phases) if p in film_allowed)
        else:
            domain = "mobile"
            allowed = tuple(int(i) for i in np.flatnonzero(shared.precipitate[j, 0]))
        present = tuple(int(i) for i in np.flatnonzero(shared.stock[j]))
        sigs[(domain, present, allowed)].append(j)
    keys = {}
    bounded = False
    for (domain, present, allowed), rows in sigs.items():
        if len(present) <= 12:
            subsets = [tuple(present[i] for i in range(len(present))
                             if mask >> i & 1)
                       for mask in range(1 << len(present))]
        else:
            bounded = True
            subsets = [()] + [(i,) for i in present] + [present]
        allowed_set = set(allowed)
        cells = _cell_ids(rows, layout)
        for subset in subsets:
            subset_set = set(subset)
            wet = set(str(x) for x in axes)
            if table.get('balance_basis'):
                wet.discard('Ti')
            for i in subset:
                wet.update(atoms.get(phases[i], set()))
            names = tuple(phases[i] for i in range(n_phases)
                          if i in subset_set or
                          (i in allowed_set and atoms.get(phases[i], set()) <= wet))
            key = (domain, tuple(sorted(wet)), names)
            keys.setdefault(key, set()).update(cells)
    return keys, bounded


def _compile_missing_group(plan, key, destination):
    model = plan.get("model") or {}
    table = plan.get("table") or {}
    domain, elements, phases = key
    name = gem_design.partition_name(key)
    totals = {k: plan["template_totals"][k] for k in elements}
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = dict(group=name, domain=domain, elements=list(elements),
                  phases=list(phases), destination=str(dest), ok=False, errors=[])
    if dest.exists():
        record["errors"].append("隔离编译目标已存在，拒绝覆盖")
        return record
    try:
        pkg = gem_design.assemble(
            dest, table, totals, list(phases),
            model.get("background", "NaCl"), model.get("mode", "SIA"))
        record["sha256"] = pkg["binding"].get("sha256")
        record["entry"] = pkg["binding"].get("entry")
        record["identity"] = pkg.get("identity")
        readback = _verify_package(plan, pkg, elements=list(elements),
                                   phases=list(phases), package_kind="isolated_missing_group")
        record["readback"] = readback
        record["ok"] = bool(readback.get("ok"))
        record["errors"].extend(readback.get("errors") or [])
    except Exception as exc:
        record["errors"].append(str(exc))
    return record


def audit_model(spec, directory, *, verify_existing=True, compile_missing=True):
    """Audit one model across initial W, full transport, phase changes, stages and hypothetical feeds."""
    plan = spec.get("gem_ct")
    require(isinstance(plan, dict) and isinstance(plan.get("model"), dict),
            "缺少 gem_ct 模型")
    model = plan["model"]
    initial = plan["initial"]
    table = plan["table"]
    stages = list(spec.get("stages") or [])
    sample = _sample_name(spec, plan)
    grid = Grid(plan)
    layout = grid.layout
    material = grid.reference
    shared = ReactionOwners.from_material(material, layout, grid.target).shared_body_capacity()
    phases = [str(p) for p in material.phases]
    water_key = gem_design.initial_water_key(model, plan.get("waters") or {})
    waters = plan["waters"]

    scenario_defs = []

    def add_def(name, kind, axes, *, transport_end, stage_indices,
                formal_required, fluid=None, note=None):
        scenario_defs.append(dict(name=name, kind=kind,
                                  axes=[str(x) for x in axes],
                                  transport_end=bool(transport_end),
                                  stage_indices=list(stage_indices),
                                  formal_required=bool(formal_required),
                                  fluid=fluid, note=note))

    stage_fluids = [str(s.get("fluid")) for s in stages]
    all_stage_indices = list(range(1, len(stages) + 1))
    add_def("initial_" + water_key, "initial_water",
            list(waters[water_key]["inventory"].keys()),
            transport_end=False, stage_indices=[0],
            formal_required=True, fluid=water_key,
            note="初始投影 W 接触使用初始配方库存轴")
    add_def("transport_full", "full_transport",
            list(model["components"][1:]), transport_end=True,
            stage_indices=all_stage_indices, formal_required=True,
            note="所有有限时长输运接触使用完整组分轴")
    hypothetical = {}
    for fluid, water in waters.items():
        if fluid == water_key:
            continue
        indices = [i for i, s in enumerate(stages, 1) if s.get("fluid") == fluid]
        axes = [k for k, v in (water.get("inventory") or {}).items()
                if isinstance(v, (int, float)) and v > 0]
        name = "hypothetical_" + str(fluid)
        hypothetical[str(fluid)] = name
        add_def(name, "hypothetical_pure_feed", axes,
                transport_end=False, stage_indices=indices,
                formal_required=False, fluid=str(fluid),
                note="假想纯供液按该配方正库存轴检查；不替代阶段换点和真实输运")

    stage_rows = []
    point_pack = plan.get("points") or {}
    for index, stage in enumerate(stages, 1):
        fluid = str(stage.get("fluid"))
        base_t, base_p, t, p = _stage_tp(spec, stage)
        inherited = (t == base_t and p == base_p)
        row = dict(stage_index=index, fluid=fluid,
                   duration_s=stage.get("duration_s"),
                   base_temperature_C=base_t, base_pressure_Pa=base_p,
                   temperature_C=t, pressure_Pa=p, inherited=inherited,
                   point_key=None, point_present=bool(inherited),
                   point_verified=bool(inherited), error=None)
        if not inherited:
            try:
                require(type(t) in (int, float) and np.isfinite(t)
                        and type(p) in (int, float) and np.isfinite(p)
                        and t > -273.15 and p > 0,
                        "阶段温压不完整或非有限数")
                key = gem_conditions.point_key(plan, float(t), float(p))
                row["point_key"] = key
                row["point_present"] = key in point_pack
                if row["point_present"]:
                    gem_conditions.verify_point(plan, key, float(t), float(p))
                    row["point_verified"] = True
                    point_systems = set((point_pack[key].get("systems") or {}).keys())
                    row["point_system_groups"] = sorted(point_systems)
                else:
                    row["error"] = "缺少该阶段温压的原生点包"
            except Exception as exc:
                row["error"] = str(exc)
        stage_rows.append(row)

    scenarios_out = []
    missing_items = []
    missing_group_keys = {}
    group_dependencies = defaultdict(set)
    existing_cache = {}

    def record_group(key, rows_cells, scenario_name, scenario_kind, axes,
                     formal_required, stage_indices, phase_variation=False,
                     base_scenario=None):
        name = gem_design.partition_name(key)
        domain, elements, key_phases = key[0], [str(x) for x in key[1]], [str(x) for x in key[2]]
        pkg = (plan.get("systems") or {}).get(name)
        present = isinstance(pkg, dict) and isinstance(pkg.get("binding"), dict)
        rec = dict(group=name, domain=domain, elements=elements,
                   phases=key_phases, present_in_plan_systems=present,
                   package_sha256=((pkg or {}).get("binding") or {}).get("sha256")
                   if present else None,
                   scenario=scenario_name, scenario_kind=scenario_kind,
                   formal_required=bool(formal_required),
                   stage_indices=list(stage_indices),
                   phase_variation=bool(phase_variation),
                   base_scenario=base_scenario)
        rec.update(_cells_info(rows_cells))
        if present and verify_existing:
            if name not in existing_cache:
                existing_cache[name] = _verify_package(
                    plan, pkg, elements=elements, phases=key_phases,
                    package_kind="existing_group")
            rec["existing_readback"] = existing_cache[name]
        if not present:
            rec["missing_in_systems"] = True
            item = dict(sample=sample, scenario=scenario_name,
                        scenario_kind=scenario_kind,
                        formal_required=bool(formal_required),
                        phase_variation=bool(phase_variation),
                        base_scenario=base_scenario,
                        stage_indices=list(stage_indices),
                        domain=domain, group=name,
                        elements=elements, phases=key_phases,
                        message=("缺少分组原生包 " + name + "；情形 " + scenario_name
                                 + "，样品 " + sample + "，域 " + domain
                                 + "，阶段 " + ",".join(map(str, stage_indices or ["hypothetical"]))
                                 + "，格数 " + str(len(set(rows_cells)))))
            item.update(_cells_info(rows_cells, include_ids=True))
            missing_items.append(item)
            missing_group_keys.setdefault(name, key)
        return rec

    # Actual stage scenarios use full transport groups.
    for definition in scenario_defs:
        axes = definition["axes"]
        groups = gem_design.groups(material, layout, shared, initial, table, axes)
        base_keys = {}
        group_records = []
        missing_records = []
        for key, rows in groups.items():
            cells = _cell_ids(rows, layout)
            base_keys[gem_design.partition_name(key)] = (key, cells)
            rec = record_group(key, cells, definition["name"], definition["kind"],
                               axes, definition["formal_required"],
                               definition["stage_indices"])
            group_records.append(rec)
            if rec.get("missing_in_systems"):
                missing_records.append(rec)
        variations = {}
        bounds = False
        if definition["kind"] in ("initial_water", "hypothetical_pure_feed"):
            var_keys, bounds = _enumerate_phase_variation(
                material, layout, shared, initial, table, axes)
            added = {}
            for key, cells in var_keys.items():
                name = gem_design.partition_name(key)
                if name in base_keys:
                    continue
                if cells:
                    added[name] = (key, cells)
            added_records = []
            missing_added = []
            for name in sorted(added):
                key, cells = added[name]
                rec = record_group(
                    key, cells, definition["name"] + ":phase_variation",
                    "phase_appear_disappear", axes,
                    definition["formal_required"], definition["stage_indices"],
                    phase_variation=True, base_scenario=definition["name"])
                added_records.append(rec)
                if rec.get("missing_in_systems"):
                    missing_added.append(rec)
            variations = dict(
                base_scenario=definition["name"],
                note=("枚举现存固相库存任意子集消失后的湿元素与允许相组合；"
                      "相出现已由投影允许相集合与当前轴包含。"),
                unique_potential_groups=len(var_keys),
                groups_added_not_in_base=len(added),
                bounded=bounds,
                added=added_records,
                missing=missing_added)
        scenarios_out.append(dict(
            name=definition["name"], kind=definition["kind"],
            formal_required=definition["formal_required"],
            transport_end=definition["transport_end"],
            axes=axes, fluid=definition["fluid"],
            stage_indices=definition["stage_indices"],
            note=definition["note"],
            groups=group_records,
            missing_groups=missing_records,
            missing_count=len(missing_records),
            phase_variation=variations))

    # Stage point / point package coverage.
    full_scenario = next(s for s in scenarios_out if s["name"] == "transport_full")
    full_required = [g for g in full_scenario["groups"]]
    missing_points = []
    for row in stage_rows:
        row["missing_transport_groups"] = [
            g["group"] for g in full_required if g.get("missing_in_systems")]
        if not row["inherited"] and not row["point_present"]:
            total_cells = int(layout.n_mobile) + len(layout.cells)
            item = dict(sample=sample,
                        scenario="stage_%d:%s" % (row["stage_index"], row["fluid"]),
                        scenario_kind="stage_point_package",
                        formal_required=True, stage_indices=[row["stage_index"]],
                        domain="mobile+film", group="*stage_point_package*",
                        point_key=row["point_key"],
                        message=("缺少阶段 %d (%s) 的温压点包 %s；样品 %s，全部 %d 格"
                                 % (row["stage_index"], row["fluid"],
                                    row["point_key"], sample, total_cells)))
            item.update(cell_count=total_cells, cell_ids=None,
                        cell_ranges=[[0, total_cells - 1]] if total_cells else [],
                        cell_first=0 if total_cells else None,
                        cell_last=total_cells - 1 if total_cells else None)
            missing_points.append(item)
            missing_items.append(item)
        elif row["point_present"] and not row["inherited"] and row.get("point_system_groups"):
            point_groups = set(row["point_system_groups"])
            for rec in full_required:
                if rec["group"] not in point_groups:
                    item = dict(
                        sample=sample,
                        scenario="stage_%d:%s" % (row["stage_index"], row["fluid"]),
                        scenario_kind="stage_point_group",
                        formal_required=True, stage_indices=[row["stage_index"]],
                        domain=rec["domain"], group=rec["group"],
                        point_key=row["point_key"],
                        message=("阶段点包缺分组 %s；样品 %s，阶段 %d，域 %s"
                                 % (rec["group"], sample, row["stage_index"],
                                    rec["domain"])))
                    item.update({k: rec[k] for k in
                                 ("cell_count", "cell_ids", "cell_ranges",
                                  "cell_first", "cell_last", "cell_sha256") if k in rec})
                    missing_points.append(item)
                    missing_items.append(item)

    compiled = {}
    if compile_missing and missing_group_keys:
        base = Path(directory)
        base.mkdir(parents=True, exist_ok=True)
        for name in sorted(missing_group_keys):
            compiled[name] = _compile_missing_group(
                plan, missing_group_keys[name], base / name)

    existing_readback = []
    if verify_existing:
        seen = set()
        for scenario in scenarios_out:
            for rec in scenario["groups"]:
                rb = rec.get("existing_readback")
                if rb and rec["group"] not in seen:
                    seen.add(rec["group"])
                    existing_readback.append(dict(group=rec["group"], **rb))
    existing_errors = [r for r in existing_readback if not r.get("ok")]

    formal_missing = [m for m in missing_items
                      if m.get("formal_required") and not m.get("phase_variation")]
    hypothetical_missing = [m for m in missing_items
                            if m.get("scenario_kind") in
                            ("hypothetical_pure_feed", "phase_appear_disappear")
                            and not m.get("formal_required")]
    phase_variation_missing = [m for m in missing_items if m.get("phase_variation")]
    stage_point_missing = [m for m in missing_items
                           if m.get("scenario_kind") in
                           ("stage_point_package", "stage_point_group")]
    compiled_errors = [r for r in compiled.values() if not r.get("ok")]
    return dict(
        schema="frreact.group-audit/1",
        sample=sample,
        scenario_order=[s["name"] for s in scenarios_out],
        scenarios=scenarios_out,
        stages=stage_rows,
        stage_points=dict(rows=stage_rows, missing=missing_points),
        missing=missing_items,
        compiled_missing=compiled,
        existing_readback=existing_readback,
        counts=dict(
            scenarios=len(scenarios_out),
            missing_total=len(missing_items),
            formal_missing=len(formal_missing),
            hypothetical_missing=len(hypothetical_missing),
            phase_variation_missing=len(phase_variation_missing),
            stage_point_missing=len(stage_point_missing),
            compiled_missing=len(compiled),
            compiled_ok=sum(1 for r in compiled.values() if r.get("ok")),
            compiled_errors=len(compiled_errors),
            existing_verified=len(existing_readback),
            existing_errors=len(existing_errors)),
        formal_missing=formal_missing,
        hypothetical_missing=hypothetical_missing,
        phase_variation_missing=phase_variation_missing,
        stage_point_missing=stage_point_missing,
        compiled_errors=compiled_errors,
        existing_errors=existing_errors,
        writes_formal_a0=False,
        writes_files=False,
        isolated_compilation_only=True,
        note=("只读枚举真实投影分组并在隔离目录编译缺失分组；不修改输入计划、"
              "不挂载新包、不写正式 A0、修订或工单。"))

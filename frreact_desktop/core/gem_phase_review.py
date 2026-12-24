"""Read-only comparison of a proposal with a queue-validated CT template.

Replay the two partition selections in gem_design.compile_systems. Neither
selection uses equilibrated or transported inventories. Never infer formation
from permission, or assume a missing proposal means a phase is forbidden.
"""
import csv
from math import isfinite
from hashlib import sha256
from io import StringIO
import re

import numpy as np


def proposals(data):
    required = {"candidate", "proposed_initial_inventory", "proposed_can_dissolve",
                "proposed_can_precipitate"}
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig")), strict=True)
    result = {}
    try:
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError("矿相提案 CSV 列缺失或重名")
        for row in reader:
            key = (row.get("candidate") or "").strip()
            if not key or key in result or None in row or None in row.values():
                raise ValueError(f"矿相提案第 {reader.line_num} 行不完整或标识重复 {key}")
            result[key] = row
    except csv.Error as exc:
        raise ValueError(f"矿相提案 CSV 解析失败 {exc}") from exc
    if not result:
        raise ValueError("矿相提案为空")
    return result


def _decision(text, sample):
    """Recognise explicit directives only. Keep the original text in the report."""
    if text in ("yes", "是"):
        return "yes"
    if text in ("no", "否") or text.startswith(("否（", "仅固定库存")):
        return "no"
    if text.startswith("候选仅溶解"):
        return "dissolve_only_proposed"
    if text.startswith("条件") and re.search(
            r"(?:：|；|，)\s*" + re.escape(sample) + r"\s+关闭(?:；|$)", text):
        return "no"
    return "unresolved"


def compare(proposal, sample, actual):
    if not proposal:
        return {"differences": [], "unresolved": ["no_exact_proposal_key"]}
    initial = proposal["proposed_initial_inventory"].strip()
    dissolve = _decision(proposal["proposed_can_dissolve"].strip(), sample)
    growth = _decision(proposal["proposed_can_precipitate"].strip(), sample)
    differences, gaps = [], []
    if initial.startswith("仅固定库存"):
        if actual["transfer_mol"] or actual["projected_active_mol"]:
            differences.append("fixed_stock_activated")
    elif initial == "无（0）":
        if actual["initial_mol"]:
            differences.append("unexpected_stock")
    elif initial.startswith("有：原岩继承"):
        if not actual["initial_mol"]:
            differences.append("missing_precursor")
    else:
        gaps.append("initial")
    if dissolve not in ("yes", "no"):
        gaps.append("dissolution")
    elif dissolve == "no" and actual["projected_active_mol"]:
        differences.append("dissolvable_stock")
    elif dissolve == "yes" and not actual["projected_active_mol"]:
        gaps.append("no_initial_dissolution_witness")
    can_grow = bool(actual["growth_domains"])
    if growth == "no" and can_grow:
        differences.append("growth_enabled")
    elif growth == "dissolve_only_proposed" and actual["permission"] != "dissolve_only":
        differences.append("proposed_dissolve_only_vs_equilibrium")
    elif growth == "unresolved":
        gaps.append("growth")
    elif growth == "yes" and not can_grow:
        gaps.append("no_initial_growth_witness")
    return dict(dissolution_directive=dissolve, growth_directive=growth,
                differences=differences, unresolved=gaps)


def _partitions(plan, grid, shared):
    from frreact_core.geochemistry.v250 import gem_design as gd
    material = grid.reference
    labels = {r["key"]: r["label"] for r in plan["table"]["species"] if r["state"] == "Solid"}
    if set(material.phases) != set(grid.phases):
        raise ValueError("投影固相清单与模型不一致")
    water = gd.initial_water_key(grid.model, plan["waters"])
    rows = []
    for selection, axes in (("initial", plan["waters"][water]["inventory"]),
                            ("full_axes", grid.keys[1:])):
        groups = gd.groups(material, grid.layout, shared, grid.initial, grid.table, axes)
        for key, indices in groups.items():
            group = gd.partition_name(key)
            binding = plan["systems"].get(group, {}).get("binding")
            names = list(key[2])
            if not binding or plan["permissions"].get(group) != names:
                raise ValueError(f"{selection} 缺少分区或权限不一致 {group}")
            if binding["system"]["phases"][1:] != [labels[k] for k in names]:
                raise ValueError(f"{group} 原生固相表与分区不一致")
            counts = {}
            for phase in names:
                j = material.phases.index(phase)
                # gem_nested.film_support uses the whole target class.
                growth = (len(indices) if key[0] == "film" else
                          int(np.count_nonzero(shared.precipitate[indices, 0, j])))
                counts[phase] = dict(
                    native_label=labels[phase],
                    with_dissolvable_stock=int(np.count_nonzero(shared.stock[indices, j] > 0)),
                    growth_supported=0 if phase in grid.dissolve else growth)
            rows.append(dict(selection=selection, domain=key[0], group=group,
                             binding_sha256=binding["sha256"], contacts=len(indices), phases=counts))
    return rows


def _projection(spec, plan, proposed):
    """Use pre-equilibration stocks at one verified thermodynamic point."""
    from frreact_core.geochemistry.v250.gem_production import Grid
    from frreact_core.geochemistry.v250.capacity_extension import ReactionOwners
    grid = Grid(plan)
    mat = grid.reference
    if not np.array_equal(grid.g["film_parent"], grid.layout.cells):
        raise ValueError("界面水母格与 CT 投影不一致")
    owners = ReactionOwners.from_material(mat, grid.layout, grid.target)
    shared = owners.shared_body_capacity()
    partitions = _partitions(plan, grid, shared)
    initial = grid.initial
    transfer = initial.get("stock_transfer") or {}
    sample = grid.model["sample"]
    stock = mat.stock.sum(axis=0)
    fixed = mat.fixed_stock.sum(axis=0)
    mapping = {str(k): str(v) for k, v in initial["label_to_slot"].items()}
    if sorted(str(item["label"]) for item in spec["materials"]) != sorted(mapping):
        raise ValueError("材料标签与 CT 映射不一致")
    materials = []
    for item in spec["materials"]:
        label = str(item["label"])
        slot = mapping[label]
        i = mat.ids.index(slot)
        rules = {}
        for j, phase in enumerate(mat.phases):
            rule = item["phase_rules"][phase]
            rules[phase] = dict(
                declared_mol=spec.get("class_inventory_mol", {}).get(label, {}).get(phase),
                projected_mol=float(stock[i, j]), projected_fixed_mol=float(fixed[i, j]),
                declared_dissolve=rule["dissolve"], reactive=bool(mat.reactive[i, j]),
                declared_site=rule["site"], projected_weight=float(mat.weights[i, j]))
        materials.append(dict(label=label, slot=slot, name=item["name"], phases=rules,
                              mobile_contacts=int(np.count_nonzero(owners.mobile.contact[:, i] > 0)),
                              film_contacts=int(np.count_nonzero(owners.film.contact[:, i] > 0))))
    phases = {}
    for j, phase in enumerate(mat.phases):
        growth = sorted({p["domain"] for p in partitions
                         if p["phases"].get(phase, {}).get("growth_supported")})
        actual = dict(
            permission="dissolve_only" if phase in grid.dissolve else "equilibrium",
            initial_mol=plan["initial_mol"][phase],
            projected_active_mol=float(shared.stock[:, j].sum()),
            transfer_mol=transfer["mol"] if transfer.get("phase") == phase else 0.0,
            growth_domains=growth)
        proposal = proposed.get(phase)
        phases[phase] = dict(actual=actual, proposal=proposal, **compare(proposal, sample, actual))
    absent = sorted(set(proposed) - phases.keys())
    unvisited = sorted(set(plan["systems"]) - {p["group"] for p in partitions})
    return dict(
        temperature_C=grid.table["T_K"]-273.15, pressure_Pa=grid.table["P_Pa"],
        phases=phases, partitions=partitions, materials=materials,
        proposal_keys_outside_model=absent, unvisited_systems=unvisited,
        held_isolated_mol=initial.get("held_isolated_mol"),
        omitted_accessible_mol=initial.get("omitted_accessible_mol"), transfer=transfer,
        needs_review=bool(absent or unvisited or any(
            p["differences"] or p["unresolved"] for p in phases.values())))


def review(spec, plan, proposal_bytes):
    """Inspect the initial template and each distinct bound point after queue.validate.

    As in preview_cell, a read-only audit cannot build a missing stage package.
    Reuse a point only within this audit, keyed by the full model and conditions.
    """
    from geochemistry.v250 import gem_conditions as conditions
    proposed = proposals(proposal_bytes)
    if not spec["stages"]:
        raise ValueError("缺少实验阶段")
    base = _projection(spec, plan, proposed)
    stages, points = [], {}
    for n, stage in enumerate(spec["stages"], 1):
        temperature = stage.get("temperature_C", spec["temperature_C"])
        pressure = stage.get("pressure_Pa", spec["pressure_Pa"])
        fluid = stage.get("fluid")
        where = f"阶段 {n} · {fluid}"
        if not isinstance(fluid, str) or fluid not in plan["waters"]:
            raise ValueError(f"{where} 缺少已绑定的供液")
        if not all(type(v) in (int, float) and isfinite(v) for v in (temperature, pressure)):
            raise ValueError(f"{where} 需要有效温度和绝压")
        item = dict(index=n, fluid=fluid, temperature_C=temperature,
                    pressure_Pa=pressure, permissions="inherited_template")
        if (temperature, pressure) != (spec["temperature_C"], spec["pressure_Pa"]):
            t, p = float(temperature), float(pressure)
            key = conditions.point_key(plan, t, p)
            item.update(point_key=key, permissions="verified_stage_point")
            if key not in points:
                try:
                    if key not in (plan.get("points") or {}):
                        raise ValueError("缺少对应原生包，请返回模型编辑器重新生成")
                    conditions.verify_point(plan, key, t, p)
                    points[key] = _projection(spec, conditions.at_point(plan, key), proposed)
                except (KeyError, TypeError, RuntimeError, ValueError, OSError, IndexError) as exc:
                    raise ValueError(f"{where} · {t:g} °C / {p/1e6:g} MPa · {key} · {exc}") from exc
        stages.append(item)
    result = dict(base, schema="frreact.gem-ct-phase-review/1",
                  sample=plan["model"]["sample"], roi=plan["model"]["roi"],
                  scope="projected_initial_inventory_only", stages=stages,
                  proposal_sha256=sha256(proposal_bytes).hexdigest(), points=points)
    result["needs_review"] |= any(point["needs_review"] for point in points.values())
    return result

"""Explicit mapping from an independent chemistry draft to a small CT test grid.

The mapping layer is intentionally separate from the formal CT archive pipeline.
It only validates spatial coupling fields when ``spatial_coupling`` is explicitly
enabled.  The supported solver path is a single-liquid SUPCRTBL raw subset
(``frreact.gem_supcrtbl_full``); gas and multiphase transport stay disabled.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

from . import gem_design_cell
from . import gem_library
from . import gem_source_registry as registry
from . import gem_system_library as system_library
from .gem_mines_workflow import recipe_digest

MAPPING_SCHEMA = "frreact.ct-explicit-mapping/1"
CONFIG_SCHEMA = "frreact.ct-coupling-config/1"
CELL_SCHEMA = "frreact.ct-mapped-cell/1"
WATER_MOL_PER_KG = 55.508
SUPPORTED_COMPILER = "frreact.gem_supcrtbl_full"
MAX_CELLS = 10000
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
KINDS = ("porous", "fracture", "solid", "impermeable")
WATER_KINDS = ("porous", "fracture")
PRECIPITATION = ("allowed", "forbidden", "dissolve_only")


def _is_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _canonical_bytes(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(data):
    return sha256(_canonical_bytes(data)).hexdigest()


def _issue(field, message):
    return {"field": field, "message": message, "severity": "error"}


def default_config(effective=None):
    """Build a field-oriented default config; spatial coupling stays off."""
    draft = {}
    recipe = {}
    if isinstance(effective, dict):
        draft = effective.get("draft") or {}
        text = effective.get("recipe_text") or ""
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    recipe = parsed
            except (ValueError, TypeError):
                recipe = {}
    solutes = []
    feed_map = {}
    for item in recipe.get("solutes") or []:
        if not isinstance(item, dict) or "name" not in item:
            continue
        try:
            amount = float(item.get("mol"))
        except (TypeError, ValueError):
            continue
        if amount > 0 and item["name"] != "H2O(aq)":
            feed_map[item["name"]] = amount / 1.0
    if not feed_map:
        for name in draft.get("aqueous_species") or []:
            if name not in ("H2O(aq)", "H+", "OH-"):
                feed_map[name] = 0.01
    solutes = [{"species": key, "mol_per_kgw": value}
               for key, value in feed_map.items()]

    rock = {}
    for item in recipe.get("rock") or []:
        if not isinstance(item, dict) or "name" not in item:
            continue
        try:
            amount = float(item.get("mol"))
        except (TypeError, ValueError):
            continue
        rock[item["name"]] = amount
    minerals = list(draft.get("minerals") or [])
    mineral_keys = {}
    for name in minerals:
        amount = rock.get(name, 0.0)
        mineral_keys[name] = {"inventory_mol": amount,
                              "precipitation": "allowed"}
    nx, ny, nz = 2, 1, 1
    cells = [[i, j, k] for k in range(nz) for j in range(ny) for i in range(nx)]
    temperature = draft.get("temperature_C", 25.0)
    pressure = draft.get("pressure_Pa", 100000.0)
    return {
        "schema": CONFIG_SCHEMA,
        "spatial_coupling": False,
        "grid": {"nx": nx, "ny": ny, "nz": nz,
                 "dx_m": 1e-3, "dy_m": 1e-3, "dz_m": 1e-3,
                 "length_unit": "m"},
        "pore_throat": {"porosity": 0.25, "throat_fraction": 0.08,
                        "permeability_m2": 1e-13,
                        "porosity_unit": "fraction",
                        "throat_unit": "fraction",
                        "permeability_unit": "m2"},
        "inlet": {"face": "x-", "flow_m3_s": 1e-9, "flow_unit": "m3/s"},
        "water_domain": {"enabled": True, "material_labels": ["matrix"],
                         "cells": [list(c) for c in cells]},
        "materials": [{"label": "matrix", "kind": "porous",
                       "cells": [list(c) for c in cells],
                       "mineral_keys": mineral_keys}],
        "feed": {"unit": "mol/kgw", "water_kg": 1.0,
                 "solution": solutes},
        "thermal": {"temperature_C": temperature,
                    "pressure_Pa": pressure,
                    "temperature_unit": "degC",
                    "pressure_unit": "Pa"},
        "properties": {"fluid_density_kg_m3": 1000.0,
                       "fluid_density_unit": "kg/m3",
                       "fluid_viscosity_Pa_s": 0.001,
                       "fluid_viscosity_unit": "Pa.s",
                       "rock_density_kg_m3": 2650.0,
                       "rock_density_unit": "kg/m3"},
    }


def _disabled(project_id, config):
    enabled = bool(config.get("spatial_coupling")) if isinstance(config, dict) else False
    return {
        "schema": MAPPING_SCHEMA,
        "project_id": project_id,
        "spatial_coupling": enabled,
        "checked": False,
        "valid": None,
        "status": "disabled",
        "issues": [],
        "note": ("未点选空间耦合：仅保留独立化学草稿，不检查网格、材料、供液与物性；"
                 "气相/多相输运保持禁用。"),
        "multiphase_enabled": False,
    }


def _parse_grid(grid, issues):
    cells = []
    info = {}
    if not isinstance(grid, dict):
        issues.append(_issue("grid", "缺少网格对象"))
        return info, cells, False
    ok = True
    dims = []
    for key in ("nx", "ny", "nz"):
        value = grid.get(key)
        if not _is_int(value) or value <= 0:
            issues.append(_issue("grid." + key,
                                 "网格尺寸必须为正整数（空网格或无效维度 %r）" % (value,)))
            ok = False
        elif value > 256:
            issues.append(_issue("grid." + key, "单维网格不得超过 256（当前 %d）" % value))
            ok = False
        else:
            dims.append(value)
    if grid.get("length_unit") != "m":
        issues.append(_issue("grid.length_unit",
                             "网格长度单位必须为 m（当前 %r）" % (grid.get("length_unit"),)))
        ok = False
    spacings = []
    for key in ("dx_m", "dy_m", "dz_m"):
        value = grid.get(key)
        if not _is_number(value) or float(value) <= 0:
            issues.append(_issue("grid." + key, "网格间距必须为正有限数（米）"))
            ok = False
        else:
            spacings.append(float(value))
    if not ok or len(dims) != 3 or len(spacings) != 3:
        return info, cells, False
    nx, ny, nz = dims
    if nx * ny * nz > MAX_CELLS:
        issues.append(_issue("grid", "网格单元总数 %d 超过隔离小算例上限 %d"
                             % (nx * ny * nz, MAX_CELLS)))
        return info, cells, False
    cells = [[i, j, k] for k in range(nz) for j in range(ny) for i in range(nx)]
    info = {"nx": nx, "ny": ny, "nz": nz,
            "dx_m": spacings[0], "dy_m": spacings[1], "dz_m": spacings[2],
            "length_unit": "m", "cell_count": len(cells),
            "cells": cells}
    return info, cells, True


def _parse_cells(value, grid_ok, dims, issues, field, allow_empty=False):
    out = []
    if not isinstance(value, list):
        issues.append(_issue(field, "网格单元必须为 [i,j,k] 列表"))
        return None
    if not value and not allow_empty:
        issues.append(_issue(field, "网格单元列表为空"))
        return None
    nx, ny, nz = dims
    seen = set()
    valid = True
    for idx, cell in enumerate(value):
        if (not isinstance(cell, (list, tuple)) or len(cell) != 3
                or not all(_is_int(c) for c in cell)):
            issues.append(_issue(field, "第 %d 个网格单元必须为整数三元组 [i,j,k]" % (idx + 1)))
            valid = False
            continue
        i, j, k = cell
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            issues.append(_issue(field, "网格单元 %s 超出网格范围 %dx%dx%d"
                                 % (list(cell), nx, ny, nz)))
            valid = False
            continue
        key = (i, j, k)
        if key in seen:
            issues.append(_issue(field, "网格单元 %s 重复" % (list(cell),)))
            valid = False
            continue
        seen.add(key)
        out.append([i, j, k])
    return out if valid else None


def _parse_materials(materials, grid_cells, dims, draft_minerals,
                     issues, grid_ok=True):
    rows = []
    if not isinstance(materials, list) or not materials:
        issues.append(_issue("materials", "缺少材料分区列表"))
        return rows, {}
    labels = {}
    owner = {}
    valid = True
    for idx, item in enumerate(materials):
        base = "materials[%d]" % idx
        if not isinstance(item, dict):
            issues.append(_issue(base, "材料项必须为对象"))
            valid = False
            continue
        label = item.get("label")
        if not isinstance(label, str) or not label.strip():
            issues.append(_issue(base + ".label", "材料标签不能为空"))
            valid = False
            label = None
        elif label in labels:
            issues.append(_issue(base + ".label", "材料标签重复：%s" % label))
            valid = False
        kind = item.get("kind")
        if kind not in KINDS:
            issues.append(_issue(base + ".kind",
                                 "未知或不支持的材料相类型 %r；仅支持 %s"
                                 % (kind, "/".join(KINDS))))
            valid = False
        cells = []
        if grid_ok:
            cells = _parse_cells(item.get("cells"), True, dims, issues,
                                 base + ".cells")
            if cells is None:
                valid = False
                cells = []
            for cell in cells:
                key = tuple(cell)
                if key in owner and owner[key] != label:
                    issues.append(_issue(base + ".cells",
                                         "网格单元 %s 重复分配到材料 %s 与 %s"
                                         % (cell, owner[key], label)))
                    valid = False
                else:
                    owner[key] = label
        keys = item.get("mineral_keys")
        parsed_keys = {}
        if not isinstance(keys, dict):
            issues.append(_issue(base + ".mineral_keys", "矿物键映射必须为对象"))
            valid = False
            keys = {}
        for name, entry in keys.items():
            kfield = base + ".mineral_keys." + str(name)
            if name not in draft_minerals:
                issues.append(_issue(kfield,
                                     "未知矿物键或未在项目化学草稿中选：%s" % name))
                valid = False
            if not isinstance(entry, dict):
                issues.append(_issue(kfield, "矿物映射必须包含库存与沉淀权限"))
                valid = False
                continue
            inventory = entry.get("inventory_mol")
            inv_ok = _is_number(inventory) and float(inventory) >= 0
            if not inv_ok:
                issues.append(_issue(kfield + ".inventory_mol",
                                     "矿物库存必须为非负有限数（mol）"))
                valid = False
            precipitation = entry.get("precipitation")
            if precipitation not in PRECIPITATION:
                issues.append(_issue(kfield + ".precipitation",
                                     "未知沉淀权限 %r；支持 allowed/forbidden"
                                     % (precipitation,)))
                valid = False
            elif precipitation == "dissolve_only":
                issues.append(_issue(
                    kfield + ".precipitation",
                    "当前受支持 SUPCRTBL 单液相子集单格不支持仅溶解（dissolve_only）；"
                    "请改用 allowed 或 forbidden，动力学/多相路径保持禁用"))
                valid = False
            if inv_ok and precipitation == "forbidden" and float(inventory) > 0:
                issues.append(_issue(
                    kfield + ".inventory_mol",
                    "禁止沉淀/参与的矿物必须库存为 0，否则初始库存会丢失"))
                valid = False
            # Zero inventory with allowed precipitation is a zero-stock
            # candidate phase: it enters the equilibrium phase set through
            # recipe["candidates"] without contributing any initial totals.
            parsed_keys[name] = {"inventory_mol": (float(inventory) if inv_ok else None),
                                 "precipitation": precipitation}
        if label and label not in labels:
            labels[label] = {"index": idx, "kind": kind,
                             "cells": cells, "mineral_keys": parsed_keys}
        rows.append({"index": idx, "label": label, "kind": kind,
                     "cells": cells, "mineral_keys": parsed_keys})
    if grid_cells is not None and grid_ok and valid:
        for cell in grid_cells:
            if tuple(cell) not in owner:
                issues.append(_issue("materials",
                                     "材料分区未覆盖网格单元 %s" % (cell,)))
                valid = False
    return rows, labels


def _parse_water_domain(domain, grid_cells, dims, labels, issues):
    if not isinstance(domain, dict):
        issues.append(_issue("water_domain", "缺少水域映射对象"))
        return None, True
    ok = True
    if domain.get("enabled") is not True:
        issues.append(_issue("water_domain.enabled", "单液相空间路径要求启用供水域"))
        ok = False
    labels_value = domain.get("material_labels")
    selected = []
    if not isinstance(labels_value, list) or not labels_value:
        issues.append(_issue("water_domain.material_labels",
                             "水域材料标签列表为空"))
        ok = False
    else:
        for label in labels_value:
            if not isinstance(label, str) or label not in labels:
                issues.append(_issue("water_domain.material_labels",
                                     "水域引用了不存在的材料标签 %r" % (label,)))
                ok = False
            else:
                if labels[label]["kind"] not in WATER_KINDS:
                    issues.append(_issue(
                        "water_domain.material_labels",
                        "材料 %s 类型 %r 不可作为单液相水域（仅支持 %s）"
                        % (label, labels[label]["kind"], "/".join(WATER_KINDS))))
                    ok = False
                selected.append(label)
    cells = _parse_cells(domain.get("cells"), True, dims, issues,
                         "water_domain.cells")
    if cells is None:
        ok = False
        cells = []
    if ok and cells is not None:
        expected = set()
        for label in selected:
            expected.update(tuple(c) for c in labels[label]["cells"])
        got = {tuple(c) for c in cells}
        if got != expected:
            missing = sorted(expected - got)
            extra = sorted(got - expected)
            detail = []
            if missing:
                detail.append("缺 " + str([list(c) for c in missing[:5]]))
            if extra:
                detail.append("多 " + str([list(c) for c in extra[:5]]))
            issues.append(_issue(
                "water_domain.cells",
                "水域单元与所选材料标签 %s 的格集合不一致（%s）"
                % (selected, "；".join(detail))))
            ok = False
    return ({"enabled": True, "material_labels": list(selected),
             "cells": cells} if ok else None), ok


def _parse_pore_throat(data, issues):
    if not isinstance(data, dict):
        issues.append(_issue("pore_throat", "缺少孔喉参数对象"))
        return None
    ok = True
    if data.get("porosity_unit") != "fraction":
        issues.append(_issue("pore_throat.porosity_unit",
                             "孔隙度单位必须为 fraction（当前 %r）"
                             % (data.get("porosity_unit"),)))
        ok = False
    if data.get("throat_unit") != "fraction":
        issues.append(_issue("pore_throat.throat_unit",
                             "孔喉占比单位必须为 fraction（当前 %r）"
                             % (data.get("throat_unit"),)))
        ok = False
    if data.get("permeability_unit") != "m2":
        issues.append(_issue("pore_throat.permeability_unit",
                             "渗透率单位必须为 m2（当前 %r）"
                             % (data.get("permeability_unit"),)))
        ok = False
    porosity = data.get("porosity")
    throat = data.get("throat_fraction")
    permeability = data.get("permeability_m2")
    if not _is_number(porosity) or not (0 < float(porosity) <= 1):
        issues.append(_issue("pore_throat.porosity",
                             "孔隙度须为 (0, 1] 的有限数"))
        ok = False
    if not _is_number(throat) or not (0 <= float(throat) <= 1):
        issues.append(_issue("pore_throat.throat_fraction",
                             "孔喉占比须为 [0, 1] 的有限数"))
        ok = False
    if not _is_number(permeability) or float(permeability) <= 0:
        issues.append(_issue("pore_throat.permeability_m2",
                             "渗透率须为正有限数（m2）"))
        ok = False
    if ok and float(throat) > float(porosity):
        issues.append(_issue("pore_throat.throat_fraction",
                             "孔喉占比 %g 不能超过孔隙度 %g"
                             % (float(throat), float(porosity))))
        ok = False
    return ({"porosity": float(porosity), "throat_fraction": float(throat),
             "permeability_m2": float(permeability),
             "porosity_unit": "fraction", "throat_unit": "fraction",
             "permeability_unit": "m2"} if ok else None)


def _inlet_cells(face, dims):
    nx, ny, nz = dims
    if face in ("x-", "x+"):
        i = 0 if face == "x-" else nx - 1
        return {(i, j, k) for k in range(nz) for j in range(ny)}
    if face in ("y-", "y+"):
        j = 0 if face == "y-" else ny - 1
        return {(i, j, k) for k in range(nz) for i in range(nx)}
    k = 0 if face == "z-" else nz - 1
    return {(i, j, k) for j in range(ny) for i in range(nx)}


def _parse_inlet(data, grid_info, water_cells, issues):
    if not isinstance(data, dict):
        issues.append(_issue("inlet", "缺少入口边界对象"))
        return None
    ok = True
    face = data.get("face")
    if face not in FACES:
        issues.append(_issue("inlet.face",
                             "入口面必须为 %s（当前 %r）" % ("/".join(FACES), face)))
        ok = False
    if data.get("flow_unit") != "m3/s":
        issues.append(_issue("inlet.flow_unit",
                             "入口流量单位必须为 m3/s（当前 %r）"
                             % (data.get("flow_unit"),)))
        ok = False
    flow = data.get("flow_m3_s")
    if not _is_number(flow) or float(flow) <= 0:
        issues.append(_issue("inlet.flow_m3_s", "入口流量须为正有限数（m3/s）"))
        ok = False
    if not ok:
        return None
    nx, ny, nz = grid_info["nx"], grid_info["ny"], grid_info["nz"]
    dx, dy, dz = grid_info["dx_m"], grid_info["dy_m"], grid_info["dz_m"]
    if face[0] == "x":
        area = dy * dz * ny * nz
    elif face[0] == "y":
        area = dx * dz * nx * nz
    else:
        area = dx * dy * nx * ny
    faces = _inlet_cells(face, (nx, ny, nz))
    if water_cells is not None:
        active = {tuple(c) for c in water_cells}
        if not (faces & active):
            issues.append(_issue("inlet.face",
                                 "入口面 %s 在水域内没有可用单元" % face))
            return None
    return {"face": face, "flow_m3_s": float(flow), "flow_unit": "m3/s",
            "face_area_m2": area,
            "superficial_velocity_m_s": float(flow) / area,
            "inlet_cells": [list(c) for c in sorted(faces)]}


def _parse_feed(data, selected_species, table_species, issues):
    if not isinstance(data, dict):
        issues.append(_issue("feed", "缺少供液对象"))
        return None
    ok = True
    if data.get("unit") != "mol/kgw":
        issues.append(_issue("feed.unit",
                             "供液浓度单位必须为 mol/kgw（当前 %r）"
                             % (data.get("unit"),)))
        ok = False
    water_kg = data.get("water_kg")
    if not _is_number(water_kg) or float(water_kg) <= 0:
        issues.append(_issue("feed.water_kg", "供液水量须为正有限数（kg）"))
        ok = False
    solution = data.get("solution")
    parsed = []
    if not isinstance(solution, list) or not solution:
        issues.append(_issue("feed.solution", "供液物种列表为空"))
        ok = False
        solution = []
    seen = set()
    charge = 0.0
    for idx, row in enumerate(solution):
        base = "feed.solution[%d]" % idx
        if not isinstance(row, dict):
            issues.append(_issue(base, "供液项必须为对象"))
            ok = False
            continue
        name = row.get("species")
        if not isinstance(name, str) or not name:
            issues.append(_issue(base + ".species", "供液物种名不能为空"))
            ok = False
            continue
        if name == "H2O(aq)":
            issues.append(_issue(base + ".species", "H2O(aq) 由供液水量给出，不得列为溶质"))
            ok = False
        elif name not in selected_species:
            issues.append(_issue(base + ".species",
                                 "未知或未在项目化学草稿中选择的物种：%s" % name))
            ok = False
        elif name not in table_species or table_species[name].get("state") != "Aqueous":
            issues.append(_issue(base + ".species",
                                 "物种 %s 不在子集来源水相表中" % name))
            ok = False
        if name in seen:
            issues.append(_issue(base + ".species", "供液物种重复：%s" % name))
            ok = False
        seen.add(name)
        amount = row.get("mol_per_kgw")
        if not _is_number(amount) or float(amount) <= 0:
            issues.append(_issue(base + ".mol_per_kgw",
                                 "供液浓度须为正有限数（mol/kgw）"))
            ok = False
        else:
            charge += float(amount) * float(
                (table_species.get(name) or {}).get("charge") or 0.0)
            parsed.append({"species": name, "mol_per_kgw": float(amount)})
    if not ok:
        return None
    return {"unit": "mol/kgw", "water_kg": float(water_kg),
            "solution": parsed,
            "feed_charge_eq_per_kgw": charge}


def _parse_thermal(data, draft, window_t, window_p, issues):
    if not isinstance(data, dict):
        issues.append(_issue("thermal", "缺少温压对象"))
        return None
    ok = True
    if data.get("temperature_unit") != "degC":
        issues.append(_issue("thermal.temperature_unit",
                             "温度单位必须为 degC（当前 %r）"
                             % (data.get("temperature_unit"),)))
        ok = False
    if data.get("pressure_unit") != "Pa":
        issues.append(_issue("thermal.pressure_unit",
                             "压力单位必须为 Pa（当前 %r）"
                             % (data.get("pressure_unit"),)))
        ok = False
    temperature = data.get("temperature_C")
    pressure = data.get("pressure_Pa")
    if not _is_number(temperature):
        issues.append(_issue("thermal.temperature_C", "温度须为有限数（degC）"))
        ok = False
    if not _is_number(pressure):
        issues.append(_issue("thermal.pressure_Pa", "压力须为有限数（Pa）"))
        ok = False
    if not ok:
        return None
    t, p = float(temperature), float(pressure)
    if window_t is not None and not (window_t[0] <= t <= window_t[1]):
        issues.append(_issue("thermal.temperature_C",
                             "温度 %g °C 超出子集窗口 %g–%g °C"
                             % (t, window_t[0], window_t[1])))
        ok = False
    if window_p is not None and not (window_p[0] <= p <= window_p[1]):
        issues.append(_issue("thermal.pressure_Pa",
                             "压力 %g Pa 超出子集窗口 %g–%g Pa"
                             % (p, window_p[0], window_p[1])))
        ok = False
    draft_t = draft.get("temperature_C")
    draft_p = draft.get("pressure_Pa")
    if _is_number(draft_t) and not math.isclose(
            t, float(draft_t), rel_tol=1e-12, abs_tol=1e-9):
        issues.append(_issue(
            "thermal.temperature_C",
            "温度 %g °C 与项目有效草稿 %g °C 不一致；请先在化学草稿/项目覆盖中修改"
            % (t, float(draft_t))))
        ok = False
    if _is_number(draft_p) and not math.isclose(
            p, float(draft_p), rel_tol=1e-12, abs_tol=1e-6):
        issues.append(_issue(
            "thermal.pressure_Pa",
            "压力 %g Pa 与项目有效草稿 %g Pa 不一致；请先在化学草稿/项目覆盖中修改"
            % (p, float(draft_p))))
        ok = False
    return {"temperature_C": t, "pressure_Pa": p,
            "temperature_unit": "degC", "pressure_unit": "Pa"} if ok else None


def _parse_properties(data, issues):
    if not isinstance(data, dict):
        issues.append(_issue("properties", "缺少物性对象"))
        return None
    ok = True
    checks = [
        ("fluid_density_kg_m3", "fluid_density_unit", "kg/m3", "流体密度"),
        ("fluid_viscosity_Pa_s", "fluid_viscosity_unit", "Pa.s", "流体粘度"),
        ("rock_density_kg_m3", "rock_density_unit", "kg/m3", "岩石密度"),
    ]
    out = {}
    for value_key, unit_key, unit, label in checks:
        unit_value = data.get(unit_key)
        unit_ok = unit_value == unit or (unit_key == "fluid_viscosity_unit"
                                         and unit_value == "Pa·s")
        if not unit_ok:
            issues.append(_issue("properties." + unit_key,
                                 "%s单位必须为 %s（当前 %r）"
                                 % (label, unit, unit_value)))
            ok = False
        value = data.get(value_key)
        if not _is_number(value) or float(value) <= 0:
            issues.append(_issue("properties." + value_key,
                                 "%s须为正有限数" % label))
            ok = False
        else:
            out[value_key] = float(value)
            out[unit_key] = unit
    return out if ok else None


def _draft_check(effective, issues):
    draft = effective.get("draft") or {}
    resolved = effective.get("resolved") or {}
    table = resolved.get("table") or {}
    table_species = {row.get("key"): row for row in table.get("species") or []
                     if isinstance(row, dict)}
    system = effective.get("system") or {}
    source = system.get("source") or draft.get("source") or {}
    # Verify source template bytes before trusting the draft/table.
    source_path = source.get("path")
    expected_sha = source.get("sha256") or resolved.get("sha256")
    if not source_path or expected_sha is None:
        issues.append(_issue("project.source", "项目有效草稿缺少来源模板路径/摘要"))
    else:
        path = Path(source_path)
        if not path.is_file():
            issues.append(_issue("project.source",
                                 "来源模板不存在：%s" % source_path))
        else:
            try:
                actual = gem_library._sha_file(path)
            except OSError as exc:
                issues.append(_issue("project.source", "来源模板无法读取：" + str(exc)))
            else:
                if actual != expected_sha:
                    issues.append(_issue(
                        "project.source",
                        "来源模板 SHA-256 不一致（期望 %s…，实际 %s…）；请恢复或重新绑定来源"
                        % (str(expected_sha)[:16], actual[:16])))
    for item in effective.get("issues") or []:
        issues.append(_issue("project", "有效草稿校验问题：" + str(item)))
    closed = registry.capability(resolved, "closed_cell") or {}
    if closed.get("compiler") != SUPPORTED_COMPILER:
        issues.append(_issue(
            "project.source",
            "当前来源未登记受支持 SUPCRTBL 单液相子集编译器 %s（实际 %r）；"
            "请显式构建/选择 SUPCRTBL 原始子集来源"
            % (SUPPORTED_COMPILER, closed.get("compiler"))))
    if draft.get("gas_eos") not in ("-", None) or "gas" in (draft.get("phase_classes") or []):
        issues.append(_issue(
            "draft.gas_eos",
            "当前空间路径仅支持 SUPCRTBL 单液相；独立气相/多相输运保持禁用"))
    if draft.get("aqueous_model") is None:
        issues.append(_issue("draft.aqueous_model", "项目草稿缺少水相活度模型"))
    # Fixed valence check against the saved system table and source valence.
    valence = dict(system.get("elements_valence") or {})
    table_valence = table.get("valence") or {}
    elements = list(draft.get("elements") or [])
    if not elements:
        issues.append(_issue("draft.elements", "项目草稿未列出化学元素"))
    for element in elements:
        if element == "Zz":
            continue
        value = valence.get(element, table_valence.get(element))
        if not _is_number(value):
            issues.append(_issue(
                "draft.elements." + str(element),
                "化学元素 %s 缺少固定价态定义（缺价态）" % element))
    aqueous = list(draft.get("aqueous_species") or [])
    selected_species = set(aqueous)
    if not aqueous:
        issues.append(_issue("draft.aqueous_species", "项目草稿未选择水相物种"))
    for name in aqueous:
        row = table_species.get(name)
        if row is None:
            issues.append(_issue("draft.aqueous_species." + str(name),
                                 "所选水相物种不在子集来源表中"))
        elif row.get("state") != "Aqueous":
            issues.append(_issue("draft.aqueous_species." + str(name),
                                 "所选物种在来源表中不是水相"))
    table_aqueous = {row.get("key") for row in table_species.values()
                     if row.get("state") == "Aqueous"}
    if aqueous and set(aqueous) != table_aqueous and \
            set(aqueous) <= set(table_species):
        issues.append(_issue(
            "draft.aqueous_species",
            "子集单格按登记水相物种清单生成；草稿水相清单与来源表不一致（表内 %d，草稿 %d）"
            % (len(table_aqueous), len(set(aqueous)))))
    minerals = list(draft.get("minerals") or [])
    for name in minerals:
        row = table_species.get(name)
        if row is None:
            issues.append(_issue("draft.minerals." + str(name),
                                 "所选矿物不在子集来源表中"))
        elif row.get("state") != "Solid":
            issues.append(_issue("draft.minerals." + str(name),
                                 "所选物种在来源表中不是固相"))
    return {
        "draft": draft, "resolved": resolved, "table": table,
        "table_species": table_species, "system": system,
        "selected_species": selected_species,
        "selected_minerals": list(minerals),
        "source": {"path": source_path, "sha256": expected_sha,
                   "id": source.get("id"),
                   "branch": source.get("branch")},
        "windows": (closed.get("temperature_window_C"),
                    closed.get("pressure_window_Pa")),
    }


def _formula_elements(table_species, recipe):
    elements = set()
    for item in recipe.get("solutes") or []:
        row = table_species.get(item["name"]) or {}
        elements.update(row.get("atoms") or {})
    for item in recipe.get("rock") or []:
        row = table_species.get(item["name"]) or {}
        elements.update(row.get("atoms") or {})
    return elements


def validate_explicit_mapping(effective, config):
    """Validate an already loaded effective project draft against a config."""
    issues = []
    if not isinstance(config, dict):
        return _mapping_result(None, effective, {}, [], False,
                               [_issue("config", "耦合配置必须为对象")])
    if config.get("schema") != CONFIG_SCHEMA:
        issues.append(_issue("config.schema",
                             "耦合配置 schema 必须为 %s" % CONFIG_SCHEMA))
    if config.get("spatial_coupling") is not True:
        return _disabled(effective.get("project", {}).get("project_id"), config)
    context = _draft_check(effective, issues)
    draft = context["draft"]
    table_species = context["table_species"]
    selected_species = context["selected_species"]
    selected_minerals = context["selected_minerals"]

    grid_info, grid_cells, grid_ok = _parse_grid(config.get("grid"), issues)
    dims = (grid_info.get("nx"), grid_info.get("ny"), grid_info.get("nz"))
    materials, labels = _parse_materials(
        config.get("materials"), grid_cells if grid_ok else None, dims,
        selected_minerals, issues, grid_ok=grid_ok)
    water, water_ok = (None, False)
    if grid_ok:
        water, water_ok = _parse_water_domain(
            config.get("water_domain"), grid_cells, dims, labels, issues)
    else:
        issues.append(_issue("water_domain", "网格无效，无法检查水域"))
    pore = _parse_pore_throat(config.get("pore_throat"), issues)
    inlet = None
    if grid_ok:
        inlet = _parse_inlet(config.get("inlet"), grid_info,
                             water["cells"] if water else None, issues)
    else:
        issues.append(_issue("inlet", "网格无效，无法检查入口"))
    feed = _parse_feed(config.get("feed"), selected_species,
                       table_species, issues)
    window_t, window_p = context["windows"]
    thermal = _parse_thermal(config.get("thermal"), draft,
                             window_t, window_p, issues)
    properties = _parse_properties(config.get("properties"), issues)

    # Water-bearing materials must map every selected mineral key.
    if water_ok:
        water_labels = set(water["material_labels"])
        for row in materials:
            if row.get("label") not in water_labels:
                continue
            present = set(row.get("mineral_keys") or {})
            missing = [name for name in selected_minerals
                       if name not in present]
            if missing:
                issues.append(_issue(
                    "materials[%d].mineral_keys" % row["index"],
                    "水域材料 %s 缺少项目已选矿物键：%s"
                    % (row.get("label"), "、".join(missing))))

    # Per-cell recipe trace and element coverage checks.
    traces = []
    if not issues and grid_ok and materials and water and pore and inlet \
            and feed and thermal and properties and not any(
                issue["field"].startswith("project") or
                issue["field"].startswith("draft")
                for issue in issues):
        material_by_cell = {}
        for mat in materials:
            for cell in mat["cells"]:
                material_by_cell[tuple(cell)] = mat
        water_cells = {tuple(c) for c in water["cells"]}
        feed_mol = feed["water_kg"]
        solute_rows = [{"name": row["species"],
                        "mol": row["mol_per_kgw"] * feed_mol}
                       for row in feed["solution"]]
        table_order = {row["key"]: idx
                       for idx, row in enumerate(context["table"].get("species") or [])
                       if isinstance(row, dict)}
        for cell in grid_cells:
            key = tuple(cell)
            mat = material_by_cell[key]
            active = key in water_cells
            mineral_trace = {}
            rock = []
            candidates = []
            excluded = []
            for name in sorted(mat["mineral_keys"],
                               key=lambda n: table_order.get(n, 10 ** 6)):
                entry = mat["mineral_keys"][name]
                permission = entry["precipitation"]
                inventory = entry["inventory_mol"]
                include = permission == "allowed"
                candidate = include and inventory <= 0
                mineral_trace[name] = {
                    "inventory_mol": inventory,
                    "precipitation": permission,
                    "included": bool(active and include),
                    "zero_stock_candidate": bool(active and candidate)}
                if active and include and inventory > 0:
                    rock.append({"name": name, "mol": inventory})
                elif active and candidate:
                    candidates.append(name)
                elif active and permission == "forbidden":
                    excluded.append(name)
            recipe = {
                "schema": "frreact.supcrtbl-subset-recipe/1",
                "temperature_C": thermal["temperature_C"],
                "pressure_Pa": thermal["pressure_Pa"],
                "water_mol": WATER_MOL_PER_KG * feed["water_kg"],
                "solutes": [dict(row) for row in solute_rows],
                "rock": rock,
                "code": draft.get("aqueous_model"),
                "params": list(draft.get("aqueous_params") or []),
                "background": draft.get("aqueous_background"),
                "mode": draft.get("aqueous_mode"),
            }
            if candidates:
                recipe["candidates"] = candidates
            trace = {
                "cell": list(cell),
                "active_water_cell": active,
                "material_label": mat["label"],
                "material_kind": mat["kind"],
                "water_domain": active,
                "mineral_keys": mineral_trace,
                "candidate_minerals": candidates,
                "excluded_minerals": excluded,
                "feed": {"unit": "mol/kgw", "water_kg": feed["water_kg"],
                         "solution": [dict(row) for row in feed["solution"]]},
                "thermal": dict(thermal),
                "properties": dict(properties),
                "pore_throat": dict(pore),
                "inlet": {"face": inlet["face"],
                          "is_inlet_cell": key in {
                              tuple(c) for c in inlet["inlet_cells"]},
                          "flow_m3_s": inlet["flow_m3_s"],
                          "face_area_m2": inlet["face_area_m2"]},
                "selected": {
                    "elements": list(draft.get("elements") or []),
                    "aqueous_species": sorted(selected_species),
                    "minerals": list(selected_minerals)},
                "project_choice": {
                    "effective_content_key": effective.get("effective_content_key"),
                    "source_sha256": context["source"]["sha256"],
                    "aqueous_model": draft.get("aqueous_model"),
                    "aqueous_params": list(draft.get("aqueous_params") or []),
                    "aqueous_background": draft.get("aqueous_background"),
                    "aqueous_mode": draft.get("aqueous_mode"),
                },
            }
            if active:
                covered = _formula_elements(table_species, recipe)
                needed = {el for el in draft.get("elements") or []
                          if el not in ("H", "O", "Zz")}
                missing_elements = sorted(needed - covered)
                trace["elements_covered"] = sorted(covered)
                if missing_elements:
                    issues.append(_issue(
                        "materials[%d].mineral_keys" % mat["index"],
                        "网格 %s 的供液与矿物库存未覆盖项目所选元素：%s"
                        % (list(cell), "、".join(missing_elements))))
                    continue
                try:
                    from . import gem_supcrtbl_full as full
                    full.validate_recipe(recipe, context["table"])
                except (ValueError, KeyError, TypeError) as exc:
                    issues.append(_issue(
                        "materials[%d].mineral_keys" % mat["index"],
                        "网格 %s 配方预检失败：%s" % (list(cell), exc)))
                    continue
                trace["recipe"] = recipe
                trace["recipe_sha256"] = recipe_digest(recipe)
            traces.append(trace)
    result = _mapping_result(None, effective, grid_info, traces,
                             True, issues)
    result["selection"] = {
        "elements": list(draft.get("elements") or []),
        "phase_classes": list(draft.get("phase_classes") or []),
        "aqueous_species": sorted(selected_species),
        "minerals": list(selected_minerals),
        "policies": {
            key: (value.get("policy") if isinstance(value, dict) else value)
            for key, value in ((effective.get("system") or {})
                               .get("selection") or {}).items()},
    }
    if not issues:
        result["cells"] = traces
        result["trace_digest"] = _digest(traces)
        result["water_domain"] = water
        result["materials"] = [
            {"label": mat["label"], "kind": mat["kind"],
             "cells": mat["cells"],
             "mineral_keys": mat["mineral_keys"]}
            for mat in materials]
        result["inlet"] = inlet
        result["pore_throat"] = pore
        result["feed"] = feed
        result["thermal"] = thermal
        result["properties"] = properties
        result["source"] = context["source"]
    return result


def _mapping_result(project_id, effective, grid_info, traces, checked,
                    issues):
    effective = effective if isinstance(effective, dict) else {}
    system = effective.get("system") or {}
    project = effective.get("project") or {}
    return {
        "schema": MAPPING_SCHEMA,
        "project_id": project_id or project.get("project_id"),
        "spatial_coupling": bool(checked),
        "checked": bool(checked),
        "valid": (bool(checked) and not issues),
        "status": "valid" if (checked and not issues) else (
            "invalid" if checked else "disabled"),
        "multiphase_enabled": False,
        "issues": issues,
        "grid": grid_info,
        "input_trace": traces,
        "cell_count": len(traces) if checked else 0,
        "effective_content_key": effective.get("effective_content_key"),
        "system_sha256": system.get("system_sha256") or system.get("sha256"),
        "system_id": system.get("system_id"),
        "system_revision": system.get("revision"),
        "draft": deepcopy(effective.get("draft") or {}),
        "overrides": deepcopy(effective.get("overrides") or {}),
    }


def _preflight(project_id, config, project_root, system_root):
    cfg = config if config is not None else default_config()
    if not isinstance(cfg, dict) or cfg.get("spatial_coupling") is not True:
        return _disabled(project_id, cfg if isinstance(cfg, dict) else {}), None
    issues = []
    if cfg.get("schema") != CONFIG_SCHEMA:
        issues.append(_issue("config.schema",
                             "耦合配置 schema 必须为 %s" % CONFIG_SCHEMA))
        base = _mapping_result(project_id, {}, {}, [], True, issues)
        return base, None
    try:
        status = system_library.project_status(
            project_id, root=project_root, system_root=system_root)
    except Exception as exc:
        return _mapping_result(project_id, {}, {}, [], True,
                               [_issue("project.project_id",
                                       "无法读取项目 %s：%s" % (project_id, exc))]), None
    if not status.get("source_verified"):
        return _mapping_result(
            project_id, {}, {}, [], True,
            [_issue("project.source",
                    "项目公共化学体系来源失效：%s"
                    % (status.get("error") or "来源核验失败"))]), None
    try:
        effective = system_library.effective_project(
            project_id, root=project_root, system_root=system_root)
    except Exception as exc:
        message = str(exc)
        field = ("project.source"
                 if any(token in message for token in ("来源", "核验", "模板",
                                                       "template", "source"))
                 else "project.project_id")
        return _mapping_result(project_id, {}, {}, [], True,
                               [_issue(field, "无法载入项目有效草稿：" + message)]), None
    result = validate_explicit_mapping(effective, cfg)
    result["project_id"] = project_id
    result["project_override_keys"] = sorted(
        (effective.get("overrides") or {}).keys())
    return result, effective


def preflight_ct_mapping(project_id, config=None, *, project_root=None,
                         system_root=None):
    """Spatial mapping preflight; no spatial checks unless explicitly enabled."""
    result, _effective = _preflight(project_id, config, project_root,
                                   system_root)
    return result


def run_mapped_cell(project_id, cell, output_dir, *, config=None,
                    project_root=None, system_root=None):
    """Run one mapped cell in a new isolated directory via native subset compiler."""
    result, effective = _preflight(project_id, config, project_root,
                                  system_root)
    if result.get("status") == "disabled":
        raise ValueError("未点选空间耦合，不能运行空间映射单格")
    if not result.get("valid"):
        raise ValueError("空间映射预检未通过：" + "；".join(
            "%s: %s" % (item["field"], item["message"])
            for item in result.get("issues") or []))
    if (not isinstance(cell, (list, tuple)) or len(cell) != 3
            or not all(_is_int(c) for c in cell)):
        raise ValueError("目标网格单元必须为整数三元组 [i,j,k]")
    key = tuple(cell)
    trace = next((item for item in result.get("input_trace") or []
                  if tuple(item["cell"]) == key), None)
    if trace is None:
        raise ValueError("目标网格单元 %s 不在当前网格中" % (list(key),))
    if not trace.get("active_water_cell") or "recipe" not in trace:
        raise ValueError("目标网格单元 %s 不在水域内，无受支持单液相配方"
                         % (list(key),))
    recipe = trace["recipe"]
    # The cell-local draft narrows minerals to phases enabled in this cell
    # (forbidden phases with zero inventory are explicitly excluded).
    local_draft = deepcopy(effective["draft"])
    active_minerals = [row["name"] for row in recipe.get("rock") or []]
    active_minerals += list(recipe.get("candidates") or [])
    table_order = [row.get("key") for row in
                   (effective["resolved"].get("table") or {}).get("species") or []]
    local_draft["minerals"] = [name for name in table_order
                               if name in active_minerals]
    if local_draft["minerals"] != active_minerals:
        local_draft["minerals"] = active_minerals
    output = Path(output_dir).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("单格核验需要新的隔离目录，禁止覆盖原文件")
    summary = gem_design_cell.run_design_cell(
        effective["resolved"], local_draft, recipe, output)
    if summary.get("recipe_sha256") != trace.get("recipe_sha256"):
        raise ValueError("原生回读配方摘要与逐格输入追踪不一致")
    source = effective["system"].get("source") or {}
    if summary.get("source", {}).get("template_sha256") != source.get("sha256"):
        raise ValueError("原生回读来源摘要与项目绑定来源不一致")
    return {
        "schema": CELL_SCHEMA,
        "project_id": project_id,
        "cell": list(key),
        "output_dir": str(output),
        "effective_content_key": result.get("effective_content_key"),
        "trace_digest": result.get("trace_digest"),
        "recipe_sha256": summary.get("recipe_sha256"),
        "trace_recipe_sha256": trace.get("recipe_sha256"),
        "closure_ok": summary.get("closure_ok"),
        "checks": summary.get("checks"),
        "readback": summary.get("readback"),
        "phases": summary.get("phases"),
        "recipe": recipe,
        "trace": trace,
        "summary": summary,
        "design_bundle": summary.get("design_bundle"),
        "source": context_source(effective),
    }


def context_source(effective):
    source = (effective.get("system") or {}).get("source") or {}
    return {"id": source.get("id"), "path": source.get("path"),
            "sha256": source.get("sha256"),
            "branch": source.get("branch")}

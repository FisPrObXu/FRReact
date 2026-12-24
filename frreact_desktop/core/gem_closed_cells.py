"""Narrow closed-cell workflows for SUPCRTBL and MINES real sources.

The shared recipe is an explicitly structural, closed batch single cell.  MINES
uses the verified GEMSGUI project compiler (``gem_mines_native``); SUPCRTBL
builds a single-liquid GEMS3K system from the registered standard-state table
(``gem_design.point`` + ``gem_design.assemble`` + ``GemNode``).  Both chains
record source records, native parameters, cold readback, bulk/charge closure
and a sealed evidence bundle.

This module never grants MINES a generic CT projection, never mixes free-energy
records from the two libraries and never writes formal revisions, A0 or
production requests.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from geochemistry.v250 import gem_aqueous
from geochemistry.v250 import gem_design as gd
from geochemistry.v250.gem_decisions import activity_contract, native_ipm_activity
from geochemistry.v250.gem_node import GemNode
from geochemistry.v250.gem_system import parse as parse_system, verified

from . import gem_mines_native as mines_native
from . import gem_mines_workflow as mines_flow
from . import gem_source_registry as registry
from . import modeling_workspace

SHARED_SCHEMA = "frreact.closed-cell-shared/1"
SCHEMA = "frreact.supcrtbl-cell-workflow/1"
BCC_SCHEMA = "frreact.closed-cell-bcc/1"
COMBINED_SCHEMA = "frreact.two-library-cell-acceptance/1"
SUPCRTBL_BACKGROUND = "NaCl"
SUPCRTBL_MODE = "SIA"

# Only compounds whose stoichiometry and behaviour are common to both chains
# are admitted.  Amounts are in mol for solutes and g for water/rock.
SOLUTES = {
    "NaCl": {"Na": 1.0, "Cl": 1.0},
    "CaCl2": {"Ca": 1.0, "Cl": 2.0},
    "NaHCO3": {"Na": 1.0, "H": 1.0, "C": 1.0, "O": 3.0},
}
ROCK = {
    "Quartz": {"composition": "Min_Quartz", "formula": {"Si": 1.0, "O": 2.0}},
}
WATER_FORMULA = {"H": 2.0, "O": 1.0}
SHARED_KEYS = {"schema", "project", "system", "branch", "temperature_C",
               "pressure_Pa", "water_g", "solutes", "rock", "phases",
               "title", "comment"}
MINE_RECIPE_KEYS = mines_native.RECIPE_KEYS


def _finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _canonical_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _write_new(path, data):
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(data)


def _same_formula(left, right):
    return (isinstance(left, dict) and isinstance(right, dict)
            and set(left) == set(right)
            and all(abs(float(left[k]) - float(right[k])) < 1e-12 for k in left))


def common_recipe():
    """Return the explicit structural shared closed-cell recipe."""
    return {
        "schema": SHARED_SCHEMA,
        "project": {"code": "FRTwoLib", "name": "common300"},
        "system": "cell300",
        "branch": "withoutss",
        "temperature_C": 300.0,
        "pressure_Pa": 20_000_000.0,
        "water_g": 1000.0,
        "solutes": [
            {"name": "NaCl", "amount_mol": 0.1},
            {"name": "CaCl2", "amount_mol": 0.01},
            {"name": "NaHCO3", "amount_mol": 0.01},
        ],
        "rock": [{"name": "Quartz", "amount_g": 2.0}],
        "phases": ["Quartz"],
        "title": "two-library common closed cell",
        "comment": "structural common bulk; not a project or geological setting",
    }


def validate_shared(recipe):
    """Validate the shared recipe without selecting or trusting either library."""
    if not isinstance(recipe, dict):
        raise ValueError("共享配方须为对象")
    if recipe.get("schema") != SHARED_SCHEMA:
        raise ValueError("共享配方 schema 不符")
    if set(recipe) != SHARED_KEYS:
        extra = sorted(set(recipe) - SHARED_KEYS)
        missing = sorted(SHARED_KEYS - set(recipe))
        raise ValueError("共享配方字段不符" + (
            ("，缺 " + "、".join(missing)) if missing else "") + (
            ("，多 " + "、".join(extra)) if extra else ""))
    project = recipe.get("project")
    if not (isinstance(project, dict) and set(project) == {"code", "name"}
            and isinstance(project.get("code"), str)
            and isinstance(project.get("name"), str)):
        raise ValueError("共享配方工程代码或名称无效")
    if not isinstance(recipe.get("system"), str):
        raise ValueError("共享配方体系名无效")
    if recipe.get("branch") not in ("withoutss", "withss"):
        raise ValueError("共享配方分支须为 withoutss 或 withss")
    for key in ("temperature_C", "pressure_Pa", "water_g"):
        value = recipe.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"共享配方 {key} 无效")
    if not _finite_positive(recipe["temperature_C"] + 273.15) or not _finite_positive(recipe["pressure_Pa"]):
        raise ValueError("共享配方温压无效")
    if not _finite_positive(recipe["water_g"]):
        raise ValueError("共享配方水量须为正")
    solutes = recipe.get("solutes")
    if not isinstance(solutes, list):
        raise ValueError("共享配方溶质须为列表")
    seen = set()
    for row in solutes:
        if (not isinstance(row, dict) or set(row) != {"name", "amount_mol"}
                or row.get("name") not in SOLUTES):
            raise ValueError("共享配方含未登记或无效溶质")
        if row["name"] in seen:
            raise ValueError(f"共享配方溶质重复 {row['name']}")
        seen.add(row["name"])
        if not _finite_positive(row.get("amount_mol")):
            raise ValueError(f"共享配方溶质用量无效 {row['name']}")
    rock = recipe.get("rock")
    if not isinstance(rock, list):
        raise ValueError("共享配方矿物须为列表")
    seen_rock = set()
    for row in rock:
        if (not isinstance(row, dict) or set(row) != {"name", "amount_g"}
                or row.get("name") not in ROCK):
            raise ValueError("共享配方含未登记或无效矿物")
        if row["name"] in seen_rock:
            raise ValueError(f"共享配方矿物重复 {row['name']}")
        seen_rock.add(row["name"])
        if not _finite_positive(row.get("amount_g")):
            raise ValueError(f"共享配方矿物用量无效 {row['name']}")
    phases = recipe.get("phases")
    if (not isinstance(phases, list) or len(set(phases)) != len(phases)
            or any(not isinstance(x, str) or x not in ROCK for x in phases)
            or set(phases) != seen_rock):
        raise ValueError("共享配方平衡相须与已登记矿物一致")
    for key in ("title", "comment"):
        value = recipe.get(key, "")
        if (not isinstance(value, str) or len(value.encode()) >= 64
                or "\n" in value or "\r" in value):
            raise ValueError(f"共享配方 {key} 无效")
    return True


def mines_recipe(shared, *, activity=None):
    """Convert the shared recipe to a MINES closed-cell recipe (without running).

    ``activity`` optionally overrides the default H/EDH_H + disabled gas block
    with a validated ``{"code", "params", "gas", ...}`` selection.
    """
    validate_shared(shared)
    elements = set(WATER_FORMULA)
    for row in shared["solutes"]:
        elements.update(SOLUTES[row["name"]])
    for row in shared["rock"]:
        elements.update(ROCK[row["name"]]["formula"])
    elements.add("Zz")
    compositions = [{"name": "Aqua", "unit": "g", "amount": float(shared["water_g"])}]
    for row in shared["solutes"]:
        compositions.append({"name": row["name"], "unit": "mol",
                             "amount": float(row["amount_mol"])})
    for row in shared["rock"]:
        compositions.append({"name": ROCK[row["name"]]["composition"], "unit": "g",
                             "amount": float(row["amount_g"])})
    aq = deepcopy(mines_native.ACTIVITY | {"phase": "aq_gen"})
    if activity is not None:
        if not isinstance(activity, dict):
            raise ValueError("activity 须为对象")
        unknown = sorted(set(activity) - {"phase", "code", "params", "gas",
                                          "gas_parameters"})
        if unknown:
            raise ValueError("activity 含未知字段: " + "、".join(unknown))
        for key in ("code", "params", "gas"):
            if key in activity:
                aq[key] = deepcopy(activity[key])
        aq["phase"] = "aq_gen"
        from geochemistry.v250 import gem_models
        if aq.get("code") not in gem_models.AQUEOUS or aq.get("gas") not in gem_models.GAS:
            raise ValueError("activity 模型代码未登记")
        vals, _warn = gem_models.validate_aqueous_params(aq["code"], aq["params"])
        aq["params"] = list(vals)
        if aq["gas"] != "-" and not aq["params"]:
            raise ValueError("activity 参数无效")
    recipe = {
        "schema": mines_native.SCHEMA,
        "project": {"code": shared["project"]["code"], "name": shared["project"]["name"]},
        "system": shared["system"],
        "branch": shared["branch"],
        "temperature_C": float(shared["temperature_C"]),
        "pressure_Pa": float(shared["pressure_Pa"]),
        "elements": sorted(elements),
        "aqueous": aq,
        "phases": list(shared["phases"]),
        "compositions": compositions,
        "title": shared["title"],
        "comment": shared["comment"],
    }
    if activity is not None and activity.get("gas_parameters") is not None:
        recipe["gas_parameters"] = deepcopy(activity["gas_parameters"])
    return recipe


def supcrtbl_inputs(shared, table):
    """Derive SUPCRTBL elemental totals and compounds from the shared recipe."""
    validate_shared(shared)
    if not isinstance(table, dict) or not isinstance(table.get("species"), list):
        raise ValueError("SUPCRTBL 标准表无效")
    rows = {row.get("key"): row for row in table["species"] if isinstance(row, dict)}
    if "H2O(aq)" not in rows:
        raise ValueError("SUPCRTBL 标准表缺少 H2O(aq)")
    valence = table.get("valence")
    if not isinstance(valence, dict):
        raise ValueError("SUPCRTBL 标准表缺少价态表")
    water_mass = rows["H2O(aq)"].get("mass_kg_mol")
    if not _finite_positive(water_mass):
        raise ValueError("SUPCRTBL 水的摩尔质量无效")
    totals = {}
    oxygen_expected = 0.0

    def add_formula(formula, moles):
        nonlocal oxygen_expected
        for element, count in formula.items():
            if element == "O":
                oxygen_expected += count * moles
            else:
                totals[element] = totals.get(element, 0.0) + count * moles

    water_mol = (float(shared["water_g"]) / 1000.0) / float(water_mass)
    add_formula(WATER_FORMULA, water_mol)
    for row in shared["solutes"]:
        add_formula(SOLUTES[row["name"]], float(row["amount_mol"]))
    phase_records = []
    for row in shared["rock"]:
        name = row["name"]
        record = rows.get(name)
        if (not isinstance(record, dict) or record.get("state") != "Solid"
                or not _same_formula(record.get("atoms"), ROCK[name]["formula"])):
            raise ValueError(f"SUPCRTBL 标准表缺少或不符合登记矿物 {name}")
        molar_mass = record.get("mass_kg_mol")
        if not _finite_positive(molar_mass):
            raise ValueError(f"SUPCRTBL 矿物摩尔质量无效 {name}")
        moles = (float(row["amount_g"]) / 1000.0) / float(molar_mass)
        add_formula(ROCK[name]["formula"], moles)
        phase_records.append(dict(name=name, moles=moles, amount_g=float(row["amount_g"])))
    totals = {key: value for key, value in totals.items() if key != "O"}
    for element, value in totals.items():
        if element not in valence or not math.isfinite(value) or value <= 0:
            raise ValueError(f"SUPCRTBL 独立组分无效 {element}")
    oxygen_calculated = gem_aqueous.oxygen(valence, totals)
    if abs(oxygen_calculated - oxygen_expected) > 1e-9 * max(1.0, oxygen_expected):
        raise ValueError("共享配方的氧与氧化态/电荷不闭合")
    ordered = {key: totals[key] for key in sorted(totals)}
    return dict(
        totals=ordered,
        components=sorted(ordered) + ["Zz"],
        phases=[row["name"] for row in shared["rock"]],
        water_mol=water_mol,
        oxygen_mol=oxygen_expected,
        oxygen_from_valence=oxygen_calculated,
        oxygen_dependent=True,
        records=phase_records,
    )


def _selected_phase_records(table, phases):
    rows = {row.get("key"): row for row in table["species"] if isinstance(row, dict)}
    out = []
    for name in phases:
        row = rows.get(name)
        if not isinstance(row, dict) or row.get("state") != "Solid":
            raise ValueError(f"SUPCRTBL 缺少纯固相记录 {name}")
        out.append({key: deepcopy(row[key]) for key in (
            "key", "label", "state", "atoms", "charge", "mass_kg_mol",
            "G_J_mol", "V_m3_mol", "model")})
    return out


def _check_activity(binding, expected=None):
    """Verify native IPM/DCH against the expected two-library activity contract."""
    _, payload = verified(binding)
    _, dch = parse_system(payload["dch"], "dch")
    _, ipm = parse_system(payload["ipm"], "ipm")
    activity = native_ipm_activity(ipm)
    if expected is None:
        expected = activity_contract(SUPCRTBL_BACKGROUND, SUPCRTBL_MODE)
    eff = expected.get("effective") if isinstance(expected, dict) else None
    if not isinstance(eff, dict):
        raise ValueError("SUPCRTBL 期望活度合同无效")
    if (activity.get("code") != eff.get("code")
            or activity.get("background") != eff.get("background")):
        raise ValueError(
            "SUPCRTBL 原生 IPM 活度合同不符: "
            f"native {activity.get('code')}/{activity.get('background')} vs "
            f"expected {eff.get('code')}/{eff.get('background')}")
    pmc = list(activity.get("PMc") or [])[:5]
    wanted = list(eff.get("params") or [])
    if len(pmc) != len(wanted) or not all(
            abs(float(a) - float(b)) < 1e-4 for a, b in zip(pmc, wanted)):
        raise ValueError(
            f"SUPCRTBL 原生 IPM 参数与 {eff.get('code')}/{eff.get('native_name')} "
            f"合同不符 {pmc} vs {wanted}")
    if not (dch and isinstance(dch.get("ccPH"), list) and dch["ccPH"]
            and dch["ccPH"][0] == "a"
            and dch["ccPH"].count("a") == 1
            and any(x not in ("a", "s") for x in dch["ccPH"]) is False
            and not any(x in ("g", "f") for x in dch["ccPH"])):
        raise ValueError("SUPCRTBL 原生 DCH 相表不是单液相加纯固相")
    if not (dch.get("Pval") and dch["Pval"][0] > 0
            and dch.get("denW") and dch["denW"][0] > 0
            and dch.get("epsW") and dch["epsW"][0] > 1):
        raise ValueError("SUPCRTBL 原生水相物性不在液相范围")
    return activity, dch


def _balance_residual(dch, node):
    ni, nd = dch["nIC"], dch["nDC"]
    matrix = dch["A"]
    if len(matrix) != ni * nd or len(node["xDC"]) != nd or len(node["bIC"]) != ni:
        raise ValueError("SUPCRTBL 原生 DCH 化学计量矩阵长度不符")
    residual = max(abs(sum(matrix[j * ni + i] * node["xDC"][j] for j in range(nd))
                       - node["bIC"][i]) for i in range(ni))
    scale = max(1.0, max(abs(x) for x in node["bIC"]))
    if not math.isfinite(residual) or residual > 1e-8 * scale:
        raise ValueError(f"SUPCRTBL 冷读回质量/电荷残差过大 {residual:g}")
    return residual, scale


def _phase_amounts(summary, node):
    amounts = {}
    for index, name in enumerate(summary["phases"]):
        value = node["xPH"][index]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < -1e-12:
            raise ValueError(f"SUPCRTBL 相量非法 {name}")
        amounts[name] = float(value)
    return amounts


def _bcc_summary(shared, receipt):
    checks = receipt.get("checks") or {}
    required = ("source_registered", "source_unchanged", "point_in_window",
                "phase_records_match", "activity_contract", "liquid_single_phase",
                "gas_disabled", "mass_and_charge_balance", "cold_load_consistent",
                "cold_solve_consistent")
    closure_checks = {name: checks.get(name) is True for name in required}
    residual = receipt["readback"].get("mass_balance_residual")
    closure_ok = (all(closure_checks.values())
                  and isinstance(residual, (int, float)) and abs(residual) <= 1e-9)
    return dict(
        schema=BCC_SCHEMA,
        basis="closed batch single cell; registered SUPCRTBL table + GEMS3K cold readback",
        components=list(receipt["components"]),
        temperature_C=receipt["temperature_C"],
        pressure_Pa=receipt["pressure_Pa"],
        bulk_inputs=dict(water_g=shared["water_g"], solutes=deepcopy(shared["solutes"]),
                         rock=deepcopy(shared["rock"])),
        elemental_totals=deepcopy(receipt["totals"]),
        oxygen_dependent=True,
        phase_amounts=[dict(name=name, amount=amount)
                       for name, amount in receipt["readback"]["phases"].items()],
        pH=receipt["readback"].get("pH"),
        Eh=receipt["readback"].get("Eh"),
        IS=receipt["readback"].get("IS"),
        Gs=receipt["readback"].get("Gs"),
        mass_balance_residual=residual,
        mass_balance_scale=receipt["readback"].get("mass_balance_scale"),
        checks=closure_checks,
        closure_ok=bool(closure_ok),
        solve_status=receipt["readback"].get("resolve", {}).get("status"),
        note=("闭合单格只核对登记 SUPCRTBL 标准态表、共享配方投料、"
              "原生元素/电荷闭合与冷读回一致性；不代表 CT 投影、开放体系或地史适用性"),
    )


def supcrtbl_closed_cell(shared, source, work_dir, *, code="H", params=None,
                         background=None, mode=None):
    """Run one SUPCRTBL closed-cell equilibrium in a fresh isolated work dir."""
    validate_shared(shared)
    try:
        from geochemistry.v250 import gem_models
        vals, param_warnings = gem_models.validate_aqueous_params(
            code, list(params) if params is not None else
            list(gem_models.AQUEOUS.get(code, {}).get("default_params") or []))
        expected_activity = activity_contract(
            background if background is not None else SUPCRTBL_BACKGROUND,
            mode if mode is not None else SUPCRTBL_MODE,
            code=code, params=vals)
        eff_activity = expected_activity["effective"]
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"SUPCRTBL 活度配置无效: {exc}") from exc
    if eff_activity.get("code") not in ("D", "H", "1"):
        raise ValueError("SUPCRTBL 闭合单格仅支持已核验的 D/H/1 水相模型")
    source = Path(source).expanduser()
    resolved = registry.resolve_ct_source({"path": str(source)}, require_supported=True)
    if resolved["source_id"] != registry.SUPCRTBL_ID:
        raise ValueError("仅支持已登记 SUPCRTBL 标准表来源")
    if not registry.supports(resolved["capabilities"], "closed_cell"):
        raise ValueError("SUPCRTBL 来源未登记闭合单格能力")
    if resolved["capabilities"]["capabilities"]["closed_cell"].get("compiler") != "gem_closed_cells.supcrtbl_closed_cell":
        raise ValueError("SUPCRTBL 闭合单格能力实现未登记")
    source_path = Path(resolved["path"])
    digest_before = mines_flow._file_digest(source_path)
    if digest_before != resolved["sha256"]:
        raise ValueError("SUPCRTBL 来源模板摘要不符")
    table_header = resolved["table"]
    if (table_header.get("database") != registry.SUPCRTBL_DATABASE
            or str(table_header.get("version")) != registry.SUPCRTBL_VERSION
            or table_header.get("sha256") != registry.SUPCRTBL_EMBEDDED_SHA256):
        raise ValueError("SUPCRTBL 库身份与登记数据库不符")
    window = registry.tp_window(resolved["capabilities"])
    if window is None:
        raise ValueError("SUPCRTBL 来源缺少已登记温压窗口")
    t0, t1, p0, p1 = window
    celsius, pascal = float(shared["temperature_C"]), float(shared["pressure_Pa"])
    if not (t0 <= celsius <= t1 and p0 <= pascal <= p1):
        raise ValueError("温压点超出已登记 CT 编译窗口")
    table = gd.point(source_path, celsius, pascal)
    if (abs(table.get("T_K", 0.0) - (celsius + 273.15)) > 1e-7
            or abs(table.get("P_Pa", 0.0) - pascal) > 1e-4):
        raise ValueError("SUPCRTBL 标准点温压与配方不符")
    if (table.get("database") != registry.SUPCRTBL_DATABASE
            or str(table.get("version")) != registry.SUPCRTBL_VERSION
            or table.get("sha256") != registry.SUPCRTBL_EMBEDDED_SHA256):
        raise ValueError("SUPCRTBL 标准点库身份不符")
    inputs = supcrtbl_inputs(shared, table)
    phases = inputs["phases"]
    phase_records = _selected_phase_records(table, phases)
    work = Path(work_dir).absolute()
    if ".." in work.parts:
        raise ValueError("工作目录不能含上级路径")
    if work.exists() or work.is_symlink():
        raise ValueError("隔离工作目录已存在，拒绝覆盖")
    modeling_workspace._assert_not_protected(work)
    work.mkdir(parents=True)
    _write_new(work / "recipe.json", _canonical_bytes(shared))
    input_doc = dict(
        schema="frreact.supcrtbl-cell-input/1",
        recipe_sha256=mines_flow.recipe_digest(shared),
        source=dict(path=str(source_path), template_sha256=digest_before,
                    source_id=resolved["source_id"], database=table["database"],
                    version=table["version"], database_sha256=table["sha256"],
                    table_fingerprint=mines_flow.recipe_digest(table)),
        temperature_C=celsius, pressure_Pa=pascal,
        totals=inputs["totals"], components=inputs["components"], phases=phases,
        water_mol=inputs["water_mol"], oxygen_mol=inputs["oxygen_mol"],
        oxygen_from_valence=inputs["oxygen_from_valence"],
        oxygen_dependent=True, phase_records=phase_records,
        activity=dict(code=eff_activity.get("code"),
                      params=list(eff_activity.get("params") or []),
                      background=eff_activity.get("background"),
                      mode=eff_activity.get("mode"),
                      gas="-"),
    )
    _write_new(work / "input.json", _canonical_bytes(input_doc))
    destination = work / "system"
    # Bind the same precision as the reference SUPCRTBL calculations.
    # The example system installed with GEMS can have a much looser DK.
    package = gd.assemble(destination, table, inputs["totals"], phases,
                          convergence=4.e-11,
                          background=eff_activity.get("background"),
                          mode=eff_activity.get("mode"), code=eff_activity.get("code"),
                          params=eff_activity.get("params"))
    binding = package["binding"]
    if (binding.get("system", {}).get("components") != inputs["components"]
            or binding.get("system", {}).get("phases") != ["water"] + phases
            or binding.get("system", {}).get("solutions") != 1
            or binding.get("mode") != eff_activity.get("mode")):
        raise ValueError("SUPCRTBL 原生体系组分/相表/模式与配方不符")
    activity, dch = _check_activity(binding, expected_activity)
    if expected_activity.get("effective", {}).get("native_key") != {
            "D": "AQELIA/aq_gen/Davies", "H": "AQELIA/aq_gen/EDH_H",
            "1": "AQELIA/aq_gen/DH_LL"}.get(eff_activity.get("code")):
        raise ValueError("SUPCRTBL 活度合同未绑定所请求的水相模型")
    with GemNode(binding) as node:
        trial = node.dump()
        identity = deepcopy(node.identity)
        if any(abs(value) > 1e-12 for value in trial["xPH"]):
            raise ValueError("SUPCRTBL 初始体系不是冷启动状态")
        solved, meta = node.solve(trial)
    _write_new(work / "equilibrium.json", _canonical_bytes(solved))
    with GemNode(binding) as node:
        node.load(solved)
        readback = node.dump()
    pH_diff = abs(readback["pH"] - solved["pH"])
    IS_diff = abs(readback["IS"] - solved["IS"])
    Gs_diff = abs(readback["Gs"] - solved["Gs"])
    xPH_diff = max(abs(a - b) for a, b in zip(readback["xPH"], solved["xPH"]))
    cold_load_ok = (pH_diff < 1e-9 and IS_diff < 1e-12
                    and Gs_diff <= 1e-6 * max(1.0, abs(solved["Gs"]))
                    and xPH_diff < 1e-12)
    if not cold_load_ok:
        raise ValueError("SUPCRTBL 冷读回与求解状态不一致")
    with GemNode(binding) as node:
        solved2, meta2 = node.solve(trial)
    cold_solve_pH = abs(solved2["pH"] - solved["pH"])
    cold_solve_IS = abs(solved2["IS"] - solved["IS"])
    cold_solve_Gs = abs(solved2["Gs"] - solved["Gs"])
    cold_solve_ok = (cold_solve_pH < 1e-4
                     and cold_solve_IS < 1e-6 * max(1.0, abs(solved["IS"]))
                     and cold_solve_Gs <= 1e-4 * max(1.0, abs(solved["Gs"])))
    if not cold_solve_ok:
        raise ValueError("SUPCRTBL 冷启动再求解未收敛到同一状态")
    residual, scale = _balance_residual(dch, readback)
    phase_amounts = _phase_amounts(binding["system"], readback)
    if (phase_amounts.get("water", 0.0) <= 0.0 or readback["xPA"][0] <= 0.0
            or readback["vPS"][0] <= 0.0 or readback["mPS"][0] <= 0.0):
        raise ValueError("SUPCRTBL 冷读回水相量或体积无效")
    for name in phases:
        if name not in phase_amounts or phase_amounts[name] < -1e-12:
            raise ValueError(f"SUPCRTBL 冷读回缺少相量 {name}")
    digest_after = mines_flow._file_digest(source_path)
    if digest_after != digest_before:
        raise ValueError("SUPCRTBL 来源文件在运行后发生变化")
    checks = dict(
        source_registered=True,
        source_unchanged=digest_after == digest_before,
        point_in_window=True,
        phase_records_match=(len(phase_records) == len(phases)),
        activity_contract=True,
        liquid_single_phase=bool(binding["system"]["solutions"] == 1 and
                                 all(x in ("a", "s") for x in dch["ccPH"])),
        gas_disabled=bool("g" not in dch["ccPH"] and "f" not in dch["ccPH"]),
        mass_and_charge_balance=bool(residual <= 1e-9),
        cold_load_consistent=bool(cold_load_ok),
        cold_solve_consistent=bool(cold_solve_ok),
    )
    readback_doc = dict(
        pH=readback["pH"], IS=readback["IS"], Eh=readback["Eh"], Gs=readback["Gs"],
        temperature_C=readback["TK"] - 273.15, pressure_Pa=readback["P"],
        phases=phase_amounts,
        water_mol=readback["xPA"][0],
        mass_balance_residual=residual,
        mass_balance_scale=scale,
        cold_load=dict(pH_diff=pH_diff, IS_diff=IS_diff, Gs_diff=Gs_diff,
                       xPH_max_diff=xPH_diff),
        cold_solve=dict(pH_diff=cold_solve_pH, IS_diff=cold_solve_IS,
                        Gs_diff=cold_solve_Gs, status=meta2.get("status")),
        resolve=dict(pH=solved["pH"], IS=solved["IS"], status=meta.get("status")),
    )
    receipt = dict(
        schema=SCHEMA,
        recipe_sha256=mines_flow.recipe_digest(shared),
        source=dict(path=str(source_path), template_sha256=digest_before,
                    source_id=resolved["source_id"], source_name=resolved["source_name"],
                    fingerprint=resolved["fingerprint"], database=table["database"],
                    version=table["version"], database_sha256=table["sha256"],
                    table_fingerprint=mines_flow.recipe_digest(table),
                    temperature_window_C=[t0, t1],
                    pressure_window_Pa=[p0, p1],
                    capabilities=deepcopy(resolved["capabilities"])),
        temperature_C=celsius, pressure_Pa=pascal,
        point=dict(T_K=table["T_K"], P_Pa=table["P_Pa"],
                   denW=table["denW"], epsW=table["epsW"],
                   species_count=len(table["species"])),
        components=inputs["components"], totals=inputs["totals"],
        phases=["water"] + phases, phase_records=phase_records,
        input=dict(path="input.json", recipe_sha256=mines_flow.recipe_digest(shared)),
        binding=binding, identity=identity,
        activity=dict(contract=expected_activity, native=activity),
        trial=dict(pH=trial["pH"], xPH=list(trial["xPH"]),
                   bIC=list(trial["bIC"])),
        readback=readback_doc, checks=checks,
        entry=binding["entry"], export_dir=str(Path(binding["entry"]).parent),
    )
    _write_new(work / "readback.json", _canonical_bytes(readback_doc))
    _write_new(work / "receipt.json", _canonical_bytes(receipt))
    bcc = _bcc_summary(shared, receipt)
    if not bcc["closure_ok"]:
        raise ValueError("SUPCRTBL 单格闭合核对未通过")
    summary = dict(
        schema=SCHEMA,
        recipe_sha256=receipt["recipe_sha256"],
        source=deepcopy(receipt["source"]),
        runtime=deepcopy(identity),
        inputs=dict(totals=deepcopy(inputs["totals"]),
                    components=list(inputs["components"]),
                    phases=list(inputs["phases"]),
                    water_mol=inputs["water_mol"]),
        checks=deepcopy(checks),
        readback=deepcopy(readback_doc),
        summary=dict(components=list(inputs["components"]),
                     phases=list(binding["system"]["phases"]),
                     species=list(binding["system"]["species"]),
                     solutions=binding["system"]["solutions"],
                     activity=deepcopy(activity),
                     system_sha256=binding["sha256"]),
        bcc=bcc,
        binding=deepcopy(binding),
        entry=receipt["entry"],
        export_dir=receipt["export_dir"],
    )
    summary["input"] = dict(path="input.json", sha256=mines_flow._file_digest(work / "input.json"),
                            recipe_sha256=summary["recipe_sha256"])
    _write_new(work / "workflow.json", _canonical_bytes(summary))
    files = mines_flow._write_manifest(work)
    summary["manifest"] = dict(path=str(work / "SHA256SUMS"), files=files,
                               sha256=mines_flow._file_digest(work / "SHA256SUMS"))
    return summary


def verify_supcrtbl_evidence(directory):
    """Verify a SUPCRTBL bundle's manifest, native binding and cold readback."""
    directory = Path(directory)
    bundle = mines_flow.verify_bundle(directory)
    receipt = json.loads((directory / "receipt.json").read_text())
    if receipt.get("schema") != SCHEMA:
        raise ValueError("SUPCRTBL 证据回执 schema 不符")
    recipe = json.loads((directory / "recipe.json").read_text())
    validate_shared(recipe)
    if mines_flow.recipe_digest(recipe) != receipt.get("recipe_sha256"):
        raise ValueError("SUPCRTBL 证据配方摘要不符")
    source = receipt.get("source") or {}
    source_path = Path(str(source.get("path") or ""))
    if not source_path.is_file() or mines_flow._file_digest(source_path) != source.get("template_sha256"):
        raise ValueError("SUPCRTBL 来源模板缺失或摘要不符")
    binding = receipt.get("binding")
    summary, payload = verified(binding)
    activity, dch = _check_activity(binding, (receipt.get("activity") or {}).get("contract"))
    if (summary.get("components") != receipt.get("components")
            or summary.get("phases") != receipt.get("phases")
            or summary.get("solutions") != 1):
        raise ValueError("SUPCRTBL 证据组分或相表与回执不符")
    equilibrium = json.loads((directory / "equilibrium.json").read_text())
    with GemNode(binding) as node:
        node.load(equilibrium)
        readback = node.dump()
    stored = receipt.get("readback") or {}
    if (abs(readback["pH"] - stored.get("pH", float("nan"))) > 1e-9
            or abs(readback["IS"] - stored.get("IS", float("nan"))) > 1e-12
            or abs(readback["Gs"] - stored.get("Gs", float("nan"))) > 1e-6 * max(1.0, abs(stored.get("Gs", 0.0)))):
        raise ValueError("SUPCRTBL 证据冷读回与回执不符")
    residual, scale = _balance_residual(dch, readback)
    if abs(residual - stored.get("mass_balance_residual", float("nan"))) > 1e-12:
        raise ValueError("SUPCRTBL 证据质量/电荷残差不符")
    phase_amounts = _phase_amounts(summary, readback)
    if set(phase_amounts) != set(stored.get("phases") or {}):
        raise ValueError("SUPCRTBL 证据相量集合不符")
    for name, value in stored["phases"].items():
        if abs(phase_amounts[name] - value) > 1e-12:
            raise ValueError(f"SUPCRTBL 证据相量不符 {name}")
    return dict(directory=str(directory), manifest=bundle,
                recipe_sha256=receipt["recipe_sha256"],
                system_sha256=binding["sha256"], residual=residual,
                checks=deepcopy(receipt["checks"]))


def _comparison(shared, mines_summary, sup_summary):
    validate_shared(shared)
    shared_digest = mines_flow.recipe_digest(shared)
    expected_mines = mines_flow.recipe_digest(mines_recipe(shared))
    m_rb = mines_summary["readback"]
    s_rb = sup_summary["readback"]
    m_phases = [row["name"] for row in mines_summary["bcc"]["phase_amounts"]]
    s_phases = [row["name"] for row in sup_summary["bcc"]["phase_amounts"]]
    checks = dict(
        mines_checks=bool(all(mines_summary["checks"].values())
                          and mines_summary["bcc"]["closure_ok"]),
        supcrtbl_checks=bool(all(sup_summary["checks"].values())
                             and sup_summary["bcc"]["closure_ok"]),
        shared_recipe_derivation=bool(mines_summary["recipe_sha256"] == expected_mines
                                      and sup_summary["recipe_sha256"] == shared_digest),
        same_temperature_pressure=bool(
            abs(m_rb["temperature_C"] - shared["temperature_C"]) < 1e-7
            and abs(s_rb["temperature_C"] - shared["temperature_C"]) < 1e-7
            and abs(m_rb["pressure_Pa"] - shared["pressure_Pa"]) <= 1e-4
            and abs(s_rb["pressure_Pa"] - shared["pressure_Pa"]) <= 1e-4),
        common_phases=bool("Quartz" in m_phases and "Quartz" in s_phases
                           and "aq_gen" in m_phases and "water" in s_phases),
        distinct_registered_sources=bool(
            mines_summary["source"].get("branch") in ("withoutss", "withss")
            and mines_summary["source"].get("fingerprint")
            and sup_summary["source"].get("source_id") == registry.SUPCRTBL_ID
            and sup_summary["source"].get("database_sha256") == registry.SUPCRTBL_EMBEDDED_SHA256),
        activity_contract=bool(
            mines_summary["bcc"]["checks"].get("activity_contract")
            and sup_summary["checks"].get("activity_contract")
            and sup_summary["summary"]["activity"].get("code") in ("D", "H", "1")
            and mines_summary["bcc"].get("aqueous_model") ==
                sup_summary["summary"]["activity"].get("code")
            and len(sup_summary["summary"]["activity"].get("PMc") or []) >= 5),
        bulk_closure=bool(mines_summary["bcc"]["closure_ok"]
                          and sup_summary["bcc"]["closure_ok"]),
    )
    return dict(
        schema=COMBINED_SCHEMA,
        shared_recipe=deepcopy(shared),
        shared_recipe_sha256=shared_digest,
        mines_recipe_sha256=mines_summary["recipe_sha256"],
        supcrtbl_recipe_sha256=sup_summary["recipe_sha256"],
        checks=checks,
        all_ok=bool(all(checks.values())),
        results=dict(
            mines=dict(source=deepcopy(mines_summary["source"]),
                       runtime=deepcopy(mines_summary["runtime"]),
                       phases=m_phases, pH=m_rb["pH"], IS=m_rb["IS"],
                       Eh=m_rb["Eh"], Gs=m_rb["Gs"],
                       mass_balance_residual=m_rb["mass_balance_residual"],
                       phase_amounts=deepcopy(mines_summary["bcc"]["phase_amounts"])),
            supcrtbl=dict(source=deepcopy(sup_summary["source"]),
                          runtime=deepcopy(sup_summary["runtime"]),
                          phases=s_phases, pH=s_rb["pH"], IS=s_rb["IS"],
                          Eh=s_rb["Eh"], Gs=s_rb["Gs"],
                          mass_balance_residual=s_rb["mass_balance_residual"],
                          phase_amounts=deepcopy(sup_summary["bcc"]["phase_amounts"])),
        ),
        differences=dict(
            pH=sup_summary["readback"]["pH"] - mines_summary["readback"]["pH"],
            IS=sup_summary["readback"]["IS"] - mines_summary["readback"]["IS"],
            Eh=sup_summary["readback"]["Eh"] - mines_summary["readback"]["Eh"],
            Gs=sup_summary["readback"]["Gs"] - mines_summary["readback"]["Gs"],
            note=("两条链使用各自真实来源记录与标准态/水相模型；"
                  "数值差不作为相等性检验，也不跨库拼接常数"),
        ),
        scope_note=("仅闭合批式单格原生核验，共享配方为结构示例而非项目或地质设定；"
                    "MINES 通用 CT 投影仍未启用，未写正式修订、A0、工单或生产结果"),
    )


def run_two_library(shared, mines_source, supcrtbl_source, output_dir, *, runtime=None):
    """Run both independent closed-cell chains and seal a combined comparison."""
    validate_shared(shared)
    root = Path(output_dir).absolute()
    if ".." in root.parts:
        raise ValueError("输出目录不能含上级路径")
    if root.exists() or root.is_symlink():
        raise ValueError("输出目录已存在，拒绝覆盖")
    modeling_workspace._assert_not_protected(root)
    root.mkdir(parents=True)
    _write_new(root / "shared-recipe.json", _canonical_bytes(shared))
    mines_recipe_doc = mines_recipe(shared)
    mines_summary = mines_flow.run_cell(
        mines_recipe_doc, mines_source, root / "mines", runtime=runtime)
    sup_summary = supcrtbl_closed_cell(shared, supcrtbl_source, root / "supcrtbl")
    mines_bundle = mines_flow.verify_bundle(root / "mines")
    sup_verify = verify_supcrtbl_evidence(root / "supcrtbl")
    comparison = _comparison(shared, mines_summary, sup_summary)
    if not comparison["all_ok"]:
        raise ValueError("两库单格验收检查未通过: " + "、".join(
            k for k, v in comparison["checks"].items() if not v))
    comparison["bundles"] = dict(mines=mines_bundle, supcrtbl=sup_verify)
    comparison["input"] = dict(path="shared-recipe.json", sha256=mines_flow._file_digest(
        root / "shared-recipe.json"), recipe_sha256=comparison["shared_recipe_sha256"])
    _write_new(root / "comparison.json", _canonical_bytes(comparison))
    files = mines_flow._write_manifest(root)
    comparison["manifest"] = dict(path=str(root / "SHA256SUMS"), files=files,
                                  sha256=mines_flow._file_digest(root / "SHA256SUMS"))
    return comparison


def describe(summary):
    """Compact human-readable summary of a SUPCRTBL closed cell."""
    if not isinstance(summary, dict):
        return ""
    checks = summary.get("checks") or {}
    bcc = summary.get("bcc") or {}
    readback = summary.get("readback") or {}
    source = summary.get("source") or {}
    lines = [
        f"SUPCRTBL 闭合单格 · 数据库 {source.get('database')} {source.get('version')}",
        f"模板摘要 {str(source.get('template_sha256'))[:16]} · "
        f"库摘要 {str(source.get('database_sha256'))[:16]}",
        f"{summary.get('summary', {}).get('components')}",
        f"T {readback.get('temperature_C'):g} °C · P {readback.get('pressure_Pa')/1e6:g} MPa",
        f"pH {readback.get('pH'):.9g} · IS {readback.get('IS'):.9g} · Eh {readback.get('Eh'):.9g}",
        f"Gs {readback.get('Gs'):.12g} J/mol · 质量/电荷残差 "
        f"{readback.get('mass_balance_residual'):.3e}",
        "闭合检查  " + ("全部通过" if all(checks.values()) and bcc.get("closure_ok")
                        else "存在失败 " + "、".join(k for k, v in checks.items() if not v)),
        "原生体系 " + str(summary.get("entry")),
    ]
    return "\n".join(lines)

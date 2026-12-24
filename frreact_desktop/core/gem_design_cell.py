"""Bind an independently authored chemistry draft to a registered closed cell.

No model, grid, CT or project is used here.  The two native compilers accept
different recipes.  Validate both the user selections and the actual recipe,
then seal the two together with an independently verified native bundle.
"""
import math
from pathlib import Path

from geochemistry.v250 import gem_system

from . import gem_closed_cells as cells
from . import gem_mines_native as mines
from . import gem_mines_workflow as workflow
from . import gem_source_registry as registry
from . import modeling_workspace
from .gem_chemical_design import Catalogue


def _gemsdb_record(entry):
    if not isinstance(entry, dict):
        return None
    if entry.get("kind") == "gemsdb":
        return entry.get("record", entry)
    if (entry.get("source_kind") == "gemsdb" and "id" in entry
            and "record" not in entry):
        return entry
    return None


def _gemsdb_default_recipe(entry, record, draft, base):
    catalogue = Catalogue(entry)
    elements = list(dict.fromkeys(draft.get("elements") or []))
    code = draft.get("aqueous_model") or "H"
    params = list(draft.get("aqueous_params") or [])
    if not params:
        params = (list(catalogue.default_params) if code == catalogue.default_code
                  else list(catalogue.aqueous_descriptor(code).get("default_params") or []))
    if "Aqua" not in catalogue.compositions:
        raise ValueError("GEMBASE 来源缺少 Aqua Compos 记录")
    compositions = [dict(name="Aqua", unit="mol", amount=55.508)]
    used = {"Aqua"}
    if ({"Na", "Cl"} <= set(elements)
            and "NaCl" in catalogue.compositions
            and catalogue.compos_totals.get("NaCl")):
        compositions.append(dict(name="NaCl", unit="mol", amount=0.1))
        used.add("NaCl")
    if ({"Ca", "Cl"} <= set(elements)
            and "CaCl2" in catalogue.compositions
            and catalogue.compos_totals.get("CaCl2")):
        compositions.append(dict(name="CaCl2", unit="mol", amount=0.01))
        used.add("CaCl2")
    phases = []
    for key in draft.get("minerals") or []:
        parts = key.split(":")
        if len(parts) < 3:
            raise ValueError("GEMBASE 矿物键无效")
        label = parts[2]
        phases.append(label)
        candidate = next((row for row in catalogue.rows["minerals"]
                          if row.key == key), None)
        if candidate is None:
            raise ValueError(f"GEMBASE 来源找不到所选矿物 {label}")
        comp = candidate.formula.strip()
        if comp not in catalogue.compositions or not catalogue.compos_totals.get(comp):
            hits = [name for name, totals in catalogue.compos_totals.items()
                    if totals and {k for k, v in totals.items() if v} == set(candidate.atoms)]
            if len(hits) != 1:
                raise ValueError(f"GEMBASE 来源缺少矿物 {label} 对应的唯一 Compos 记录")
            comp = hits[0]
        if comp in used:
            continue
        compositions.append(dict(name=comp, unit="mol", amount=0.01))
        used.add(comp)
    # Keep only structural default salts whose required elements are selected.
    recipe = {
        "schema": mines.GEMBASE_SCHEMA,
        "source_id": record["id"],
        "project": dict(base["project"]),
        "system": base["system"],
        "branch": record["branch"],
        "temperature_C": base["temperature_C"],
        "pressure_Pa": base["pressure_Pa"],
        "elements": sorted(elements),
        "aqueous": dict(phase="aq_gen", code=code, params=params,
                        gas=draft.get("gas_eos") or "-"),
        "phases": phases,
        "compositions": compositions,
        "title": "gembase structural example",
        "comment": "structure example only; not a geological setting",
    }
    return recipe


def default_recipe(entry, draft):
    """Editable structural example, only for an explicit load-example action."""
    recipe = cells.common_recipe()
    for field in ("temperature_C", "pressure_Pa"):
        if draft.get(field) is not None:
            recipe[field] = draft[field]
    if entry.get("kind") == "mines":
        recipe["branch"] = entry["record"]["branch"]
        code = draft.get("aqueous_model") or "H"
        params = list(draft.get("aqueous_params") or [])
        if not params:
            catalogue = Catalogue(entry)
            params = (list(catalogue.default_params) if code == catalogue.default_code
                      else list(catalogue.aqueous_descriptor(code).get("default_params") or []))
        activity = dict(phase="aq_gen", code=code, params=params,
                        gas=draft.get("gas_eos") or "-")
        built = cells.mines_recipe(recipe, activity=activity)
        if draft.get("gas_parameters") is not None:
            built["gas_parameters"] = draft["gas_parameters"]
        return built
    record = _gemsdb_record(entry)
    if record is not None:
        return _gemsdb_default_recipe(entry, record, draft, recipe)
    cap = registry.capability(entry, "closed_cell") or {}
    if cap.get("compiler") == "frreact.gem_supcrtbl_full":
        raise ValueError("原始子集来源请按所选物种填写溶质与矿物摩尔用量")
    if entry.get("source_id") != registry.SUPCRTBL_ID:
        raise ValueError("本来源没有登记单格示例")
    return recipe


def _compare(label, selected, required, errors):
    if required - selected:
        errors.append(f"配方需要的{label}未选择 " + "、".join(sorted(required - selected)))
    if selected - required:
        errors.append(f"草稿所选{label}未列入配方 " + "、".join(sorted(selected - required)))


def _expected_activity(draft):
    code = draft.get("aqueous_model")
    if not code:
        raise ValueError("请选择水相活度模型")
    return dict(phase="aq_gen", code=code,
                params=list(draft.get("aqueous_params") or []),
                gas=draft.get("gas_eos", "-"))


def _check_mines(record, recipe, solids, elements, errors, draft=None, *, gemsdb=False):
    label = "GEMBASE" if gemsdb else "MINES"
    if recipe.get("branch") != record["branch"]:
        raise ValueError(f"配方与所选 {label} 相分支不一致")
    if draft is not None:
        expected = _expected_activity(draft)
        if recipe.get("aqueous") != expected:
            raise ValueError(f"{label} 配方 aqueous 与草稿所选水相模型/参数/气相不一致")
        if not gemsdb and draft.get("gas_parameters") is not None:
            if recipe.get("gas_parameters") != draft["gas_parameters"]:
                raise ValueError(f"{label} 配方 gas_parameters 与草稿所选参数集不一致")
        elif "gas_parameters" in recipe:
            if not gemsdb:
                raise ValueError("草稿未选择气相参数集但配方携带 gas_parameters；请对齐后重试")
    info, _ = workflow.check_recipe(recipe, record["path"])
    mines.packed_key(recipe)
    expected_id = info["source_id"] if gemsdb else "gems:mines:" + info["branch"]
    if info["fingerprint"] != record["sha256"] or record["id"] != expected_id:
        raise ValueError(f"{label} 来源在校验期间发生变化")
    # Mapping a display name alone could substitute a different phase record.
    by_name = {}
    solid_stages = ("s", "c") if gemsdb else ("s",)
    for item in info["phases"]:
        key = item["key"].split(":")
        if (len(key) == 5 and key[0] == "s" and key[3] in solid_stages
                and len(item["references"]) == 1):
            by_name[key[2]] = item["key"]
    _compare("矿物", solids, {by_name[name] for name in recipe["phases"]}, errors)
    _compare("组分", elements, set(recipe["elements"]), errors)
    # check_recipe has established uniqueness and validated all Compos ICs.
    names = {row["name"] for row in recipe["compositions"]}
    formulas = {key.split(":")[0]: totals for key, totals in info["compos_totals"].items()
                if key.split(":")[0] in names}
    supplied = {"Zz"} | {key for row in formulas.values() for key, amount in row.items() if amount}
    if elements - supplied:
        errors.append("投料未提供所选组分 " + "、".join(sorted(elements - supplied)))
    return formulas


def _check_supcrtbl(record, recipe, solids, elements, species, errors, draft=None):
    if draft is not None and draft.get("gas_eos") != "-":
        raise ValueError("SUPCRTBL 来源未登记独立气相生成能力；请关闭独立气相")
    inputs = cells.supcrtbl_inputs(recipe, record["table"])
    if recipe["branch"] != "withoutss":
        errors.append("当前 SUPCRTBL 单格仅支持纯固相，请使用 withoutss")
    if not registry.within_tp(record, recipe["temperature_C"], recipe["pressure_Pa"],
                              "closed_cell"):
        errors.append("超出 SUPCRTBL 已登记单格温压范围 250–300 °C、17–20 MPa")
    # The SUPCRTBL native formulation derives oxygen from valence and adds
    # charge automatically. Neither is an independent analytical amount.
    _compare("组分", elements, set(inputs["totals"]) | {"O", "Zz"}, errors)
    _compare("矿物", solids, set(inputs["phases"]), errors)
    if species:
        available = {row["key"] for row in record["table"]["species"]
                     if row["state"] == "Aqueous"
                     and set(row["atoms"]) <= set(inputs["totals"]) | {"O"}}
        if species != available:
            errors.append("SUPCRTBL 单格会使用全部组分相容水相物种，不能执行指定的物种子集")


def _check_subset(catalogue, record, draft, recipe, elements, solids, species, errors):
    from . import gem_supcrtbl_full as full
    if draft.get("gas_eos") != "-":
        raise ValueError("SUPCRTBL 原始子集来源未登记独立气相生成能力；请关闭独立气相")
    bulk, expected = full.validate_recipe(recipe, record["table"])
    eff = expected["effective"]
    if (draft.get("aqueous_model") != eff.get("code")
            or list(draft.get("aqueous_params") or []) != list(eff.get("params") or [])
            or draft.get("aqueous_background") != eff.get("background")
            or draft.get("aqueous_mode") != eff.get("mode")):
        errors.append("草稿水相活度模型/参数/背景/模式与子集配方不一致")
    if recipe.get("branch") is not None and recipe.get("branch") != "withoutss":
        errors.append("当前 SUPCRTBL 子集单格仅支持纯固相（withoutss）")
    _compare("组分", elements, set(bulk["totals"]) | {"O", "Zz"}, errors)
    _compare("矿物", solids, set(bulk["phases"]), errors)
    available = {row["key"] for row in record["table"]["species"]
                 if row["state"] == "Aqueous"}
    if species and species != available:
        errors.append("本子集模板按登记水相物种清单生成（留空表示采用全部 "
                      + "、".join(sorted(available)) + "）；请全选或留空，"
                      "或回到全库构建器创建新子集")
    return None


def _prepare(entry, draft, recipe):
    errors = []
    formulas = None
    try:
        if not isinstance(recipe, dict):
            raise ValueError("请提供单格配方对象")
        catalogue = Catalogue(entry)
        catalogue.validate(draft)
        errors.extend(catalogue.issues(draft))
        elements = set(draft["elements"])
        solids = set(draft["minerals"])
        species = set(draft["aqueous_species"])
        for field, label in (("temperature_C", "温度 °C"), ("pressure_Pa", "绝压 Pa")):
            if recipe.get(field) != draft[field]:
                errors.append(f"草稿与单格配方的{label}不一致")
        subset_source = (catalogue.cap or {}).get("compiler") == "frreact.gem_supcrtbl_full"
        if subset_source:
            if draft["aqueous_model"] is None:
                errors.append("请选择水相活度模型")
            elif draft["aqueous_model"] not in catalogue.supported_aqueous_codes:
                errors.append(catalogue.aqueous_descriptor(draft["aqueous_model"])["source_reason"])
            _check_subset(catalogue, catalogue.verify(), draft, recipe,
                          elements, solids, species, errors)
        elif catalogue.mines or catalogue.gemsdb:
            label = "MINES" if catalogue.mines else "GEMBASE"
            if draft["aqueous_model"] is None:
                errors.append("请选择水相活度模型")
            elif draft["aqueous_model"] not in catalogue.supported_aqueous_codes:
                errors.append(catalogue.aqueous_descriptor(draft["aqueous_model"])["source_reason"])
            if species:
                errors.append(f"{label} 单格由原生 aq_gen 生成水相，尚不能指定水相物种子集")
            formulas = _check_mines(catalogue.source, recipe, solids, elements, errors,
                                    draft, gemsdb=catalogue.gemsdb)
        elif catalogue.source["id"] == registry.SUPCRTBL_ID:
            _check_supcrtbl(catalogue.verify(), recipe, solids, elements, species, errors, draft)
        else:
            errors.append("本来源没有登记独立单格编译路径")
    except (TypeError, ValueError, KeyError, OSError, RuntimeError, OverflowError) as exc:
        errors.append(str(exc))
    return errors, formulas


def design_check(entry, draft, recipe):
    """Return actionable blocking diagnostics without invoking a solver."""
    return _prepare(entry, draft, recipe)[0]


def _audit_bulk(summary, recipe, formulas):
    """Compare actual DBR bIC to signed user amounts, not only to xDC."""
    _, payload = gem_system.inspect_system(summary["entry"])
    dch = gem_system.parse(payload["dch"], "dch")[1]
    dbr = gem_system.parse(payload["dbr"], "dbr")[1]
    actual = dict(zip(dch["ICNL"], dbr["bIC"], strict=True))
    if formulas is None:
        expected = dict(summary["inputs"]["totals"], Zz=0.)
        water = summary["readback"]["water_mol"]
    else:
        # TCompos::Reduce_Conc in the reference GEMS modules. Compos.C
        # contains the normalized IC inventory; ICmm is in kg/mol.
        masses = dict(zip(dch["ICNL"], dch["ICmm"], strict=True))
        expected = {"Zz": 0.}
        mole_scale = {"mol": 1., "mmol": 1e-3, "umol": 1e-6, "µmol": 1e-6}
        kg_scale = {"kg": 1., "g": 1e-3, "mg": 1e-6}
        for row in recipe["compositions"]:
            atoms = formulas[row["name"]]
            unit = row["unit"]
            if unit in mole_scale:
                moles = row["amount"] * mole_scale[unit]
            else:
                mass = sum(n * masses[k] for k, n in atoms.items() if n)
                if not math.isfinite(mass) or mass <= 0:
                    raise ValueError(f"投料 {row['name']} 的摩尔质量无效")
                moles = row["amount"] * kg_scale[unit] / mass
            for key, count in atoms.items():
                if count:
                    expected[key] = expected.get(key, 0.) + count * moles
        water = dbr["xPA"][0]
    if not math.isfinite(water) or water <= 0 or set(expected) != set(actual):
        raise ValueError("单格水量或投料对应的组分集合不符")
    for key, total in actual.items():
        if not math.isclose(total, expected[key], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"{key} 投料为 {expected[key]:.12g} mol，原生读回为 {total:.12g} mol")
    return dict(input_mol=expected, native_mol=actual, water_mol=water)


def run_design_cell(entry, draft, recipe, output_dir):
    """Run exactly one explicitly configured native cell in a new directory."""
    errors, formulas = _prepare(entry, draft, recipe)
    if errors:
        raise ValueError("\n".join(errors))
    root = Path(output_dir).expanduser().absolute()
    if ".." in root.parts or root.exists() or root.is_symlink():
        raise ValueError("单格核验需要新的隔离目录，禁止覆盖原文件")
    modeling_workspace._assert_not_protected(root)
    source = draft["source"]
    path = Path(source["path"])
    is_mines = entry.get("kind") == "mines"
    is_gemsdb = _gemsdb_record(entry) is not None
    if is_mines and path.resolve() in root.resolve().parents:
        raise ValueError("请在 MINES 来源目录以外保存核验结果")
    if is_gemsdb and path.resolve() in root.resolve().parents:
        raise ValueError("请在 GEMBASE 来源目录以外保存核验结果")
    encoded = cells._canonical_bytes(draft)
    root.mkdir(parents=True)
    cells._write_new(root / "design.json", encoded)
    work = root / "native"
    if is_mines or is_gemsdb:
        summary = workflow.run_cell(recipe, path, work)
        workflow.verify_bundle(work)
        digest = summary["source"]["fingerprint"]
    elif (registry.capability(entry, "closed_cell") or {}).get("compiler") == "frreact.gem_supcrtbl_full":
        from . import gem_supcrtbl_full as full
        summary = full.run_subset_cell(recipe, path, work)
        full.verify_evidence(work)
        digest = summary["source"]["template_sha256"]
    else:
        summary = cells.supcrtbl_closed_cell(
            recipe, path, work, code=draft["aqueous_model"],
            params=draft["aqueous_params"], background=draft["aqueous_background"],
            mode=draft["aqueous_mode"])
        cells.verify_supcrtbl_evidence(work)
        digest = summary["source"]["template_sha256"]
    if digest != source["sha256"] or summary["recipe_sha256"] != workflow.recipe_digest(recipe):
        raise ValueError("原生回读来源或配方摘要不符")
    if (root / "design.json").read_bytes() != encoded:
        raise ValueError("核验中的草稿发生变化")
    summary["bulk_audit"] = _audit_bulk(summary, recipe, formulas)
    cells._write_new(root / "bulk-audit.json", cells._canonical_bytes(summary["bulk_audit"]))
    workflow._write_manifest(root)
    summary["design_bundle"] = workflow.verify_bundle(root)
    return summary


def describe(summary):
    from . import gem_supcrtbl_full as full
    if summary.get("schema") == full.SCHEMA:
        report = full
    else:
        report = (workflow if summary["schema"] in (workflow.SCHEMA,
                                                    workflow.GEMBASE_WORKFLOW_SCHEMA)
                  else cells)
    values = summary["bulk_audit"]
    return (report.describe(summary)
            + f"\n平衡水量 {values['water_mol']:.9g} mol · 投料与原生组分核对通过"
            + "\n原生总量 mol（Zz 为 mol eq）  "
            + "  ".join(f"{k}={v:.9g}" for k, v in values["native_mol"].items()))

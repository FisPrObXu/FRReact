"""Shared capability matrix, gas EOS audit and gas-liquid contrast diagnostics.

Rules in this module are derived from the same registries used by the desktop
catalogue, project save/validation, recipe generation and native readback:
``gem_source_registry`` for source/compiler capability, and
``geochemistry.v250.gem_models`` for model contracts and independent numeric
evaluation.  A supported flag is never treated as a positive example and a
single-cell gas result never opens multiphase transport.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from frreact_desktop.core import gem_source_registry as registry
from geochemistry.v250 import gem_models as gm

MATRIX_SCHEMA = "frreact.thermo-capability-matrix/1"
EOS_SCHEMA = "frreact.gas-eos-audit/1"
CONTRAST_SCHEMA = "frreact.gas-liquid-contrast/1"
MODEL_SAMPLE = {
    "CO2": [304.1282, 73.773, 0.22394, 0.70644, -0.03626, 0.0, 0.0],
    "CH4": [190.564, 45.99, 0.01142, 0.0, 0.0, 0.0, 0.0],
}


class GasDisappearanceError(ValueError):
    """Requested independent gas phase vanished or has zero composition."""


def _source_id(source):
    if not isinstance(source, dict):
        raise ValueError("来源记录须为对象")
    for key in ("id", "source_id"):
        if isinstance(source.get(key), str) and source[key]:
            return source[key]
    raise ValueError("来源记录缺少 id/source_id")


def _branch(source):
    return source.get("branch") if isinstance(source, dict) else None


def _examples_for(examples, *, source_id, branch, aqueous_model, gas_code,
                  spatial=False):
    matched = []
    for row in examples or []:
        if not isinstance(row, dict) or not row.get("passed"):
            continue
        if row.get("source_id") != source_id:
            continue
        if row.get("branch") not in (None, branch):
            continue
        if row.get("aqueous_model") != aqueous_model:
            continue
        if (row.get("gas_code") or "-") != gas_code:
            continue
        if bool(row.get("spatial")) != spatial:
            continue
        matched.append({
            "case_id": row.get("case_id"),
            "evidence": row.get("evidence"),
            "passed": True,
            "reference_check": deepcopy(row.get("reference_check")),
        })
    return matched


def build_capability_matrix(sources, positive_examples=None):
    """Build source x model x phase-class x T-P x parameter x single/spatial rows."""
    if not isinstance(sources, list) or not sources:
        raise ValueError("能力矩阵需要至少一个已登记来源")
    examples = list(positive_examples or [])
    rows = []
    summaries = []
    for source in sources:
        sid = _source_id(source)
        branch = _branch(source)
        caps = registry.source_capabilities(source).get("capabilities") or {}
        closed = caps.get("closed_cell") if isinstance(caps.get("closed_cell"), dict) else {}
        ct = caps.get("ct_projection") if isinstance(caps.get("ct_projection"), dict) else {}
        aq_codes = list(closed.get("supported_aqueous_codes") or [])
        if not aq_codes and isinstance(closed.get("aqueous"), dict):
            aq_codes = [closed["aqueous"].get("code")]
        gas_codes = list(closed.get("supported_gas_codes") or ["-"])
        ct_aq = list(ct.get("supported_aqueous_codes") or aq_codes)
        closed_supported = bool(closed.get("supported")) and bool(aq_codes)
        ct_supported = bool(ct.get("supported"))
        window = registry.tp_window(source, "ct_projection") if ct_supported else None
        closed_window = None
        if isinstance(closed.get("temperature_window_C"), (list, tuple)) and \
                isinstance(closed.get("pressure_window_Pa"), (list, tuple)):
            closed_window = {
                "temperature_window_C": [float(x) for x in closed["temperature_window_C"]],
                "pressure_window_Pa": [float(x) for x in closed["pressure_window_Pa"]],
                "scope": closed.get("temperature_scope") or "compiler_verified_window",
            }
        if closed_window is None and window is not None:
            closed_window = {
                "temperature_window_C": [window[0], window[1]],
                "pressure_window_Pa": [window[2], window[3]],
                "scope": "compiler_verified_window",
            }
        if closed_window is None:
            closed_window = {
                "temperature_window_C": None, "pressure_window_Pa": None,
                "scope": closed.get("temperature_scope") or
                "per_recipe_equilibrium_no_global_window",
            }
        summaries.append({
            "source_id": sid,
            "branch": branch,
            "title": source.get("title") or source.get("name"),
            "source_kind": source.get("source_kind") or source.get("source_role"),
            "license_status": source.get("license_status"),
            "closed_cell_supported": closed_supported,
            "closed_cell_compiler": closed.get("compiler"),
            "ct_projection_supported": ct_supported,
            "ct_projection_compiler": ct.get("compiler"),
            "ct_projection_reason": ct.get("reason"),
            "supported_aqueous_codes": aq_codes,
            "supported_gas_codes": gas_codes,
            "temperature_scope": closed_window,
        })
        if not aq_codes:
            rows.append({
                "source_id": sid, "branch": branch,
                "realization": "unsupported",
                "aqueous_model": None, "gas_code": None,
                "phase_classes": [],
                "single_cell_supported": False,
                "single_cell_status": "disabled",
                "single_cell_reason": closed.get("reason") or "该来源未登记闭合单格模型",
                "single_cell_examples": [],
                "spatial_supported": False,
                "spatial_status": "disabled",
                "spatial_reason": ct.get("reason") or "该来源未登记空间投影能力",
                "spatial_examples": [],
                "multiphase_transport_supported": False,
                "gap_class": "engineering_issue",
            })
            continue
        for aq in aq_codes:
            aq_info = gm.AQUEOUS.get(aq)
            if aq_info is None:
                raise ValueError(f"来源 {sid} 声明了未登记水相模型 {aq!r}")
            for gas in gas_codes:
                if gas not in gm.GAS:
                    raise ValueError(f"来源 {sid} 声明了未登记气相模型 {gas!r}")
                gas_info = gm.GAS[gas]
                phases = ["aqueous", "solid"] + (["gas"] if gas != "-" else [])
                aq_ok = aq in aq_codes
                gas_ok = gas in gas_codes
                single_ok = bool(closed_supported and aq_ok and gas_ok)
                if single_ok:
                    single_status = "supported"
                    single_reason = None
                    ex = _examples_for(examples, source_id=sid, branch=branch,
                                       aqueous_model=aq, gas_code=gas)
                    if ex:
                        verification = "verified_positive"
                    else:
                        verification = "unverified_no_positive_example"
                else:
                    single_status = "disabled"
                    single_reason = closed.get("reason") or (
                        f"来源 {sid} 未声明 {aq}/{gas} 组合")
                    ex = []
                    verification = "disabled"
                spatial_ok = bool(ct_supported and single_ok and gas == "-"
                                  and aq in ct_aq)
                if spatial_ok:
                    spatial_status = "supported"
                    spatial_reason = None
                    sex = _examples_for(examples, source_id=sid, branch=branch,
                                        aqueous_model=aq, gas_code=gas,
                                        spatial=True)
                    spatial_verification = ("verified_positive" if sex
                                            else "unverified_no_positive_example")
                else:
                    spatial_status = "disabled"
                    sex = []
                    spatial_verification = "disabled"
                    if gas != "-" and single_ok:
                        spatial_reason = ("单个闭合气相单元已验证不代表多相空间输运；"
                                          "未登记气液两相 CT 投影/输运能力，保持禁用"
                                          + (f"（{ct.get('reason')}）"
                                             if ct.get("reason") else ""))
                    else:
                        spatial_reason = ct.get("reason") or "该来源未登记空间投影能力"
                rows.append({
                    "source_id": sid,
                    "branch": branch,
                    "realization": "closed_single_cell" if single_ok else "disabled",
                    "aqueous_model": aq,
                    "aqueous_name": aq_info.get("name"),
                    "aqueous_family": aq_info.get("family"),
                    "sMod": aq_info.get("sMod"),
                    "default_params": list(aq_info.get("default_params") or []),
                    "editable": list(aq_info.get("editable") or []),
                    "parameter_source": "model_default_or_explicit_project_parameter_set",
                    "validity": deepcopy(aq_info.get("validity") or {}),
                    "warnings": [aq_info.get("warning")] if aq_info.get("warning") else [],
                    "gas_code": gas,
                    "gas_name": gas_info.get("name"),
                    "gas_family": gas_info.get("family"),
                    "gas_sMod": gas_info.get("sMod"),
                    "gas_requires_dmc": bool(gas_info.get("requires_dmc")),
                    "gas_validity": deepcopy(gas_info.get("validity") or {}),
                    "phase_classes": phases,
                    "temperature_pressure": deepcopy(closed_window),
                    "single_cell_supported": single_ok,
                    "single_cell_status": single_status,
                    "single_cell_reason": single_reason,
                    "single_cell_verification": verification,
                    "single_cell_examples": ex,
                    "spatial_supported": spatial_ok,
                    "spatial_status": spatial_status,
                    "spatial_reason": spatial_reason,
                    "spatial_verification": spatial_verification,
                    "spatial_examples": sex,
                    "multiphase_transport_supported": False,
                    "multiphase_transport_reason": (
                        "未登记气液两相空间输运能力；不得由单个气相单元自动开启"),
                    "independent_reference": (
                        "geochemistry.v250.gem_models.evaluate_aqueous"
                        " + evaluate_gas + native_check_from_system"),
                    "gap_class": (None if single_ok else "engineering_issue"),
                })
    return {
        "schema": MATRIX_SCHEMA,
        "sources": summaries,
        "rows": rows,
        "rules": {
            "shared_registries": ["gem_source_registry", "gem_models"],
            "ui_save_generate_readback_share_capability": True,
            "supported_without_positive_example_is_unverified": True,
            "single_cell_gas_does_not_enable_multiphase_transport": True,
            "numeric_differences_do_not_prove_scientific_applicability": True,
        },
    }


def matrix_choice(matrix, *, source_id, aqueous_model, gas_code="-", branch=None):
    """Resolve one matrix row; used by tests to compare UI/save/generator rules."""
    hits = [row for row in matrix.get("rows", [])
            if row.get("source_id") == source_id
            and row.get("aqueous_model") == aqueous_model
            and row.get("gas_code") == gas_code
            and (branch is None or row.get("branch") == branch)]
    if len(hits) != 1:
        raise ValueError("能力矩阵组合不唯一或不存在 "
                         f"{source_id}/{branch}/{aqueous_model}/{gas_code}: {len(hits)}")
    return hits[0]


def _capture_error(fn, pattern=None):
    try:
        value = fn()
    except Exception as exc:  # expected rejection
        message = str(exc)
        if pattern and pattern not in message:
            return {"rejected": True, "message": message,
                    "pattern_expected": pattern, "pattern_matched": False}
        return {"rejected": True, "message": message, "pattern_matched": True}
    return {"rejected": False, "unexpected_result": value}


def audit_gas_eos(sample=None):
    """Audit component parameters, mixing rules, BIPs and accepted/rejected terms."""
    species_params = deepcopy(sample or MODEL_SAMPLE)
    p_zero = gm.make_parameter_set("gas_eos", "P", name="P-zero",
                                   species_params=species_params)
    p_bip = gm.make_parameter_set("gas_eos", "P", name="P-bip",
                                  species_params=species_params,
                                  bips=[["CO2", "CH4", 0.1]])
    norm_bip = gm.validate_gas_params("P", species_params,
                                      bips=[["CO2", "CH4", 0.1]])
    x = [0.8, 0.2]
    t_k, p_pa = 308.15, 10_000_000.0
    eval_zero = gm.evaluate_gas("P", species_params, x, temperature_K=t_k,
                                pressure_Pa=p_pa, bips={})
    eval_bip = gm.evaluate_gas("P", species_params, x, temperature_K=t_k,
                               pressure_Pa=p_pa, bips={"CO2:CH4": 0.1})
    eval_seven = gm.evaluate_gas("7", species_params, x, temperature_K=t_k,
                                 pressure_Pa=p_pa, bips={})
    eval_ideal = gm.evaluate_gas("I", {"CO2": None, "CH4": None}, x,
                                 temperature_K=t_k, pressure_Pa=p_pa)
    write_zero = gm.native_write_check(p_zero)
    write_bip = _capture_error(lambda: gm.native_write_check(p_bip), "BIP")
    bips_summary = {
        "standalone_supported": True,
        "native_write_supported": False,
        "native_write_reason": write_bip.get("message"),
        "normalized_bips": norm_bip["bips"],
        "warnings": norm_bip["warnings"],
        "evaluator_difference_at_10MPa": {
            "Z_zero": eval_zero["Z"], "Z_bip": eval_bip["Z"],
            "fugacity_zero_bar": dict(zip(eval_zero["species"],
                                          eval_zero["fugacity_bar"])),
            "fugacity_bip_bar": dict(zip(eval_bip["species"],
                                         eval_bip["fugacity_bar"])),
            "max_fugacity_abs_diff": max(
                abs(a - b) for a, b in zip(eval_zero["fugacity_bar"],
                                           eval_bip["fugacity_bar"])),
        },
        "native_write_check_zero_bip": {
            "status": write_zero.get("status"),
            "requires_native_DMc_readback": write_zero.get("requires_native_DMc_readback"),
        },
    }
    rejections = {
        "unknown_bip_species": _capture_error(
            lambda: gm.validate_gas_params("P", species_params,
                                           bips={"CO2:H2O": 0.1}), "BIP"),
        "bip_out_of_range": _capture_error(
            lambda: gm.validate_gas_params("P", species_params,
                                           bips=[["CO2", "CH4", 1.5]]), "kij"),
        "self_bip_nonzero": _capture_error(
            lambda: gm.validate_gas_params("P", species_params,
                                           bips=[["CO2", "CO2", 0.1]]), "同一物种"),
        "wrong_mixing_rule": _capture_error(
            lambda: gm.validate_gas_params("P", species_params,
                                           mixing_rule="ideal"), "PRSV/PR78"),
        "ideal_with_nonzero_dmc": _capture_error(
            lambda: gm.validate_gas_params("I", species_params), "非零 DMc"),
        "missing_dmc_columns": _capture_error(
            lambda: gm.validate_gas_params(
                "P", {"CO2": species_params["CO2"][:6]}), "7 项 DMc"),
        "gas_units_pa": _capture_error(
            lambda: gm.validate_gas_params(
                "P", species_params, units={"pressure": "Pa"}), "单位不匹配"),
        "native_write_nonzero_bip": write_bip,
        "missing_native_species": _capture_error(
            lambda: gm.native_write_check(
                gm.make_parameter_set("gas_eos", "P", species_params=species_params),
                native_gas_species={"CO2": list(species_params["CO2"])}),
            "缺少物种"),
        "native_dmc_mismatch": _capture_error(
            lambda: gm.native_write_check(
                gm.make_parameter_set("gas_eos", "P", species_params=species_params),
                native_gas_species={
                    "CO2": [x + 1.0 for x in species_params["CO2"]],
                    "CH4": list(species_params["CH4"])}),
            "不一致"),
    }
    return {
        "schema": EOS_SCHEMA,
        "aqueous_models": {
            code: {
                "name": info["name"], "family": info["family"],
                "sMod": info["sMod"], "native_key": info["native_key"],
                "parameter_names": list(info["parameter_names"]),
                "default_params": list(info["default_params"]),
                "editable": list(info["editable"]),
                "validity": deepcopy(info.get("validity") or {}),
                "warning": info.get("warning"),
            }
            for code, info in gm.AQUEOUS.items()
        },
        "gas_models": {
            code: {
                "name": info["name"], "family": info["family"],
                "sMod": info.get("sMod"), "native_key": info.get("native_key"),
                "phase_name": info.get("phase_name"),
                "mixing_rule": info.get("mixing_rule"),
                "requires_dmc": info.get("requires_dmc"),
                "dmc_columns": info.get("dmc_columns"),
                "dmc_names": deepcopy(info.get("dmc_names")),
                "validity": deepcopy(info.get("validity") or {}),
            }
            for code, info in gm.GAS.items()
        },
        "catalog_only_models": {
            code: {"family": family, "reason": reason}
            for code, (family, reason) in gm.CATALOG_ONLY.items()
        },
        "bips": bips_summary,
        "contrast_vectors": {
            "temperature_K": t_k, "pressure_Pa": p_pa,
            "x": dict(zip(eval_zero["species"], x)),
            "ideal": {k: eval_ideal[k] for k in ("Z", "phi", "fugacity_bar",
                                                 "molar_volume_cm3")},
            "PRSV_zero_bip": {k: eval_zero[k] for k in ("Z", "phi", "fugacity_bar",
                                                       "molar_volume_cm3")},
            "PRSV_0p1_bip": {k: eval_bip[k] for k in ("Z", "phi", "fugacity_bar",
                                                      "molar_volume_cm3")},
            "PR78_zero_bip": {k: eval_seven[k] for k in ("Z", "phi", "fugacity_bar",
                                                        "molar_volume_cm3",
                                                        "warnings")},
            "parameter_sample_note": (
                "Generic PRSV/PR78 component test vector; native MINES cells use "
                "DMc read back from the selected database DComp records and gated "
                "by native_write_check."),
        },
        "rejections": rejections,
        "source_contract": {
            "component_parameters": "Tc(K), Pc(bar), omega, k1/k2/k3 or PR78 ignored columns; 7 DMc values explicit",
            "mixing_rules": ["ideal (I only)", "van_der_waals constant kij (P/7)"],
            "interaction_terms": "constant binary kij is computable in the independent evaluator; nonzero BIP cannot be written by the current native headless generator and is explicitly rejected before native write",
            "pr78_ignored_columns": "DMc[3:7] are preserved/read back with warning and ignored by native model 7",
        },
    }


def _resolve_dump(summary, dump_path=None):
    if dump_path is not None:
        path = Path(dump_path)
        if not path.is_file():
            raise ValueError(f"原生 dump.json 不存在: {path}")
        return path
    candidates = []
    manifest = summary.get("manifest")
    if isinstance(manifest, dict) and manifest.get("path"):
        candidates.append(Path(manifest["path"]).parent / "dump.json")
    export_dir = summary.get("export_dir")
    if export_dir:
        p = Path(export_dir)
        candidates.extend([p.parents[1] / "dump.json", p / "dump.json"])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError("无法定位原生 dump.json；请显式提供 dump_path")


def _parse_dcs(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    dcs = doc.get("dcs")
    if not isinstance(dcs, dict) or not dcs:
        raise ValueError("原生 dump 缺少物种化学计量 dcs")
    table = {}
    for key, text in dcs.items():
        parts = str(key).split()
        if not parts:
            continue
        name = parts[-1]
        elems = {}
        for term in str(text).split(","):
            term = term.strip()
            if not term:
                continue
            if ":" not in term:
                raise ValueError(f"原生化学计量格式异常 {name}: {term!r}")
            elem, count = term.split(":", 1)
            elems[elem] = elems.get(elem, 0.0) + float(count)
        if name in table and table[name] != elems:
            raise ValueError(f"原生化学计量物种重名冲突 {name}")
        table[name] = elems
    return table


def diagnose_gas_disappearance(summary):
    """Return a gas disappearance diagnostic without mutating the summary."""
    gas = summary.get("gas") if isinstance(summary, dict) else None
    draft_code = None
    if isinstance(gas, dict):
        draft_code = gas.get("code")
    if not isinstance(gas, dict) or draft_code in (None, "-"):
        return {"requested": False, "disappeared": False,
                "code": draft_code, "diagnostic": "gas disabled or absent"}
    readback = summary.get("readback") or {}
    phases = readback.get("phases") or {}
    phase_name = gas.get("phase")
    phase_amount = phases.get(phase_name) if phase_name in phases else None
    comp = gas.get("composition") or {}
    comp_sum = sum(float(v) for v in comp.values()
                   if isinstance(v, (int, float)) and math.isfinite(v))
    disappeared = (phase_amount is None or not math.isfinite(float(phase_amount))
                   or float(phase_amount) <= 0.0 or comp_sum <= 0.0)
    detail = (f"独立气相消失：原生相量 {phase_amount!r} mol、组成和 {comp_sum!r}；"
              "不能把零气相作为独立气相有效算例")
    return {
        "requested": True, "code": draft_code, "phase": phase_name,
        "phase_amount_mol": phase_amount, "composition_sum": comp_sum,
        "disappeared": bool(disappeared),
        "diagnostic": detail if disappeared else "独立气相相量与组成均为正",
    }


def analyze_gas_contrast(summary, dump_path=None):
    """Check phase amounts, interphase element budget, fugacity, phi, Z, V."""
    gas = summary.get("gas")
    diag = diagnose_gas_disappearance(summary)
    if not diag["requested"]:
        raise ValueError("该结果未启用独立气相，不能作为气液对照")
    if diag["disappeared"]:
        raise GasDisappearanceError(diag["diagnostic"])
    readback = summary.get("readback") or {}
    pressure_pa = readback.get("pressure_Pa", summary.get("bcc", {}).get("pressure_Pa"))
    temp_c = readback.get("temperature_C", summary.get("bcc", {}).get("temperature_C"))
    if not isinstance(pressure_pa, (int, float)) or not isinstance(temp_c, (int, float)):
        raise ValueError("气液对照缺少原生温度压力读回")
    p_bar = float(pressure_pa) / 1e5
    t_k = float(temp_c) + 273.15
    gas_phase = gas.get("phase")
    phase_amounts = readback.get("phases") or {}
    rows = readback.get("species_mol")
    if not isinstance(rows, list) or not rows:
        raise ValueError("缺少原生 species_mol 冷读回")
    dcs = _parse_dcs(_resolve_dump(summary, dump_path))
    phase_elements = {}
    total_elements = {}
    missing_formulas = []
    for row in rows:
        if not isinstance(row, dict) or "name" not in row:
            raise ValueError("species_mol 行格式异常")
        name = row["name"]
        if name not in dcs:
            missing_formulas.append(name)
            continue
        moles = float(row.get("mol", 0.0))
        phase = row.get("phase")
        bucket = phase_elements.setdefault(phase, {})
        for elem, count in dcs[name].items():
            if elem == "Zz":
                continue
            value = moles * count
            bucket[elem] = bucket.get(elem, 0.0) + value
            total_elements[elem] = total_elements.get(elem, 0.0) + value
    if missing_formulas:
        raise ValueError("原生 dump 缺少物种化学计量: " + "、".join(sorted(set(missing_formulas))))
    bulk = (summary.get("bulk_audit") or {}).get("input_mol")
    if not isinstance(bulk, dict):
        bulk = (summary.get("inputs") or {}).get("totals")
    if not isinstance(bulk, dict):
        raise ValueError("气液对照缺少 bulk 输入元素总量，无法核对相间元素预算")
    element_residuals = {}
    for elem, expected in bulk.items():
        if elem == "Zz":
            continue
        element_residuals[elem] = total_elements.get(elem, 0.0) - float(expected)
    max_abs = max((abs(v) for v in element_residuals.values()), default=0.0)
    scale = max([1.0] + [abs(float(v)) for k, v in bulk.items() if k != "Zz"])
    element_rel = max_abs / scale
    gas_elements = phase_elements.get(gas_phase, {})
    aqueous_phase = next((p for p in phase_amounts if p != gas_phase), None)
    aqueous_elements = phase_elements.get(aqueous_phase, {}) if aqueous_phase else {}
    gas_fractions = {}
    for elem, expected in bulk.items():
        if elem == "Zz":
            continue
        expected = float(expected)
        gas_fractions[elem] = (gas_elements.get(elem, 0.0) / expected
                               if abs(expected) > 1e-300 else 0.0)
    nr = gas.get("native_readback") or {}
    species = list(nr.get("species") or gas.get("species") or [])
    comp = gas.get("composition") or {}
    x_nr = list(nr.get("x") or [])
    if species and x_nr:
        x_diff = max(abs(float(comp.get(nm, 0.0)) - float(xv))
                     for nm, xv in zip(species, x_nr))
    else:
        x_diff = None
    x_sum = sum(float(v) for v in comp.values())
    phi = list(nr.get("phi") or [])
    fugacity = list(nr.get("fugacity_bar") or [])
    fug_by_name = gas.get("fugacity_bar") or {}
    fugacity_identity_diff = None
    if species and len(phi) == len(species) and len(fugacity) == len(species):
        calc = [float(x_nr[i]) * float(phi[i]) * p_bar for i in range(len(species))]
        diffs = [abs(a - b) / max(abs(b), 1e-30) for a, b in zip(calc, fugacity)]
        # also compare dict values at species names
        order_diffs = [abs(float(fug_by_name.get(nm, 0.0)) - f)
                       for nm, f in zip(species, fugacity)]
        fugacity_identity_diff = max(diffs)
        fug_order_diff = max(order_diffs) if order_diffs else 0.0
    else:
        fug_order_diff = None
    z_native = nr.get("Z")
    v_cm3 = nr.get("molar_volume_cm3")
    pv_z = None
    z_rel = None
    if isinstance(z_native, (int, float)) and isinstance(v_cm3, (int, float)):
        pv_z = p_bar * 1e5 * (float(v_cm3) * 1e-6) / (gm.R_CONST * t_k)
        z_rel = abs(pv_z - float(z_native)) / max(abs(float(z_native)), 1e-12)
    checks = {
        "gas_phase_amount_positive": float(phase_amounts.get(gas_phase, 0.0)) > 0.0,
        "composition_sums_to_one": abs(x_sum - 1.0) <= 1e-8,
        "composition_matches_native_x": (x_diff is not None and x_diff <= 1e-12),
        "fugacity_equals_x_phi_P": (fugacity_identity_diff is not None
                                    and fugacity_identity_diff <= 1e-9
                                    and fug_order_diff <= 1e-9),
        "Z_equals_PV_over_RT": (z_rel is not None and z_rel <= 1e-9),
        "interphase_element_budget_closed": element_rel <= 1e-8,
    }
    if str(gas.get("code")) == "I":
        checks["ideal_phi_is_one"] = all(abs(float(v) - 1.0) <= 1e-12 for v in phi)
        checks["ideal_Z_is_one"] = abs(float(z_native) - 1.0) <= 1e-12
    return {
        "schema": CONTRAST_SCHEMA,
        "ok": all(checks.values()),
        "code": gas.get("code"),
        "phase": gas_phase,
        "phase_amount_mol": float(phase_amounts.get(gas_phase, 0.0)),
        "phase_amounts": deepcopy(phase_amounts),
        "temperature_C": float(temp_c),
        "pressure_Pa": float(pressure_pa),
        "composition": deepcopy(comp),
        "composition_sum": x_sum,
        "composition_vs_native_x_max_diff": x_diff,
        "fugacity_bar": dict(zip(species, fugacity)) if species and fugacity else deepcopy(fug_by_name),
        "phi": dict(zip(species, phi)) if species and phi else {},
        "Z": z_native,
        "molar_volume_cm3": v_cm3,
        "fugacity_identity_max_rel_diff": fugacity_identity_diff,
        "fugacity_order_max_abs_diff": fug_order_diff,
        "Z_from_PV_over_RT": pv_z,
        "Z_relative_diff": z_rel,
        "gas_phase_elements_mol": gas_elements,
        "aqueous_phase": aqueous_phase,
        "aqueous_phase_elements_mol": aqueous_elements,
        "gas_element_fraction_of_bulk": gas_fractions,
        "element_residual_mol": element_residuals,
        "element_budget_max_abs_residual": max_abs,
        "element_budget_relative_residual": element_rel,
        "dissolved_volatiles_mol": {
            row["name"]: row["mol"] for row in rows
            if row.get("phase") != gas_phase and row.get("name") in {
                "CO2@", "CH4@", "CO@", "HCO3-", "CO3-2"}
        },
        "gas_disappearance_diagnostic": diag,
        "checks": checks,
        "parameters_origin": gas.get("parameters_origin"),
        "write_check_status": (gas.get("write_check") or {}).get("status"),
        "warnings": list(nr.get("warnings") or []),
    }


def summarize_gas_contrast(cases):
    """Compare analyzed ideal/PRSV/PR78 cases relative to the ideal baseline."""
    by_code = {}
    for row in cases:
        code = row.get("code")
        if not code or code in by_code:
            raise ValueError("气液对照病例代码缺失或重复")
        by_code[code] = row
    if "I" not in by_code:
        raise ValueError("气液辨识力对照需要理想气相 I 作为参照基线")
    base = by_code["I"]
    deltas = {}
    for code, row in by_code.items():
        if code == "I":
            continue
        deltas[code] = {
            "phase_amount_mol_diff": row["phase_amount_mol"] - base["phase_amount_mol"],
            "phase_amount_mol_rel_diff": abs(row["phase_amount_mol"] - base["phase_amount_mol"])
            / max(abs(base["phase_amount_mol"]), 1e-30),
            "Z": row["Z"], "Z_vs_ideal": row["Z"] - base["Z"],
            "molar_volume_cm3": row["molar_volume_cm3"],
            "molar_volume_vs_ideal": row["molar_volume_cm3"] - base["molar_volume_cm3"],
            "phi": row["phi"], "fugacity_bar": row["fugacity_bar"],
            "gas_element_fraction_of_bulk": row["gas_element_fraction_of_bulk"],
            "gas_element_fraction_diff_vs_ideal": {
                elem: row["gas_element_fraction_of_bulk"].get(elem, 0.0)
                - base["gas_element_fraction_of_bulk"].get(elem, 0.0)
                for elem in base["gas_element_fraction_of_bulk"]
            },
        }
    return {
        "schema": "frreact.gas-liquid-contrast-summary/1",
        "baseline": "I",
        "cases": {code: {
            "phase_amount_mol": row["phase_amount_mol"],
            "Z": row["Z"], "molar_volume_cm3": row["molar_volume_cm3"],
            "phi": row["phi"], "composition": row["composition"],
            "gas_element_fraction_of_bulk": row["gas_element_fraction_of_bulk"],
            "ok": row["ok"],
        } for code, row in by_code.items()},
        "deltas_vs_ideal": deltas,
    }

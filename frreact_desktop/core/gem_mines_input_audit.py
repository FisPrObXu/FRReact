"""Read-only audit of raw MINES Compos records used as engineering inputs.

The audit decodes the original DB19.1 ``compos`` objects (not names, notes or
pre-converted JSON) and records units, mass normalization, charge/valence,
redox split, phase-coverage limits and license status.  It never edits the
source database, never launches a solver and never turns a record label into a
normalization assumption.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

from . import gem_mines

SCHEMA = "frreact.mines-input-audit/1"
BRANCH = "withoutss"
TARGET_KEYS = {
    "F_Seawater": ("F_Seawater", "FL", "Seawater_1kg"),
    "R_Basalt": ("R_Basalt", "RO", "Basaltic_glass_1kg"),
}

# IUPAC 2021 standard atomic weights (g/mol), explicitly recorded in output.
ATOMIC_WEIGHTS = {
    "H": 1.008, "O": 15.999, "C": 12.011, "Na": 22.990, "Cl": 35.45,
    "K": 39.0983, "Mg": 24.305, "Ca": 40.078, "S": 32.06, "Al": 26.9815,
    "Si": 28.085, "Ti": 47.867, "Fe": 55.845,
}
FORMAL_VALENCE = {
    "H": 1, "O": -2, "C": 4, "S": 6, "Cl": -1, "Na": 1, "K": 1,
    "Ca": 2, "Mg": 2, "Si": 4, "Al": 3, "Ti": 4,
}
LICENSE = {
    "status": "unbound_no_local_license_evidence",
    "engine_license_distinct_from_data_license": True,
    "redistribution": "not_concluded",
    "note": ("No local license evidence is bound to this GEM-Selektor/MINES "
             "database snapshot; audit and isolated engineering checks do not "
             "establish redistribution rights."),
}
TRIAL_CONDITION_FIELDS = (
    "water_rock_ratio", "temperature_C", "pressure_Pa", "redox_basis",
    "candidate_phases", "gas_boundary", "reference_result",
)


def _text(raw):
    body = raw.split(b"\0", 1)[0]
    try:
        return body.decode("ascii").rstrip()
    except UnicodeDecodeError:
        return body.decode("latin-1").rstrip()


def _symbols(raw, width):
    if not raw:
        return []
    if len(raw) % width:
        raise ValueError(f"记录符号段长度 {len(raw)} 不是 {width} 的整数倍")
    return [_text(raw[i:i + width]) for i in range(0, len(raw), width)]


def _compos_rows(directory, branch):
    if branch != BRANCH:
        raise ValueError("原始 Compos 审计仅登记 withoutss 分支")
    files = gem_mines._read_files(directory, branch=branch)
    names = sorted(n for n in files if n.startswith("compos.") and n.endswith(".ndx"))
    if len(names) != 1:
        raise ValueError(f"未找到唯一 compos 索引，实际 {names}")
    name = names[0]
    stem = name[:-4]
    meta, rows = gem_mines.scan_pair(name, files[name], files[stem + ".pdb"])
    return files, name, meta, rows


def _decode_record(key, objects, *, ic_widths, ic_prefixes):
    key_tuple = tuple(key)
    label = _text(objects[1])
    note = _text(objects[2])
    flags = _text(objects[0])
    dims = list(struct.unpack("<6h", objects[3]))
    ic_count = dims[0]
    if ic_count <= 0 or ic_count > 64:
        raise ValueError(f"独立组分数异常 {ic_count}")
    masvol = list(struct.unpack("<8f", objects[4]))
    if len(objects[5]) != ic_count * 8:
        raise ValueError("IC 用量段长度与组分数不符")
    amounts = list(struct.unpack(f"<{ic_count}d", objects[5]))
    if any(not math.isfinite(x) for x in amounts):
        raise ValueError("IC 用量含非有限数")
    stride = sum(ic_widths)
    if len(objects[7]) != ic_count * stride:
        raise ValueError("IC 键段长度与组分数不符")
    symbols, prefixes = [], []
    for i in range(ic_count):
        prefix = gem_mines.fields(objects[7][i * stride:(i + 1) * stride], ic_widths)
        symbol = prefix[0]
        if not symbol:
            raise ValueError(f"第 {i} 个 IC 符号为空")
        if ic_prefixes[prefix] != 1:
            raise ValueError(f"IC 前缀不唯一 {prefix}")
        symbols.append(symbol)
        prefixes.append(":".join(prefix))
    if len(set(symbols)) != len(symbols):
        raise ValueError("IC 符号重复")
    ic_units = _text(objects[10]) if objects[10] else ""
    if ic_units and len(ic_units) != ic_count:
        raise ValueError("IC 单位段长度与组分数不符")
    dc_symbols = _symbols(objects[8], 20)
    dc_units = _text(objects[12]) if objects[12] else ""
    if dc_symbols and len(objects[16]) != len(dc_symbols) * 8:
        raise ValueError("DC 用量段长度与符号数不符")
    dc_amounts = (list(struct.unpack(f"<{len(dc_symbols)}d", objects[16]))
                  if dc_symbols else [])
    if len(dc_units) not in (0, len(dc_symbols)):
        raise ValueError("DC 单位段长度与符号数不符")
    return {
        "key": list(key_tuple),
        "key_text": ":".join(key_tuple),
        "label": label,
        "note": note,
        "flags_raw": flags,
        "ic_dimensions": dims,
        "ic_symbols": symbols,
        "ic_prefixes": prefixes,
        "ic_units": list(ic_units),
        "ic_mol": dict(zip(symbols, amounts)),
        "dc_symbols": dc_symbols,
        "dc_units": list(dc_units),
        "dc_mol": dict(zip(dc_symbols, dc_amounts)),
        "raw_masvol": masvol,
    }


def _chemistry(record):
    mu = {symbol: float(value) for symbol, value in record["ic_mol"].items()}
    missing_aw = sorted(set(mu) - set(ATOMIC_WEIGHTS))
    if missing_aw:
        raise ValueError("缺少原子量 " + "、".join(missing_aw))
    computed_mass_kg = sum(mu[s] * ATOMIC_WEIGHTS[s] for s in mu) / 1000.0
    total_mol = sum(mu.values())
    stored_mass_kg = float(record["raw_masvol"][0])
    stored_total_mol = float(record["raw_masvol"][6])
    # Valence treatment.  R_Basalt carries an explicit Fe redox split in the
    # DC section; F_Seawater has no split and uses formal element valences.
    redox = None
    valence = dict(FORMAL_VALENCE)
    if record["dc_mol"]:
        fe3 = record["dc_mol"].get("Fe|3|")
        fe2 = record["dc_mol"].get("Fe")
        if fe3 is not None and fe2 is not None:
            if abs((fe3 + fe2) - mu.get("Fe", 0.0)) > 1e-9:
                raise ValueError("Fe 氧化态分拆与总 Fe 不闭合")
            redox = {
                "Fe|3|": float(fe3), "Fe_2plus": float(fe2),
                "assigned_charges": {"Fe|3|": 3, "Fe_2plus": 2},
                "evidence": "record DC names/amounts (Fe|3| and Fe rows)",
            }
    charge_terms = {}
    residual = 0.0
    abs_sum = 0.0
    for symbol, amount in mu.items():
        if symbol == "Fe" and redox is not None:
            term = redox["Fe|3|"] * 3.0 + redox["Fe_2plus"] * 2.0
        else:
            valence_value = valence.get(symbol)
            if valence_value is None:
                raise ValueError(f"缺少正式价态 {symbol}")
            term = amount * valence_value
        charge_terms[symbol] = term
        residual += term
        abs_sum += abs(term)
    # Counterfactual: ignoring the Fe redox split would mis-balance the rock.
    unsplit_residual = None
    if redox is not None:
        unsplit_residual = residual - redox["Fe|3|"] * 3.0 - redox["Fe_2plus"] * 2.0 \
            + (redox["Fe|3|"] + redox["Fe_2plus"]) * 2.0
    label_claim = None
    if "1kg" in record["label"].lower().replace(" ", "") or \
            "1kg" in record["key_text"].lower():
        label_claim = 1.0
    return {
        "total_mol_from_ic": total_mol,
        "stored_masvol_total_mol_hint": stored_total_mol,
        "total_mol_rel_diff": abs(total_mol - stored_total_mol) / max(1.0, total_mol),
        "computed_mass_kg": computed_mass_kg,
        "stored_mass_kg": stored_mass_kg,
        "mass_rel_diff": abs(computed_mass_kg - stored_mass_kg) / max(1e-12, computed_mass_kg),
        "atomic_weights_g_mol": {s: ATOMIC_WEIGHTS[s] for s in sorted(mu)},
        "formal_valence": {s: (valence.get(s) if s != "Fe" or redox is None
                              else {"Fe|3|": 3, "Fe_2plus": 2}) for s in sorted(mu)},
        "redox_split": redox,
        "charge_terms_mol_charge": charge_terms,
        "charge_residual_mol_charge": residual,
        "charge_abs_sum": abs_sum,
        "charge_relative_residual": abs(residual) / max(1e-12, abs_sum),
        "unsplit_Fe_charge_residual": unsplit_residual,
        "label_mass_claim_kg": label_claim,
        "label_claim_matches_stored_mass": (
            None if label_claim is None else
            abs(label_claim - stored_mass_kg) <= 1e-3 * max(label_claim, stored_mass_kg)),
    }


def _phase_coverage(record):
    return {
        "record_is_bulk_composition": True,
        "solid_phases_in_record": [],
        "dc_rows_are_valence_or_component_rows": bool(record["dc_symbols"]),
        "dc_symbols": list(record["dc_symbols"]),
        "note": ("Compos stores a bulk composition; it does not define a mineral "
                 "assemblage, alteration phases or a gas boundary. Candidate "
                 "phases must be requested explicitly by the researcher."),
    }


def audit_mines_inputs(directory, *, branch=BRANCH):
    """Decode and audit the two raw MINES Compos records without writing."""
    directory = Path(directory)
    files, index_name, meta, rows = _compos_rows(directory, branch)
    icomp_name = next(n for n in files if n.startswith("icomp.") and n.endswith(".ndx"))
    _ic_meta, ic_rows = gem_mines.scan_pair(
        icomp_name, files[icomp_name],
        files[icomp_name[:-4] + ".pdb"])
    ic_widths = gem_mines.SCHEMA["icomp"][2][:2]
    # Prefixes are (symbol, class) fields from the raw icomp key.
    prefixes = {}
    for ikey, _p, _o in ic_rows:
        if len(ikey) >= 2:
            # scan_pair already trimmed trailing spaces; normalize with widths.
            raw = gem_mines.fields(b"".join(x.ljust(w).encode("ascii") for x, w in
                                           zip(ikey, ic_widths)), ic_widths)
            prefixes[raw] = prefixes.get(raw, 0) + 1
    records = {}
    found_keys = {}
    for wanted in TARGET_KEYS.values():
        found_keys[wanted] = None
    for key, _pos, objects in rows:
        for name, wanted in TARGET_KEYS.items():
            if tuple(key) == wanted:
                found_keys[wanted] = (key, objects)
    missing = [":".join(k) for k, v in found_keys.items() if v is None]
    if missing:
        raise ValueError("MINES 原始 Compos 缺少记录: " + "、".join(missing))
    for name, wanted in TARGET_KEYS.items():
        key, objects = found_keys[wanted]
        record = _decode_record(objects=objects, key=key, ic_widths=ic_widths,
                                ic_prefixes=prefixes)
        record["chemistry"] = _chemistry(record)
        record["phase_coverage"] = _phase_coverage(record)
        record["material_interpretation"] = (
            "seawater_analytical_composition" if name == "F_Seawater" else
            "basaltic_glass_bulk_composition_from_note_not_whole_rock")
        record["normalization"] = {
            "stored_basis_mass_kg": record["chemistry"]["stored_mass_kg"],
            "one_composition_unit_mass_kg": record["chemistry"]["computed_mass_kg"],
            "recipe_unit_mol_amount_1_mass_kg": record["chemistry"]["computed_mass_kg"],
            "recipe_unit_kg_amount_1_mass_kg": 1.0,
            "scale_factor_for_1kg": 1.0 / record["chemistry"]["stored_mass_kg"],
            "label_claim_kg": record["chemistry"]["label_mass_claim_kg"],
            "label_matches_stored_basis": record["chemistry"]["label_claim_matches_stored_mass"],
            "name_cannot_infer_normalization": True,
        }
        records[record["key_text"]] = record
    return {
        "schema": SCHEMA,
        "source": {
            "directory": str(directory),
            "branch": branch,
            "compos_index": index_name,
            "index_sha256": meta["index_sha256"],
            "pdb_sha256": meta["pdb_sha256"],
            "read_only": True,
            "writes_performed": False,
        },
        "records": records,
        "license": dict(LICENSE),
        "limits": [
            "raw records are bulk compositions, not mineral assemblages",
            "formal charge residual is reported, not silently rebalanced",
            "basaltic glass note is not whole-rock equivalence",
            "real tutorial/formal conditions await researcher specification",
        ],
    }


def delivered_mass_kg(record, unit, amount):
    """Mass delivered by a recipe row for an audited record (engineering check)."""
    if type(amount) not in (int, float) or not math.isfinite(amount) or amount <= 0:
        raise ValueError("投料用量须为正有限数")
    mole_scale = {"mol": 1.0, "mmol": 1e-3, "umol": 1e-6, "µmol": 1e-6}
    kg_scale = {"kg": 1.0, "g": 1e-3, "mg": 1e-6}
    if unit in mole_scale:
        units = float(amount) * mole_scale[unit]
        return units * record["chemistry"]["computed_mass_kg"]
    if unit in kg_scale:
        return float(amount) * kg_scale[unit]
    raise ValueError(f"不支持的单位 {unit!r}")


def check_mass_basis(record, unit, amount, *, expected_mass_kg, rel_tol=1e-4):
    """Reject a recipe row whose explicit unit/amount contradicts the mass claim."""
    actual = delivered_mass_kg(record, unit, amount)
    if abs(actual - expected_mass_kg) > rel_tol * max(expected_mass_kg, 1e-12):
        raise ValueError(
            f"{record['key_text']} 标签声称 {expected_mass_kg!r} kg，但配方 "
            f"{amount!r} {unit} 实际投料 {actual:.9g} kg；名称/标签不能推断归一化，"
            "请显式选择单位或按实际组成归一化")
    return {"unit": unit, "amount": float(amount),
            "delivered_mass_kg": actual,
            "expected_mass_kg": float(expected_mass_kg),
            "relative_error": abs(actual - expected_mass_kg) / max(expected_mass_kg, 1e-12)}


def require_basalt_trial_conditions(conditions):
    """Require explicit scientific choices before any basalt tutorial run."""
    if not isinstance(conditions, dict):
        raise ValueError("玄武岩玻璃试验必须显式给出科学条件对象")
    missing = [key for key in TRIAL_CONDITION_FIELDS
               if conditions.get(key) in (None, "", [], {})]
    if missing:
        raise ValueError("玄武岩玻璃试验条件缺失，等待研究者指定: " + "、".join(missing))
    material = conditions.get("material_type")
    if material not in ("basaltic_glass", "whole_rock"):
        raise ValueError("必须显式区分 basaltic_glass 与 whole_rock")
    if material == "whole_rock":
        raise ValueError("R_Basalt 记录注释为玄武岩玻璃，不能直接当作全岩数据")
    return dict(conditions)

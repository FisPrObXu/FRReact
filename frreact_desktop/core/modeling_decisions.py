"""Offline modeling-decision state for the unified FRReact desktop.

Independent implementation against catalog, thermodynamic tables and exported
GEMS3K phase tables.  Nothing here launches a transport job, edits a formal
revision, writes a formal A0 or imports GEMSGUI source code.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
import re
import sqlite3
from pathlib import Path

DECISIONS_SCHEMA = "frreact.modeling-decisions/1"
ROOT = Path(__file__).resolve().parents[2]

# Aqueous activity models and gas EOS are represented by stable local codes.
# The numeric guidance is shown as interface guidance only, never as a
# calculated proof that a sample is valid.
AQUEOS = {
    "D": dict(code="D", name="Davies", family="Davies", key="AQELIA/aq_gen/Davies",
              native_key="AQELIA/aq_gen/Davies", native_name="Davies",
              generator_key="Davies", sMod="DNNSNNNN", LsMod=[2, 0, 4],
              default_params=[0.0, 0.0, 0.0, 1.0, 0.0], editable=[3],
              parameter_names=["reserved0", "reserved1", "reserved2", "flagH2O", "reserved4"],
              supported=True, guidance_max_I=0.5,
              note="Davies 方程（GEMS3K 原生 key AQELIA/aq_gen/Davies，sMod DNNSNNNN）；"
                   "默认 flagH2O=1，适用离子强度上限仅作界面提示"),
    "U": dict(code="U", name="User-Provided", family="User", key="AQELSI/aq_spec/User-Provided",
              supported=False, guidance_max_I=9.9,
              note="目录登记，当前原生生成器未实现用户自定义活度系数模型"),
    "H": dict(code="H", name="THelgeson", family="Extended Debye-Huckel", key="AQELIA/aq_gen/EDH_H",
              native_key="AQELIA/aq_gen/EDH_H", native_name="EDH_H",
              generator_key="EDH_H", sMod="HNNSNNNN", LsMod=[2, 0, 4],
              default_params=[0.03, 3.72, 1.0, 1.0, 1.0], editable=[0, 1, 2, 3, 4],
              parameter_names=["b_gamma", "a_size", "flagNeut", "flagH2O", "flagElect"],
              supported=True, guidance_max_I=1.5,
              note="3 项扩展 Debye-Hückel（Helgeson 版本，原生 AQE key EDH_H，sMod HNNSNNNN；"
                   "flagElect=1 对应 NaCl 背景参数化）"),
    "3": dict(code="3", name="EDH_K", family="Extended Debye-Huckel", key="AQELIA/aq_gen/EDH_K",
              supported=False, guidance_max_I=1.0,
              note="目录登记；缺少逐物种参数/DMc，未纳入已核验原生生成路径"),
    "2": dict(code="2", name="DH_K", family="Debye-Huckel", key="AQELIA/aq_gen/DH_K",
              supported=False, guidance_max_I=0.3,
              note="目录登记；缺少逐物种参数/DMc，未纳入已核验原生生成路径"),
    "1": dict(code="1", name="DH_LL", family="Debye-Huckel", key="AQELIA/aq_gen/DH_LL",
              native_key="AQELIA/aq_gen/DH_LL", native_name="DH_LL",
              generator_key="DH_LL", sMod="1NNSNNNN", LsMod=[2, 0, 4],
              default_params=[0.0, 0.0, 0.0, 1.0, 0.0], editable=[3],
              parameter_names=["reserved0", "reserved1", "flagNeut_unused", "flagH2O", "reserved4"],
              supported=True, guidance_max_I=0.01,
              note="极限 Debye-Hückel（原生 key AQELIA/aq_gen/DH_LL，sMod 1NNSNNNN）；"
                   "仅适用于很低离子强度的经验外推"),
    "Y": dict(code="Y", name="EDH_Y", family="Extended Debye-Huckel", key="AQELIA/aq_gen/EDH_Y",
              supported=False, guidance_max_I=None,
              note="目录登记；缺少逐物种参数/DMc，未纳入已核验原生生成路径"),
    "-": dict(code="-", name="None", family="None", key="AQELIA/aq_gen/None",
              supported=False, guidance_max_I=None, note="不启用溶液活度模型（非单液相求解路径）"),
}
GAS_EOS_SCHEMA = "frreact.gas-eos-native-codes/2"
GAS_EOS = {
    "I": dict(code="I", name="Ideal", display_name="Ideal", family="ideal_gas_mixture",
              key="GASMXID/gas_gen/gm Ideal", native_key="GASMXID/gas_gen/gm Ideal",
              native_name="Ideal", generator_key="Ideal", native_sMod="INNINNNN",
              LsMod=[0, 0, 0], phase_name="gas_gen", phase_code="g-----",
              supported=True, requires_dmc=False, mixing_rule="ideal",
              note="理想气体混合物（原生 code I，sMod INNINNNN，phi=1，Z=1）"),
    "U": dict(code="U", name="User-Provided", display_name="User-Provided", family="user",
              key="FLUID/fluid_spec/User-Provided", native_key="FLUID/fluid_spec/User-Provided",
              supported=False, note="目录登记；当前无原生生成/参数合同"),
    "F": dict(code="F", name="CG_EoS", display_name="CG_EoS", family="CG",
              key="CG/fluid_gen/CG_EoS", native_key="CG/fluid_gen/CG_EoS",
              supported=False, note="目录登记；CG 流体 EOS 未纳入已核验生成路径"),
    "P": dict(code="P", name="PRSV_EoS", display_name="PRSV_EoS (Peng-Robinson-SV)",
              family="peng_robinson_sv", key="PRSV/fluid_gen/PRSV_EoS",
              native_key="PRSV/fluid_gen/PRSV_EoS", native_name="PRSV",
              generator_key="PRSV_EoS", native_sMod="PNNSNNNN",
              LsMod=[2, 2, 2], phase_name="fluid_gen", phase_code="f++---",
              supported=True, requires_dmc=True, mixing_rule="van_der_waals",
              note="原生 code P = PRSV（Peng-Robinson-Stryjek-Vera，sMod PNNSNNNN，"
                   "7 列 DMc 临界参数 + k1/k2/k3）"),
    "7": dict(code="7", name="PR78_EoS", display_name="PR78_EoS (Peng-Robinson 1978)",
              family="peng_robinson_1978", key="PR/fluid_gen/PR_EoS",
              native_key="PR/fluid_gen/PR_EoS", native_name="PR78",
              generator_key="PR_EoS", native_sMod="7NNSNNNN",
              LsMod=[2, 2, 2], phase_name="fluid_gen", phase_code="f++---",
              supported=True, requires_dmc=True, mixing_rule="van_der_waals",
              note="原生 code 7 = PR78（Peng-Robinson 1978，GEMS key PR_EoS，sMod 7NNSNNNN）"),
    "E": dict(code="E", name="SRK_EoS", display_name="SRK_EoS", family="SRK",
              key="SRK/fluid_gen/SRK_EoS", native_key="SRK/fluid_gen/SRK_EoS",
              supported=False, note="目录登记；SRK 流体 EOS 未纳入已核验生成路径"),
    "-": dict(code="-", name="Disabled", display_name="Disabled", family="disabled",
              key="NONE/gas/Disabled", native_key=None, supported=True,
              requires_dmc=False, note="不生成独立气相/流体相；溶解挥发分保留在液相组分中"),
}
_LEGACY_GAS_EOS = {
    "P": dict(code="P", name="PR_EoS", key="PR/fluid_gen/PR_EoS",
              old_meaning="旧界面把 code P 命名为 PR_EoS / key PR/fluid_gen/PR_EoS；"
                          "实际原生 GEMS3K P 是 PRSV (PNNSNNNN)，PR_EoS 的原生 code 是 7"),
    "7": dict(code="7", name="PRSV_EoS", key="PRSV/fluid_gen/PRSV_EoS",
              old_meaning="旧界面把 code 7 命名为 PRSV_EoS / key PRSV/fluid_gen/PRSV_EoS；"
                          "实际原生 GEMS3K 7 是 PR78/PR_EoS (7NNSNNNN)，PRSV 的原生 code 是 P"),
}
_AQ_ALIASES = {
    "d": "D", "davies": "D", "u": "U", "user": "U", "user-provided": "U",
    "h": "H", "edh_h": "H", "edh-h": "H", "t-helgeson": "H", "thelegeson": "H",
    "t_helgeson": "H", "helgeson": "H", "edh": "H", "3": "3", "edh_k": "3",
    "edh-k": "3", "2": "2", "dh_k": "2", "dh-k": "2", "1": "1",
    "dh_ll": "1", "dh-ll": "1", "y": "Y", "edh_y": "Y", "edh-y": "Y",
    "-": "-", "none": "-", "no": "-", "": "-",
}
# Native-code aliases.  ``pr``/``pr_eos`` belong to native code 7 (PR78/PR_EoS);
# ``p``/``prsv``/``prsv_eos`` belong to native code P (PRSV).  Persisted legacy
# P/7 values without GAS_EOS_SCHEMA are flagged by legacy_gas_eos_record() and
# are never silently reinterpreted.
_GAS_ALIASES = {
    "i": "I", "ideal": "I", "u": "U", "user": "U", "f": "F", "cg": "F",
    "cg_eos": "F", "p": "P", "prsv": "P", "prsv_eos": "P", "pns...": "P",
    "7": "7", "pr": "7", "pr_eos": "7", "pr78": "7", "pr78_eos": "7",
    "e": "E", "srk": "E", "srk_eos": "E",
    "-": "-", "none": "-", "no": "-", "disabled": "-", "": "-",
}


def _normalise_code(value, table, aliases, default):
    if value is None:
        return default
    if isinstance(value, dict):
        for key in ("aqueous_code", "aqueous_activity_model_code", "eos_code",
                    "gas_eos_code", "code", "aqueous_activity_model",
                    "gas_eos", "eos"):
            if key in value:
                return _normalise_code(value[key], table, aliases, default)
        return default
    text = str(value).strip()
    if text in table:
        return text
    return aliases.get(text.casefold(), default)


def get_acode(selection=None):
    """Return the local aqueous activity-model code (default D)."""
    if selection is None:
        return "D"
    if isinstance(selection, dict):
        md = selection.get("modeling_decisions") if "modeling_decisions" in selection else selection
        if isinstance(md, dict):
            for key in ("aqueous_model", "aqueous_activity_model"):
                if key in md:
                    value = md[key]
                    if isinstance(value, dict):
                        value = (value.get("requested_code") or value.get("code")
                                 or value.get("name") or value.get("key"))
                    return _normalise_code(value, AQUEOS, _AQ_ALIASES, "D")
        if "decisions" in selection and isinstance(selection["decisions"], dict):
            return get_acode(selection["decisions"])
    return _normalise_code(selection, AQUEOS, _AQ_ALIASES, "D")


def get_gcode(gas_enabled=False, selection=None):
    """Return the local gas EOS code; disabled independent gas forces '-'."""
    if not gas_enabled:
        if isinstance(selection, dict) and "enabled" in selection:
            if not bool(selection["enabled"]):
                return "-"
        elif not gas_enabled:
            return "-"
    if isinstance(selection, dict):
        for key in ("eos", "eos_code", "gas_eos", "gas_eos_code", "model"):
            if key in selection:
                return _normalise_code(selection[key], GAS_EOS, _GAS_ALIASES, "I")
    return _normalise_code(selection, GAS_EOS, _GAS_ALIASES, "I")


def aqueous_model_descriptor(code=None, selection=None):
    return dict(AQUEOS[get_acode(code if code is not None else selection)])


def gas_eos_descriptor(code=None, gas_enabled=True, selection=None):
    if not gas_enabled:
        code = "-"
    else:
        code = get_gcode(True, code if code is not None else selection)
    return dict(GAS_EOS[code])


def legacy_gas_eos_record(record):
    """Detect saved P/7 gas records from the old reversed descriptor contract.

    Returns ``None`` for absent/disabled/ideal or new contract-marked records.
    The original fields are preserved in the returned preview; no caller may
    silently reinterpret an ambiguous legacy value as either native code.
    """
    if not isinstance(record, dict):
        return None
    if record.get("eos_contract_version") == GAS_EOS_SCHEMA:
        return None
    stored = record.get("eos")
    if stored not in ("P", "7"):
        return None
    desc = record.get("eos_descriptor") if isinstance(record.get("eos_descriptor"), dict) else {}
    stored_name = (record.get("eos_name") or desc.get("name") or record.get("name"))
    stored_key = (record.get("eos_key") or desc.get("key") or record.get("key"))
    legacy = _LEGACY_GAS_EOS[stored]
    evidence = []
    if stored_name == legacy["name"]:
        evidence.append("stored_name_matches_old_reversed_descriptor")
    if stored_key == legacy["key"]:
        evidence.append("stored_key_matches_old_reversed_descriptor")
    if evidence or record.get("eos_descriptor") is not None:
        # Whether or not the old human-readable label was persisted, a P/7
        # record created before the native-code contract is ambiguous.
        evidence.append("pre_native_code_contract")
    else:
        evidence.append("unmarked_persisted_code")
    return dict(
        schema="frreact.gas-eos-legacy-ambiguity/1",
        ambiguous=True,
        stored=dict(code=stored, name=stored_name, key=stored_key,
                    contract_version=record.get("eos_contract_version")),
        evidence=evidence,
        old_mapping=dict(legacy),
        corrected_native=dict(
            code=stored,
            descriptor=deepcopy(GAS_EOS[stored]),
            actual_model=(GAS_EOS[stored]["name"]),
        ),
        candidates=[
            dict(code="P", name=GAS_EOS["P"]["name"], native_key=GAS_EOS["P"]["key"],
                 native_sMod=GAS_EOS["P"]["native_sMod"],
                 meaning="选择原生 code P（PRSV，sMod PNNSNNNN）"),
            dict(code="7", name=GAS_EOS["7"]["name"], native_key=GAS_EOS["7"]["key"],
                 native_sMod=GAS_EOS["7"]["native_sMod"],
                 meaning="选择原生 code 7（PR78/PR_EoS，sMod 7NNSNNNN）"),
        ],
        message=(
            "已保存的气相 EOS code 来自旧反向描述表（P↔PR_EoS、7↔PRSV_EoS）："
            "旧记录无法自动判定用户意图；请通过 migrate_gas_eos 显式选择目标原生 code。"
            "原始字段完整保留，禁止静默改写。"),
    )


def gas_eos_available_for(gas_enabled, requested=None, *, record=None):
    """When independent gas is absent the EOS combo is disabled, never active."""
    if not gas_enabled:
        return dict(enabled=False, code="-", effective=dict(GAS_EOS["-"]),
                    requested_code=None, reason="independent_gas_disabled",
                    legacy_ambiguous=False, migration_required=False)
    legacy = legacy_gas_eos_record(record) if record is not None else None
    if legacy is not None and requested in ("P", "7"):
        return dict(enabled=True, code=requested, effective=None,
                    requested_code=requested,
                    reason="legacy_gas_eos_ambiguous",
                    legacy_ambiguous=True, migration_required=True,
                    legacy_record=legacy)
    code = _normalise_code(requested, GAS_EOS, _GAS_ALIASES, "I")
    if code == "-":
        code = "I"
    desc = GAS_EOS[code]
    return dict(enabled=True, code=code, effective=deepcopy(desc),
                requested_code=code, reason=None,
                legacy_ambiguous=False, migration_required=False,
                supported=bool(desc.get("supported")),
                support_reason=(None if desc.get("supported") else desc.get("note")))


def set_gas_config(decisions, enabled, eos=None):
    """Return updated decisions with the explicit native-code gas contract."""
    md = deepcopy(decisions if isinstance(decisions, dict) else {})
    gas = deepcopy(md.get("gas") if isinstance(md.get("gas"), dict) else {})
    enabled = bool(enabled)
    if not enabled:
        gas["enabled"] = False
        gas["eos"] = "-"
        gas["eos_contract_version"] = GAS_EOS_SCHEMA
        gas.pop("eos_disabled_reason", None)
        gas["eos_disabled_reason"] = "independent_gas_disabled"
        gas["eos_requested"] = None
        gas["eos_descriptor"] = deepcopy(GAS_EOS["-"])
        gas.pop("legacy_ambiguous", None)
        gas.pop("migration_required", None)
        md["gas"] = gas
        return md
    requested = eos if eos is not None else gas.get("eos")
    if gas.get("eos_contract_version") != GAS_EOS_SCHEMA and gas.get("eos") in ("P", "7"):
        info = gas_eos_available_for(True, gas.get("eos"), record=gas)
        if info.get("legacy_ambiguous"):
            raise ValueError(info["legacy_record"]["message"])
    code = _normalise_code(requested, GAS_EOS, _GAS_ALIASES, "I")
    if code == "-":
        raise ValueError("独立气相已启用时不能选择禁用 EOS '-'；关闭气相请设 enabled=False")
    info = gas_eos_available_for(True, code)
    gas["enabled"] = True
    gas["eos"] = code
    gas["eos_contract_version"] = GAS_EOS_SCHEMA
    gas["eos_descriptor"] = deepcopy(info["effective"])
    gas["eos_requested"] = code
    gas["eos_disabled_reason"] = None
    gas.pop("legacy_ambiguous", None)
    gas.pop("migration_required", None)
    md["gas"] = gas
    return md


def migrate_gas_eos(decisions, target_code, *, interpretation=None):
    """Explicit migration preview/application preserving every legacy field.

    ``target_code`` is the chosen native code (``P`` = PRSV, ``7`` = PR78,
    ``I`` = ideal, ``-`` = disabled).  The original gas block is embedded under
    ``legacy_migration.original_gas`` and never discarded.
    """
    md = deepcopy(decisions if isinstance(decisions, dict) else {})
    gas = deepcopy(md.get("gas") if isinstance(md.get("gas"), dict) else {})
    legacy = legacy_gas_eos_record(gas)
    if legacy is None:
        raise ValueError("当前气相记录不是旧反向表 P/7 模糊记录，无需迁移")
    code = _normalise_code(target_code, GAS_EOS, _GAS_ALIASES, None)
    if code is None:
        raise ValueError("请显式选择目标原生 EOS code：P(PRSV)、7(PR78)、I(ideal) 或 -(disabled)")
    preview = dict(
        schema="frreact.gas-eos-migration/1",
        legacy=legacy,
        chosen_target=dict(code=code, descriptor=deepcopy(GAS_EOS[code]),
                           meaning=("disabled" if code == "-" else
                                    f"原生 code {code}: {GAS_EOS[code]['name']} "
                                    f"({GAS_EOS[code].get('native_sMod')})")),
        interpretation=interpretation or "explicit_user_choice",
        preserved_original=deepcopy(gas),
        requires_explicit_choice=True,
        writes_formal=False,
    )
    new_gas = deepcopy(gas)
    new_gas["eos"] = code
    new_gas["eos_contract_version"] = GAS_EOS_SCHEMA
    if code == "-":
        new_gas["enabled"] = False
        new_gas["eos_requested"] = None
        new_gas["eos_descriptor"] = deepcopy(GAS_EOS["-"])
    else:
        new_gas["eos_requested"] = code
        new_gas["eos_descriptor"] = deepcopy(GAS_EOS[code])
    new_gas.pop("legacy_ambiguous", None)
    new_gas.pop("migration_required", None)
    new_gas["legacy_migration"] = dict(
        schema="frreact.gas-eos-migration/1",
        original_gas=deepcopy(gas),
        chosen_code=code,
        legacy_evidence=legacy["evidence"],
        interpretation=preview["interpretation"],
        message=legacy["message"],
    )
    preview["migrated_gas"] = new_gas
    return preview


# ---------------------------------------------------------------------------
# PHREEQC source parsing (actual files, independent of existing summary lists)
# ---------------------------------------------------------------------------

_PHREEQC_KEYWORDS = {
    "SOLUTION_MASTER_SPECIES", "SOLUTION_SPECIES", "PHASES", "EXCHANGE_MASTER_SPECIES",
    "EXCHANGE_SPECIES", "SURFACE_MASTER_SPECIES", "SURFACE_SPECIES", "RATES", "END",
    "PITZER", "SIT", "ELEMENTS", "LLNL_AQUEOUS_MODEL_PARAMETERS",
    "NAMED_EXPRESSIONS", "ISOTOPES", "ISOTOPE_RATIOS", "CALCULATE_VALUES",
    "SOLUTION_MODEL", "EXCHANGE", "SURFACE", "KINETICS", "USER_PRINT",
    "USER_PUNCH", "USER_GRAPH", "SELECTED_OUTPUT", "EQUILIBRIUM_PHASES",
    "SOLUTION", "REACTION", "REACTION_PRESSURE", "REACTION_TEMPERATURE",
    "GAS_BINARY_PARAMETERS", "GAS_PHASE", "REFERENCES", "TITLE",
}
_PHREEQC_CACHE = {}


def _first_float(tokens, index):
    try:
        return float(tokens[index])
    except (ValueError, IndexError, TypeError):
        return None


def _species_name(lhs):
    text = lhs.strip()
    if not text:
        return ""
    # Leading stoichiometric coefficient, with or without whitespace, e.g.
    # "2 H2O", "1.000H2O" or "1.000e-".
    match = re.match(r"^\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*([A-Za-z(].*)$", text)
    if match:
        text = match.group(1)
    token = text.split()[0] if text.split() else ""
    token = token.rstrip(";,")
    if not token or token[0].isdigit():
        return ""
    return token


def _parse_phreeqc_source(path, metadata=None):
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _PHREEQC_CACHE.get(key)
    if cached is not None:
        return deepcopy(cached)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    elements = []
    master = {}
    species = {}
    minerals = {}
    gas_phases = {}
    definitions = {"species": {}, "phases": {}}
    section = ""
    current_species = None
    current_phase = None
    title = ""
    grid = None
    pitzer_species = set()
    llnl_species = 0
    gamma_entries = []
    llnl_gamma_entries = []
    analytical_species = 0
    analytical_phases = 0
    volume_species = 0
    volume_phases = 0
    temperature_species = 0
    bad_gamma = []
    phase_no_reaction = []
    phase_no_logk = []
    species_no_gamma_charged = []

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if not title:
                m = re.search(r"(?:Thermoddem|LLNL|phreeqc|wateq|minteq)[^\n,]*",
                              stripped, re.IGNORECASE)
                if m:
                    title = m.group(0).strip("# ").strip()
            continue
        first = stripped.split()[0] if stripped.split() else ""
        upper = first.upper()
        if upper in _PHREEQC_KEYWORDS and not raw[:1].isspace():
            section = upper
            current_species = None
            current_phase = None
            continue
        if section == "ELEMENTS":
            if not raw[:1].isspace():
                token = stripped.split()[0]
                if token not in elements:
                    elements.append(token)
            continue
        if section == "SOLUTION_MASTER_SPECIES":
            if not raw[:1].isspace() or len(stripped.split()) >= 2:
                parts = stripped.split()
                if len(parts) >= 2:
                    element = re.match(r"[A-Z][a-z]?", parts[0])
                    if element:
                        el = element.group(0)
                        if el not in elements:
                            elements.append(el)
                        master[el] = parts[1]
            continue
        if section == "SOLUTION_SPECIES":
            tokens = stripped.split()
            opt_first = tokens[0].lower() if tokens else ""
            is_option = stripped.startswith("-") or opt_first in (
                "log_k", "logk", "delta_h", "analytic", "temperatures", "vm")
            if is_option and current_species is not None:
                opt = "-" + opt_first.lstrip("-")
                rec = species[current_species]
                rec["options"].add(opt)
                if opt == "-gamma":
                    a = _first_float(tokens, 1)
                    b = _first_float(tokens, 2)
                    if a is None or b is None:
                        bad_gamma.append(current_species)
                    else:
                        rec["a0"] = a
                        rec["b_gamma"] = b
                        rec["gamma"] = {"a0": a, "b_gamma": b, "source": "-gamma"}
                        gamma_entries.append({"species": current_species, "a0": a,
                                              "b_gamma": b, "line": stripped})
                elif opt in ("-llnl_gamma", "-co2_llnl_gamma"):
                    val = _first_float(tokens, 1)
                    if opt == "-co2_llnl_gamma" and val is None:
                        # Drummond (1981) CO2 flag: no numeric argument on the line.
                        rec["llnl_gamma"] = "CO2_Drummond"
                        rec["co2_llnl_gamma"] = True
                        llnl_gamma_entries.append({"species": current_species,
                                                   "llnl_gamma": "CO2_Drummond",
                                                   "line": stripped})
                    elif val is None:
                        bad_gamma.append(current_species)
                    else:
                        rec["llnl_gamma"] = val
                        llnl_gamma_entries.append({"species": current_species,
                                                   "llnl_gamma": val, "line": stripped})
                elif opt in ("-analytical_expression", "-analytic"):
                    rec["has_analytical_expression"] = True
                    analytical_species += 1
                    temperature_species += 1
                elif opt in ("-temperatures", "-temps"):
                    rec["has_temperatures"] = True
                    temperature_species += 1
                elif opt == "-vm":
                    rec["has_vm"] = True
                    volume_species += 1
                continue
            if "=" in stripped:
                lhs, _, rhs = stripped.partition("=")
                # SOLUTION_SPECIES defines the first species on the right side.
                name = _species_name(rhs)
                if not name:
                    continue
                rec = species.get(name)
                if rec is None:
                    rec = dict(name=name, reaction=stripped, options=set(), gamma=None,
                               llnl_gamma=None, a0=None, b_gamma=None)
                    species[name] = rec
                else:
                    rec.setdefault("duplicate_lines", []).append(stripped)
                    definitions["species"].setdefault(name, []).append(stripped)
                current_species = name
                current_phase = None
            continue
        if section == "PHASES":
            tokens = stripped.split()
            opt_first = tokens[0].lower() if tokens else ""
            is_option = stripped.startswith("-") or opt_first in (
                "log_k", "logk", "delta_h", "analytic", "temps", "temperatures", "vm", "delta_v")
            if is_option and current_phase is not None:
                opt = "-" + opt_first.lstrip("-")
                rec = minerals[current_phase]
                rec["options"].add(opt)
                if opt == "-log_k":
                    rec["log_k"] = stripped
                elif opt in ("-analytical_expression", "-analytic"):
                    rec["analytical_expression"] = stripped
                    analytical_phases += 1
                elif opt in ("-temps", "-temperatures"):
                    rec["temperatures"] = stripped
                elif opt == "-vm":
                    rec["vm"] = stripped
                    volume_phases += 1
                elif opt == "-delta_v":
                    rec["delta_v"] = stripped
                continue
            if "=" in stripped and current_phase is not None:
                minerals[current_phase]["reaction"] = stripped
                continue
            if not raw[:1].isspace() and "=" not in stripped:
                name = stripped.split()[0]
                if not name:
                    continue
                if name in minerals:
                    definitions["phases"].setdefault(name, []).append(name)
                rec = dict(name=name, reaction=None, log_k=None, options=set())
                minerals[name] = rec
                current_phase = name
                current_species = None
                if re.search(r"\(g\)\s*$", name, re.IGNORECASE):
                    gas_phases[name] = rec
            continue
        if section == "PITZER":
            if "=" in stripped:
                lhs = stripped.split("=")[0]
                name = _species_name(lhs)
                if name:
                    pitzer_species.add(name)
            continue
        if section == "LLNL_AQUEOUS_MODEL_PARAMETERS":
            if stripped.lower().startswith("-temperatures"):
                values = []
                for token in stripped.split()[1:]:
                    try:
                        values.append(float(token))
                    except ValueError:
                        pass
                if values:
                    grid = values
            continue

    # Duplicate standard-state detection: repeated names and identical
    # reactions / logK definitions under different phase names.
    duplicate_species = sorted(k for k, v in definitions["species"].items() if v)
    duplicate_phases = sorted(k for k, v in definitions["phases"].items() if v)
    by_reaction = {}
    for name, rec in minerals.items():
        reaction = (rec.get("reaction") or "").replace(" ", "")
        logk = rec.get("log_k") or rec.get("analytical_expression") or ""
        if reaction:
            sig = (reaction, logk.strip())
            by_reaction.setdefault(sig, []).append(name)
    duplicate_standards = [
        {"phase": name, "same_as": group}
        for group in by_reaction.values() if len(group) > 1
        for name in group
    ]

    for name, rec in species.items():
        if not rec.get("reaction"):
            continue
        charge = 0
        # Last charge suffix on the species name; neutral species end in (aq)
        # or digits/letters without trailing charge marker.
        m = re.search(r"([+-])(\d*)$", name)
        if m:
            charge = (1 if m.group(1) == "+" else -1) * int(m.group(2) or 1)
        if charge != 0 and name not in ("e-", "H+", "OH-") and rec["gamma"] is None and rec["llnl_gamma"] is None:
            species_no_gamma_charged.append(name)
    for name, rec in minerals.items():
        if not rec.get("reaction"):
            phase_no_reaction.append(name)
        if not rec.get("log_k") and not rec.get("analytical_expression"):
            phase_no_logk.append(name)

    # Species containing each element: exact-ish formula token scan.
    present_symbols = {}
    for name in species:
        for el in elements:
            if el in name:
                present_symbols.setdefault(el, 0)
                present_symbols[el] += 1
    missing_master = [el for el in elements if el not in present_symbols]

    issues = []
    if duplicate_species:
        issues.append(dict(kind="duplicate_standard_state", level="warning",
                           message=f"水相物种重复定义 {len(duplicate_species)} 个",
                           items=duplicate_species[:50]))
    if duplicate_phases:
        issues.append(dict(kind="duplicate_standard_state", level="warning",
                           message=f"固相/气相重复定义 {len(duplicate_phases)} 个",
                           items=duplicate_phases[:50]))
    if duplicate_standards:
        issues.append(dict(kind="duplicate_standard_state", level="warning",
                           message=f"相同反应与标准态重复 {len(duplicate_standards)} 条",
                           items=duplicate_standards[:50]))
    if bad_gamma:
        issues.append(dict(kind="incompatible_record", level="warning",
                           message=f"活度参数格式不完整 {len(bad_gamma)} 个物种",
                           items=sorted(set(bad_gamma))[:50]))
    if phase_no_reaction:
        issues.append(dict(kind="missing_species", level="warning",
                           message=f"相记录缺少反应式 {len(phase_no_reaction)} 个",
                           items=sorted(phase_no_reaction)[:50]))
    if phase_no_logk:
        issues.append(dict(kind="missing_species", level="warning",
                           message=f"相记录缺少 logK/解析式 {len(phase_no_logk)} 个",
                           items=sorted(phase_no_logk)[:50]))
    if species_no_gamma_charged:
        issues.append(dict(kind="missing_species", level="info",
                           message=f"带电水相物种无显式 -gamma/-llnl_gamma {len(species_no_gamma_charged)} 个",
                           items=sorted(species_no_gamma_charged)[:50]))
    if master:
        undefined_master = [f"{el}:{sp}" for el, sp in master.items() if sp not in species]
        if undefined_master:
            issues.append(dict(kind="missing_species", level="warning",
                               message=f"主物种记录缺失 {len(undefined_master)} 个",
                               items=undefined_master[:50]))

    meta = metadata or {}
    aq_model = meta.get("aqueous_activity_model") or meta.get("model_type") or ""
    low = aq_model.casefold()
    if "pitzer" in low or pitzer_species:
        default_code = "H"
        default_model = aq_model or "Pitzer specific-ion interaction"
    elif "llnl" in low or llnl_gamma_entries:
        default_code = "1"
        default_model = aq_model or "LLNL extended Debye-Huckel"
    elif "wateq" in low or gamma_entries:
        default_code = "H"
        default_model = aq_model or "Extended Debye-Huckel (WATEQ)"
    else:
        default_code = "D"
        default_model = aq_model or "Davies"
    file_version = meta.get("file_version") or {}
    detected = file_version.get("detected") or {}
    if isinstance(meta.get("version"), dict):
        version = meta["version"].get("created") or meta["version"].get("value")
    elif meta.get("version"):
        version = meta["version"]
    elif detected:
        version = "; ".join(f"{k}={v}" for k, v in detected.items())
    elif file_version.get("filename"):
        version = str(file_version["filename"])
    elif meta.get("display_name"):
        version = str(meta["display_name"])
    else:
        version = path.stem

    gas_names = sorted(gas_phases)
    mineral_names = sorted(k for k in minerals if k not in gas_phases)
    aqueous_species = sorted(species)
    temp_range = dict(meta.get("temperature_range") or {})
    if grid:
        temp_range.setdefault("declared_parameter_grid_C", grid)
    source = dict(
        id="phreeqc:" + (meta.get("database_id") or path.stem),
        database_id=meta.get("database_id") or path.stem,
        engine="PhreeqcRM",
        name=meta.get("display_name") or path.name,
        title=meta.get("title") or meta.get("display_name") or path.name,
        version=str(version),
        license=(meta.get("provenance") or {}).get("distribution")
        or (meta.get("provenance") if isinstance(meta.get("provenance"), str) else None)
        or "PHREEQC 3.8.6-17100 (USGS, public domain)",
        provenance=deepcopy(meta.get("provenance") or {}),
        path=str(path),
        sha256=sha256(path.read_bytes()).hexdigest(),
        expected_sha256=meta.get("sha256"),
        exists=True,
        sublibrary_summary=[
            {"id": "SOLUTION_SPECIES", "label": "水相物种", "count": len(aqueous_species)},
            {"id": "PHASES", "label": "固相/气相", "count": len(mineral_names) + len(gas_names)},
            {"id": "SOLUTION_MASTER_SPECIES", "label": "主物种/元素", "count": len(elements)},
            {"id": "PITZER", "label": "Pitzer 交互", "count": len(pitzer_species)},
        ],
        sublibraries=["SOLUTION_MASTER_SPECIES", "SOLUTION_SPECIES", "PHASES"]
        + (["PITZER"] if pitzer_species else []),
        phase_classes=[
            {"id": "aqueous", "label": "水相物种", "count": len(aqueous_species)},
            {"id": "mineral", "label": "矿物/固相", "count": len(mineral_names)},
            {"id": "gas", "label": "气相", "count": len(gas_names)},
        ],
        elements=elements,
        major_elements=sorted((meta.get("major_elements") or {}).keys()),
        aqueous_species=aqueous_species,
        minerals=mineral_names,
        gas_phases=gas_names,
        master_species=dict(master),
        gamma_parameters={
            "count_gamma": len(gamma_entries),
            "count_llnl_gamma": len(llnl_gamma_entries),
            "gamma_entries": gamma_entries[:200],
            "llnl_gamma_entries": llnl_gamma_entries[:200],
            "charged_without_explicit_gamma": sorted(species_no_gamma_charged)[:100],
            "source": "actual -gamma/-llnl_gamma lines",
        },
        neutral_species=sorted(
            name for name in species
            if not re.search(r"[+-](?:\d+)?$", name)
        )[:300],
        neutral_species_count=sum(
            1 for name in species if not re.search(r"[+-](?:\d+)?$", name)
        ),
        aqueous_models=[
            {"code": code, **{k: v for k, v in AQUEOS[code].items() if k != "code"}}
            for code in (["H"] if ("pitzer" in low or "llnl" in low or "wateq" in low)
                         else ["D"])
        ] or [{"code": "D", **AQUEOS["D"]}],
        default_aqueous_code=default_code,
        default_aqueous_model=default_model,
        temperature_dependence=dict(
            llnl_grid_C=grid or temp_range.get("declared_parameter_grid_C"),
            assumed_range_C=temp_range.get("assumed_model_range_C"),
            declared_min_C=temp_range.get("declared_min_C"),
            declared_max_C=temp_range.get("declared_max_C"),
            analytical_expression_species=analytical_species,
            temperature_species=temperature_species,
            analytical_expression_phases=analytical_phases,
            molar_volume_species=volume_species,
            molar_volume_phases=volume_phases,
        ),
        volume_parameters=dict(
            species=volume_species, phases=volume_phases,
            model=(meta.get("pressure_parameters") or {}).get("model"),
        ),
        pitzer=bool(pitzer_species or "pitzer" in low),
        gas_eos_parameters={
            "gas_phase_count": len(gas_names),
            "note": "PHREEQC 气相由 PHASES 中 (g) 记录定义；EOS 选择独立显示",
        },
        issues=issues,
        parsed_species_count=len(species),
        parsed_phase_count=len(minerals),
    )
    if source["expected_sha256"] and source["expected_sha256"] != source["sha256"]:
        source["issues"].insert(0, dict(
            kind="incompatible_record", level="error",
            message="数据库文件哈希与登记不一致",
            items=[source["sha256"], source["expected_sha256"]]))
    _PHREEQC_CACHE[key] = source
    return deepcopy(source)


def _registry_and_assets(root=None):
    root = Path(root) if root else ROOT
    registry_path = root / "frreact_core/geochemistry/runtime_assets/database_registry.json"
    assets_root = root / "frreact_core/geochemistry/runtime_assets"
    entries = []
    if registry_path.is_file():
        try:
            reg = json.loads(registry_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            reg = {}
        for item in reg.get("databases", []):
            rel = item.get("asset_relative_path")
            candidate = assets_root / rel if rel else None
            if not candidate or not candidate.is_file():
                # Some historical registry copies carry only an absolute path.
                alternative = Path(item.get("asset_path", ""))
                candidate = alternative if alternative.is_file() else candidate
            entries.append((item, candidate))
    return entries, root


NATIVE_AQUEOUS_MODELS = {
    desc["sMod"]: {k: desc[k] for k in ("code", "name", "family", "key", "native_name") if k in desc}
    for desc in AQUEOS.values() if desc.get("sMod")
}


def _parse_native_ipm(binding):
    from frreact_core.geochemistry.v250.gem_system import parse, verified
    system, payload = verified(binding)
    _, ipm = parse(payload["ipm"], "ipm")
    return system, ipm


def native_aqueous_from_binding(binding):
    """Read the actual GEMS3K IPM aqueous model and activity parameters."""
    record = {"ok": False, "raw_sMod": None, "raw_PMc": None, "raw_LsMod": None,
              "code": None, "name": None, "family": None, "key": None,
              "native_name": None, "sMod": None,
              "background": None, "parameters": None, "warnings": [],
              "phase_index": 0, "phase_count": 0, "all_sMod": []}
    try:
        from frreact_core.geochemistry.v250.gem_decisions import native_ipm_activity
        system, ipm = _parse_native_ipm(binding)
        smod = list(ipm.get("sMod") or [])
        first = native_ipm_activity(ipm, phase_index=0)
        code = first["code"]
        desc = AQUEOS.get(code, {})
        record.update(
            ok=True,
            raw_sMod=[first["raw_sMod"]],
            sMod=list(first.get("sMod") or [first["raw_sMod"]]),
            raw_PMc=list(first["PMc"]),
            raw_LsMod=list(first["LsMod"]),
            code=code, name=desc.get("name", first.get("name")),
            family=desc.get("family", first.get("family")),
            key=desc.get("key", first.get("native_key")),
            native_name=desc.get("native_name", first.get("native_name")),
            native_key=first.get("native_key"),
            background=first.get("background"),
            mode="SIA",
            parameters=dict(
                PMc=list(first["PMc"]),
                params=list(first["parameters"]["params"]),
                LsMod=list(first["LsMod"]),
                sMod=list(first.get("sMod") or []),
                flagMol=first.get("flagMol"),
                phase_index=first.get("phase_index"),
                parameter_set_api=("frreact_core.geochemistry.v250.gem_models.")),
            flagMol=first.get("flagMol"),
            warnings=list(first.get("warnings") or []),
            phase_index=0, phase_count=len(smod),
            all_sMod=smod,
            source=dict(id=binding.get("source") or (binding.get("system") or {}).get("database"),
                        version=(binding.get("system") or {}).get("version"),
                        sha256=(binding.get("system") or {}).get("sha256"),
                        binding_sha256=binding.get("sha256"), entry=binding.get("entry")),
            temperature_C=(system or {}).get("temperature_C"),
            pressure_Pa=(system or {}).get("pressure_Pa"))
        # Expose any non-aqueous native model codes (e.g. gas) separately so a
        # reader never mistakes a fluid phase for the aqueous activity model.
        other = []
        for idx, raw in enumerate(smod[1:], start=1):
            other.append(dict(phase_index=idx, raw_sMod=raw))
        record["other_phases"] = other
    except (ValueError, TypeError, KeyError, OSError) as exc:
        record["error"] = str(exc)
    return record


def native_gas_from_binding(binding):
    """Read an optional generated gas/fluid phase from the native IPM."""
    record = {"ok": False, "present": False, "code": "-", "name": "Disabled",
              "raw_sMod": None, "sMod": None, "LsMod": None, "LsMdc": None,
              "dmc_columns": 0, "DMc": [], "parameters": None}
    try:
        from frreact_core.geochemistry.v250.gem_decisions import native_ipm_gas
        system, ipm = _parse_native_ipm(binding)
        info = native_ipm_gas(ipm)
        if info is None:
            record.update(ok=True, present=False, code="-", name="Disabled",
                          raw_sMod=None, sMod=None, LsMod=None, LsMdc=None,
                          dmc_columns=0, DMc=[], parameters=None,
                          temperature_C=(system or {}).get("temperature_C"),
                          pressure_Pa=(system or {}).get("pressure_Pa"))
            return record
        code = info["code"]
        desc = GAS_EOS.get(code, {})
        record.update(
            ok=True, present=True, code=code,
            name=desc.get("name", info.get("name")),
            family=desc.get("family", info.get("family")),
            key=desc.get("key", info.get("native_key")),
            native_key=info.get("native_key"),
            native_name=desc.get("native_name"),
            raw_sMod=[info["raw_sMod"]],
            sMod=list(info.get("sMod") or [info["raw_sMod"]]),
            LsMod=list(info.get("LsMod") or []),
            LsMdc=list(info.get("LsMdc") or []),
            dmc_columns=int(info.get("dmc_columns") or 0),
            DMc=list(info.get("DMc") or []),
            phase_index=info.get("phase_index"),
            phase_count=info.get("phase_count"),
            parameters=dict(dmc_columns=int(info.get("dmc_columns") or 0),
                            DMc=list(info.get("DMc") or []),
                            LsMod=list(info.get("LsMod") or []),
                            LsMdc=list(info.get("LsMdc") or [])),
            temperature_C=(system or {}).get("temperature_C"),
            pressure_Pa=(system or {}).get("pressure_Pa"))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        record["error"] = str(exc)
    return record


def native_gas_summary(spec):
    parts = {}
    present = False
    codes = []
    for key, binding in native_bindings(spec):
        rec = native_gas_from_binding(binding)
        parts[key] = rec
        if rec.get("ok") and rec.get("present"):
            present = True
            if rec.get("code") not in codes:
                codes.append(rec.get("code"))
    return dict(partitions=parts, present=present, codes=codes,
                read_ok=bool(parts) and all(p.get("ok") for p in parts.values()),
                consistent=len(codes) <= 1)


def _same_native_vector(left, right, tol=1e-4):
    if left is None or right is None:
        return left is right
    try:
        a, b = list(left), list(right)
    except TypeError:
        return left == right
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if abs(float(x) - float(y)) > tol:
                return False
        elif repr(x) != repr(y):
            return False
    return True


def native_aqueous_summary(spec):
    """Read all available bindings and expose per-partition model/parameter truth."""
    parts = {}
    all_models = []
    all_pmc = []
    all_smod = []
    all_backgrounds = []
    all_params = []
    for key, binding in native_bindings(spec):
        rec = native_aqueous_from_binding(binding)
        parts[key] = rec
        if rec.get("ok"):
            all_smod.append(rec.get("raw_sMod"))
            all_pmc.append(rec.get("raw_PMc"))
            all_backgrounds.append(rec.get("background"))
            all_params.append((rec.get("parameters") or {}).get("params"))
            if rec.get("code") not in all_models:
                all_models.append(rec.get("code"))
    return dict(partitions=parts, models=all_models,
                codes=[m for m in all_models if m],
                raw_sMod=all_smod[0] if all_smod else None,
                raw_PMc=all_pmc[0] if all_pmc else None,
                background=(all_backgrounds[0] if all_backgrounds else None),
                params=(all_params[0] if all_params else None),
                consistent=(len(all_models) <= 1
                            and len({repr(x) for x in all_smod}) <= 1
                            and all(_same_native_vector(all_pmc[0], x)
                                    for x in all_pmc[1:])
                            and len({repr(x) for x in all_backgrounds}) <= 1),
                read_ok=bool(parts) and all(p.get("ok") for p in parts.values()))


def _bound_gems_license(source_id, database_path, version, sha256):
    """Bind license text only to the exact source signature that was confirmed."""
    evidence = "var/development/GEM-R1/third-party/rkt/env/info/licenses/LICENSE"
    if (source_id == "gems:supcrtbl" and Path(database_path).name == "supcrtbl.json"
            and str(version) == "2.13.0"
            and sha256 == "d74e179fdff9b193e9622deb2f17117cb7af4f13ba91a467e24dc5d8adbb8d78"):
        return dict(
            status="bound_author_confirmed",
            license=("Reaktoro MIT 2.13.0 (engine and embedded SUPCRTBL database; "
                     "existing Reaktoro 2.13.0 MIT license record, author-confirmed 2026-12-19)"),
            license_components=[
                {"component": "Reaktoro 2.13.0", "license": "MIT", "evidence": evidence},
                {"component": "SUPCRTBL embedded database",
                 "license": ("MIT under existing Reaktoro 2.13.0 license record "
                             "(author-confirmed 2026-12-19)"), "evidence": evidence},
            ])
    return dict(
        status="unbound_no_local_license_evidence",
        license=("No license evidence is bound to this exact source id/version/sha256; "
                 "distinguish engine license, embedded data source and local-use decision."),
        license_components=[
            {"component": "GEMS3K engine", "license": "see native distribution license",
             "evidence": None, "status": "unverified"},
            {"component": f"thermodynamic data {source_id} {version} {sha256}",
             "license": "unverified", "evidence": None,
             "status": "no_bound_license_record"},
        ])


def _gems_source_from_table(table, binding=None, *, model=None, source_ref=None, resolved=None):
    if not isinstance(table, dict):
        return None
    database = str(table.get("database") or "databases/reaktoro/unknown")
    database_path = database.replace("\\", "/")
    stem = Path(database_path).stem
    model = model if isinstance(model, dict) else {}
    generic = bool(resolved or model.get("source_id") or model.get("generic_ct")
                   or model.get("generic_grid") or model.get("source_capabilities"))
    species = table.get("species") or []
    solids = [r for r in species if r.get("state") == "Solid"]
    aq = [r for r in species if r.get("state") == "Aqueous"]
    gas = []
    models = []
    duplicate_solutions = []
    if binding and isinstance(binding, dict):
        try:
            sysrec = binding.get("system") or {}
            models = list(sysrec.get("models") or [])
            duplicate_solutions = list(sysrec.get("duplicate_solutions") or [])
            gas = [p for p in (sysrec.get("phases") or [])
                   if p not in ("water",) and p not in {r.get("key") for r in solids}
                   and p not in {r.get("label") for r in solids}]
        except (AttributeError, TypeError):
            pass
    elements = sorted((table.get("kg_mol") or {}).keys())
    valence = dict(table.get("valence") or {})
    issues = []
    if duplicate_solutions:
        issues.append(dict(kind="duplicate_standard_state", level="warning",
                           message=f"原生体系存在重复标准态 {len(duplicate_solutions)} 组",
                           items=duplicate_solutions[:50]))
    duplicate_keys = sorted(
        k for k in {r.get("key") for r in species}
        if sum(1 for r in species if r.get("key") == k) > 1)
    if duplicate_keys:
        issues.append(dict(kind="duplicate_standard_state", level="warning",
                           message=f"导出表存在重复物种/端元 {len(duplicate_keys)} 个",
                           items=duplicate_keys[:50]))
    if isinstance(resolved, dict):
        source_id = str(resolved.get("source_id") or ("gems:" + stem))
        source_name = str(resolved.get("source_name") or database_path)
        source_role = resolved.get("source_role")
        branch = resolved.get("branch")
        fingerprint = resolved.get("fingerprint") or resolved.get("sha256")
        template_sha = resolved.get("sha256")
        record_path = resolved.get("path") or database_path
        caps = deepcopy(resolved.get("capabilities"))
        resolution_error = resolved.get("registration_error")
        exists = Path(record_path).is_file()
    elif generic:
        source_id = str(model.get("source_id") or ("gems:" + stem))
        source_name = str(model.get("source_name") or database_path)
        ref = source_ref if isinstance(source_ref, dict) else {}
        record_path = str(ref.get("path") or database_path)
        template_sha = ref.get("sha256") or model.get("source_fingerprint") or table.get("sha256")
        fingerprint = model.get("source_fingerprint") or template_sha
        branch = model.get("source_branch")
        caps = model.get("source_capabilities")
        if isinstance(caps, dict) and caps:
            caps = deepcopy(caps)
        else:
            from . import gem_source_registry as _registry
            try:
                caps = _registry.template_capabilities(
                    table, path=Path(record_path)) if Path(record_path).is_file() else None
            except (OSError, ValueError):
                caps = None
            if caps is None:
                caps = {"schema": "frreact.source-capabilities/1",
                        "source_role": "unregistered_template",
                        "capabilities": {"browse_catalog": True, "native_readback": False,
                                         "closed_cell": {"supported": False,
                                                         "reason": "来源未登记闭合单格能力"},
                                         "ct_projection": {"supported": False,
                                                           "reason": "来源能力未登记或无效",
                                                           "temperature_window_C": None,
                                                           "pressure_window_Pa": None}},
                        "limits_scope": "none_global_per_compiler"}
        source_role = caps.get("source_role") if isinstance(caps, dict) else None
        resolution_error = None
        exists = Path(record_path).is_file()
    else:
        source_id = "gems:" + stem
        source_name = database_path
        source_role = None
        branch = None
        fingerprint = None
        template_sha = None
        record_path = database_path
        caps = None
        resolution_error = None
        exists = True
    version = str(table.get("version") or "")
    source_sha = table.get("sha256")
    lic = _bound_gems_license(source_id, database_path, version, source_sha)
    native_aq = native_aqueous_from_binding(binding) if isinstance(binding, dict) else {}
    native_gas = native_gas_from_binding(binding) if isinstance(binding, dict) else {}
    native_model = ("GEMS3K native IPM sMod " + "/".join(models) if models else None)
    aq_models = []
    if native_aq.get("ok"):
        aq_models.append(dict(code=native_aq["code"], name=native_aq["name"],
                              family=native_aq["family"], key=native_aq["key"],
                              native_name=native_aq.get("native_name"),
                              raw_sMod=native_aq.get("raw_sMod"),
                              raw_PMc=native_aq.get("raw_PMc"),
                              raw_LsMod=native_aq.get("raw_LsMod"),
                              background=native_aq.get("background"),
                              parameters=native_aq.get("parameters"),
                              warnings=native_aq.get("warnings") or [],
                              native=True, supported=True,
                              note="从原生 IPM sMod/PMc 读回"))
    else:
        aq_models.append({"code": "D", **{k: v for k, v in AQUEOS["D"].items() if k != "code"},
                          "native_models": models, "native": False, "supported": False,
                          "note": "尚无原生绑定可读回；界面默认不是可用模型声明"})
    from . import gem_source_registry as registry
    if caps is None:
        if source_id == registry.SUPCRTBL_ID:
            caps = registry.supcrtbl_capabilities(table)
        else:
            caps = {"schema": registry.SCHEMA, "source_role": "unregistered_gems_table",
                    "capabilities": {
                        "browse_catalog": True, "native_readback": True,
                        "closed_cell": {"supported": False,
                                        "reason": "该导出表未登记闭合单格配方编译能力"},
                        "ct_projection": {"supported": False,
                                          "reason": "该导出表未登记标准态生成器/CT 投影编译能力"},
                    }, "limits_scope": "none"}
    if resolution_error:
        issues.append(dict(kind="invalid_capability_registration", level="error",
                           scope="data_source", message=resolution_error,
                           items=[source_id, Path(record_path).name]))
    if (generic or resolved is not None) and not exists:
        issues.append(dict(kind="missing_source_file", level="error", scope="data_source",
                           message="已登记的热力学源模板文件缺失",
                           items=[source_id, record_path]))
    record = dict(
        id=source_id,
        source_kind="projection_table",
        source_role=(caps.get("source_role") if isinstance(caps, dict) else source_role),
        branch=branch,
        engine="GEMS3K",
        name=source_name,
        title=Path(record_path).name,
        version=version,
        capabilities=caps,
        license=lic["license"],
        license_status=lic["status"],
        license_components=lic["license_components"],
        path=record_path,
        sha256=(template_sha if (generic or resolved is not None) else source_sha),
        exists=exists,
        embedded_sha256=source_sha,
        sublibraries=([record_path] if (generic or resolved is not None) else [database_path]),
        sublibrary_summary=[dict(id=record_path, label=Path(record_path).name,
                                 count=len(species))],
        phase_classes=[
            {"id": "aqueous", "label": "水相物种", "count": len(aq)},
            {"id": "solid", "label": "固相端元", "count": len(solids)},
            {"id": "gas", "label": "气相", "count": len(gas)},
        ],
        elements=elements,
        valence=valence,
        aqueous_species=[r.get("key") for r in aq],
        minerals=[r.get("key") for r in solids],
        gas_phases=gas,
        exported_species=species,
        models=models,
        duplicate_solutions=duplicate_solutions,
        aqueous_models=aq_models,
        default_aqueous_code=(native_aq.get("code") if native_aq.get("ok") else None),
        default_aqueous_model=native_model,
        default_aqueous_background=native_aq.get("background"),
        default_raw_sMod=native_aq.get("raw_sMod"),
        default_raw_PMc=native_aq.get("raw_PMc"),
        default_aqueous_native_name=native_aq.get("native_name"),
        default_aqueous_parameters=native_aq.get("parameters"),
        native_aqueous_readback=native_aq,
        default_gas_code=(native_gas.get("code") if native_gas.get("ok") else None),
        native_gas_readback=native_gas if native_gas else None,
        temperature_dependence=dict(
            T_K=table.get("T_K"),
            P_Pa=table.get("P_Pa"),
            denW=table.get("denW"),
            epsW=table.get("epsW"),
            database=database_path,
        ),
        gas_eos_parameters={"gas_phase_count": len(gas),
                            "native_readback": (native_gas if native_gas.get("ok") else None),
                            "note": "原生体系 ccPH 气相/流体相计数与 IPM 读回"},
        issues=issues,
    )
    if generic or resolved is not None:
        record["fingerprint"] = fingerprint
        registration = (resolved.get("registration") if isinstance(resolved, dict) else None) \
            if isinstance(resolved, dict) else None
        if registration:
            record["registration"] = deepcopy(registration)
    return record


def list_data_sources(spec=None, root=None, catalog_path=None):
    """Build the source inventory from actual files and any supplied spec."""
    sources = []
    entries, root = _registry_and_assets(root)
    for meta, path in entries:
        if path and Path(path).is_file():
            source = _parse_phreeqc_source(path, meta)
            if source:
                sources.append(source)
    # GEMS source: from supplied spec when available, else the real catalog.
    tables = []
    if isinstance(spec, dict) and isinstance(spec.get("gem_ct"), dict):
        plan = spec["gem_ct"]
        if isinstance(plan.get("table"), dict):
            first_binding = None
            if isinstance(spec.get("gem_system"), dict):
                first_binding = spec["gem_system"]
            elif isinstance(plan.get("systems"), dict) and plan["systems"]:
                first_binding = next(iter(plan["systems"].values())).get("binding")
            tables.append((plan["table"], first_binding,
                           dict(model=plan.get("model") or {},
                                source_ref=(plan.get("inputs") or {}).get("source"))))
    if not tables:
        cat = Path(catalog_path) if catalog_path else root / "var/catalog/frreact_catalog.sqlite"
        if cat.is_file():
            try:
                con = sqlite3.connect(f"file:{cat}?mode=ro", uri=True)
                rows = con.execute("select spec_json from model_revisions").fetchall()
                con.close()
                seen = set()
                for (sj,) in rows:
                    try:
                        s = json.loads(sj)
                    except (TypeError, ValueError):
                        continue
                    if s.get("chemistry_engine") == "GEMS3K":
                        t = (s.get("gem_ct") or {}).get("table")
                        if isinstance(t, dict):
                            sig = (t.get("database"), t.get("sha256"), t.get("version"))
                            if sig not in seen:
                                seen.add(sig)
                                b = s.get("gem_system")
                                if not b and (s.get("gem_ct") or {}).get("systems"):
                                    b = next(iter(s["gem_ct"]["systems"].values())).get("binding")
                                tables.append((t, b, dict(
                                    model=(s.get("gem_ct") or {}).get("model") or {},
                                    source_ref=((s.get("gem_ct") or {}).get("inputs") or {}).get("source"))))
            except (sqlite3.Error, OSError):
                pass
    def add_source(src, identity=None):
        if not src:
            return
        if identity is None:
            identity = (src.get("id"), src.get("branch"), src.get("fingerprint"),
                        src.get("path"), src.get("sha256"))
        existing = {(x.get("id"), x.get("branch"), x.get("fingerprint"),
                     x.get("path"), x.get("sha256")) for x in sources}
        if identity not in existing:
            sources.append(src)
    for table, binding, meta in tables:
        src = _gems_source_from_table(table, binding, **meta)
        add_source(src)
    # Enumerate actual registered templates (including digest-bound sidecars)
    # without hardcoding table-300.json or a single database.
    from .gem_source_registry import discover_templates, SUPCRTBL_ID
    for row in discover_templates():
        # Decisions and Qt bind a database by id. A template is chosen separately
        # by path/digest in the native designer. Never shadow the bound phase set
        # with another export of the same database (e.g. a different redox basis).
        if row["source_id"] == SUPCRTBL_ID and any(x["id"] == SUPCRTBL_ID for x in sources):
            continue
        src = _gems_source_from_table(row["table"], None, resolved=row)
        add_source(src)
    # MINES raw directories are registered read-only with branch-specific identity.
    from .gem_source_registry import list_mines_sources
    for src in list_mines_sources(root):
        add_source(src)
    return sources


def get_data_source(source_id, spec=None, root=None, catalog_path=None):
    for source in list_data_sources(spec=spec, root=root, catalog_path=catalog_path):
        if source["id"] == source_id or source.get("name") == source_id:
            return source
    return None


def _gems_source_for_spec(spec, root=None, catalog_path=None):
    if not isinstance(spec, dict):
        return None
    if isinstance(spec.get("gem_ct"), dict) and isinstance(spec["gem_ct"].get("table"), dict):
        binding = spec.get("gem_system")
        if not binding and isinstance(spec["gem_ct"].get("systems"), dict) and spec["gem_ct"]["systems"]:
            binding = next(iter(spec["gem_ct"]["systems"].values())).get("binding")
        plan = spec["gem_ct"]
        return _gems_source_from_table(
            plan["table"], binding, model=plan.get("model") or {},
            source_ref=(plan.get("inputs") or {}).get("source"))
    return None


def default_decisions(spec):
    """Derive decision metadata without mutating an old revision."""
    engine = spec.get("chemistry_engine") or ("GEMS3K" if "gem_ct" in spec else "PhreeqcRM")
    existing = spec.get("modeling_decisions") if isinstance(spec.get("modeling_decisions"), dict) else {}
    out = dict(schema=DECISIONS_SCHEMA, engine=engine)
    source = None
    preferred_source = existing.get("data_source_id")
    preferred_missing = False
    if preferred_source and existing.get("engine") in (None, engine):
        candidate = get_data_source(preferred_source, spec=spec)
        if candidate is not None:
            source = candidate
        else:
            # An explicitly saved source that is now absent must block rather
            # than silently switching to another database.
            preferred_missing = True
            saved = existing.get("data_source") if isinstance(existing.get("data_source"), dict) else {}
            source = deepcopy(saved) if saved.get("id") == preferred_source else {
                "id": preferred_source, "name": preferred_source, "title": preferred_source,
                "version": "", "license": "unverified", "license_status": None,
                "license_components": [], "sha256": None, "engine": engine,
                "path": None, "sublibraries": [], "phase_classes": [], "elements": [],
                "valence": {}, "aqueous_species": [], "minerals": [], "capabilities": None,
            }
            source = dict(source, exists=False, issues=list(source.get("issues") or []) + [dict(
                kind="missing_source", level="error", scope="data_source",
                message="已保存的数据源文件或登记缺失；不能静默切换到其他数据库",
                items=[preferred_source])])
    if source is None and engine == "GEMS3K":
        source = _gems_source_for_spec(spec)
        if source is None:
            # Catalog fallback for old GEMS revisions without a CT table:
            # only a source whose registered compiler supports CT projection.
            from .gem_source_registry import supports
            for candidate in list_data_sources():
                if candidate["engine"] == "GEMS3K" and supports(candidate, "ct_projection"):
                    source = candidate
                    break
    elif source is None:
        database_id = spec.get("database_id") or ""
        for candidate in list_data_sources(spec=spec):
            if candidate["engine"] == "PhreeqcRM" and (
                    not database_id or candidate.get("database_id") == database_id or
                    Path(candidate.get("path", "")).stem == database_id):
                source = candidate
                break
        if source is None:
            phreeqc = [x for x in list_data_sources(spec=spec) if x["engine"] == "PhreeqcRM"]
            source = phreeqc[0] if phreeqc else None
    if source is None:
        out.update(data_source_id=None, data_source=None, sublibraries=[], phase_classes=[],
                   elements=[], valence={}, aqueous_dc=[], endmembers=[],
                   aqueous_model={"code": get_acode(existing or spec)},
                   gas={"enabled": False, "eos": "-"},
                   invalidated_native=list(existing.get("invalidated_native") or []),
                   native_valid=bool(existing.get("native_valid",
                                                   not existing.get("invalidated_native"))),
                   workspace=deepcopy(existing.get("workspace") or {}))
        return out
    if "database_id" in source:
        out["data_source_id"] = source["id"]
    else:
        out["data_source_id"] = source["id"]
    out["data_source"] = {
        "id": source["id"], "name": source["name"], "title": source["title"],
        "version": source["version"], "license": source["license"],
        "license_status": source.get("license_status"),
        "sha256": source["sha256"], "engine": source["engine"],
        "path": source["path"],
        "license_components": source.get("license_components"),
        "source_kind": source.get("source_kind"),
        "source_role": source.get("source_role"),
        "branch": source.get("branch"),
        "fingerprint": source.get("fingerprint"),
        "capabilities": deepcopy(source.get("capabilities")),
    }
    out["sublibraries_available"] = list(source.get("sublibraries") or [])
    out["phase_classes_available"] = [c["id"] for c in source.get("phase_classes", [])]
    out["sublibraries"] = list(existing["sublibraries"]) if "sublibraries" in existing else list(out["sublibraries_available"])
    phase_classes = list(out["phase_classes_available"])
    out["phase_classes"] = list(existing["phase_classes"]) if "phase_classes" in existing else phase_classes
    out["elements_available"] = list(source.get("elements") or [])
    if engine == "GEMS3K" and isinstance(spec.get("gem_ct"), dict):
        comps = (spec["gem_ct"].get("model") or {}).get("components") or []
        default_elements = [c for c in comps if c != "water_tracer"]
        if not default_elements:
            default_elements = out["elements_available"]
    else:
        default_elements = out["elements_available"]
    out["elements"] = list(existing["elements"]) if "elements" in existing else default_elements
    out["valence_available"] = dict(source.get("valence") or {})
    out["valence"] = dict(existing["valence"]) if "valence" in existing else dict(out["valence_available"])
    out["aqueous_dc_available"] = list(source.get("aqueous_species") or [])
    out["endmembers_available"] = list(source.get("minerals") or [])
    # An empty explicit list means "all actual records selected", avoiding
    # copying thousands of names into legacy metadata.
    out["aqueous_dc"] = list(existing["aqueous_dc"]) if "aqueous_dc" in existing else list(out["aqueous_dc_available"])
    out["endmembers"] = list(existing["endmembers"]) if "endmembers" in existing else list(out["endmembers_available"])
    selection_modes = {}
    for key in ("sublibraries", "phase_classes", "elements", "valence",
                "aqueous_dc", "endmembers"):
        if key in existing:
            selection_modes[key] = "explicit_empty" if existing[key] in ([], {}) else "explicit"
        else:
            selection_modes[key] = existing.get("selection_modes", {}).get(key, "inherit")
    out["selection_modes"] = selection_modes
    if engine == "GEMS3K":
        native_aq = native_aqueous_summary(spec)
        native_models = sorted({str(x) for p in native_aq.get("partitions", {}).values()
                                for x in (p.get("raw_sMod") or [])[:1]})
        native_model_text = ("GEMS3K native IPM sMod " + "/".join(native_models)
                             if native_aq.get("read_ok") else None)
        existing_am = existing.get("aqueous_model")
        saved_am = existing_am if isinstance(existing_am, dict) else {}
        raw_saved_code = None
        if isinstance(existing_am, dict):
            raw_saved_code = (existing_am.get("requested_code") or existing_am.get("code"))
            if raw_saved_code is not None:
                raw_saved_code = str(raw_saved_code)
        if raw_saved_code:
            requested_code = (_normalise_code(raw_saved_code, AQUEOS, _AQ_ALIASES, None)
                              or raw_saved_code)
            requested_from = "saved_decision"
        elif existing_am is None and source.get("default_aqueous_code"):
            requested_code = source.get("default_aqueous_code")
            requested_from = "native_inherited"
        else:
            requested_code = get_acode(existing or spec)
            requested_from = "saved_decision"
        req_desc = (dict(AQUEOS[requested_code]) if requested_code in AQUEOS else {
            "code": requested_code, "name": str(requested_code), "family": "unknown",
            "key": "GEMS3K/native/" + str(requested_code), "guidance_max_I": None,
            "supported": False, "note": "未登记的水相活度模型代码，禁止静默替换"})
        saved_params = None
        if isinstance(saved_am.get("params"), (list, tuple)):
            saved_params = list(saved_am["params"])
        elif isinstance(saved_am.get("parameters"), dict) and isinstance(
                saved_am["parameters"].get("params"), (list, tuple)):
            saved_params = list(saved_am["parameters"]["params"])
        elif isinstance(saved_am.get("parameters"), (list, tuple)):
            saved_params = list(saved_am["parameters"])
        requested_params = list(saved_params) if saved_params is not None else list(
            req_desc.get("default_params") or [])
        saved_background = saved_am.get("background") if isinstance(
            saved_am.get("background"), str) else None
        saved_mode = saved_am.get("mode") if isinstance(saved_am.get("mode"), str) else "SIA"
        param_warnings = []
        param_error = None
        capability_supported = bool(req_desc.get("supported"))
        requested_background = saved_background
        requested_mode = saved_mode
        if capability_supported:
            try:
                from frreact_core.geochemistry.v250 import gem_models as _gm
                from frreact_core.geochemistry.v250 import gem_decisions as _gd
                requested_params, param_warnings = _gm.validate_aqueous_params(
                    requested_code, requested_params)
                contract = _gd.activity_contract(
                    saved_background, saved_mode, code=requested_code,
                    params=requested_params)
                eff_contract = contract["effective"]
                requested_background = eff_contract["background"]
                requested_mode = eff_contract["mode"]
            except Exception as exc:  # missing parameter/unsupported combination is explicit
                param_error = str(exc)
                capability_supported = False
        else:
            param_error = req_desc.get("note") or "水相模型无原生生成能力"
        eff = None
        if native_aq.get("read_ok"):
            first = next(iter(native_aq["partitions"].values()))
            eff_code = first.get("code")
            eff = dict(
                code=eff_code,
                name=first.get("name") or AQUEOS.get(eff_code, {}).get("name"),
                family=first.get("family") or AQUEOS.get(eff_code, {}).get("family"),
                key=first.get("key") or AQUEOS.get(eff_code, {}).get("key"),
                native_name=first.get("native_name"),
                native_model=native_model_text,
                raw_sMod=native_aq.get("raw_sMod"),
                raw_PMc=native_aq.get("raw_PMc"),
                raw_LsMod=first.get("raw_LsMod"),
                background=native_aq.get("background"),
                mode="SIA",
                parameters=first.get("parameters"),
                params=(first.get("parameters") or {}).get("params"),
                warnings=list(first.get("warnings") or []),
                partitions=native_aq.get("partitions"),
                consistent=native_aq.get("consistent"),
                source=dict(
                    id=out.get("data_source_id"), version=source.get("version"),
                    sha256=source.get("sha256"), binding_sha256=(first.get("source") or {}).get("binding_sha256")),
            )
        code_conflict = bool(eff and requested_code != eff.get("code"))
        native_params = (eff or {}).get("params")
        param_conflict = False
        if eff and capability_supported and isinstance(native_params, (list, tuple)):
            try:
                param_conflict = (len(list(requested_params)) != len(list(native_params))
                                  or max(abs(float(a) - float(b)) for a, b in zip(
                                      requested_params, native_params)) > 1e-4)
            except (TypeError, ValueError):
                param_conflict = True
        background_conflict = bool(eff and requested_background is not None
                                   and requested_background != eff.get("background"))
        mode_conflict = bool(eff and requested_mode not in (None, "SIA"))
        conflict = bool(code_conflict or param_conflict or background_conflict or mode_conflict)
        consistent = bool(native_aq.get("consistent"))
        supported_native = bool(eff and capability_supported and consistent
                                and not conflict and not param_error)
        unsupported_reason = None
        if not capability_supported and param_error:
            unsupported_reason = f"{requested_code}/{req_desc.get('name')}: {param_error}"
        elif eff is None:
            unsupported_reason = ("没有可用原生包可读回实际水相模型；不能静默沿用旧模型生成/提交")
        elif conflict:
            detail = []
            if code_conflict:
                detail.append(f"模型请求 {requested_code}/{req_desc.get('name')} vs 实际 {eff.get('code')}/{eff.get('name')}")
            if param_conflict:
                detail.append(f"参数请求 {list(requested_params)} vs 实际 {native_params}")
            if background_conflict:
                detail.append(f"背景请求 {requested_background} vs 实际 {eff.get('background')}")
            if mode_conflict:
                detail.append(f"模式请求 {requested_mode} 非 SIA")
            unsupported_reason = (
                "桌面/旧决策与原生 IPM 不一致（" + "；".join(detail) + f"；实际 sMod {eff.get('raw_sMod')}, "
                f"背景 {eff.get('background')}）；请新建修订并明确选择模型/参数，不要改写旧修订")
        elif not consistent:
            unsupported_reason = "不同原生分区的 sMod/PMc/背景不一致，无法确认单一有效水相模型"
        revision_reason = None
        if conflict:
            revision_reason = (
                f"新建修订并明确选择水相模型/参数（请求 {requested_code}/{req_desc.get('name')} "
                f"vs 实际 {eff.get('code')}/{eff.get('name')}）；不要改写旧修订")
        out["aqueous_model"] = dict(
            code=req_desc["code"], name=req_desc["name"], family=req_desc["family"],
            key=req_desc["key"], guidance_max_I=req_desc["guidance_max_I"],
            note=req_desc["note"], native_model=(eff or {}).get("native_model"),
            native_name=req_desc.get("native_name"),
            expected_sMod=req_desc.get("sMod"),
            requested_code=req_desc["code"], requested_name=req_desc["name"],
            requested_from=requested_from,
            params=list(requested_params), background=requested_background, mode=requested_mode,
            parameter_names=list(req_desc.get("parameter_names") or []),
            editable=list(req_desc.get("editable") or []),
            parameter_warnings=list(param_warnings),
            parameter_error=param_error,
            capability_supported=bool(capability_supported),
            native_verified=bool(eff and not conflict and consistent),
            supported=supported_native,
            effective=eff, conflict=conflict,
            conflict_reason=unsupported_reason,
            unsupported_reason=unsupported_reason,
            revision_entry=(dict(required=True, reason=revision_reason)
                            if conflict else None),
        )
    else:
        aq_code = get_acode(existing or spec)
        aq_desc = aqueous_model_descriptor(aq_code)
        saved_am = existing.get("aqueous_model") if isinstance(existing.get("aqueous_model"), dict) else {}
        params = list(saved_am.get("params") or aq_desc.get("default_params") or [])
        out["aqueous_model"] = dict(
            code=aq_desc["code"], name=aq_desc["name"], family=aq_desc["family"],
            key=aq_desc["key"], guidance_max_I=aq_desc["guidance_max_I"],
            note=aq_desc["note"], native_model=source.get("default_aqueous_model"),
            requested_code=aq_desc["code"], effective=None, conflict=False,
            conflict_reason=None, revision_entry=None,
            params=params, background=saved_am.get("background"), mode=saved_am.get("mode", "SIA"),
            capability_supported=bool(aq_desc.get("supported")),
            parameter_names=list(aq_desc.get("parameter_names") or []),
            editable=list(aq_desc.get("editable") or []),
        )
    gas_cfg = spec.get("gas") if isinstance(spec.get("gas"), dict) else {}
    existing_gas = existing.get("gas") if isinstance(existing.get("gas"), dict) else {}
    gas_enabled = bool(gas_cfg.get("enabled")) if "enabled" in gas_cfg else bool(
        existing_gas.get("enabled"))
    requested = None
    if existing_gas:
        requested = existing_gas.get("eos")
    if requested is None and gas_cfg.get("eos") is not None:
        requested = gas_cfg.get("eos")
    gas_requested_raw = requested
    if isinstance(requested, str):
        requested_norm = (_normalise_code(requested, GAS_EOS, _GAS_ALIASES, None)
                          or requested)
    else:
        requested_norm = requested
    gas_info = gas_eos_available_for(
        gas_enabled, requested_norm, record=(existing_gas if gas_enabled else None))
    gas_desc = gas_info.get("effective")
    legacy_ambiguous = bool(gas_info.get("legacy_ambiguous"))
    gas_supported = bool((not gas_enabled) or (
        gas_desc and gas_desc.get("supported") and not legacy_ambiguous))
    out["gas"] = dict(
        enabled=gas_enabled,
        components=list(gas_cfg.get("components") or []),
        partial_pressure_Pa=dict(gas_cfg.get("partial_pressure_Pa") or {}),
        eos=gas_info["code"],
        eos_descriptor=gas_desc,
        eos_requested=gas_requested_raw if gas_requested_raw is not None else gas_info["requested_code"],
        eos_requested_normalised=requested_norm,
        eos_disabled_reason=gas_info["reason"],
        supported=gas_supported,
        support_reason=(gas_desc.get("note") if gas_desc and not gas_desc.get("supported")
                        else (gas_info.get("legacy_record", {}) or {}).get("message")
                        if legacy_ambiguous else None),
        contract_version=(None if legacy_ambiguous else GAS_EOS_SCHEMA),
        legacy_ambiguous=legacy_ambiguous,
        migration_required=bool(gas_info.get("migration_required")),
        legacy_record=deepcopy(gas_info.get("legacy_record")),
        native_sMod=(gas_desc or {}).get("native_sMod"),
        phase_name=(gas_desc or {}).get("phase_name"),
        requires_dmc=bool((gas_desc or {}).get("requires_dmc")),
        gas_parameters=deepcopy(gas_cfg.get("gas_parameters") or existing_gas.get("gas_parameters")
                                or existing_gas.get("parameters")),
    )
    out["invalidated_native"] = list(existing.get("invalidated_native") or [])
    out["native_valid"] = bool(existing.get("native_valid",
                                            not existing.get("invalidated_native")))
    out["workspace"] = deepcopy(existing.get("workspace") or {})
    return out


SELECTION_KEYS = ("sublibraries", "phase_classes", "elements", "valence",
                 "aqueous_dc", "endmembers")


def resolve_selections(decisions):
    """Distinguish inherited defaults, explicit lists and explicit empty lists."""
    out = {}
    modes = decisions.get("selection_modes") if isinstance(decisions.get("selection_modes"), dict) else {}
    for key in SELECTION_KEYS:
        available = decisions.get(key + "_available")
        if isinstance(available, dict):
            available = dict(available)
        else:
            available = list(available or [])
        present = key in decisions and decisions.get(key) is not None
        if present:
            value = deepcopy(decisions.get(key))
            if modes.get(key) == "inherit" and value == available:
                mode = "inherit"
            else:
                mode = "explicit_empty" if not value else "explicit"
        else:
            value = deepcopy(available)
            mode = "inherit"
        if isinstance(available, dict):
            unknown = sorted(set(value) - set(available)) if isinstance(value, dict) else sorted(available)
            missing_from_available = sorted(set(available) - set(value)) if isinstance(value, dict) else []
        else:
            unknown = [x for x in value if x not in available] if isinstance(value, list) else []
            missing_from_available = [x for x in available if x not in value] if isinstance(value, list) else []
        out[key] = dict(mode=mode, value=value, available=available,
                        unknown=unknown, omitted_from_available=missing_from_available,
                        empty=not bool(value),
                        explicit=(mode != "inherit"))
    return out


def resolve_modeling_decisions(spec, decisions=None):
    """Single resolver shared by panel, previews, save/dispatch and queue."""
    base = default_decisions(spec)
    if decisions is None:
        md = base
        inferred_from_presence = False
    else:
        md = deepcopy(decisions)
        inferred_from_presence = "selection_modes" not in md
        for key in ("data_source_id", "data_source", "elements_available",
                    "valence_available", "aqueous_dc_available", "endmembers_available",
                    "sublibraries_available", "phase_classes_available",
                    "engine", "workspace"):
            if key not in md:
                md[key] = deepcopy(base.get(key))
        for key in ("sublibraries", "phase_classes", "elements", "valence",
                    "aqueous_dc", "endmembers"):
            if key not in md:
                md[key] = deepcopy(base.get(key))
        modes = dict(base.get("selection_modes") or {})
        if not inferred_from_presence and isinstance(md.get("selection_modes"), dict):
            modes.update(md["selection_modes"])
        elif inferred_from_presence:
            modes = {}
            for key in SELECTION_KEYS:
                if key in decisions:
                    modes[key] = ("explicit_empty" if not decisions[key] else "explicit")
                else:
                    modes[key] = "inherit"
        md["selection_modes"] = modes
        # Recompute aqueous conflict/effective description if caller varied it.
        store = md.get("aqueous_model") if isinstance(md.get("aqueous_model"), dict) else {}
        requested_code = store.get("requested_code") or store.get("code")
        if requested_code:
            tmp_spec = dict(spec)
            tmp_spec["modeling_decisions"] = dict(md, aqueous_model=dict(store, code=requested_code))
            fresh = default_decisions(tmp_spec)
            fresh_am = fresh["aqueous_model"]
            # If a switch already invalidated the package, fresh native readback is
            # empty; preserve the explicit unsupported/conflict reason and revision
            # entry instead of degrading it to a generic "no package" message.
            if fresh_am.get("effective") is None and store and (
                    store.get("conflict") or store.get("conflict_reason")
                    or store.get("unsupported_reason") or store.get("revision_entry")):
                for key in ("conflict", "conflict_reason", "revision_entry",
                            "unsupported_reason"):
                    if key in store:
                        fresh_am[key] = deepcopy(store.get(key))
                fresh_am["supported"] = False
                fresh_am["effective"] = None
            md["aqueous_model"] = fresh_am
        gas_store = md.get("gas") if isinstance(md.get("gas"), dict) else None
        if gas_store is None:
            md["gas"] = deepcopy(base.get("gas"))
        else:
            tmp_spec = dict(spec)
            tmp_spec["modeling_decisions"] = dict(md, gas=gas_store)
            fresh_gas = default_decisions(tmp_spec)["gas"]
            md["gas"] = fresh_gas
    selections = resolve_selections(md)
    # Make resolved selections explicit in returned effective dict while retaining modes.
    eff = deepcopy(md)
    for key in SELECTION_KEYS:
        eff[key] = deepcopy(selections[key]["value"])
    eff["selection_modes"] = {k: selections[k]["mode"] for k in SELECTION_KEYS}
    return dict(decisions=eff, selections=selections,
                source=md.get("data_source"), base=md)


def set_selection(spec, key, value, decisions=None):
    """Persist an explicit (possibly empty) selection and invalidate stale native files."""
    if key not in SELECTION_KEYS:
        raise ValueError("未知选择项 " + str(key))
    md = decisions or default_decisions(spec)
    modes = dict(md.get("selection_modes") or {})
    changed = deepcopy(md.get(key)) != deepcopy(value) or modes.get(key) == "inherit"
    draft = deepcopy(spec)
    new_md = deepcopy(md)
    new_md[key] = deepcopy(value)
    new_md.setdefault("selection_modes", {})[key] = (
        "explicit_empty" if not value else "explicit")
    draft["modeling_decisions"] = new_md
    if not changed:
        return draft, {"changed": False, "invalidated": None}
    out, record = invalidate_native_packages(
        draft, "selection_changed", {"key": key,
                                    "mode": new_md["selection_modes"][key],
                                    "count": len(value) if hasattr(value, "__len__") else None})
    return out, {"changed": True, "invalidated": record, "key": key,
                 "mode": new_md["selection_modes"][key]}


def compile_modeling_decisions(spec, decisions=None):
    """Input compiler gate: returns resolved decisions or refuses with explicit errors."""
    checked = check_modeling_issues(spec, decisions=decisions)
    if not checked.get("ok") or not checked.get("dispatchable"):
        messages = [x.get("message") for x in checked.get("errors") or []]
        raise ValueError("建模决策不可生成/提交: " + "; ".join(messages[:6]))
    return checked["effective"]


# ---------------------------------------------------------------------------
# Exported phase table and readback audit
# ---------------------------------------------------------------------------

def _binding_point(spec, binding):
    """Locate a binding inside stage point packages (template or group system)."""
    if not isinstance(spec, dict) or not isinstance(binding, dict):
        return None, None, None, None
    plan = spec.get("gem_ct")
    if not isinstance(plan, dict):
        return None, None, None, None
    entry = binding.get("entry")
    sha = binding.get("sha256")
    for pkey, point in (plan.get("points") or {}).items():
        if not isinstance(point, dict):
            continue
        b = ((point.get("template") or {}).get("binding") or {})
        if (entry and b.get("entry") == entry) or (sha and b.get("sha256") == sha):
            return pkey, point, "template", None
        for group, rec in (point.get("systems") or {}).items():
            b = ((rec or {}).get("binding") or {})
            if (entry and b.get("entry") == entry) or (sha and b.get("sha256") == sha):
                return pkey, point, "system", group
    return None, None, None, None


def _binding_table(spec, key=None, binding=None):
    """Use the table matching a stage point package, never the initial table."""
    if not isinstance(spec, dict):
        return None
    plan = spec.get("gem_ct")
    if not isinstance(plan, dict):
        return None
    table = plan.get("table")
    if key and str(key).startswith("point:"):
        parts = str(key).split(":", 2)
        if len(parts) == 3:
            point = (plan.get("points") or {}).get(parts[1])
            if isinstance(point, dict) and isinstance(point.get("table"), dict):
                return point["table"]
    _, point, _, _ = _binding_point(spec, binding)
    if isinstance(point, dict) and isinstance(point.get("table"), dict):
        return point["table"]
    return table


def _binding_group_permissions(spec, binding):
    if not isinstance(spec, dict):
        return None
    plan = spec.get("gem_ct")
    if not isinstance(plan, dict):
        return None
    sha = binding.get("sha256") if isinstance(binding, dict) else None
    entry = binding.get("entry") if isinstance(binding, dict) else None
    systems = plan.get("systems") or {}
    for group, rec in systems.items():
        b = (rec or {}).get("binding") or {}
        if (entry and b.get("entry") == entry) or (sha and b.get("sha256") == sha):
            perms = plan.get("permissions", {}).get(group)
            if perms is not None:
                return group, list(perms)
    _, point, kind, pgroup = _binding_point(spec, binding)
    if isinstance(point, dict) and kind == "system":
        perms = (point.get("permissions") or {}).get(pgroup)
        if perms is None:
            perms = (plan.get("permissions") or {}).get(pgroup)
        if perms is not None:
            return pgroup, list(perms)
    if isinstance(spec.get("gem_system"), dict) and spec["gem_system"].get("entry") == entry:
        return "template", None
    return None, None


def phase_table_audit(spec=None, binding=None, table=None):
    """Read DCH/IPM/DBR bytes once and audit the exported phase table."""
    from frreact_core.geochemistry.v250.gem_system import parse, verified, fingerprint
    from frreact_core.geochemistry.v250 import gem_system as gs

    if binding is None and isinstance(spec, dict):
        plan = spec.get("gem_ct") or {}
        binding = spec.get("gem_system")
        if not binding and isinstance(plan.get("systems"), dict) and plan["systems"]:
            binding = next(iter(plan["systems"].values())).get("binding")
    if table is None and isinstance(spec, dict):
        table = (spec.get("gem_ct") or {}).get("table")
    if not isinstance(binding, dict):
        return dict(ok=False, readable=False, issues=[
            {"kind": "missing_species", "level": "error", "message": "缺少 GEMS3K 原生绑定"}] )
    issues = []
    result = dict(ok=False, readable=False, binding_sha256=binding.get("sha256"),
                  entry=binding.get("entry"), source=binding.get("source"),
                  mode=binding.get("mode"), system=None, phases=[], species=[],
                  duplicate_solutions=[], issues=issues)
    try:
        system, payload = verified(binding)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        issues.append({"kind": "incompatible_record", "level": "error",
                       "message": "原生包核验失败: " + str(exc)})
        return result
    result["system"] = {
        "components": system["components"], "species": system["species"],
        "phases": system["phases"], "solutions": system["solutions"],
        "models": system["models"], "temperature_C": system["temperature_C"],
        "pressure_Pa": system["pressure_Pa"],
        "duplicate_solutions": system.get("duplicate_solutions", []),
        "files": system["files"], "DHB": system["DHB"], "DK": system["DK"],
        "surface_area": system.get("surface_area"),
    }
    result["duplicate_solutions"] = system.get("duplicate_solutions", [])
    if system.get("duplicate_solutions"):
        issues.append({"kind": "duplicate_standard_state", "level": "warning",
                       "message": "DCH/IPM 检测到重复标准态",
                       "items": system["duplicate_solutions"]})
    try:
        _, dch = parse(payload["dch"], "dch")
        _, ipm = parse(payload["ipm"], "ipm")
        _, dbr = parse(payload["dbr"], "dbr")
        result["readable"] = True
    except (ValueError, TypeError, KeyError) as exc:
        issues.append({"kind": "incompatible_record", "level": "error",
                       "message": "DCH/IPM/DBR 解析失败: " + str(exc)})
        return result
    ic = list(dch.get("ICNL") or [])
    dc = list(dch.get("DCNL") or [])
    ph = list(dch.get("PHNL") or [])
    counts = list(dch.get("nDCinPH") or [])
    n_sol = int(dch.get("nPS") or 0)
    ccph = list(dch.get("ccPH") or [])
    if not (ic and dc and ph) or len(set(ph)) != len(ph) or len(set(ic)) != len(ic):
        issues.append({"kind": "duplicate_standard_state", "level": "warning",
                       "message": "导出相表存在重复相名或空轴"})
    phase_index = [j for j, c in enumerate(counts) for _ in range(int(c))]
    species_per_phase = []
    start = 0
    for i, phase in enumerate(ph):
        count = int(counts[i]) if i < len(counts) else 0
        names = dc[start:start + count]
        start += count
        species_per_phase.append((phase, names))
    # Phase table records in native phase order.
    phases_out = []
    for i, (phase, names) in enumerate(species_per_phase):
        kind = "solution" if i < n_sol else (
            "gas" if i < len(ccph) and ccph[i] in ("g", "f") else "solid")
        phases_out.append(dict(index=i, phase=phase, kind=kind,
                               species=names, count=len(names)))
    result["phases"] = phases_out
    result["species"] = dc
    result["components"] = ic
    result["conditions"] = {"T_K": dch.get("TKval"), "P_Pa": dch.get("Pval")}
    result["models"] = list(ipm.get("sMod") or [])
    # DCH structural invariants matching the production validator.
    if len(phase_index) != len(dc) or sum(int(x) for x in counts) != len(dc):
        issues.append({"kind": "incompatible_record", "level": "error",
                       "message": "相内物种数与 DC 轴不一致"})
    if len(ic) != int(dch.get("nIC") or 0) or len(dc) != int(dch.get("nDC") or 0):
        issues.append({"kind": "incompatible_record", "level": "error",
                       "message": "IC/DC 轴长度与 nIC/nDC 不一致"})
    if any(c in ("g", "f") for c in ccph):
        result["gas_phases"] = [p for p, c in zip(ph, ccph) if c in ("g", "f")]
    group, permitted = _binding_group_permissions(spec, binding)
    result["group"] = group
    result["permitted_phases"] = permitted
    if table:
        result["table_sha256"] = table.get("sha256")
        result["table_database"] = table.get("database")
        rows = table.get("species") or []
        by_label = {}
        for row in rows:
            by_label.setdefault(row.get("label"), row)
            by_label.setdefault(row.get("key"), row)
        if abs(float(table.get("T_K", 0)) - float((dch.get("TKval") or [0])[0])) > 1e-6:
            issues.append({"kind": "incompatible_record", "level": "error",
                           "message": "原生包温度与当前热力学表不一致",
                           "items": [table.get("T_K"), (dch.get("TKval") or [None])[0]]})
        if abs(float(table.get("P_Pa", 0)) - float((dch.get("Pval") or [0])[0])) > 1e-3:
            issues.append({"kind": "incompatible_record", "level": "error",
                           "message": "原生包压力与当前热力学表不一致",
                           "items": [table.get("P_Pa"), (dch.get("Pval") or [None])[0]]})
        # Expected species set for this partition.
        comp_set = set(ic) | {"O"}
        allowed_phases = None
        if permitted is not None:
            allowed_phases = set(permitted)
        else:
            allowed_phases = {p for p in system["phases"] if p != "water"}
        expected = []
        for row in rows:
            atoms = set((row.get("atoms") or {}).keys())
            if not atoms <= comp_set:
                continue
            if row.get("state") == "Aqueous":
                expected.append(row)
            elif (row.get("key") in allowed_phases or row.get("label") in allowed_phases):
                expected.append(row)
        expected_labels = [r.get("label") for r in expected]
        result["expected_species_count"] = len(expected)
        if expected_labels != dc:
            missing = [x for x in expected_labels if x not in dc]
            extra = [x for x in dc if x not in expected_labels]
            if missing:
                issues.append({"kind": "missing_species", "level": "error",
                               "message": "热力学表记录未包含在原生包",
                               "items": missing[:80]})
            if extra:
                issues.append({"kind": "incompatible_record", "level": "warning",
                               "message": "原生包含当前表之外的物种/端元",
                               "items": extra[:80]})
        g0 = dch.get("G0") or []
        v0 = dch.get("V0") or []
        g0_bad, v0_bad = [], []
        for i, label in enumerate(dc):
            row = by_label.get(label)
            if row is None:
                continue
            if i < len(g0) and row.get("G_J_mol") is not None:
                if not math.isclose(g0[i], row["G_J_mol"], rel_tol=1e-10, abs_tol=1e-6):
                    g0_bad.append(label)
            if i < len(v0) and row.get("V_m3_mol") is not None:
                if not math.isclose(v0[i], row["V_m3_mol"], rel_tol=1e-10, abs_tol=1e-15):
                    v0_bad.append(label)
        if g0_bad or v0_bad:
            issues.append({"kind": "missing_species", "level": "error",
                           "message": "原生包标准态能量或体积与表记录不一致",
                           "items": (g0_bad + v0_bad)[:50]})
        result["table_rows_compared"] = len(dc)
        # Per-phase exported rows enriched with table formulas.
        for phase in phases_out:
            detailed = []
            for label in phase["species"]:
                row = by_label.get(label)
                if row:
                    detailed.append(dict(
                        species=label, key=row.get("key"), state=row.get("state"),
                        atoms=row.get("atoms"), charge=row.get("charge"),
                        molar_mass_kg_mol=row.get("mass_kg_mol"),
                        molar_volume_m3_mol=row.get("V_m3_mol"),
                        G_J_mol=row.get("G_J_mol")))
                else:
                    detailed.append(dict(species=label, missing_from_table=True))
            phase["records"] = detailed
    # Mismatch with spec identity/conditions.
    if isinstance(spec, dict) and spec.get("gem_ct"):
        plan = spec["gem_ct"]
        try:
            table_tp_t = float((table or {}).get("T_K", 0)) - 273.15
            table_tp_p = float((table or {}).get("P_Pa", 0))
            gs.check_tp(system, table_tp_t, table_tp_p)
        except ValueError as exc:
            issues.append({"kind": "incompatible_record", "level": "error",
                           "message": str(exc)})
        # identity check when present
        systems = plan.get("systems") or {}
        for key, rec in systems.items():
            if (rec or {}).get("binding", {}).get("entry") == binding.get("entry"):
                ident = (rec or {}).get("identity") or {}
                if ident and ident.get("system_sha256") not in (None, binding.get("sha256")):
                    issues.append({"kind": "incompatible_record", "level": "error",
                                   "message": "记录的原生读回身份与绑定不符"})
                break
    errors = [x for x in issues if x.get("level") == "error"]
    result["ok"] = bool(result["readable"] and not errors)
    return result


def exported_phase_table(spec, binding=None):
    audit = phase_table_audit(spec=spec, binding=binding,
                              table=_binding_table(spec, None, binding))
    return dict(ok=audit["ok"], readable=audit["readable"],
                system=audit.get("system"), phases=audit.get("phases", []),
                components=audit.get("components", []),
                species=audit.get("species", []), issues=audit.get("issues", []))


# ---------------------------------------------------------------------------
# Element dependencies and issue display
# ---------------------------------------------------------------------------

def _table_rows(spec):
    return ((spec.get("gem_ct") or {}).get("table") or {}).get("species") or []


def _atoms_by_mineral(spec):
    out = {}
    for row in _table_rows(spec):
        if row.get("state") == "Solid":
            out[row.get("key")] = row.get("atoms") or {}
            out.setdefault(row.get("label"), row.get("atoms") or {})
    return out


def element_dependencies(spec, element):
    """Identify exactly which feeds, minerals and materials contain *element*."""
    e = str(element)
    feeds = []
    solutions = spec.get("solutions")
    if isinstance(solutions, dict):
        for key, sol in solutions.items():
            comp = (sol or {}).get("composition") or {}
            if e in comp:
                feeds.append(dict(kind="feed_solution", id=key, name=(sol or {}).get("name") or key,
                                  value_mol_kgw=comp.get(e), breaks=True))
    fluid = spec.get("fluid") or {}
    if isinstance(fluid, dict) and isinstance(fluid.get("composition"), dict) and e in fluid["composition"]:
        feeds.append(dict(kind="fluid_initial", id="fluid", name=fluid.get("name") or fluid.get("source") or "fluid",
                          value_mol_kgw=fluid["composition"].get(e), breaks=True))
    stages = []
    for i, stage in enumerate(spec.get("stages") or []):
        if isinstance(stage, dict):
            k = stage.get("fluid")
            comp = ((solutions or {}).get(k) or {}).get("composition") or {}
            if e in comp:
                stages.append(dict(index=i, fluid=k, value_mol_kgw=comp.get(e)))
    # Solid inventory and phase formulas.
    atoms = _atoms_by_mineral(spec)
    class_inv = spec.get("class_inventory_mol") or {}
    minerals = []
    for mineral in spec.get("minerals") or []:
        name = mineral.get("name") if isinstance(mineral, dict) else str(mineral)
        formula = atoms.get(name) or {}
        if not (e in formula):
            continue
        class_amounts = {}
        for label, inv in class_inv.items():
            if isinstance(inv, dict) and inv.get(name):
                class_amounts[str(label)] = inv.get(name)
        minerals.append(dict(
            name=name, stoichiometry=formula.get(e),
            inventory_mol=mineral.get("inventory_mol") if isinstance(mineral, dict) else None,
            permission=(mineral or {}).get("permission") if isinstance(mineral, dict) else None,
            class_inventory_mol=class_amounts,
            breaks=True if float((mineral or {}).get("inventory_mol") or 0) > 0 or class_amounts else False,
            affects_allowed_phase=True))
    materials = []
    phase_rules = {}
    for mineral in minerals:
        phase_rules.setdefault(mineral["name"], True)
    for mat in spec.get("materials") or []:
        label = str((mat or {}).get("label"))
        inv = class_inv.get(label) or {}
        affected = []
        for name in phase_rules:
            amount = inv.get(name) if isinstance(inv, dict) else None
            frac = ((mat or {}).get("solid_mineral_fractions") or {}).get(name)
            rule = ((mat or {}).get("phase_rules") or {}).get(name)
            if (isinstance(amount, (int, float)) and amount > 0) or (isinstance(frac, (int, float)) and frac > 0):
                affected.append(dict(phase=name, class_inventory_mol=amount, solid_fraction=frac,
                                     rule=rule))
            elif rule is not None and (rule.get("dissolve") or rule.get("site") is not None):
                # Phase is permitted in this material even if initial stock is zero.
                pass
        restricted = [p for p in ((mat or {}).get("restricted_precipitation_phases") or [])
                      if p in phase_rules]
        if affected or restricted:
            materials.append(dict(
                label=(mat or {}).get("label"), name=(mat or {}).get("name"),
                material_kind=(mat or {}).get("material_kind"),
                hydraulic_domain=(mat or {}).get("hydraulic_domain"),
                affected_minerals=affected, restricted_precipitation_phases=restricted,
                breaks=bool(affected or restricted)))
    # Aqueous species containing the element in the exported table.
    species = []
    for row in _table_rows(spec):
        if row.get("state") == "Aqueous" and e in (row.get("atoms") or {}):
            species.append(row.get("key"))
    groups = []
    for key, rec in ((spec.get("gem_ct") or {}).get("systems") or {}).items():
        b = (rec or {}).get("binding") or {}
        sysrec = b.get("system") or {}
        if e in (sysrec.get("components") or []):
            groups.append(key)
    removed_breaks = dict(
        feeds=feeds, minerals=[m for m in minerals if m["breaks"] or True],
        materials=materials, stages=stages, groups=groups,
        species_count=len(species), species_sample=species[:30],
        breaks=bool(feeds or minerals or materials or groups))
    return removed_breaks


def element_breaks_for_decision(spec, decisions=None):
    md = decisions or default_decisions(spec)
    selected = set(md.get("elements") or [])
    available = md.get("elements_available") or []
    if md.get("engine") == "GEMS3K":
        comps = ((spec.get("gem_ct") or {}).get("model") or {}).get("components") or []
        base = [c for c in comps if c != "water_tracer"] or list(md.get("elements") or available)
    else:
        base = list(md.get("elements") or available)
    removed = [e for e in base if e not in selected]
    reports = []
    for element in removed:
        dep = element_dependencies(spec, element)
        dep = dict(dep, element=element)
        reports.append(dep)
    return reports


def check_modeling_issues(spec, decisions=None, source=None):
    """Single validation used by panel, preview, save-for-dispatch and queue."""
    resolved = resolve_modeling_decisions(spec, decisions)
    md = resolved["decisions"]
    selections = resolved["selections"]
    if source is None:
        src_id = md.get("data_source_id")
        source = get_data_source(src_id, spec=spec) if src_id else None
    issues = []
    if md.get("engine") not in ("GEMS3K", "PhreeqcRM"):
        issues.append(dict(kind="incompatible_record", level="error", scope="engine",
                           message=f"未知化学引擎: {md.get('engine')!r}；仅支持 GEMS3K / PhreeqcRM",
                           items=[md.get("engine")]))
    if source:
        for issue in source.get("issues") or []:
            issues.append(dict(issue, scope="data_source"))
    # Native invalidation is blocking, not merely a warning.
    if md.get("invalidated_native"):
        last = md["invalidated_native"][-1]
        issues.append(dict(kind="native_invalidated", level="error", scope="native",
                           message="原生包已因数据源/水相模型/选择变化失效，须按新输入重建并读回",
                           items=[last.get("reason")]))
    audited = []
    bindings = native_bindings(spec)
    for key, binding in bindings:
        audit = phase_table_audit(spec=spec, binding=binding,
                                  table=_binding_table(spec, key, binding))
        audited.append(dict(key=key, ok=audit["ok"], readable=audit["readable"],
                            issues=audit["issues"]))
        for issue in audit["issues"]:
            issues.append(dict(issue, scope="native:" + key))
    if md.get("engine") == "GEMS3K":
        table = (spec.get("gem_ct") or {}).get("table") or {}
        rows = table.get("species") or []
        table_solids = {r.get("key") for r in rows if r.get("state") == "Solid"}
        table_aq = {r.get("key") for r in rows if r.get("state") == "Aqueous"}
        model = (spec.get("gem_ct") or {}).get("model") or {}
        from frreact_core.geochemistry.v250 import gem_design as _gd
        if _gd.generic_model(model):
            ds = md.get("data_source") if isinstance(md.get("data_source"), dict) else {}
            if md.get("data_source_id") != model.get("source_id"):
                issues.append(dict(kind="source_mismatch", level="error",
                                   scope="data_source",
                                   message="建模决策来源与通用 CT 原生来源不一致",
                                   items=[md.get("data_source_id"), model.get("source_id")]))
            if ds.get("branch") != model.get("source_branch"):
                issues.append(dict(kind="source_mismatch", level="error",
                                   scope="data_source",
                                   message="建模决策来源分支与原生来源不一致",
                                   items=[ds.get("branch"), model.get("source_branch")]))
            if ds.get("fingerprint") != model.get("source_fingerprint"):
                issues.append(dict(kind="source_mismatch", level="error",
                                   scope="data_source",
                                   message="建模决策来源指纹与原生来源不一致",
                                   items=[ds.get("fingerprint"), model.get("source_fingerprint")]))
            if ds.get("capabilities") != model.get("source_capabilities"):
                issues.append(dict(kind="source_mismatch", level="error",
                                   scope="data_source",
                                   message="建模决策来源能力与原生来源不一致",
                                   items=[ds.get("id"), model.get("source_id")]))
        from .gem_preflight import input_issues
        issues.extend(input_issues(spec))
        # Aqueous model truth vs saved request.
        am = md.get("aqueous_model") or {}
        if am.get("conflict"):
            issues.append(dict(kind="aqueous_model_conflict", level="error",
                               scope="aqueous_model",
                               message=am.get("conflict_reason") or
                               "保存的桌面水相模型与原生 IPM 矛盾",
                               items=[am.get("requested_code"),
                                      (am.get("effective") or {}).get("code")],
                               revision_entry=am.get("revision_entry")))
        elif not am.get("supported") or not isinstance(am.get("effective"), dict):
            issues.append(dict(kind="unsupported_aqueous_model", level="error",
                               scope="aqueous_model",
                               message=am.get("conflict_reason") or am.get("unsupported_reason")
                               or "缺少可用原生水相模型参数/新包；不能静默沿用 H",
                               items=[am.get("requested_code") or am.get("code")]))
        # Gas/EOS contract: fixed CT single-liquid mapping remains explicit;
        # standalone closed-cell gas generation is available for off/I/P/7.
        gas = md.get("gas") if isinstance(md.get("gas"), dict) else (spec.get("gas") or {})
        if gas.get("enabled"):
            if gas.get("legacy_ambiguous"):
                issues.append(dict(kind="legacy_gas_eos_ambiguous", level="error",
                                   scope="gas",
                                   message=(gas.get("support_reason") or
                                            "旧气相 EOS code 来自反向描述表，需显式迁移"),
                                   items=[gas.get("eos"), gas.get("eos_requested")],
                                   legacy_record=deepcopy(gas.get("legacy_record"))))
            elif not (isinstance(gas.get("eos_descriptor"), dict)
                      and gas["eos_descriptor"].get("supported")):
                issues.append(dict(kind="unsupported_gas_eos", level="error",
                                   scope="gas",
                                   message=gas.get("support_reason") or
                                   "气相 EOS 未纳入已核验原生生成路径",
                                   items=[gas.get("eos"), gas.get("eos_requested")]))
            elif (spec.get("gem_ct") is not None
                  or (spec.get("gem_ct") is None and
                      (spec.get("chemistry_engine") or "") == "GEMS3K")):
                issues.append(dict(kind="unsupported_gas_generation", level="error",
                                   scope="gas",
                                   message=("固定 CT 单液相模型必须保持独立气相关闭，不能只改开关；"
                                            "含气单格体系请在独立化学/闭合单格系统定义中求解"),
                                   items=[gas.get("eos") or gas.get("eos_requested")]))
        if source and source.get("license_status") not in (None, "bound_author_confirmed"):
            issues.append(dict(kind="license_unbound", level="error", scope="data_source",
                               message="数据源许可未按源 ID/版本/摘要绑定本地证据",
                               items=[source.get("id"), source.get("version"),
                                      source.get("sha256")]))
        elif source and source.get("license_status") is None:
            issues.append(dict(kind="license_unbound", level="error", scope="data_source",
                               message="数据源缺少许可证据状态",
                               items=[source.get("id")]))
        if source:
            from .gem_source_registry import supports as _supports, capability as _capability
            if not _supports(source, "ct_projection"):
                reason = _capability(source, "ct_projection").get("reason") or "未登记 CT 投影编译能力"
                issues.append(dict(kind="unsupported_ct_source", level="error",
                                   scope="data_source",
                                   message="数据源不支持当前 GEMS3K CT 生成/提交: " + str(reason),
                                   items=[source.get("id"), source.get("branch")]))
            if source.get("source_kind") == "mines_raw" and isinstance(spec.get("solutions"), dict):
                from .gem_source_registry import mines_feed_diagnostics
                for diag in mines_feed_diagnostics(source, spec.get("solutions")):
                    if diag.get("missing_elements"):
                        issues.append(dict(kind="missing_feed_element", level="warning",
                                           scope="data_source.feed:" + str(diag.get("fluid")),
                                           message=diag.get("message") or "供液缺少源元素",
                                           items=diag["missing_elements"],
                                           blocks=diag.get("blocks") or []))
                    if diag.get("redox_pseudo_species"):
                        issues.append(dict(kind="feed_redox_review", level="warning",
                                           scope="data_source.feed:" + str(diag.get("fluid")),
                                           message="；".join(diag.get("warnings") or []),
                                           items=diag["redox_pseudo_species"]))
        # Empty selections are explicit, never silently turned into full lists.
        for key in ("elements", "aqueous_dc", "endmembers", "phase_classes", "sublibraries"):
            if selections[key]["empty"]:
                issues.append(dict(kind="empty_selection", level="error", scope="selection",
                                   message=f"{key} 显式为空；不得用缺省继承替代",
                                   items=[key, selections[key]["mode"]]))
            bad = selections[key]["unknown"]
            if bad:
                issues.append(dict(kind="unknown_selection", level="error", scope="selection",
                                   message=f"{key} 含数据源之外的名称", items=list(bad)[:50]))
        model_phases = list(model.get("phases") or [])
        missing_phases = [p for p in model_phases if p not in table_solids]
        if missing_phases:
            issues.append(dict(kind="missing_species", level="error", scope="model",
                               message="模型端元在热力学表缺失", items=missing_phases))
        selected_end = set(selections["endmembers"]["value"] or [])
        end_gap = [p for p in model_phases if p not in selected_end]
        if end_gap:
            level = "error" if selections["endmembers"]["explicit"] else "warning"
            kind = "native_rebuild_required" if level == "error" else "missing_species"
            issues.append(dict(kind=kind, level=level, scope="selection",
                               message=("已取消端元后原原生包仍含这些相；未实现自动重建，"
                                        "必须拒绝生成/提交并另建新修订/新包"
                                        if level == "error" else "已取消选择或缺失的端元"),
                               items=end_gap))
        selected_dc = set(selections["aqueous_dc"]["value"] or [])
        dc_gap = [s for s in sorted(table_aq) if s not in selected_dc]
        if dc_gap:
            level = "error" if selections["aqueous_dc"]["explicit"] else "warning"
            kind = "native_rebuild_required" if level == "error" else "missing_species"
            issues.append(dict(kind=kind, level=level, scope="selection",
                               message=("已取消水相 DC 后原原生包 DCH 仍含这些物种；"
                                        "未实现自动重建，必须拒绝生成/提交"
                                        if level == "error" else "已取消选择的水相 DC"),
                               items=dc_gap[:50]))
        selected_el = set(selections["elements"]["value"] or [])
        comps = [c for c in (model.get("components") or []) if c != "water_tracer"]
        comp_gap = [c for c in comps if c not in selected_el]
        if comp_gap:
            issues.append(dict(kind="missing_species", level="error", scope="selection",
                               message="模型独立组分不在已选元素中", items=comp_gap))
        if source:
            src_el = set(source.get("elements") or [])
            bad_el = [e for e in selected_el if e not in src_el]
            if bad_el:
                issues.append(dict(kind="incompatible_record", level="error", scope="selection",
                                   message="所选数据源不含元素", items=bad_el))
        for key, binding in bindings:
            a = phase_table_audit(spec=spec, binding=binding,
                                  table=_binding_table(spec, key, binding))
            if gas.get("enabled") and a.get("gas_phases") is None:
                issues.append(dict(kind="missing_species", level="error", scope="native:" + key,
                                   message="已启用独立气相但该原生分区无气相记录",
                                   items=[]))
            if a.get("gas_phases") and not gas.get("enabled"):
                issues.append(dict(kind="incompatible_record", level="error", scope="native:" + key,
                                   message="固定 CT 单液相模型不允许自由气相",
                                   items=a.get("gas_phases")))
        for dep in element_breaks_for_decision(spec, md):
            if dep.get("feeds") or dep.get("minerals") or dep.get("materials"):
                issues.append(dict(
                    kind="missing_species", level="error", scope="selection",
                    message=f"取消元素 {dep['element']} 会破坏供液/矿物/材料",
                    items=[x.get("id") or x.get("name") for x in dep.get("feeds", [])][:10]
                    + [m.get("name") for m in dep.get("minerals", [])][:10]
                    + [f"材料{m.get('label')}" for m in dep.get("materials", [])][:10],
                    detail=dep))
    # Material phase-rule consistency and duplicates.
    minerals = {m.get("name") for m in spec.get("minerals") or [] if isinstance(m, dict)}
    for mat in spec.get("materials") or []:
        rules = (mat or {}).get("phase_rules") or {}
        if rules and minerals and set(rules) != minerals:
            issues.append(dict(kind="missing_species", level="warning", scope="material",
                               message=f"材料 {mat.get('label')} 相规则清单与端元清单不一致",
                               items=sorted(set(rules) ^ minerals)[:50]))
        for p in (mat or {}).get("restricted_precipitation_phases") or []:
            rule = rules.get(p) if isinstance(rules, dict) else None
            if rule and (not rule.get("site") or not rule.get("volume")
                         or mat.get("hydraulic_domain") != "可达"):
                issues.append(dict(kind="incompatible_record", level="warning", scope="material",
                                   message=f"材料 {mat.get('label')} 限域沉淀 {p} 需要可达、位置和孔容",
                                   items=[p]))
    grouped = {"incompatible_record": [], "duplicate_standard_state": [], "missing_species": []}
    for issue in issues:
        grouped.setdefault(issue.get("kind", "incompatible_record"), []).append(issue)
    errors = [i for i in issues if i.get("level") == "error"]
    ok = not errors
    return dict(ok=ok, dispatchable=ok, issues=issues, grouped=grouped, errors=errors,
                audited_native=audited, effective=md, selections=selections,
                blocking=errors, revision_entry=((md.get("aqueous_model") or {}).get("revision_entry")))


# ---------------------------------------------------------------------------
# Invalidation on data-source / aqueous-model change
# ---------------------------------------------------------------------------

def native_bindings(spec):
    """Return all binding-bearing native packages, including stage point packages.

    Feed solution DBRs have no *.lst binding path and are reported separately by
    ``native_feed_fingerprints`` so legacy seven-package counts stay stable.
    """
    out = []
    if isinstance(spec.get("gem_system"), dict):
        out.append(("template", spec["gem_system"]))
    if isinstance(spec.get("external_native"), list):
        for i, rec in enumerate(spec["external_native"]):
            if isinstance(rec, dict) and isinstance(rec.get("binding"), dict):
                out.append((f"external:{rec.get('key', i)}", rec["binding"]))
    plan = spec.get("gem_ct") or {}
    for key, rec in (plan.get("systems") or {}).items():
        binding = (rec or {}).get("binding")
        if isinstance(binding, dict):
            out.append((key, binding))
    for point_key, point in sorted((plan.get("points") or {}).items()):
        if not isinstance(point, dict):
            continue
        template = (point.get("template") or {}).get("binding")
        if isinstance(template, dict):
            out.append((f"point:{point_key}:template", template))
        for group, rec in (point.get("systems") or {}).items():
            binding = (rec or {}).get("binding")
            if isinstance(binding, dict):
                out.append((f"point:{point_key}:system:{group}", binding))
    return out


def _binding_category(key):
    if key == "template":
        return "template"
    if str(key).startswith("external:"):
        return "external"
    if str(key).startswith("point:"):
        return ("point_template" if str(key).endswith(":template")
                else "point_system")
    return "system"


def _canonical_sha(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode()).hexdigest()


def native_feed_fingerprints(spec):
    """Fingerprint feed solution DBR packages (no *.lst binding path)."""
    plan = spec.get("gem_ct") or {}
    records = []

    def one(scope, fluid, water):
        if not isinstance(water, dict):
            return
        native = water.get("native")
        native_ok = isinstance(native, dict)
        records.append(dict(
            key=(f"feed:{fluid}" if scope == "main"
                 else f"point:{scope}:feed:{fluid}"),
            scope=scope, fluid=fluid,
            system_sha256=water.get("system"),
            native_sha256=_canonical_sha(native) if native_ok else None,
            available=bool(native_ok),
            temperature_K=(native.get("TK") if native_ok else None),
            pressure_Pa=(native.get("P") if native_ok else None),
            pH=water.get("pH"),
            density_kg_m3=water.get("density_kg_m3"),
            inventory=deepcopy(water.get("inventory") or {}),
            native_invalidated=bool(water.get("native_invalidated"))))

    for fluid, water in (plan.get("waters") or {}).items():
        one("main", fluid, water)
    for point_key, point in sorted((plan.get("points") or {}).items()):
        if isinstance(point, dict):
            for fluid, water in (point.get("waters") or {}).items():
                one(point_key, fluid, water)
    return records


def native_inventory_fingerprints(spec):
    records = []
    for key, binding in native_bindings(spec):
        records.append(dict(key=key, sha256=binding.get("sha256"),
                            entry=binding.get("entry"), source=binding.get("source"),
                            category=_binding_category(key),
                            system_sha256=(binding.get("system") or {}).get("sha256")
                            if isinstance(binding.get("system"), dict) else None))
    return records


def native_package_inventory(spec):
    """Complete inventory: binding-bearing packages plus feed DBR fingerprints."""
    bindings = native_inventory_fingerprints(spec)
    feeds = native_feed_fingerprints(spec)
    categories = {}
    for rec in bindings:
        categories[rec["category"]] = categories.get(rec["category"], 0) + 1
    categories["feed"] = len(feeds)
    return dict(bindings=bindings, feeds=feeds, categories=categories,
                total_packages=len(bindings) + len(feeds),
                binding_count=len(bindings), feed_count=len(feeds))


INVALIDATION_CHANGE_POLICIES = {
    "temperature_pressure_changed": dict(
        categories=["template", "external", "system", "point_template",
                    "point_system", "feed"],
        note="温压改变影响全部热力学导出、供液 DBR、模板、分区与阶段点包"),
    "species_changed": dict(
        categories=["template", "external", "system", "point_template",
                    "point_system", "feed"],
        note="物种/相基改变影响全部体系、供液与阶段点包"),
    "library_changed": dict(
        categories=["template", "external", "system", "point_template",
                    "point_system", "feed"],
        note="数据库/来源库改变使全部既有原生包失效"),
    "inventory_changed": dict(
        categories=["system", "point_template", "point_system"],
        note="库存/相存在改变可能改变分组；模板与供液在温压源不变时保留，分组与阶段点需重建"),
    "permissions_changed": dict(
        categories=["system", "point_template", "point_system"],
        note="空间权限/可达相集合改变只影响分区体系与包含分区的阶段点包"),
    "data_source_changed": dict(
        categories=["template", "external", "system", "point_template",
                    "point_system", "feed"], note="数据源改变使全部原生包失效"),
    "aqueous_model_changed": dict(
        categories=["template", "external", "system", "point_template",
                    "point_system", "feed"], note="活度模型改变使全部原生包失效"),
}
_ALL_NATIVE_CATEGORIES = {"template", "external", "system", "point_template",
                          "point_system", "feed"}


def _invalidate_packages(spec, reason, details=None, decisions=None, *,
                         categories=None, legacy=True):
    draft = deepcopy(spec)
    categories = set(categories if categories is not None else _ALL_NATIVE_CATEGORIES)
    before = native_inventory_fingerprints(spec)
    feeds_before = native_feed_fingerprints(spec)
    affected_bindings = [r for r in before if r.get("category") in categories]
    retained_bindings = [r for r in before if r.get("category") not in categories]
    affected_feeds = feeds_before if "feed" in categories else []
    retained_feeds = [] if "feed" in categories else feeds_before
    record = dict(reason=reason, details=deepcopy(details or {}),
                  change_kind=reason,
                  affected_categories=sorted(categories),
                  invalidated=(before if legacy else affected_bindings),
                  affected_packages=affected_bindings,
                  feed_invalidated=affected_feeds,
                  retained_packages=retained_bindings,
                  retained_feeds=retained_feeds,
                  dispatchable=False,
                  policy_note=(INVALIDATION_CHANGE_POLICIES.get(reason) or {}).get("note"))
    md = deepcopy(decisions) if isinstance(decisions, dict) else default_decisions(spec)
    md["native_valid"] = False
    md["invalidated_native"] = list(md.get("invalidated_native") or []) + [record]
    draft["modeling_decisions"] = md
    if "template" in categories:
        draft.pop("gem_system", None)
        draft.pop("gem_phase_map", None)
    if "external" in categories:
        draft.pop("external_native", None)
    if isinstance(draft.get("gem_ct"), dict):
        plan = draft["gem_ct"]
        if "system" in categories:
            plan["systems"] = {}
            plan["native_invalidated"] = True
        if "point_template" in categories or "point_system" in categories or "system" in categories:
            had_points = bool(plan.get("points"))
            plan["points"] = {}
            if had_points or "point_template" in categories or "point_system" in categories:
                plan["points_invalidated"] = True
        if "feed" in categories:
            waters = plan.get("waters")
            if isinstance(waters, dict):
                for water in waters.values():
                    if isinstance(water, dict):
                        water.pop("native", None)
                        water.pop("system", None)
                        water["native_invalidated"] = True
        if categories & {"template", "external", "system", "point_template",
                         "point_system", "feed"}:
            plan["native_invalidated"] = True
    return draft, record


def invalidate_native_packages(spec, reason, details=None, decisions=None):
    """Invalidate all native packages (legacy data-source/aqueous-model contract)."""
    return _invalidate_packages(
        spec, reason, details, decisions,
        categories=_ALL_NATIVE_CATEGORIES, legacy=True)


def invalidate_affected_packages(spec, change_kind, details=None, decisions=None):
    """Targeted invalidation for T/P, species, inventory, permission or library changes."""
    if change_kind not in INVALIDATION_CHANGE_POLICIES:
        raise ValueError("未知失效变更类别: " + str(change_kind))
    categories = set(INVALIDATION_CHANGE_POLICIES[change_kind]["categories"])
    return _invalidate_packages(spec, change_kind, details, decisions,
                                categories=categories, legacy=False)


def _apply_source_metadata(md, source):
    md["data_source_id"] = source["id"]
    md["data_source"] = {
        "id": source["id"], "name": source["name"], "title": source["title"],
        "version": source["version"], "license": source["license"],
        "license_status": source.get("license_status"),
        "sha256": source.get("sha256"), "engine": source.get("engine"),
        "path": source.get("path"),
        "license_components": source.get("license_components"),
        "source_kind": source.get("source_kind"),
        "source_role": source.get("source_role"),
        "branch": source.get("branch"),
        "fingerprint": source.get("fingerprint"),
        "capabilities": deepcopy(source.get("capabilities")),
    }
    md["sublibraries"] = list(source.get("sublibraries") or [])
    md["phase_classes"] = [c["id"] for c in source.get("phase_classes", [])]
    md["elements_available"] = list(source.get("elements") or [])
    md["elements"] = list(md["elements_available"])
    md["valence_available"] = dict(source.get("valence") or {})
    md["valence"] = dict(md["valence_available"])
    md["aqueous_dc_available"] = list(source.get("aqueous_species") or [])
    md["aqueous_dc"] = list(md["aqueous_dc_available"])
    md["endmembers_available"] = list(source.get("minerals") or [])
    md["endmembers"] = list(md["endmembers_available"])
    return md


def set_data_source(spec, source_id, decisions=None):
    source = get_data_source(source_id, spec=spec)
    if source is None:
        raise ValueError(f"找不到数据源 {source_id}")
    md = decisions or default_decisions(spec)
    current = md.get("data_source_id")
    if current == source["id"]:
        draft = deepcopy(spec)
        draft["modeling_decisions"] = deepcopy(md)
        return draft, {"changed": False, "invalidated": None}
    draft, record = invalidate_native_packages(
        spec, "data_source_changed", {"from": current, "to": source["id"]})
    new_md = draft["modeling_decisions"]
    _apply_source_metadata(new_md, source)
    new_md["native_valid"] = False
    return draft, {"changed": True, "invalidated": record,
                   "from": current, "to": source["id"],
                   "status": native_package_status(draft)}


def set_aqueous_model(spec, code, decisions=None, *, params=None, background=None,
                      mode=None):
    """Switch/configure an aqueous activity model and invalidate stale native packages.

    D/Davies (DNNSNNNN), H/THelgeson (HNNSNNNN) and 1/DH_LL (1NNSNNNN) are
    implemented against the shared native contract; catalog-only codes are
    recorded as unsupported with an explicit reason.  Existing native packages
    are invalidated rather than silently reinterpreted, and a new build/readback
    is required before dispatch.
    """
    if isinstance(code, dict):
        raise ValueError("set_aqueous_model 需要模型 code 字符串")
    raw = str(code).strip() if code is not None else None
    if raw in AQUEOS:
        new_code = raw
    else:
        new_code = _normalise_code(raw, AQUEOS, _AQ_ALIASES, None)
    if new_code is None or new_code not in AQUEOS:
        raise ValueError(f"未知水相活度模型代码: {code!r}；已登记 {sorted(AQUEOS)}")
    desc = dict(AQUEOS[new_code])
    md = decisions or default_decisions(spec)
    am = md.get("aqueous_model") or {}
    current = am.get("requested_code") or am.get("code") or get_acode(spec)
    cur_params = am.get("params") if isinstance(am.get("params"), (list, tuple)) else None
    if cur_params is None and isinstance(am.get("effective"), dict):
        cur_params = (am["effective"].get("parameters") or {}).get("params")
    cur_bg = am.get("background")
    cur_mode = am.get("mode") or "SIA"
    target_params = (list(params) if isinstance(params, (list, tuple))
                     else (list(cur_params) if current == new_code and cur_params is not None
                           else list(desc.get("default_params") or [])))
    target_bg = background if background is not None else (
        cur_bg if current == new_code and background is None else None)
    target_mode = mode if mode is not None else (cur_mode if current == new_code else "SIA")
    warnings = []
    param_error = None
    capability = bool(desc.get("supported"))
    if capability:
        try:
            from frreact_core.geochemistry.v250 import gem_models as _gm
            from frreact_core.geochemistry.v250 import gem_decisions as _gd
            target_params, warnings = _gm.validate_aqueous_params(new_code, target_params)
            contract = _gd.activity_contract(target_bg, target_mode,
                                             code=new_code, params=target_params)
            eff_contract = contract["effective"]
            target_bg = eff_contract["background"]
            target_mode = eff_contract["mode"]
        except Exception as exc:
            param_error = str(exc)
            capability = False
    else:
        param_error = desc.get("note") or "该活度模型缺少原生参数与生成能力"
    same = (current == new_code
            and [float(x) for x in (cur_params or [])] == [float(x) for x in target_params]
            and cur_bg == target_bg and cur_mode == target_mode
            and bool(am.get("capability_supported", capability)) == capability)
    if same:
        draft = deepcopy(spec)
        draft["modeling_decisions"] = deepcopy(md)
        return draft, {"changed": False, "invalidated": None, "aqueous_model": desc,
                       "supported": bool(am.get("supported")),
                       "capability_supported": capability,
                       "params": list(target_params), "background": target_bg,
                       "mode": target_mode, "parameter_warnings": list(warnings)}
    draft, record = invalidate_native_packages(
        spec, "aqueous_model_changed",
        {"from": current, "to": new_code, "params": list(target_params),
         "background": target_bg, "mode": target_mode}, decisions=md)
    new_md = draft["modeling_decisions"]
    engine = new_md.get("engine") or md.get("engine")
    supported = False  # old native packages/readback were invalidated
    if capability:
        reason = (f"已切换到水相活度模型 {new_code}/{desc['name']} "
                  f"(原生 {desc.get('native_key')}, sMod {desc.get('sMod')}, "
                  f"背景 {target_bg}, 模式 {target_mode}, 参数 {list(target_params)})；"
                  "旧原生包已失效，必须按新模型/参数重新生成并冷读回校验")
    else:
        reason = (f"水相模型 {new_code}/{desc['name']} 缺少原生参数与生成能力: "
                  f"{param_error or desc.get('note')}；旧包已失效，不能静默沿用 H")
    new_md["aqueous_model"] = dict(
        code=desc["code"], name=desc["name"], family=desc["family"], key=desc["key"],
        guidance_max_I=desc["guidance_max_I"], note=desc["note"],
        native_model=None, native_name=desc.get("native_name"),
        expected_sMod=desc.get("sMod"),
        requested_code=desc["code"], requested_name=desc["name"],
        requested_from="user", supported=False, effective=None,
        capability_supported=capability, native_verified=False,
        conflict=False, conflict_reason=None,
        param_error=param_error, parameter_warnings=list(warnings),
        params=list(target_params), background=target_bg, mode=target_mode,
        parameter_names=list(desc.get("parameter_names") or []),
        editable=list(desc.get("editable") or []),
        revision_entry=None,
        unsupported_reason=reason,
    )
    new_md["native_valid"] = False
    return draft, {"changed": True, "invalidated": record,
                   "from": current, "to": new_code,
                   "supported": supported, "capability_supported": capability,
                   "reason": reason,
                   "params": list(target_params), "background": target_bg,
                   "mode": target_mode, "parameter_warnings": list(warnings),
                   "status": native_package_status(draft)}


def set_aqueous_parameters(spec, params=None, *, code=None, background=None,
                           mode=None, decisions=None):
    """Edit only parameters/background for the current (or explicitly chosen) model."""
    md = decisions or default_decisions(spec)
    am = md.get("aqueous_model") or {}
    target = code if code is not None else (am.get("requested_code") or am.get("code") or
                                          get_acode(spec))
    if params is None and code is not None:
        params = None
    elif params is None:
        params = am.get("params")
    return set_aqueous_model(spec, target, md, params=params,
                             background=background, mode=mode)


# ---------------------------------------------------------------------------
# Native readback: viewable is not readable is not dispatchable
# ---------------------------------------------------------------------------

def _structural_view(entry):
    """Can the package files at least be inspected/parsed without trusting hashes?"""
    from frreact_core.geochemistry.v250.gem_system import inspect_system
    try:
        summary, _ = inspect_system(entry)
        return True, summary, None
    except (ValueError, OSError, TypeError, KeyError) as exc:
        return False, None, str(exc)


def readback_native_package(spec=None, binding=None, key=None):
    """Read back a supported external/stored package, never merely view it."""
    if binding is None and isinstance(spec, dict):
        for k, b in native_bindings(spec):
            if key is None or k == key:
                binding = b
                key = k
                break
    if not isinstance(binding, dict) or not binding.get("entry"):
        return dict(viewable=False, readable=False, dispatchable=False, key=key,
                    errors=["缺少原生包清单路径"], issues=[], phase_table=None)
    entry = binding.get("entry")
    path = Path(str(entry))
    viewable, inspected, view_error = _structural_view(entry)
    result = dict(
        key=key, entry=entry, source=binding.get("source"),
        sha256=binding.get("sha256"), viewable=viewable,
        readable=False, dispatchable=False, phase_table=None,
        errors=[], issues=[], identity=None, checks={},
    )
    if view_error:
        result["errors"].append("清单/文件无法解析: " + view_error)
    if not path.is_file():
        result["errors"].append("清单文件不存在")
    # Raw readable files check (even before hash verification).
    result["checks"]["files_present"] = path.is_file()
    if viewable and inspected:
        result["checks"]["summary_sha256"] = sha_ok = (
            binding.get("system") == inspected if binding.get("system") else False)
        result["checks"]["viewable_summary_matches"] = bool(sha_ok)
    # Readable requires verified hashes + phase table audit + native open/dump.
    audit = phase_table_audit(spec=spec, binding=binding,
                              table=_binding_table(spec, key, binding) if isinstance(spec, dict) else None)
    result["phase_table"] = audit
    for issue in audit.get("issues", []):
        result["issues"].append(issue)
    readable = bool(audit.get("readable"))
    if not readable:
        result["errors"].append("原生文件哈希/结构与绑定不符")
    try:
        from frreact_core.geochemistry.v250.gem_node import GemNode
        with GemNode(binding) as node:
            dump = node.dump()
            result["identity"] = dict(node.identity)
            result["checks"]["native_open_dump"] = True
            result["checks"]["native_T_K"] = dump.get("TK")
            result["checks"]["native_P_Pa"] = dump.get("P")
    except (RuntimeError, ValueError, OSError, TypeError, KeyError) as exc:
        result["errors"].append("原生回读失败: " + str(exc))
        result["checks"]["native_open_dump"] = False
        readable = False
    result["readable"] = bool(readable and audit.get("ok", False) or (readable and not result["issues"]))
    # More exact: readable needs readable audit and successful native open.
    result["readable"] = bool(audit.get("readable") and result["checks"].get("native_open_dump")
                              and not any(i.get("level") == "error" for i in result["issues"]))
    # Dispatchable also depends on revision consistency.
    dispatch_issues = []
    if isinstance(spec, dict):
        md = default_decisions(spec)
        if md.get("invalidated_native"):
            dispatch_issues.append("原生包已标记失效，须重新生成")
        if md.get("engine") != "GEMS3K" or not isinstance(spec.get("gem_ct"), dict):
            dispatch_issues.append("当前修订不是完整 GEMS3K CT 模型")
        plan = spec.get("gem_ct") or {}
        if (key and key not in ("template",) and not key.startswith("external:")
                and not key.startswith("point:")):
            if key not in (plan.get("systems") or {}):
                dispatch_issues.append("分区绑定不在当前修订中")
        gas = spec.get("gas") or {}
        if gas.get("enabled"):
            dispatch_issues.append("固定 CT 耦合当前不支持独立气相")
        a_gas = audit.get("gas_phases") or []
        if a_gas:
            dispatch_issues.append("原生包含气相/流体相，不能派发到单液相 CT")
        table = plan.get("table") or {}
        try:
            sysrec = binding.get("system") or inspected or {}
            t = table.get("T_K")
            p = table.get("P_Pa")
            if t is not None and sysrec.get("temperature_C") and not (
                    sysrec["temperature_C"][0] <= t - 273.15 <= sysrec["temperature_C"][-1]):
                dispatch_issues.append("当前温度超出原生温压表")
            if p is not None and sysrec.get("pressure_Pa") and not (
                    sysrec["pressure_Pa"][0] <= p <= sysrec["pressure_Pa"][-1]):
                dispatch_issues.append("当前压力超出原生温压表")
        except (TypeError, KeyError, IndexError):
            pass
        controls = ((plan.get("model") or {}).get("package_controls") or {})
        for k in ("DK", "DHB"):
            if controls and k in controls and binding.get("system", {}).get(k) != controls[k]:
                dispatch_issues.append(f"原生 {k} 容差与模型不一致")
        if key and key.startswith("external:"):
            # Compatible external still must pass identity/readback checks.
            pass
        ident = {}
        if key and key.startswith("point:"):
            parts = key.split(":", 2)
            if len(parts) == 3:
                point = (plan.get("points") or {}).get(parts[1]) or {}
                if parts[2] == "template":
                    ident = ((point.get("template") or {}).get("identity") or {})
                elif parts[2].startswith("system:"):
                    group = parts[2][len("system:"):]
                    ident = ((point.get("systems") or {}).get(group) or {}).get("identity") or {}
        elif key and key not in ("template",) and key not in ("external:external"):
            ident = ((plan.get("systems") or {}).get(key) or {}).get("identity") or {}
        if ident:
                if ident.get("system_sha256") != binding.get("sha256"):
                    dispatch_issues.append("记录身份与原生 SHA-256 不符")
                if result.get("identity"):
                    for field in ("engine_version", "engine_sha256", "bridge_sha256",
                                  "chemistry_engine", "mode"):
                        if field in ident and ident.get(field) != result["identity"].get(field):
                            dispatch_issues.append(f"原生回读身份 {field} 不一致")
    result["dispatch_issues"] = dispatch_issues
    result["dispatchable"] = bool(result["readable"] and not dispatch_issues)
    result["status"] = ("dispatchable" if result["dispatchable"] else
                        "readable_not_dispatchable" if result["readable"] else
                        "viewable_not_readable" if result["viewable"] else "unreadable")
    return result


def native_package_status(spec, include_external=True):
    rows = []
    for key, binding in native_bindings(spec):
        if key.startswith("external:") and not include_external:
            continue
        rows.append(readback_native_package(spec=spec, binding=binding, key=key))
    return rows


def register_external_native(spec, entry, source="external package", mode="SIA", key=None):
    """Read back an external package and attach it only if readable; never
    treat a merely viewable package as dispatchable."""
    from frreact_core.geochemistry.v250.gem_system import register
    result = dict(ok=False, key=None, binding=None, status=None,
                  viewable=False, readable=False, dispatchable=False)
    try:
        binding = register(entry, source, mode)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        # Try to distinguish inspectable-but-unverified from broken.
        viewable, _, err = _structural_view(entry)
        result.update(viewable=bool(viewable), error=str(exc),
                      structural_error=err)
        return result
    key = key or ("external:" + str(binding.get("sha256", ""))[:12])
    rb = readback_native_package(spec=spec, binding=binding, key=key)
    result.update(ok=bool(rb.get("readable")), binding=binding, key=key,
                  viewable=rb.get("viewable", False), readable=rb.get("readable", False),
                  dispatchable=rb.get("dispatchable", False), status=rb.get("status"),
                  readback=rb)
    if rb.get("readable"):
        draft = deepcopy(spec)
        rec = dict(key=key, entry=binding["entry"], source=source, mode=mode,
                   binding=binding, status=rb.get("status"),
                   readback_sha256=binding.get("sha256"))
        ext = list(draft.get("external_native") or [])
        ext = [x for x in ext if x.get("key") != key] + [rec]
        draft["external_native"] = ext
        result["draft"] = draft
    return result


# ---------------------------------------------------------------------------
# Activity / property / gas-EOS report
# ---------------------------------------------------------------------------

VOLATILE_ELEMENTS = ("C", "N", "S", "Sred")


def load_initial_summary(spec):
    """Read the stored initial CT summary in read-only mode and verify its hash."""
    plan = spec.get("gem_ct") or {}
    ref = (plan.get("inputs") or {}).get("initial") or {}
    path = ref.get("path")
    out = dict(available=False, path=path, sha256=ref.get("sha256"))
    if not path or not Path(path).is_file():
        out["reason"] = "初始 CT 汇总文件缺失"
        return out
    try:
        raw = Path(path).read_bytes()
        digest = sha256(raw).hexdigest()
        out["actual_sha256"] = digest
        if ref.get("sha256") and digest != ref["sha256"]:
            out["reason"] = "初始 CT 汇总哈希与记录不符"
            return out
        data = json.loads(raw.decode("utf-8"))
        out.update(available=True, data=data)
        return out
    except (OSError, ValueError) as exc:
        out["reason"] = str(exc)
        return out


def _native_water_summary(water):
    """Summarize stored feed DBR; H2O(aq) is the last exported feed species."""
    if not isinstance(water, dict):
        return dict(available=False, reason="missing_water")
    native = water.get("native")
    if not isinstance(native, dict):
        return dict(available=False, reason="native_feed_missing_or_invalidated")
    try:
        xdc = [float(x) for x in native.get("xDC", [])]
        gam = [float(x) for x in native.get("gam", [])]
        total = sum(xdc)
        aw = None
        if xdc and total > 0 and len(gam) >= len(xdc):
            last = len(xdc) - 1
            aw = gam[last] * xdc[last] / total
        rmb = [abs(float(x)) for x in native.get("rMB", [])]
        return dict(
            available=True,
            water_activity=aw,
            water_activity_basis="gam(last H2O(aq))*xDC(last)/sum(xDC)",
            pH=native.get("pH"), ionic_strength=native.get("IS"),
            density_kg_m3=water.get("density_kg_m3"),
            chloride_mol_kg=water.get("chloride_mol_kg"),
            solution_m3=water.get("solution_m3"),
            free_water_mol=water.get("free_water_mol"),
            solute_g_kg=water.get("solute_g_kg"),
            species_count=len(xdc),
            bIC=list(native.get("bIC", [])),
            max_rMB=max(rmb) if rmb else None,
            native_phase_check=("last feed species is H2O(aq)" if len(xdc) >= 1 else None),
        )
    except (TypeError, ValueError) as exc:
        return dict(available=False, reason=str(exc))


def _gamma_report(spec, decisions, source):
    engine = decisions.get("engine")
    if engine == "GEMS3K":
        table = (spec.get("gem_ct") or {}).get("table") or {}
        info = dict(
            parametrised_for_gamma_a0=False,
            b_gamma="not parameterised in SUPCRTBL/Reaktoro export",
            a0="not parameterised in SUPCRTBL/Reaktoro export",
            note=("GEMS3K 使用原生 IPM 活度模型；导出表/绑定 DCH-IPM 不含逐物种 "
                  "PHREEQC 式 b_gamma、a0 参数，界面不伪造该值。"),
            native_models=[], raw_sMod=None, raw_PMc=None,
            aqueous_model=decisions.get("aqueous_model"),
        )
        bindings = native_bindings(spec)
        if bindings:
            try:
                from frreact_core.geochemistry.v250.gem_system import parse, verified
                _, payload = verified(bindings[0][1])
                _, ipm = parse(payload["ipm"], "ipm")
                info["native_models"] = list(ipm.get("sMod") or [])
                info["raw_sMod"] = ipm.get("sMod")
                info["raw_PMc"] = ipm.get("PMc")
            except (ValueError, OSError, TypeError, KeyError) as exc:
                info["error"] = str(exc)
        return info
    if source:
        gp = source.get("gamma_parameters") or {}
        return dict(
            parametrised_for_gamma_a0=bool(gp.get("count_gamma") or gp.get("count_llnl_gamma")),
            b_gamma=(gp.get("gamma_entries") or [None])[0].get("b_gamma")
            if gp.get("gamma_entries") else None,
            a0=(gp.get("gamma_entries") or [None])[0].get("a0")
            if gp.get("gamma_entries") else None,
            gamma_entries=gp.get("gamma_entries") or [],
            llnl_gamma_entries=gp.get("llnl_gamma_entries") or [],
            count_gamma=gp.get("count_gamma", 0),
            count_llnl_gamma=gp.get("count_llnl_gamma", 0),
            charged_without_explicit_gamma=gp.get("charged_without_explicit_gamma") or [],
            note="b_gamma 与 a0 来自实际数据库 -gamma/-llnl_gamma 参数行；未列物种不补造参数。",
            aqueous_model=decisions.get("aqueous_model"),
        )
    return dict(parametrised_for_gamma_a0=False, b_gamma=None, a0=None,
                note="缺少实际数据库解析结果")


def activity_property_report(spec, decisions=None, source=None):
    resolved = resolve_modeling_decisions(spec, decisions)
    md = resolved["decisions"]
    if source is None and md.get("data_source_id"):
        source = get_data_source(md["data_source_id"], spec=spec)
    engine = md.get("engine")
    plan = spec.get("gem_ct") or {}
    table = plan.get("table") or {}
    waters_meta = plan.get("waters") or {}
    waters = {k: _native_water_summary(w) for k, w in waters_meta.items()}
    # Pressure/temperature dependence from actual records.
    tp = dict(
        engine=engine,
        T_K=table.get("T_K"), T_C=(table["T_K"] - 273.15) if table.get("T_K") is not None else None,
        P_Pa=table.get("P_Pa"),
        P_MPa=(table["P_Pa"] / 1e6) if table.get("P_Pa") is not None else None,
        database=table.get("database"), database_sha256=table.get("sha256"),
        water_derivatives={
            "denW": table.get("denW"),
            "epsW": table.get("epsW"),
            "layout": "[value, d/dT, d2/dT2, d/dP, d2/dP2] × 1e5^P/1e10^PP",
        } if table else None,
        stage_temperatures_C=[s.get("temperature_C") for s in (spec.get("stages") or [])
                              if isinstance(s, dict)],
        source_temperature_dependence=(source or {}).get("temperature_dependence"),
        note=("温压依赖来自导出表的实际 T/P、denW/epsW 导数表及数据库参数化；"
              "PHREEQC 数据库按实际 -analytical_expression/-temperatures/LLNL 网格统计。"),
    )
    # Background salt and neutral species.
    neutral = []
    if engine == "GEMS3K":
        neutral = [r.get("key") for r in _table_rows(spec)
                   if r.get("state") == "Aqueous" and abs(float(r.get("charge") or 0.0)) < 1e-12]
    elif source:
        neutral = list(source.get("neutral_species") or [])
    background = dict(
        model_background=(plan.get("model") or {}).get("background"),
        feed_chloride_mol_kg={k: (w.get("chloride_mol_kg") if w.get("available") else None)
                              for k, w in waters.items()},
        feed_Na_mol_kg={k: ((waters_meta.get(k) or {}).get("inventory") or {}).get("Na")
                        for k in waters_meta},
        note="背景盐由模型字段与各供液实际离子强度/氯度给出；不把代理盐当作实测组分。",
    )
    neutral_report = dict(
        count=len(neutral), species=neutral[:200],
        source=("导出表 charge==0 的水相物种" if engine == "GEMS3K"
                else "实际数据库解析中无尾部电荷标记的物种"),
    )
    am_report = md.get("aqueous_model") or {}
    eff_report = am_report.get("effective") if isinstance(am_report.get("effective"), dict) else None
    if eff_report:
        eff_code = eff_report.get("code")
        base_desc = dict(AQUEOS.get(eff_code) or {
            "code": eff_code, "name": eff_report.get("name"), "family": eff_report.get("family"),
            "key": eff_report.get("key"), "guidance_max_I": None, "note": "未登记模型代码",
            "parameter_names": [], "editable": []})
        aq_desc = dict(base_desc)
        aq_desc.update(dict(eff_report))
        eff_parameters = eff_report.get("parameters")
        if not isinstance(eff_parameters, dict):
            eff_parameters = am_report.get("parameters")
        aq_desc.update(
            guidance_max_I=base_desc.get("guidance_max_I"),
            note=base_desc.get("note"),
            requested_code=am_report.get("requested_code"),
            requested_name=am_report.get("requested_name"),
            requested_from=am_report.get("requested_from"),
            conflict=am_report.get("conflict"),
            conflict_reason=am_report.get("conflict_reason"),
            revision_entry=am_report.get("revision_entry"),
            supported=am_report.get("supported"),
            capability_supported=am_report.get("capability_supported"),
            native_verified=am_report.get("native_verified"),
            parameters=eff_parameters,
            params=(am_report.get("params") or
                    (eff_parameters or {}).get("params")
                    if isinstance(eff_parameters, dict) else am_report.get("params")),
            background=am_report.get("background") or eff_report.get("background"),
            mode=am_report.get("mode"),
            parameter_warnings=list(am_report.get("parameter_warnings") or
                                    (eff_report.get("warnings") or [])),
            parameter_error=am_report.get("parameter_error"),
            unsupported_reason=am_report.get("unsupported_reason"),
        )
    else:
        aq_desc = dict(am_report or aqueous_model_descriptor(spec))
        if am_report:
            aq_desc.setdefault("parameter_warnings", am_report.get("parameter_warnings") or [])
            aq_desc.setdefault("parameters", {"params": am_report.get("params"),
                                              "background": am_report.get("background"),
                                              "mode": am_report.get("mode")})
    guidance = aq_desc.get("guidance_max_I")
    is_values = {k: (w.get("ionic_strength") if w.get("available") else None)
                 for k, w in waters.items()}
    numeric_is = [v for v in is_values.values() if isinstance(v, (int, float))]
    salinity = dict(
        native_ionic_strength=is_values,
        chloride_mol_kg={k: ((waters_meta.get(k) or {}).get("chloride_mol_kg"))
                         for k in waters_meta},
        aqueous_model_code=aq_desc.get("code"),
        guidance_max_I=guidance,
        within_guidance=(max(numeric_is) <= guidance if numeric_is and guidance is not None else None),
        note="适用盐度上限为界面提示；实际可用性须由模型验证/单格残差判断，不能据此宣称验证通过。",
    )
    # Independent liquid property sources.
    hyd = ((plan.get("physical") or {}).get("config") or {}).get("hydraulics") or {}
    denw = table.get("denW") or []
    epsw = table.get("epsW") or []
    densities = []
    for k, wm in waters_meta.items():
        ns = waters.get(k) or {}
        densities.append(dict(
            key=k, value_kg_m3=wm.get("density_kg_m3"),
            available=bool(ns.get("available")),
            source=("native feed DBR Ms/Vs" if ns.get("available") else
                    "native feed invalidated/unavailable")))
    if hyd:
        densities.append(dict(key="hydraulic_reference", value_kg_m3=hyd.get("density_kg_m3"),
                              available=True, source="gem_ct.physical.config.hydraulics.density_kg_m3"))
    dielectric = dict(
        value=epsw[0] if epsw else None,
        source=("Reaktoro waterElectroPropsJohnsonNorton(T,P).epsilon 导数表首项"
                if epsw else "未提供（缺少 GEMS/Reaktoro 导出表）"),
        derivatives=epsw,
        independent_of_density=True,
        independent_of_viscosity=True,
    )
    viscosity = dict(
        value_Pa_s=hyd.get("viscosity_Pa_s"),
        source=("IAPWS 纯水黏度 mu(T,denW[0]) × USGS WSP 2321 附录 D 式 D3 NaCl 代理修正 "
                "(m=feed chloride mol/kg；使用 denW[0] 纯水密度)"
                if hyd else "未提供"),
        pure_water_density_kg_m3=denw[0] if denw else None,
        chloride_mol_kg={k: ((waters_meta.get(k) or {}).get("chloride_mol_kg"))
                         for k in waters_meta},
        proxy=True,
        independent_of_solution_density=True,
        nuance="黏度参考使用纯水 denW[0] 与氯度代理；供液液相密度使用 native DBR Ms/Vs，两者独立显示。",
    )
    # Gas existence vs EOS.
    gas_cfg = spec.get("gas") if isinstance(spec.get("gas"), dict) else {}
    gas_md = md.get("gas") if isinstance(md.get("gas"), dict) else {}
    gas_enabled = bool(gas_md.get("enabled", gas_cfg.get("enabled")))
    requested = gas_md.get("eos") if gas_enabled else None
    eos = gas_eos_available_for(
        gas_enabled, requested,
        record=(gas_md if (gas_enabled and not gas_md.get("legacy_ambiguous")) else
                (gas_md if gas_enabled else None)))
    if gas_md.get("legacy_ambiguous") and gas_enabled:
        eos = dict(eos, enabled=True, code=gas_md.get("eos"), effective=None,
                   requested_code=gas_md.get("eos"),
                   reason="legacy_gas_eos_ambiguous",
                   legacy_ambiguous=True, migration_required=True,
                   legacy_record=deepcopy(gas_md.get("legacy_record")))
    native_gas = native_gas_summary(spec) if engine == "GEMS3K" else None
    volatile_totals = {}
    totals = plan.get("template_totals") or {}
    for el in VOLATILE_ELEMENTS:
        if el in totals:
            volatile_totals[el] = totals[el]
    for k, sol in (spec.get("solutions") or {}).items():
        comp = (sol or {}).get("composition") or {}
        for el in VOLATILE_ELEMENTS:
            if el in comp:
                volatile_totals.setdefault(el, comp[el])
    volatile_species = [r.get("key") for r in _table_rows(spec)
                        if r.get("state") == "Aqueous" and
                        any(el in (r.get("atoms") or {}) for el in VOLATILE_ELEMENTS)]
    gas_effective = eos.get("effective") if isinstance(eos.get("effective"), dict) else None
    gas_report = dict(
        gas_present=gas_enabled,
        gas_components=list(gas_md.get("components") or gas_cfg.get("components") or []),
        partial_pressure_Pa=dict(gas_md.get("partial_pressure_Pa") or
                                 gas_cfg.get("partial_pressure_Pa") or {}),
        eos_enabled=eos["enabled"],
        eos_code=eos["code"],
        eos=eos["effective"],
        eos_name=(gas_effective or {}).get("name"),
        eos_native_name=(gas_effective or {}).get("native_name"),
        eos_native_key=(gas_effective or {}).get("native_key") or (gas_effective or {}).get("key"),
        eos_native_sMod=(gas_effective or {}).get("native_sMod"),
        eos_phase_name=(gas_effective or {}).get("phase_name"),
        eos_requires_dmc=bool((gas_effective or {}).get("requires_dmc")),
        eos_supported=bool((not gas_enabled) or (gas_effective and gas_effective.get("supported")
                                                 and not eos.get("legacy_ambiguous"))),
        eos_requested=eos.get("requested_code") if eos.get("requested_code") is not None else gas_md.get("eos_requested"),
        eos_selectable=bool(gas_enabled and gas_effective and not eos.get("legacy_ambiguous")),
        disabled_reason=eos.get("reason"),
        support_reason=(gas_md.get("support_reason") or
                        (gas_effective or {}).get("note") if not (gas_effective or {}).get("supported", True) else None),
        contract_version=gas_md.get("contract_version"),
        legacy_ambiguous=bool(eos.get("legacy_ambiguous") or gas_md.get("legacy_ambiguous")),
        migration_required=bool(eos.get("migration_required") or gas_md.get("migration_required")),
        legacy_record=deepcopy(eos.get("legacy_record") or gas_md.get("legacy_record")),
        gas_parameters=deepcopy(gas_md.get("gas_parameters") or gas_cfg.get("gas_parameters")),
        native_gas_readback=native_gas,
        declared_gas_phases=(source or {}).get("gas_phases") if source else None,
        dissolved_volatiles=dict(
            elements=volatile_totals,
            conserved=True,
            species_count=len(volatile_species),
            species_sample=volatile_species[:30],
            note=("独立气相关闭时 EOS 禁用；溶解挥发物（C/N/S/Sred 等）仍在液相组分中守恒，"
                  "不会因关闭气相而删除。"),
        ),
        note="气相存在性（独立气相/实际气相记录）与 EOS 选择分开；关闭气相时 EOS 必为禁用。",
    )
    return dict(
        schema="frreact.activity-report/1",
        engine=engine,
        source=(md.get("data_source") or {}),
        aqueous_model=aq_desc,
        b_gamma_a0=_gamma_report(spec, md, source),
        temperature_pressure=tp,
        background_salt=background,
        neutral_species=neutral_report,
        water_activity={k: (w.get("water_activity") if w.get("available") else None)
                        for k, w in waters.items()},
        water_details=waters,
        applicable_salinity=salinity,
        liquid_properties=dict(
            density=dict(entries=densities,
                         note="供液密度来自 native DBR 实际 Ms/Vs；水力参考密度单列。"),
            dielectric=dielectric,
            viscosity=viscosity,
            independence="密度、介电常数、黏度分别列出计算来源与数值，不互相替代。",
        ),
        gas=gas_report,
    )


_RECORD_AUDIT_CACHE = {}


def _point_record_audit(table, probes, window):
    key = (
        table.get("sha256"), table.get("version"), table.get("database"),
        json.dumps(probes, sort_keys=True, ensure_ascii=False),
        tuple(window) if window else None,
    )
    if key not in _RECORD_AUDIT_CACHE:
        from geochemistry.v250 import gem_design
        _RECORD_AUDIT_CACHE[key] = gem_design.record_audit(
            table, probes=probes, limits=window)
    return deepcopy(_RECORD_AUDIT_CACHE[key])


def point_applicability(spec, decisions=None, source=None, probes=None,
                        temperature_C=None, pressure_Pa=None):
    """Pointwise applicability report for a CT pressure/temperature point.

    Combines the compiler window, raw template record declarations (via the
    isolated Reaktoro probe), single-liquid/Psat, activity/water-activity and
    salinity guidance, independent liquid density/viscosity sources, and the
    gas/EOS policy.  It never silently widens the window and does not claim
    source coverage from absent or default record bounds.
    """
    from frreact_desktop.core import gem_source_registry as registry
    resolved = resolve_modeling_decisions(spec, decisions)
    md = resolved["decisions"]
    if source is None and md.get("data_source_id"):
        source = get_data_source(md["data_source_id"], spec=spec)
    if source is None and isinstance(md.get("data_source"), dict):
        source = deepcopy(md["data_source"])
    plan = spec.get("gem_ct") or {}
    table = plan.get("table") or {}
    model = plan.get("model") or {}
    checks = []

    def check(name, ok, detail=None):
        checks.append(dict(name=name, ok=bool(ok), detail=detail))
        return bool(ok)

    requested_t = spec.get("temperature_C") if temperature_C is None else temperature_C
    requested_p = spec.get("pressure_Pa") if pressure_Pa is None else pressure_Pa
    finite_point = bool(
        isinstance(requested_t, (int, float)) and math.isfinite(requested_t)
        and isinstance(requested_p, (int, float)) and math.isfinite(requested_p))
    requested_t = float(requested_t) if finite_point else None
    requested_p = float(requested_p) if finite_point else None
    if not finite_point:
        check("finite_requested_point", False, "温压值缺失或无效")
        return dict(
            schema="frreact.point-applicability/1", status="not_applicable",
            engine=md.get("engine"), requested=None, checks=checks,
            reasons=["温压值缺失或无效"], coverage_claimed=False,
        )

    caps = None
    if isinstance(source, dict):
        caps = source.get("capabilities")
    if not caps:
        caps = ((md.get("data_source") or {}).get("capabilities")
                if isinstance(md.get("data_source"), dict) else None)
    if not caps and table.get("database") == registry.SUPCRTBL_DATABASE:
        caps = registry.supcrtbl_capabilities(table)
    window = registry.tp_window(caps) if caps else None
    if window is None and table.get("database") == registry.SUPCRTBL_DATABASE:
        window = (250.0, 300.0, 17e6, 20e6)
    within_window = bool(
        window is not None and window[0] <= requested_t <= window[1]
        and window[2] <= requested_p <= window[3])
    window_detail = dict(
        temperature_window_C=list(window[:2]) if window else None,
        pressure_window_Pa=list(window[2:]) if window else None,
        temperature_C=requested_t, pressure_Pa=requested_p,
        window_scope=((caps or {}).get("capabilities", caps or {})
                      .get("ct_projection", {}) if isinstance(caps, dict) else {}).get("window_scope"),
    )
    check("within_compiler_window", within_window, window_detail)
    reasons = []
    if not within_window:
        reasons.append(
            "温压点超出已登记/编译窗口 %s °C、%s MPa 绝压；不能仅改上限，须先建立有来源覆盖"
            % (
                ("%g–%g" % (window[0], window[1])) if window else "—",
                ("%g–%g" % (window[2] / 1e6, window[3] / 1e6)) if window else "—",
            ))

    # Authoritative template table point match (stage points do not overwrite
    # the stored initial table, so mismatch is reported explicitly).
    table_t = (table.get("T_K") - 273.15) if isinstance(table.get("T_K"), (int, float)) else None
    table_p = table.get("P_Pa") if isinstance(table.get("P_Pa"), (int, float)) else None
    table_matches = bool(
        table_t is not None and table_p is not None
        and abs(table_t - requested_t) <= 1e-9
        and abs(table_p - requested_p) <= max(1e-6, abs(requested_p) * 1e-12))
    check("table_point_matches_requested", table_matches, dict(
        table_temperature_C=table_t, table_pressure_Pa=table_p,
        requested_temperature_C=requested_t, requested_pressure_Pa=requested_p,
        note=("非初始阶段的同表点或不同点需使用已编译 point 包并由调用方传入；"
              "此处只核对存储 table 表头")))

    probe = dict(
        label="requested",
        temperature_C=requested_t,
        pressure_Pa=requested_p,
    )
    probe_list = [probe]
    for item in probes or []:
        if isinstance(item, dict):
            probe_list.append(dict(item))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            probe_list.append(dict(temperature_C=item[0], pressure_Pa=item[1]))
    audit = None
    audit_error = None
    try:
        if table:
            audit = _point_record_audit(table, probe_list, window)
        else:
            audit_error = "缺少热力学标准表，不能执行记录审计"
    except Exception as exc:
        audit_error = str(exc)
    requested_audit = None
    if isinstance(audit, dict):
        requested_audit = next((p for p in audit.get("probes") or []
                                if p.get("label") == "requested"), None)
    record_bounds_ok = bool(
        requested_audit is not None
        and requested_audit.get("all_template_records_within_declared_bounds"))
    check("record_declared_bounds", record_bounds_ok, dict(
        error=audit_error,
        violations=(requested_audit or {}).get("declared_record_rejections"),
        template_records_without_explicit_bounds=(requested_audit or {}).get(
            "template_records_without_explicit_bounds"),
    ))
    if audit_error:
        reasons.append("记录审计失败: " + audit_error)
    elif requested_audit is None:
        reasons.append("缺少请求点的原始记录审计结果")
    elif not record_bounds_ok:
        names = [x.get("name") for x in requested_audit.get("declared_record_rejections") or []]
        reasons.append("模板物种声明的记录边界拒绝请求点: " + ", ".join(str(x) for x in names[:8]))

    psat = (requested_audit or {}).get("psat_Pa")
    single_liquid = bool(
        requested_audit is not None and requested_audit.get("single_liquid")
        and requested_audit.get("water_props_evaluable"))
    check("single_liquid_psat", single_liquid, dict(
        psat_Pa=psat, pressure_Pa=requested_p,
        margin_Pa=(requested_p - psat) if isinstance(psat, (int, float)) else None,
        water_props_evaluable=(requested_audit or {}).get("water_props_evaluable"),
        electro_props_evaluable=(requested_audit or {}).get("electro_props_evaluable"),
        note="P > Psat 且水物性可评估才视为单液相点；否则不得外推液相 EOS",
    ))
    if not single_liquid:
        reasons.append("请求点不满足 P>Psat 水物性可评估的单液相条件，禁止液相外推")

    try:
        activity = activity_property_report(spec, decisions=decisions, source=source)
        act_error = None
    except Exception as exc:
        activity = {}
        act_error = str(exc)
    aq = activity.get("aqueous_model") or {}
    aq_effective = {
        k: deepcopy(aq.get(k)) for k in (
            "code", "name", "family", "key", "native_name", "native_model", "raw_sMod",
            "raw_PMc", "raw_LsMod", "background", "mode", "params", "parameters",
            "warnings", "consistent", "partitions", "source", "capability_supported",
            "native_verified", "supported", "conflict")
        if k in aq
    }
    aq_code = aq.get("code")
    aq_expected_smod = [AQUEOS.get(aq_code, {}).get("sMod")] if AQUEOS.get(
        aq_code, {}).get("sMod") else None
    aq_supported = bool(
        aq.get("supported") and aq_code in ("D", "H", "1")
        and aq.get("raw_sMod") == aq_expected_smod
        and aq.get("consistent") is True
        and not aq.get("conflict")
        and aq.get("native_verified", True)
        and aq.get("parameter_error") in (None, ""))
    check("aqueous_model_supported", aq_supported, dict(
        error=act_error, requested_code=aq.get("requested_code"),
        requested_name=aq.get("requested_name"), code=aq_code,
        effective_code=aq_code, background=aq.get("background"),
        mode=aq.get("mode"), params=aq.get("params"),
        raw_sMod=aq.get("raw_sMod"), expected_sMod=aq_expected_smod,
        consistent=aq.get("consistent"),
        capability_supported=aq.get("capability_supported"),
        native_verified=aq.get("native_verified"),
        parameter_error=aq.get("parameter_error"),
        conflict=aq.get("conflict"), conflict_reason=aq.get("conflict_reason"),
        unsupported_reason=aq.get("unsupported_reason"),
    ))
    if not aq_supported:
        reasons.append("水相活度模型/参数/背景缺少已核验的原生读回，或存在冲突/待重建"
                       "（已实现 D/H/1，需按实际 sMod/PMc 读回）")

    water_activity = activity.get("water_activity") or {}
    water_details = activity.get("water_details") or {}
    water_activity_ok = bool(
        water_activity and all(isinstance(v, (int, float)) and math.isfinite(v)
                               for v in water_activity.values())
        and all((water_details.get(k) or {}).get("available") for k in water_activity))
    check("water_activity_available", water_activity_ok, dict(
        water_activity=water_activity,
        source=((activity.get("aqueous_model") or {}).get("name")),
    ))
    if not water_activity_ok:
        reasons.append("缺少可读回的水活度（供液 native DBR）")

    salinity = activity.get("applicable_salinity") or {}
    salinity_ok = bool(salinity.get("within_guidance") is True)
    check("salinity_within_guidance", salinity_ok, dict(
        native_ionic_strength=salinity.get("native_ionic_strength"),
        guidance_max_I=salinity.get("guidance_max_I"),
        within_guidance=salinity.get("within_guidance"),
        note="适用盐度上限仅作界面提示；完整判定还须以单格原生残差与 Audit 为准",
    ))
    if not salinity_ok:
        reasons.append("供液离子强度超出当前活度模型盐度适用提示或缺少可读回的离子强度数据")

    liquid = activity.get("liquid_properties") or {}
    densities = (liquid.get("density") or {}).get("entries") or []
    density_ok = bool(densities and all(
        d.get("available") and isinstance(d.get("value_kg_m3"), (int, float))
        and math.isfinite(d["value_kg_m3"]) and d["value_kg_m3"] > 0 for d in densities))
    viscosity = liquid.get("viscosity") or {}
    viscosity_ok = bool(
        isinstance(viscosity.get("value_Pa_s"), (int, float))
        and math.isfinite(viscosity["value_Pa_s"]) and viscosity["value_Pa_s"] > 0)
    dielectric = liquid.get("dielectric") or {}
    dielectric_ok = bool(
        isinstance(dielectric.get("value"), (int, float))
        and math.isfinite(dielectric["value"]) and dielectric["value"] > 0)
    check("liquid_properties_independent_available",
          density_ok and viscosity_ok and dielectric_ok, dict(
              density=density_ok, viscosity=viscosity_ok, dielectric=dielectric_ok,
              preservation="密度/黏度/介电常数分别保留来源，不互相替代"))
    if not (density_ok and viscosity_ok and dielectric_ok):
        reasons.append("液体密度/黏度/介电常数来源不完整，不能完成液体物性判定")

    waters_meta = plan.get("waters") or {}
    cl_values = []
    for rec in waters_meta.values():
        val = (rec or {}).get("chloride_mol_kg")
        if isinstance(val, (int, float)) and math.isfinite(val):
            cl_values.append(float(val))
    hyd = ((plan.get("physical") or {}).get("config") or {}).get("hydraulics") or {}
    hyd_ok = bool(
        hyd and waters_meta and len(cl_values) == len(waters_meta)
        and 10.0 <= requested_t <= 350.0
        and max(cl_values) <= 5.0 and min(cl_values) >= 0.0
        and 1e5 <= requested_p <= 5e7
        and isinstance(hyd.get("viscosity_Pa_s"), (int, float))
        and math.isfinite(hyd["viscosity_Pa_s"]) and hyd["viscosity_Pa_s"] > 0)
    check("hydraulic_proxy_domain", hyd_ok, dict(
        bounds=dict(temperature_C=[10.0, 350.0], chloride_mol_kg=[0.0, 5.0],
                    pressure_Pa=[1e5, 5e7]),
        temperature_C=requested_t, pressure_Pa=requested_p,
        feed_chloride_mol_kg=cl_values,
        viscosity_Pa_s=hyd.get("viscosity_Pa_s"),
        note="水力参考使用 IAPWS 纯水黏度×USGS NaCl 氯度代理修正（仅代理）",
    ))
    if not hyd_ok:
        reasons.append("请求点或供液氯度超出水力参考代理适用域，或缺少水力参考参数")

    gas = activity.get("gas") or {}
    gas_present = bool(gas.get("gas_present"))
    gas_ok = bool(
        not gas_present and not gas.get("eos_enabled")
        and gas.get("eos_code") == "-"
        and gas.get("eos_requested") in (None, "-"))
    check("gas_disabled_and_eos_not_applicable", gas_ok, dict(
        gas_present=gas_present,
        gas_components=gas.get("gas_components") or [],
        eos_enabled=gas.get("eos_enabled"), eos_code=gas.get("eos_code"),
        eos_requested=gas.get("eos_requested"),
        dissolved_volatiles_conserved=(gas.get("dissolved_volatiles") or {}).get("conserved"),
        policy=("液相受限时关闭独立气相和挥发流体；失活 EOS，不应用气相 EOS；"
                "溶解挥发物继续在液相组分中守恒"),
    ))
    if not gas_ok:
        reasons.append("存在独立气相/请求 EOS，固定 CT 单液相编译器不支持；须关闭气相或另行原生开发")

    # Local model selection mapping: only options with generation/readback
    # support are enabled; disabled entries stay visible with exact reasons.
    from frreact_core.geochemistry.v250.gem_design import generic_model
    # brothers.regenerate uses the default H contract for fixed CT designs.
    fixed_ct = bool(model) and not generic_model(model)
    local_mapping = {}
    for code in ("D", "H", "1", "3", "2", "Y", "U", "-"):
        desc = dict(AQUEOS[code])
        capability = bool(desc.get("supported"))
        current_readback = bool(aq_supported and aq_code == code)
        if capability and fixed_ct and code != "H":
            supported = False
            reason = "当前固定 CT 设计仅生成 H 模型。其他模型可在通用设计中配置。"
        elif capability:
            supported = True
            reason = (None if current_readback else
                      f"{code}/{desc.get('name')} 已有原生生成/求解契约；"
                      "当前绑定尚未按此模型/参数生成，切换将失效旧包并要求重建读回")
        else:
            supported = False
            reason = desc.get("note") or f"{code}/{desc.get('name')} 缺少参数与生成能力"
        local_mapping[code] = dict(
            kind="aqueous", code=code, name=desc.get("name"),
            key=desc.get("key"), native_key=desc.get("native_key"),
            native_name=desc.get("native_name"), sMod=desc.get("sMod"),
            generation_supported=supported, capability_supported=capability,
            current_native_readback=current_readback,
            supported_in_current_package=current_readback,
            reason=reason,
        )
    for code in ("-", "I", "U", "F", "P", "7", "E"):
        desc = gas_eos_descriptor(code, gas_enabled=False if code == "-" else True)
        capability = (code == "-") or (
            AQUEOS.get("H") is not None and bool((GAS_EOS.get(code) or {}).get("supported")))
        selected_here = bool(gas.get("eos_code") == code and gas.get("eos_supported"))
        local_mapping["gas:" + code] = dict(
            kind="gas", code=code, name=desc.get("name"),
            native_key=desc.get("native_key"), native_name=desc.get("native_name"),
            native_sMod=desc.get("native_sMod"),
            key=desc.get("key"),
            generation_supported=bool(capability),
            capability_supported=bool(capability),
            ct_projection_supported=(code == "-"),
            selected_in_current_spec=selected_here,
            effective_when_gas_disabled=(code == "-"),
            reason=("独立气相关闭时 EOS 强制禁用（仅禁用值 -）"
                    if code == "-" else
                    (desc.get("note") if not capability else
                     "独立气相/流体 EOS 可在独立化学/闭合单格体系生成并冷读回；"
                     "固定 CT 单液相投影保持关闭")),
        )
    check("local_choice_mapping", True, dict(
        mapping=local_mapping,
        note="选项列表对照 D/H/1 与 off/I/P/7 原生契约；目录项保留说明，未实现项不开放生成/提交"))

    status = "applicable" if all(x["ok"] for x in checks) and not reasons else "not_applicable"
    pressure_semantics = dict(
        formation_absolute_Pa=requested_p,
        formation_absolute_MPa=requested_p / 1e6,
        formation_absolute_bar=requested_p / 1e5,
        thermodynamic_reference_Pa=table_p,
        thermodynamic_reference_K=table.get("T_K"),
        reference_matches_requested=table_matches,
        note=("地层绝压用于阶段/边界条件；热力学参考压为导出表头 P/T；"
              "水力驱动压差由边界另算；孔容约束乘子只属于单格平衡约束，"
              "四者不互换（详见 preview_cell.pressure_semantics）"),
    )
    out = dict(
        schema="frreact.point-applicability/1",
        status=status,
        applicable=(status == "applicable"),
        engine=md.get("engine"),
        data_source=dict(
            id=(source or {}).get("id"), version=(source or {}).get("version"),
            sha256=(source or {}).get("sha256"),
            database=table.get("database"), database_version=table.get("version"),
            database_sha256=table.get("sha256"),
        ),
        requested=dict(
            temperature_C=requested_t, temperature_K=requested_t + 273.15,
            pressure_Pa=requested_p, pressure_MPa=requested_p / 1e6,
            pressure_bar=requested_p / 1e5,
        ),
        compiler=dict(
            window_C=list(window[:2]) if window else None,
            window_Pa=list(window[2:]) if window else None,
            within=within_window, detail=window_detail,
        ),
        pressure_semantics=pressure_semantics,
        checks=checks,
        reasons=reasons,
        water_activity_model=dict(
            code=aq.get("code"), name=aq.get("name"),
            background=aq.get("background"), mode=aq.get("mode"),
            params=aq.get("params"), parameters=aq.get("parameters"),
            parameter_warnings=aq.get("parameter_warnings") or [],
            parameter_error=aq.get("parameter_error"),
            capability_supported=aq.get("capability_supported"),
            native_verified=aq.get("native_verified"),
            effective=aq_effective, requested_code=aq.get("requested_code"),
            requested_name=aq.get("requested_name"),
            supported=aq.get("supported"), conflict=aq.get("conflict"),
            conflict_reason=aq.get("conflict_reason"),
            unsupported_reason=aq.get("unsupported_reason"),
            guidance_max_I=aq.get("guidance_max_I"),
        ),
        salinity=salinity,
        water_activity=water_activity,
        liquid_properties=dict(
            density=liquid.get("density"),
            viscosity=liquid.get("viscosity"),
            dielectric=liquid.get("dielectric"),
            independence=liquid.get("independence"),
        ),
        phase_separation=dict(
            psat_Pa=psat, single_liquid=single_liquid,
            margin_Pa=(requested_p - psat) if isinstance(psat, (int, float)) else None,
            gas_policy=gas,
            liquid_restricted=not single_liquid,
        ),
        local_choice_mapping=local_mapping,
        record_audit=audit,
        record_audit_error=audit_error,
        coverage_claimed=False,
        extension_requirements=((audit or {}).get("extension_requirements") or []),
        note=("本报告为逐点判定与可追溯证据；applicable 不等于全部单格/阶段已通过，"
              "不构成高温延伸覆盖声明。"),
    )
    if table.get("balance_basis") and requested_t >= 355.:
        from frreact_core.geochemistry.v250.gem_redox import HIGH_T_NOTE
        out["note"] += HIGH_T_NOTE
    return out


# ---------------------------------------------------------------------------
# BCC accounting: water, solid inventory, spatial permissions
# ---------------------------------------------------------------------------

def bcc_accounting(spec):
    plan = spec.get("gem_ct") or {}
    table = plan.get("table") or {}
    rows = _table_rows(spec)
    row_by_key = {r.get("key"): r for r in rows}
    waters_meta = plan.get("waters") or {}
    water_rows = []
    for key, sol in (spec.get("solutions") or {}).items():
        comp = dict((sol or {}).get("composition") or {})
        wm = waters_meta.get(key) or {}
        ns = _native_water_summary(wm)
        water_rows.append(dict(
            key=key, name=(sol or {}).get("name"), unit=(sol or {}).get("unit"),
            source=(sol or {}).get("source"), inventory_mol_kgw=comp,
            inventory_sum_mol_kgw=sum(float(v) for v in comp.values() if isinstance(v, (int, float))),
            charge_mol_eq=wm.get("charge_mol_eq"),
            pH=wm.get("pH"), ionic_strength=wm.get("ionic_strength"),
            density_kg_m3=wm.get("density_kg_m3"),
            chloride_mol_kg=wm.get("chloride_mol_kg"),
            free_water_mol=wm.get("free_water_mol"),
            solution_m3=wm.get("solution_m3"),
            native_available=ns.get("available"),
            native_bIC=ns.get("bIC"),
            native_max_rMB=ns.get("max_rMB"),
            native_species_count=ns.get("species_count"),
            water_activity=ns.get("water_activity") if ns.get("available") else None,
            native_reason=ns.get("reason"),
        ))
    # Solid rows and class inventory split.
    class_inv = spec.get("class_inventory_mol") or {}
    solid_rows = []
    closure_inv = []
    for mineral in spec.get("minerals") or []:
        if not isinstance(mineral, dict):
            continue
        name = mineral.get("name")
        per_class = {}
        for label, inv in class_inv.items():
            if isinstance(inv, dict) and name in inv:
                per_class[str(label)] = inv.get(name)
        class_sum = sum(float(v) for v in per_class.values() if isinstance(v, (int, float)))
        initial = mineral.get("inventory_mol")
        row = row_by_key.get(name) or {}
        delta = (class_sum - float(initial)) if isinstance(initial, (int, float)) else None
        closure_inv.append(dict(mineral=name, initial_mol=initial,
                                class_sum_mol=class_sum, delta_mol=delta))
        solid_rows.append(dict(
            mineral=name, inventory_mol=initial, permission=mineral.get("permission"),
            class_inventory_mol=per_class, class_sum_mol=class_sum,
            closure_delta_mol=delta, molar_volume_m3_mol=mineral.get("molar_volume_m3_mol"),
            atoms=row.get("atoms"), formula_label=row.get("label"),
            in_table=bool(row), solid_fraction_by_material={
                str(m.get("label")): ((m.get("solid_mineral_fractions") or {}).get(name))
                for m in (spec.get("materials") or []) if isinstance(m, dict)
            },
        ))
    # Spatial permissions by material and by fixed group.
    spatial_materials = []
    for mat in spec.get("materials") or []:
        if not isinstance(mat, dict):
            continue
        label = str(mat.get("label"))
        inv = class_inv.get(label) or {}
        inv_nonzero = {k: v for k, v in inv.items()
                       if isinstance(v, (int, float)) and v != 0}
        rules = mat.get("phase_rules") or {}
        allowed_dissolve = []
        allowed_sites = []
        volume_phases = []
        for phase, rule in rules.items():
            if not isinstance(rule, dict):
                continue
            if mat.get("hydraulic_domain") == "可达" and rule.get("dissolve"):
                allowed_dissolve.append(phase)
            if mat.get("hydraulic_domain") == "可达" and rule.get("site") is not None:
                allowed_sites.append(phase)
            if rule.get("volume") and mat.get("hydraulic_domain") == "可达":
                volume_phases.append(phase)
        spatial_materials.append(dict(
            label=label, name=mat.get("name"), material_kind=mat.get("material_kind"),
            hydraulic_domain=mat.get("hydraulic_domain"),
            accessible=(mat.get("hydraulic_domain") == "可达"),
            flow_enabled=mat.get("flow_enabled"),
            restricted_precipitation_phases=list(mat.get("restricted_precipitation_phases") or []),
            class_inventory_mol=inv_nonzero, class_inventory_sum_mol=sum(inv_nonzero.values()),
            solid_mineral_fractions=dict(mat.get("solid_mineral_fractions") or {}),
            allowed_dissolve_phases=allowed_dissolve,
            precipitation_site_phases=allowed_sites,
            volume_feedback_phases=volume_phases,
            porosity=mat.get("porosity"),
            phase_rules=rules,
        ))
    spatial_groups = []
    permissions = plan.get("permissions") or {}
    systems = plan.get("systems") or {}
    for key, phases in permissions.items():
        b = (systems.get(key) or {}).get("binding") or {}
        sr = b.get("system") or {}
        spatial_groups.append(dict(
            group=key, components=list(sr.get("components") or []),
            permitted_phases=list(phases or []),
            species_count=len(sr.get("species") or []),
            system_sha256=b.get("sha256"), binding_entry=b.get("entry"),
            source=b.get("source"),
        ))
    initial = plan.get("initial") or {}
    volume = plan.get("volume") or {}
    init_summary = load_initial_summary(spec)
    init_data = init_summary.get("data") or {}
    held = {k: v for k, v in (initial.get("held_isolated_mol") or {}).items() if v}
    omitted = {k: v for k, v in (initial.get("omitted_accessible_mol") or {}).items() if v}
    max_delta = max((abs(r["delta_mol"]) for r in closure_inv
                     if isinstance(r.get("delta_mol"), (int, float))), default=0.0)
    mobile = init_data.get("mobile_m3", initial.get("mobile_m3"))
    film = init_data.get("film_m3", initial.get("film_m3"))
    pore = init_data.get("pore_m3", initial.get("pore_m3"))
    closure = dict(
        class_inventory_max_delta_mol=max_delta,
        class_inventory_closed=bool(max_delta < 1e-12),
        mobile_m3=mobile, film_m3=film, pore_m3=pore,
        initial_summary_verified=bool(init_summary.get("available")),
        initial_summary_sha256=init_summary.get("actual_sha256"),
        initial_summary_path=init_summary.get("path"),
        initial_summary_reason=init_summary.get("reason"),
        mobile_plus_film_m3=(mobile + film) if isinstance(mobile, (int, float)) and
        isinstance(film, (int, float)) else None,
        pore_matches_sum=(abs((mobile + film) - pore) < 1e-18)
        if all(isinstance(x, (int, float)) for x in (mobile, film, pore)) else None,
        original_pore_m3=volume.get("original_pore_m3"),
        projected_pore_m3=volume.get("projected_pore_m3"),
        retained_fraction=volume.get("retained_fraction"),
        film_cells=volume.get("film_cells"),
        held_isolated_nonzero=held, omitted_accessible_nonzero=omitted,
        gas_disabled=(not bool((spec.get("gas") or {}).get("enabled"))),
        note="BCC 按水（各供液与 native bIC/水活度）、固体库存（总量及分区）和空间权限分账。",
    )
    # Structured BCC tables (fluid / solid / units / IC / charge / dry mass /
    # accessible and isolated pools / volumes) kept alongside the legacy keys.
    table_species = {r.get("key"): r for r in table.get("species") or []
                     if isinstance(r, dict)}
    t_k = table.get("T_K")
    p_pa = table.get("P_Pa")
    psat = table.get("Psat_Pa")
    unit_conversions = dict(
        temperature={"K": (float(t_k) if isinstance(t_k, (int, float)) else None),
                     "C_to_K": "K = C + 273.15",
                     "K_to_C": "C = K - 273.15"},
        pressure={"Pa": p_pa,
                  "MPa": (p_pa / 1e6) if isinstance(p_pa, (int, float)) else None,
                  "bar": (p_pa / 1e5) if isinstance(p_pa, (int, float)) else None,
                  "MPa_to_Pa": "Pa = MPa * 1e6",
                  "bar_to_Pa": "Pa = bar * 1e5"},
        amount={"mol": 1.0, "umol": 1e6, "mol_to_umol": "umol = mol * 1e6"},
        concentration={"molality": "mol/kg water (配方 mol/kgw)",
                       "extensive_mol": "molality * recipe dose kg water"},
        volume={"m3": 1.0, "cm3": 1e6, "m3_per_mol": 1.0},
    )
    conditions = dict(
        temperature_C=(t_k - 273.15) if isinstance(t_k, (int, float)) else None,
        temperature_K=t_k, pressure_Pa=p_pa,
        pressure_MPa=(p_pa / 1e6) if isinstance(p_pa, (int, float)) else None,
        pressure_bar=(p_pa / 1e5) if isinstance(p_pa, (int, float)) else None,
        Psat_Pa=psat,
        liquid_stable=(bool(isinstance(p_pa, (int, float)) and isinstance(psat, (int, float))
                            and p_pa > psat) if psat is not None else None),
        database=table.get("database"), database_sha256=table.get("sha256"),
        table_sha256=(plan.get("inputs") or {}).get("source", {}).get("sha256")
        if isinstance((plan.get("inputs") or {}).get("source"), dict) else None,
    )
    # Enrich per-solid rows with units, IC atoms, mass/volume, accessible and
    # isolated pools (existing keys are unchanged).
    held_by_name = dict(initial.get("held_isolated_mol") or {})
    omitted_by_name = dict(initial.get("omitted_accessible_mol") or {})
    for row in solid_rows:
        mineral = row.get("mineral")
        spec_row = table_species.get(mineral) or {}
        inv = row.get("inventory_mol")
        mass_mol = spec_row.get("mass_kg_mol")
        vol_mol = row.get("molar_volume_m3_mol")
        if vol_mol is None:
            vol_mol = spec_row.get("V_m3_mol")
        row.update(
            inventory_umol=(inv * 1e6 if isinstance(inv, (int, float)) else None),
            molar_mass_kg_mol=mass_mol,
            inventory_mass_kg=(inv * mass_mol if isinstance(inv, (int, float))
                               and isinstance(mass_mol, (int, float)) else None),
            stock_volume_m3=(inv * vol_mol if isinstance(inv, (int, float))
                             and isinstance(vol_mol, (int, float)) else None),
            accessible_mol=inv,
            held_isolated_mol=float(held_by_name.get(mineral, 0.0) or 0.0),
            omitted_accessible_mol=float(omitted_by_name.get(mineral, 0.0) or 0.0),
            formula=spec_row.get("label"), charge=spec_row.get("charge"),
            state=spec_row.get("state"), model=spec_row.get("model"),
            ic_atoms=spec_row.get("atoms"),
            unit_inventory="mol",
        )
    # Per-element IC / charge table (fluid recipes and solid stock).
    valences = table.get("valence") or {}
    elements = sorted(set(valences) | {
        e for r in table.get("species") or [] for e in (r.get("atoms") or {})
        if e != "O"
    })
    ic_rows = []
    water_by_key = {w.get("key"): w for w in water_rows}
    for el in elements:
        solids_mol = {}
        for row in solid_rows:
            atoms = row.get("ic_atoms") or {}
            n = atoms.get(el, 0.0)
            inv = row.get("accessible_mol")
            if n and isinstance(inv, (int, float)) and inv:
                solids_mol[row["mineral"]] = inv * n
        ic_rows.append(dict(
            element=el, valence=valences.get(el),
            water_mol_kgw={k: ((w.get("inventory_mol_kgw") or {}).get(el))
                           for k, w in water_by_key.items()},
            solid_mol=solids_mol,
            solid_mol_total=sum(solids_mol.values()),
            template_total_mol=(plan.get("template_totals") or {}).get(el),
            unit="mol (solid) / mol/kgw (water)",
        ))
    charge_rows = []
    for w in water_rows:
        comp = w.get("inventory_mol_kgw") or {}
        charge_rows.append(dict(
            key=w.get("key"), charge_mol_eq=w.get("charge_mol_eq"),
            computed_from_composition_mol_eq=None if table.get("balance_basis") else sum(
                float(v) * float(valences.get(el, 0.0) or 0.0)
                for el, v in comp.items() if isinstance(v, (int, float))),
            neutrality_axis="Zz", unit="mol eq per kg water",
            note="原生水溶液以 Zz 零电荷轴守恒；原生 bIC/残差见水量表。"))
    dry_known = bool(isinstance(spec.get("dry_kg"), (int, float)))
    spec_dry = spec.get("dry_kg") if dry_known else initial.get("dry_kg")
    calc_dry = sum(float(r.get("inventory_mass_kg") or 0.0) for r in solid_rows
                   if isinstance(r.get("inventory_mass_kg"), (int, float)))
    dry_mass = dict(
        spec_dry_kg=spec_dry,
        computed_from_inventory_kg=calc_dry,
        delta_kg=(calc_dry - float(spec_dry)
                  if isinstance(spec_dry, (int, float)) else None),
        unit="kg", note="干质量按当前活性固相库存与标准表摩尔质量求和；原岩账另有独立干质量。",
    )
    stock_transfer = deepcopy(initial.get("stock_transfer"))
    accessible_isolated = dict(
        accessible_mapped_mol=deepcopy(plan.get("initial_mol") or {}),
        held_isolated_nonzero=held, omitted_accessible_nonzero=omitted,
        held_isolated_total_mol=sum(float(v) for v in held.values()),
        omitted_accessible_total_mol=sum(float(v) for v in omitted.values()),
        referenced_pools=dict(
            mapped_mol=deepcopy((init_data.get("rock") or {}).get("mapped_mol")
                                if isinstance(init_data.get("rock"), dict) else None),
            isolated_mol=deepcopy((init_data.get("rock") or {}).get("pools", {}).get("isolated")
                                  if isinstance(init_data.get("rock"), dict)
                                  and isinstance(init_data.get("rock", {}).get("pools"), dict)
                                  else None)),
        stock_transfer=stock_transfer,
        stock_transfer_present=bool(stock_transfer),
        note=("active/accessible 为 plan.initial_mol；held_isolated 与 omitted_accessible "
              "单列且不混入活性库存（stock_transfer 若存在按原凭据记录）。"),
    )
    volumes = dict(
        unit="m3",
        mobile_m3=mobile, film_m3=film, pore_m3=pore,
        original_pore_m3=volume.get("original_pore_m3"),
        projected_pore_m3=volume.get("projected_pore_m3"),
        retained_fraction=volume.get("retained_fraction"),
        film_cells=volume.get("film_cells"),
        reference_solid_m3=plan.get("reference_solid_m3"),
        solid_inventory_volume_m3=sum(
            float(r.get("stock_volume_m3") or 0.0) for r in solid_rows),
        water_recipe_solution_m3={
            k: ((w.get("solution_m3") if w.get("solution_m3") is not None
                 else (waters_meta.get(k) or {}).get("solution_m3")))
            for k, w in water_by_key.items()},
        water_free_water_mol={k: w.get("free_water_mol") for k, w in water_by_key.items()},
        water_recipe_unit="m3 solution per kg water; mol free water per kg water",
        projected_contact_rule=("initial W 按投影后格孔容 / recipe solution_m3 剂量装填；"
                                 "原 CT NPZ 的 free_water_kg 单列为 original，不用于覆盖投影后水"),
    )
    return dict(schema="frreact.bcc-accounting/1", water=water_rows, solid=solid_rows,
                spatial_materials=spatial_materials, spatial_groups=spatial_groups,
                closure=closure, class_inventory_mol=deepcopy(class_inv),
                initial_mol=deepcopy(plan.get("initial_mol") or {}),
                template_totals=deepcopy(plan.get("template_totals") or {}),
                unit_conversions=unit_conversions, conditions=conditions,
                ic=ic_rows, charge=charge_rows, dry_mass=dry_mass,
                accessible_isolated=accessible_isolated, volumes=volumes,
                tables=dict(
                    fluid_columns=["key", "name", "unit", "inventory_mol_kgw", "charge_mol_eq",
                                   "pH", "ionic_strength", "density_kg_m3", "solution_m3",
                                   "free_water_mol", "water_activity", "native_available"],
                    solid_columns=["mineral", "inventory_mol", "inventory_umol",
                                   "accessible_mol", "held_isolated_mol",
                                   "omitted_accessible_mol", "permission", "atoms", "formula",
                                   "molar_volume_m3_mol", "stock_volume_m3", "inventory_mass_kg"],
                    ic_columns=["element", "valence", "water_mol_kgw", "solid_mol",
                                "solid_mol_total", "template_total_mol"],
                    charge_columns=["key", "charge_mol_eq", "computed_from_composition_mol_eq",
                                    "neutrality_axis"],
                    volumes_columns=["mobile_m3", "film_m3", "pore_m3", "original_pore_m3",
                                     "projected_pore_m3", "retained_fraction", "film_cells",
                                     "reference_solid_m3", "solid_inventory_volume_m3"]),
                )


# ---------------------------------------------------------------------------
# Single-cell equilibrium preview (in memory only; no formal A0)
# ---------------------------------------------------------------------------

def _resolve_stage(spec, stage):
    stages = spec.get("stages") or []
    if isinstance(stage, int):
        if not 0 <= stage < len(stages):
            raise ValueError("阶段索引超出范围")
        return stage, stages[stage]
    if isinstance(stage, dict):
        return None, stage
    text = str(stage)
    for i, rec in enumerate(stages):
        if isinstance(rec, dict) and (str(rec.get("fluid")) == text or str(i) == text):
            return i, rec
    raise ValueError(f"找不到阶段 {stage!r}")


def _resolve_material(spec, label):
    for mat in spec.get("materials") or []:
        if str((mat or {}).get("label")) == str(label):
            return mat
    raise ValueError(f"找不到材料 {label!r}")


def _select_preview_group(spec, fluid_key, domain, material, stock):
    plan = spec.get("gem_ct") or {}
    systems = plan.get("systems") or {}
    permissions = plan.get("permissions") or {}
    waters = plan.get("waters") or {}
    feed = dict((waters.get(fluid_key) or {}).get("inventory") or {})
    # If feed native missing, fall back to solutions composition.
    if not feed:
        feed = dict(((spec.get("solutions") or {}).get(fluid_key) or {}).get("composition") or {})
    if not feed:
        raise ValueError(f"找不到供液 {fluid_key!r}")
    feed_elements = {k for k, v in feed.items() if isinstance(v, (int, float)) and v > 0}
    stock_phases = {k for k, v in stock.items() if isinstance(v, (int, float)) and v > 0}
    candidates = []
    for key, rec in systems.items():
        if not str(key).startswith(domain + "-"):
            continue
        b = (rec or {}).get("binding") or {}
        sr = b.get("system") or {}
        comps = set(sr.get("components") or [])
        phases = set(permissions.get(key) or [])
        if not feed_elements <= comps:
            continue
        if stock_phases and not stock_phases <= phases:
            continue
        if domain == "mobile":
            # Prefer the water-only partition when no reactive stock belongs to
            # the material; otherwise prefer the partition containing stock.
            if stock_phases:
                pref = 0 if stock_phases <= phases and len(phases) > 0 else 2
            else:
                pref = 0 if not phases else 1
        else:
            pref = 0
        candidates.append((pref, len(comps), len(phases), key))
    if not candidates:
        return None, dict(feed_elements=sorted(feed_elements),
                          stock_phases=sorted(stock_phases),
                          reason="no_partition_covers_feed_and_stock")
    candidates.sort()
    return candidates[0][3], dict(feed_elements=sorted(feed_elements),
                                  stock_phases=sorted(stock_phases))


def preview_material_recipe(spec, stage, domain="mobile", material_label=1, cell_id=0, *,
                            decisions=None, solve=True):
    """Single-cell equilibrium preview by stage/domain/material.

    Uses only stored inputs and native bindings, solves in memory with a
    normalization of 1 kg water, and never writes formal A0 or revision files.
    """
    result = dict(
        schema="frreact.single-cell-preview/1",
        preview_kind="material_recipe",
        grid_cell=False,
        scale="material_recipe_1kg_water",
        ok=False, errors=[], warnings=[], stage=stage, domain=domain,
        material_label=str(material_label), cell_id=cell_id,
        writes_formal_a0=False, writes_files=False,
        normalization=("1 kg water material recipe (mol/kgw); NOT a true grid cell "
                        "and not its voxel water/stock ratio; cell_id is only a "
                        "native trial label"),
        note=("Legacy material-scale recipe tool. For real CT contact construction "
              "use preview_cell (preview_kind=grid_cell)."),
    )
    if (spec.get("chemistry_engine") or ("GEMS3K" if "gem_ct" in spec else "")) != "GEMS3K":
        result["errors"].append("单格平衡预览当前仅支持 GEMS3K 固定 CT 模型")
        return result
    md = decisions or default_decisions(spec)
    if md.get("invalidated_native"):
        result["errors"].append("原生包已失效：数据源或水相模型变化后须重新生成，不能预览")
        result["invalidated"] = True
        return result
    plan = spec.get("gem_ct")
    if not isinstance(plan, dict) or not isinstance(plan.get("systems"), dict):
        result["errors"].append("缺少 GEMS3K 原生分区体系")
        return result
    if domain not in ("mobile", "film"):
        result["errors"].append("域须为 mobile 或 film")
        return result
    try:
        stage_idx, stage_rec = _resolve_stage(spec, stage)
    except ValueError as exc:
        result["errors"].append(str(exc))
        return result
    if not isinstance(stage_rec, dict):
        result["errors"].append("阶段记录无效")
        return result
    fluid_key = str(stage_rec.get("fluid"))
    result["fluid_key"] = fluid_key
    result["stage_index"] = stage_idx
    stage_T = stage_rec.get("temperature_C")
    result["stage_temperature_C"] = stage_T
    try:
        material = _resolve_material(spec, material_label)
    except ValueError as exc:
        result["errors"].append(str(exc))
        return result
    result["material_name"] = material.get("name")
    result["hydraulic_domain"] = material.get("hydraulic_domain")
    result["material_kind"] = material.get("material_kind")
    if material.get("hydraulic_domain") != "可达":
        result["errors"].append("材料不可达，无水相接触权限")
        result["missing_phases"] = [dict(phase=None, reason="material_inaccessible",
                                         detail=f"材料 {material_label} 的化学接触不可达")]
        return result
    if not isinstance(cell_id, int) or cell_id < 0:
        result["errors"].append("cell_id 须为非负整数")
        return result
    table = plan.get("table") or {}
    # Material stock: mobile uses per-class mineral inventory; film starts at zero.
    class_inv = (spec.get("class_inventory_mol") or {}).get(str(material_label)) or {}
    raw_stock = {} if domain == "film" else {
        str(k): float(v) for k, v in class_inv.items()
        if isinstance(v, (int, float)) and v > 0
    }
    group, selection_info = _select_preview_group(spec, fluid_key, domain, material, raw_stock)
    result["selection_info"] = selection_info
    if group is None:
        result["errors"].append("找不到覆盖该供液与材料库存的固定分区分组")
        return result
    rec = plan["systems"][group]
    binding = rec.get("binding")
    identity = rec.get("identity")
    result["group"] = group
    result["binding_sha256"] = (binding or {}).get("sha256")
    result["system_sha256"] = ((binding or {}).get("system") or {}).get("sha256")
    result["native_identity"] = deepcopy(identity)
    # Permission and missing-phase accounting against material and group.
    model_phases = list((plan.get("model") or {}).get("phases") or [])
    permissions = plan.get("permissions") or {}
    group_allowed = set(permissions.get(group) or [])
    rows = _table_rows(spec)
    key_by_label = {}
    for row in rows:
        key_by_label.setdefault(row.get("label"), row.get("key"))
        key_by_label.setdefault(row.get("key"), row.get("key"))
    minerals = {m.get("name"): m for m in (spec.get("minerals") or [])
                if isinstance(m, dict)}
    rules = material.get("phase_rules") or {}
    restricted = set(material.get("restricted_precipitation_phases") or [])
    missing = []
    permitted = {}
    accessible = material.get("hydraulic_domain") == "可达"
    model_dissolve_only = set((plan.get("model") or {}).get("dissolution_only") or [])
    for phase in model_phases:
        in_table = any(r.get("key") == phase for r in rows if r.get("state") == "Solid")
        in_group = phase in group_allowed
        rule = rules.get(phase)
        info = minerals.get(phase) or {}
        perm_mode = info.get("permission") or "equilibrium"
        if not in_table:
            missing.append(dict(phase=phase, reason="missing_table_record",
                                detail="热力学表缺少该固相记录"))
            permitted[phase] = dict(dissolve=False, precipitate=False,
                                    reason="missing_table_record")
            continue
        if not in_group:
            missing.append(dict(phase=phase, reason="not_in_domain_group",
                                detail=f"固定分区 {group} 不包含该相（缺相或域权限限制）"))
            permitted[phase] = dict(dissolve=False, precipitate=False,
                                    reason="not_in_domain_group")
            continue
        if rule is None:
            missing.append(dict(phase=phase, reason="no_material_phase_rule",
                                detail="材料未配置该相规则"))
            permitted[phase] = dict(dissolve=False, precipitate=False,
                                    reason="no_material_phase_rule")
            continue
        dissolve_ok = bool(accessible and rule.get("dissolve")
                           and perm_mode in ("equilibrium", "dissolve_only"))
        site = rule.get("site")
        precip_ok = bool(accessible and site is not None
                         and perm_mode in ("equilibrium", "precipitate_only"))
        reason = None
        if phase in restricted:
            if not (precip_ok and rule.get("volume") and accessible):
                precip_ok = False
                reason = "restricted_precipitation_requires_site_volume_access"
        if phase in model_dissolve_only:
            precip_ok = False
        if not dissolve_ok and not precip_ok:
            reason = reason or "material_or_mineral_permission_excludes_phase"
            missing.append(dict(phase=phase, reason=reason,
                                detail="当前域/材料不允许溶解或沉淀该相"))
        permitted[phase] = dict(dissolve=dissolve_ok, precipitate=precip_ok,
                                site=site, volume=bool(rule.get("volume")),
                                permission=perm_mode, reason=reason)
    result["phase_permissions"] = permitted
    result["missing_phases"] = missing
    # Additional missing records: selected/table solids not in model phases.
    selected_end = md.get("endmembers") or md.get("endmembers_available") or []
    for phase in sorted(set(selected_end) - set(model_phases)):
        missing.append(dict(phase=phase, reason="not_in_model_phases",
                            detail="已选端元不在当前模型相清单中"))
    # Feed aqueous dictionary for native trial.
    waters_meta = plan.get("waters") or {}
    feed = dict((waters_meta.get(fluid_key) or {}).get("inventory") or {})
    if not feed:
        feed = dict(((spec.get("solutions") or {}).get(fluid_key) or {}).get("composition") or {})
    try:
        from frreact_core.geochemistry.v250.gem_ct_batch import Audit
        from frreact_core.geochemistry.v250.gem_node import GemNode
    except (ImportError, OSError) as exc:
        result["errors"].append("无法导入原生平衡接口: " + str(exc))
        return result
    try:
        with GemNode(binding) as node:
            tmpl = node.dump()
            audit = Audit(binding, tmpl, table)
            aq = {k: float(feed.get(k, 0.0) if isinstance(feed.get(k), (int, float)) else 0.0)
                  for k in audit.names[:-1]}
            # Elements in feed that the group lacks would be silently dropped.
            dropped = sorted(set(feed) - set(audit.names[:-1]) - {"Zz"})
            if dropped:
                result["errors"].append("供液元素不在该分区独立组分中: " + "、".join(dropped))
                return result
            # Stock dict must contain exactly all exported solids in the group.
            stock = {k: 0.0 for k in audit.solids}
            for key, val in raw_stock.items():
                mapped = key_by_label.get(key, key)
                if mapped in stock:
                    stock[mapped] = float(val)
                elif val:
                    result["errors"].append(f"材料库存 {key} 不在该分区固相中")
            if result["missing_phases"]:
                # Positive stock excluded by permissions cannot be silently dropped.
                for miss in list(result["missing_phases"]):
                    phase = miss.get("phase")
                    if phase and float(raw_stock.get(phase, 0.0)) > 0 and miss.get("reason") != "not_in_model_phases":
                        result["errors"].append(f"材料库存 {phase} 缺少可用原生相: {miss.get('reason')}")
            if result["errors"]:
                return result
            # GEMS3K requires every system component to have a positive input
            # amount (> pa_DB). A pore/film material can legitimately start with
            # zero of a component that exists in the fixed group (for example
            # Al in a mineral-free region). Add an explicit, auditable numeric
            # floor for preview only; never write it into a formal A0/revision.
            zero_axes = {}
            floor = 1.0e-12
            for j, name in enumerate(audit.names[:-1]):
                total = float(aq.get(name, 0.0))
                for k, phase in enumerate(audit.solids):
                    amount = float(stock.get(phase, 0.0))
                    if amount:
                        total += amount * float(audit.A[audit.n + k, j])
                if total <= 0.0:
                    aq[name] = floor
                    zero_axes[name] = floor
            if zero_axes:
                result["zero_initial_component_floor"] = zero_axes
                result["warnings"].append(
                    "预览中以下组分的初始总量为 0，GEMS3K 要求正输入量；仅为数值预览加入 "
                    f"{floor:g} mol/kgw 下界（不写正式 A0）："
                    + ", ".join(sorted(zero_axes)))
            q = audit.trial(tmpl, int(cell_id), aq, stock, [])
            q = dict(q)
            q["dll"] = list(q["dll"])
            q["dul"] = list(q["dul"])
            n_aq = audit.n
            phase_bounds = {}
            for j, phase in enumerate(audit.solids, start=n_aq):
                perm = permitted.get(phase) or {}
                amount = float(stock.get(phase, 0.0))
                dis = bool(perm.get("dissolve"))
                pre = bool(perm.get("precipitate"))
                if dis and pre and phase not in model_dissolve_only:
                    q["dll"][j] = 0.0
                    # keep template upper bound (1e6) for equilibrium precipitation
                    phase_bounds[phase] = dict(lower_mol=0.0,
                                               upper_mol=float(q["dul"][j]),
                                               mode="equilibrium")
                elif dis and not pre:
                    q["dll"][j] = 0.0
                    q["dul"][j] = amount
                    phase_bounds[phase] = dict(lower_mol=0.0, upper_mol=amount,
                                               mode="dissolve_only")
                elif pre and not dis:
                    if amount > 0:
                        # Protected stock cannot be represented by separate stock
                        # and precipitation in one native DC; hold it fixed and
                        # record this explicit preview restriction.
                        q["dll"][j] = amount
                        q["dul"][j] = amount
                        result["warnings"].append(
                            f"相 {phase} 有库存但材料只允许沉淀；预览中固定库存，不模拟新增沉淀")
                        phase_bounds[phase] = dict(lower_mol=amount, upper_mol=amount,
                                                   mode="protected_stock_fixed")
                    else:
                        q["dll"][j] = 0.0
                        phase_bounds[phase] = dict(lower_mol=0.0,
                                                   upper_mol=float(q["dul"][j]),
                                                   mode="precipitate_only")
                else:
                    q["dll"][j] = 0.0
                    q["dul"][j] = 0.0
                    phase_bounds[phase] = dict(lower_mol=0.0, upper_mol=0.0,
                                               mode="excluded")
            result["phase_bounds"] = phase_bounds
            result["valid_ic"] = dict(zip(audit.names, q["bIC"]))
            result["bIC"] = list(q["bIC"])
            result["dul"] = list(q["dul"])
            result["dll"] = list(q["dll"])
            if not solve:
                result["ok"] = True
                result["preview_only"] = "trial constructed; solve skipped"
                return result
            out, stats = node.solve(q)
            result["solver_status"] = stats
            result["status_code"] = out.get("NodeStatusCH")
            result["temperature_C"] = out.get("TK", 273.15) - 273.15
            result["pressure_Pa"] = out.get("P")
            result["temperature_matches_stage"] = (
                abs(result["temperature_C"] - float(stage_T)) < 1e-6
                if isinstance(stage_T, (int, float)) else None)
            result["pH"] = out.get("pH")
            result["ionic_strength"] = out.get("IS")
            result["residual_max_rMB"] = (max(abs(float(x)) for x in out.get("rMB", []))
                                          if out.get("rMB") else None)
            check_ok = False
            try:
                metrics = audit.check(q, out, 1.0)
                check_ok = True
                result["residuals"] = dict(
                    mole_charge_balance=metrics[0], oxygen_balance=metrics[1],
                    charge_axis=metrics[2], affinity_gap=metrics[3],
                    rMB_max=result["residual_max_rMB"], passed=True)
                result["check_ok"] = True
                if audit.redox:
                    result["redox"] = audit.redox_state(out)
                    if result["temperature_C"] >= 355.:
                        from frreact_core.geochemistry.v250.gem_redox import HIGH_T_NOTE
                        result["warnings"].append(HIGH_T_NOTE)
            except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
                result["check_ok"] = False
                result["residuals"] = dict(rMB_max=result["residual_max_rMB"],
                                           passed=False, error=str(exc))
                result["errors"].append("原生残差/互补检查未通过: " + str(exc))
            # Compose DC, mass, volume and saturation states.
            xdc = [float(x) for x in out.get("xDC", [])]
            xph = [float(x) for x in out.get("xPH", [])]
            omph = [float(x) for x in out.get("omPH", [])]
            vps = [float(x) for x in out.get("vPS", [])]
            mps = [float(x) for x in out.get("mPS", [])]
            aqueous_dc = []
            for i in range(n_aq):
                label = audit.labels[i]
                amount = xdc[i] if i < len(xdc) else None
                aqueous_dc.append(dict(species=label, amount_mol_kgw=amount))
            solid_dc = []
            for i in range(n_aq, len(audit.labels)):
                label = audit.labels[i]
                solid_dc.append(dict(species=label,
                                     amount_mol_kgw=xdc[i] if i < len(xdc) else None))
            result["DC"] = dict(aqueous=aqueous_dc, solid=solid_dc,
                                aqueous_labels=[d["species"] for d in aqueous_dc],
                                solid_labels=[d["species"] for d in solid_dc])
            aqueous_mass = mps[0] if mps else None
            aqueous_volume = vps[0] if vps else None
            solid_mass = sum(xdc[i] * float(audit.mass[i])
                             for i in range(n_aq, len(xdc))) if len(xdc) == len(audit.mass) else None
            solid_volume = sum(xdc[i] * float(audit.volume[i])
                               for i in range(n_aq, len(xdc))) if len(xdc) == len(audit.volume) else None
            water_index = n_aq - 1
            water_mol = xdc[water_index] if water_index < len(xdc) else None
            result["amounts"] = dict(
                normalization="mol/kg water (native extensive scale per 1 kg H2O basis)",
                water_mol=water_mol,
                aqueous_dc_sum_mol=sum(xdc[:n_aq]) if xdc else None,
                solid_dc_sum_mol=sum(xdc[n_aq:]) if xdc else None,
                total_dc_sum_mol=sum(xdc) if xdc else None,
                aqueous_component_sums={k: v for k, v in zip(audit.names, q["bIC"])},
            )
            result["mass_kg"] = dict(
                aqueous=aqueous_mass,
                solid=solid_mass,
                total=out.get("Ms"),
                per_kg_water_basis=True,
            )
            result["volume_m3"] = dict(
                aqueous=aqueous_volume,
                solid=solid_volume,
                total=out.get("Vs"),
                per_kg_water_basis=True,
            )
            # Saturation/phase states.
            saturation = []
            group_solids = list(audit.solids)
            for phase in model_phases:
                if phase in group_solids:
                    idx = group_solids.index(phase)
                    amount = xph[1 + idx] if 1 + idx < len(xph) else None
                    si = omph[1 + idx] if 1 + idx < len(omph) else None
                    if si is not None and isinstance(si, (int, float)):
                        if amount is not None and amount > 1e-12:
                            state = "present"
                        elif si > 1e-7:
                            state = "supersaturated"
                        elif si >= -1e-7:
                            state = "at_boundary"
                        else:
                            state = "undersaturated"
                    else:
                        state = "unknown"
                    rec_row = next((r for r in rows
                                    if r.get("key") == phase and r.get("state") == "Solid"), {})
                    saturation.append(dict(
                        phase=phase, in_group=True, amount_mol_kgw=amount,
                        saturation_index=si, state=state,
                        stock_mol_kgw=float(stock.get(phase, 0.0)),
                        bounds=phase_bounds.get(phase),
                        molar_volume_m3_mol=rec_row.get("V_m3_mol"),
                        permission=(minerals.get(phase) or {}).get("permission"),
                    ))
                else:
                    miss = next((m for m in missing if m.get("phase") == phase), None)
                    saturation.append(dict(
                        phase=phase, in_group=False, amount_mol_kgw=None,
                        saturation_index=None, state="missing",
                        stock_mol_kgw=float(raw_stock.get(phase, 0.0)),
                        reason=(miss or {}).get("reason", "not_in_domain_group"),
                    ))
            result["saturation"] = saturation
            result["saturation_convention"] = "omPH affinity/ln(10), positive = supersaturated"
            result["native_open"] = dict(engine=node.identity.get("chemistry_engine"),
                                         engine_version=node.identity.get("engine_version"),
                                         system_sha256=node.identity.get("system_sha256"))
            result["ok"] = bool(result.get("status_code") in (2, 6) and check_ok
                                 and not result["errors"])
    except (RuntimeError, ValueError, OSError, TypeError, KeyError) as exc:
        result["errors"].append("单格预览失败: " + str(exc))
    return result


def _grid_preview_phase_bounds(audit, stock, budget, permitted_phase, dissolve_only,
                               model_phases, group_allowed, row_stock_ext):
    """Native dll/dul and permission report from the formal support budget."""
    bounds = {}
    permissions = {}
    missing = []
    mask = budget.get("mask") or []
    release = budget.get("release") or []
    names = budget.get("phases") or []
    for phase in model_phases:
        in_group = phase in group_allowed
        info = dict(in_group=bool(in_group), dissolve=False, precipitate=False,
                    reason=None)
        if not in_group:
            info["reason"] = "not_in_domain_group"
            permissions[phase] = info
            missing.append(dict(phase=phase, reason="not_in_domain_group",
                                detail=f"固定分区不含该相（缺相或域权限限制）"))
            continue
        if phase not in names:
            info["reason"] = "not_in_group_permission_budget"
            permissions[phase] = info
            missing.append(dict(phase=phase, reason="not_in_group_permission_budget",
                                detail="权限预算中没有该相"))
            continue
        j = names.index(phase)
        precip = bool((mask[0][j] if len(mask) > 0 and len(mask[0]) > j else False))
        credit = float(release[0][j] if len(release) > 0 and len(release[0]) > j else 0.0)
        stock_phase = row_stock_ext.get(phase, 0.0)
        dissolve = bool(credit > 0.0 or (stock_phase > 0.0 and precip))
        info.update(dissolve=dissolve, precipitate=precip,
                    accessible_volume_m3=credit, stock_mol=stock_phase)
        if not dissolve and not precip:
            info["reason"] = "material_or_group_excludes_phase"
            missing.append(dict(phase=phase, reason="material_or_group_excludes_phase",
                                detail="权限预算不允许溶解或沉淀该相"))
        permissions[phase] = info
    return permissions, missing


PREVIEW_FAILURE_GUIDE = {
    "guess_policy": ("初猜策略", "选择 cold AIA 或 SIA；SIA 仅接受同格同域有效父态，失败会保留原始输入并回退冷 AIA"),
    "engine": ("化学引擎", "在「计算体系」切回 GEMS3K 固定 CT 模型"),
    "modeling_decisions": ("建模决策（元素/DC/端元/来源/气相）", "回到「建模决策」选择页恢复被改动项并按新输入重新生成原生包；失效旧包不可沿用"),
    "native_system": ("原生分区体系", "回到模型编辑器生成或重新载入含完整分区体系的 GEMS3K CT 模型"),
    "domain": ("反应域", "将域设为 mobile 或 film"),
    "panel": ("预览面板", "将面板设为 initial、feed 或 exchange"),
    "cell_id": ("格号", "将 cell_id 设为整数并在 0..N-1 范围内"),
    "stage": ("阶段选择", "在阶段表/预览下拉选择实际存在的阶段索引或供液名"),
    "temperature_pressure_point": ("阶段温压/温压点原生包", "核对阶段温度与绝对压力、数据源窗口和分区组；返回模型编辑器重新生成该阶段温压点包后复验"),
    "ct_grid": ("格号/CT 网格输入", "将 cell_id 改到允许范围，并核对网格与标签文件路径及 SHA-256 未被改动"),
    "material_layout": ("CT 材料/布局/权限", "核对 CT 几何、材料物性、相规则与分区权限；若上游改动需从 CT 模型重新生成"),
    "film_parent": ("格号/水域", "改用 mobile 域，或选择存在界面水膜的 film parent 格号"),
    "material_label": ("材料编号", "按该格实际主导材料修改材料编号，或改选正确格号"),
    "initial_water": ("初始水配方", "在模型编辑器明确并绑定初始水配方后重新生成"),
    "water_recipe": ("供液配方", "在供液绑定页核对配方组成和原生进液溶液包后重新生成"),
    "projected_volume": ("投影水域/配方溶液体积", "核对 CT 投影孔容、域布局和配方 solution_m3 后重新生成"),
    "water_quantity": ("格内水量/溶质", "核对 CT 自由水与配方剂量，禁止用数值下限补足零水量"),
    "feed_solution_package": ("进液独立溶液包", "返回模型编辑器重新生成该供液的独立 feed 原生溶液包"),
    "partition_groups": ("分区组/元素轴", "核对供液元素、矿物库存与权限分区；缺失正式分组须另建候选原生包，不能用数值补料或其他分组替代"),
    "zero_initial_component_axis": ("组分轴/分区", "选择包含该组分来源的正式分区或重新生成候选原生包，禁止数值补料"),
    "native_audit_check": ("原生残差/互补检查", "核对库存、相界与孔容输入；不得放宽守恒、非负或稳定性限制"),
    "native_preview_solve": ("格内求解输入", "核对阶段温压、供液、材料、相权限和库存；保留首错，必要时回到上游重新生成原生包"),
}


def preview_failure_guide(location):
    """Return the localized input field and upstream correction for a failure."""
    field, fix = PREVIEW_FAILURE_GUIDE.get(
        str(location), ("预览输入", "核对阶段、供液、材料、相权限、格号与原生包摘要后修正上游输入并重新生成"))
    return dict(input_field=field, upstream_fix=fix)


def modeling_failure_details(spec, checked, stage):
    """Build localized failure details from check_modeling_issues output."""
    issues = checked.get("errors", [])

    def issue_text(issue):
        scope = issue.get("scope") or issue.get("kind")
        items = issue.get("items") or []
        suffix = (f"（字段 {scope}" + (f"，项 {items[:4]}" if items else "") + "）"
                  if scope else "")
        return str(issue.get("message", "")) + suffix

    point_scopes = []
    for issue in issues:
        scope = str(issue.get("scope") or "")
        if scope.startswith("native:point:"):
            key = scope[len("native:"):]
            parts = key.split(":")
            if len(parts) >= 3 and parts[0] == "point":
                group_name = (parts[3] if len(parts) >= 4 and parts[2] == "system"
                              else None)
                point_scopes.append((key, group_name))
    point_issue = None
    if point_scopes:
        named = [item for item in point_scopes if item[1]]
        point_issue = named[0] if named else point_scopes[0]
    if point_issue:
        location = "temperature_pressure_point"
        native_group = point_issue[1]
    else:
        location = "modeling_decisions"
        native_group = next(
            (str(issue.get("scope")).split("native:", 1)[1]
             for issue in issues
             if str(issue.get("scope") or "").startswith("native:")), None)
    stage_idx = None
    fluid = None
    if point_issue:
        try:
            resolved_stage, resolved_rec = _resolve_stage(spec, stage)
            if isinstance(resolved_rec, dict):
                stage_idx = resolved_stage
                fluid = str(resolved_rec.get("fluid"))
        except (ValueError, TypeError, KeyError):
            pass
    message = ("建模决策未通过统一校验，停止生成新输入: " +
               "；".join(issue_text(x) for x in issues[:3]))
    if location == "temperature_pressure_point" and "请返回模型编辑器" not in message:
        message += "；请返回模型编辑器重新生成该阶段温压点包后复验"
    return dict(
        location=location, message=message,
        input_fields=[x.get("scope") or x.get("kind") for x in issues[:8]],
        group=native_group, stage_index=stage_idx, fluid=fluid)


def preview_cell(spec, stage, domain="mobile", material_label=None, cell_id=0, *,
                 decisions=None, solve=True, panel="initial",
                 guess="AIA", parent_snapshot=None, include_snapshot=False):
    """TRUE grid-cell preview using the formal CT material/layout/contact inputs.

    Never falls back to a 1 kg water material recipe, never adds a numeric floor
    for zero axes, and never writes a formal A0/revision/result.
    """
    plan_hint = spec.get("gem_ct") if isinstance(spec, dict) else None
    sample = (spec.get("sample") if isinstance(spec, dict) else None) or (
        ((plan_hint or {}).get("model") or {}).get("sample") if isinstance(plan_hint, dict) else None)
    result = dict(
        schema="frreact.grid-cell-preview/1", preview_kind="grid_cell",
        panel=panel, ok=False, errors=[], warnings=[], stage=stage, domain=domain,
        cell_id=cell_id, material_label=material_label, sample=sample, fluid_key=None,
        stage_index=None, group=None, writes_formal_a0=False,
        writes_files=False, normalization="mol per kg of water recipe, scaled by projected domain volume / recipe solution volume",
        failure_location=None,
    )

    def _fail(location, message, **extra):
        result["errors"].append(message)
        location_record = dict(
            location=location, panel=panel, domain=domain, cell_id=cell_id,
            stage=stage, sample=result.get("sample"),
            stage_index=result.get("stage_index"), fluid=result.get("fluid_key"),
            group=result.get("group"), material_label=result.get("material_label"),
            message=message, **preview_failure_guide(location))
        location_record.update(extra)
        result["failure_location"] = location_record
        return result
    try:
        guess_mode = str(guess or "AIA").upper()
    except Exception:
        guess_mode = ""
    if guess_mode not in ("AIA", "SIA"):
        return _fail("guess_policy", "初猜策略须为 cold AIA 或 SIA（同格同域有效父态）")
    if (spec.get("chemistry_engine") or ("GEMS3K" if "gem_ct" in spec else "")) != "GEMS3K":
        return _fail("engine", "真实格预览当前仅支持 GEMS3K 固定 CT 模型")
    try:
        checked = check_modeling_issues(spec, decisions=decisions)
    except Exception as exc:
        return _fail("modeling_decisions", "建模决策校验失败: " + str(exc))
    if not checked.get("ok") or not checked.get("dispatchable"):
        result["modeling_issues"] = checked.get("errors")
        result["revision_entry"] = checked.get("revision_entry")
        details = modeling_failure_details(spec, checked, stage)
        result["stage_index"] = details["stage_index"]
        result["fluid_key"] = details["fluid"]
        return _fail(details["location"], details["message"],
                     input_fields=details["input_fields"],
                     group=details["group"],
                     stage_index=details["stage_index"],
                     fluid=details["fluid"])
    plan = spec.get("gem_ct")
    if not isinstance(plan, dict) or not isinstance(plan.get("systems"), dict):
        return _fail("native_system", "缺少 GEMS3K 原生分区体系")
    import numpy as np
    if domain not in ("mobile", "film"):
        return _fail("domain", "域须为 mobile 或 film")
    if panel not in ("initial", "feed", "exchange"):
        return _fail("panel", "panel 须为 initial/feed/exchange")
    if not isinstance(cell_id, int) or isinstance(cell_id, bool):
        return _fail("cell_id", "cell_id 须为整数")
    try:
        stage_idx, stage_rec = _resolve_stage(spec, stage)
    except ValueError as exc:
        return _fail("stage", str(exc))
    if not isinstance(stage_rec, dict):
        return _fail("stage", "阶段记录无效")
    fluid_key = str(stage_rec.get("fluid"))
    result["fluid_key"] = fluid_key
    result["stage_index"] = stage_idx
    initial_tp = spec.get("temperature_C"), spec.get("pressure_Pa")
    stage_T = stage_rec.get("temperature_C", initial_tp[0])
    stage_P = stage_rec.get("pressure_Pa", initial_tp[1])
    resolved = None
    if plan.get("table", {}).get("balance_basis"):
        from geochemistry.v250.gem_conditions import stage_manifest
        from geochemistry.v250.gem_system import fingerprint
        try:
            if stage_idx is None:
                stage_idx = spec["stages"].index(stage_rec)
            position = 0 if panel == "initial" else stage_idx + 1
            resolved = stage_manifest(spec, through=position)[-1]
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            return _fail("temperature_pressure_point", f"请核对阶段表及对应温压包　{exc}")
        stage_T, stage_P = resolved["temperature_C"], resolved["pressure_Pa"]
        fluid_key = resolved["fluid"]
        result.update(resolved_stage=resolved, fluid_key=fluid_key,
                      stage_index=None if panel=="initial" else stage_idx)
    requested = initial_tp if panel == "initial" else (stage_T, stage_P)
    result.update(stage_temperature_C=stage_T, stage_pressure_Pa=stage_P,
                  point_kind="initial" if panel == "initial" else "stage", point_key=None)
    tmpl_binding = spec.get("gem_system") or {}
    try:
        if not all(type(x) in (float, int) and math.isfinite(x) for x in (*initial_tp, *requested)):
            raise ValueError("温压值缺失或无效")
        base = plan["table"]
        if base["T_K"] != initial_tp[0] + 273.15 or base["P_Pa"] != initial_tp[1]:
            raise ValueError("初始温压和已生成体系不符，请重新生成")
        if requested != initial_tp:
            # Previews are read-only. Never compile a missing point or use A0 as fallback.
            from geochemistry.v250 import gem_conditions
            t, p = map(float, requested)
            key = gem_conditions.point_key(plan, t, p)
            result["point_key"] = key
            if key not in (plan.get("points") or {}):
                raise ValueError(f"缺少 {t:g} °C / {p/1e6:g} MPa 绝压的原生包 {key}，请返回模型编辑器重新生成")
            if resolved is None:
                gem_conditions.verify_point(plan, key, t, p)
            tmpl_binding = plan["points"][key]["template"]["binding"]
            plan = gem_conditions.at_point(plan, key)
        table = plan["table"]
        result.update(native_T_K=table["T_K"], native_P_Pa=table["P_Pa"],
                      temperature_C=requested[0], pressure_Pa=requested[1])
    except (KeyError, ValueError, TypeError, RuntimeError, OSError, AttributeError) as exc:
        detail = str(exc)
        if "请返回模型编辑器" not in detail:
            detail += "；请返回模型编辑器重新生成该阶段温压点包后复验"
        return _fail("temperature_pressure_point",
                     f"{result.get('sample') or '—'} · 阶段 "
                     f"{stage_idx if stage_idx is not None else stage} · {panel} · "
                     f"{fluid_key} 温压点核验失败 · {detail}",
                     fluid=fluid_key, stage_index=stage_idx,
                     requested_temperature_C=requested[0],
                     requested_pressure_Pa=requested[1],
                     point_key=result.get("point_key"))
    try:
        files = plan.get("inputs") or {}
        grid_meta = files.get("grid") or {}
        grid_path = Path(grid_meta["path"])
        labels_meta = files.get("labels") or {}
        labels_path = Path(labels_meta["path"])
        from hashlib import sha256 as _sha
        if _sha(grid_path.read_bytes()).hexdigest() != grid_meta.get("sha256"):
            raise ValueError("网格文件 SHA-256 不匹配")
        if _sha(labels_path.read_bytes()).hexdigest() != labels_meta.get("sha256"):
            raise ValueError("标签文件 SHA-256 不匹配")
        original_ct_water_kg = None
        with np.load(grid_path, allow_pickle=False) as grid_npz:
            n_cells = int(grid_npz["count"].shape[0])
            if not 0 <= cell_id < n_cells:
                raise ValueError(f"cell_id 越界：允许 0..{n_cells - 1}，收到 {cell_id}")
            if "free_water_kg" in grid_npz.files:
                original_ct_water_kg = np.asarray(
                    grid_npz["free_water_kg"], dtype=float).copy()
    except (KeyError, OSError, ValueError) as exc:
        return _fail("ct_grid", "读取真实 CT 网格失败: " + str(exc))
    # Formal material/layout/owners exactly as compile_systems and Grid.contact.
    try:
        from frreact_core.geochemistry.v250 import gem_design
        from frreact_core.geochemistry.v250.gem_production import Grid
        from frreact_core.geochemistry.v250.capacity_extension import ReactionOwners
        from frreact_core.geochemistry.v250.gem_nested import support, film_support, Ledger
        from frreact_core.geochemistry.v250.gem_ct_batch import Audit
        from frreact_core.geochemistry.v250.gem_node import GemNode
        # Grid builds the projected solid/pore geometry, class mapping, water vectors
        # and mobile/film layout without dispatching MPI or advancing a request.
        production = Grid(plan)
        grid, material, layout = production.g, production.reference, production.layout
        initial, target, site = production.initial, production.target, production.site
        pore = material.pore()
        if not np.array_equal(grid["film_parent"], layout.cells):
            raise ValueError("真实格布局的 film_parent 与网格不一致")
        shared = ReactionOwners.from_material(material, layout, target).shared_body_capacity()
    except Exception as exc:
        return _fail("material_layout", "构建正式材料/布局/权限失败: " + str(exc))
    n_mobile = int(layout.n_mobile)
    result["n_mobile"] = n_mobile
    film_pos = None
    if domain == "film":
        hits = np.flatnonzero(np.asarray(layout.cells) == int(cell_id))
        if len(hits) != 1:
            return _fail("film_parent",
                         "该格没有界面水/膜（不是 film parent），不能预览膜反应；请改用 mobile 域或选择带膜格的 cell_id")
        film_pos = int(hits[0])
        row_index = n_mobile + film_pos
        result["film_index"] = film_pos
        result["film_water_m3"] = float(layout.volume_m3[row_index])
        result["film_parent"] = int(layout.cells[film_pos])
    else:
        row_index = int(cell_id)
    result["row_index"] = row_index
    # Actual cell material from the grid counts (dominant class = max voxel count).
    # Grid class ids are stock slots; translate them back to the material labels
    # used by the materials table, inventory and UI (49R remaps labels 3/4 to
    # slots 4/5 because slot 3 is unused).
    counts = np.asarray(grid["count"][cell_id])
    dom_idx = int(np.argmax(counts))
    slot_to_label = {
        str(slot): str(label)
        for label, slot in (((plan.get("initial") or {}).get("label_to_slot")) or {}).items()
    }
    grid_class_ids = [int(x) for x in grid["class_ids"]]
    material_class_ids = [slot_to_label.get(str(x), str(x)) for x in grid_class_ids]
    raw_class_id = str(grid_class_ids[dom_idx])
    actual_label = slot_to_label.get(raw_class_id, raw_class_id)
    result["cell_class_counts"] = [int(x) for x in counts]
    result["cell_dominant_material"] = actual_label
    result["grid_class_id"] = raw_class_id
    if material_label is not None and str(material_label) != actual_label:
        return _fail("material_label",
                     f"指定材料 {material_label} 与格 {cell_id} 的实际主导材料 {actual_label} 不符",
                     requested_material=str(material_label), actual_material=actual_label)
    result["material_label"] = actual_label
    result["grid_material_matches"] = True
    result["class_ids"] = grid_class_ids
    result["material_class_ids"] = material_class_ids
    # Water/stock source for the requested panel.
    phase_names = list(material.phases)
    model = plan.get("model") or {}
    model_phases = list(model.get("phases") or phase_names)
    key_by_label = {}
    for r in table.get("species") or []:
        key_by_label.setdefault(r.get("label"), r.get("key"))
        key_by_label.setdefault(r.get("key"), r.get("key"))
    # Grid.advance initializes every domain with the model's initial water,
    # irrespective of the first injected fluid. Feed and hypothetical exchange
    # fill the same projected volume with the selected recipe. Neither
    # simulates a transported front.
    from frreact_core.geochemistry.v250 import gem_design as _gd
    if _gd.generic_model(model):
        try:
            initial_water = _gd.initial_water_key(model, plan.get("waters") or {})
        except (ValueError, TypeError) as exc:
            return _fail("initial_water", str(exc))
    else:
        initial_water = (model.get("initial_water") or model.get("initial_bath")
                         or "W")
    basis = initial_water if panel == "initial" else fluid_key
    recipe = (plan.get("waters") or {}).get(basis) or {}
    feed = recipe.get("inventory") or {}
    if not feed or basis not in production.vectors:
        return _fail("water_recipe", f"配方 {basis!r} 缺少组成或原生溶液向量")
    volume = float(layout.volume_m3[row_index])
    solution = float(recipe["solution_m3"])
    if not (math.isfinite(volume) and volume > 0 and math.isfinite(solution) and solution > 0):
        return _fail("projected_volume", "投影水域或原生配方溶液体积无效")
    # Follow Grid.contact at t=0 and ct_contact.jobs exactly. The recipe dose
    # is distinct from H2O tracer mass after aqueous speciation.
    fw = volume / solution
    aq_row = production.vectors[basis] * (1000 * volume)
    if not (math.isfinite(fw) and fw > 0 and np.isfinite(aq_row).all()
            and (aq_row >= 0).all() and aq_row[0] > 0):
        return _fail("water_quantity", "该格/域没有有效的水量或溶质库存")
    axes = list(feed) if panel == "initial" else [k for k,v in feed.items() if v > 0]
    components = production.keys[1:]
    liquid = dict(zip(components, (aq_row[1:] / fw).tolist(), strict=True))
    water_moles = dict(zip(components, aq_row[1:].tolist(), strict=True))
    kind, note = {
        "initial": ("projected_A0", f"投影后水域按 {initial_water} 初始配方装填，采用正式 A0 接触输入"),
        "feed": ("stage_feed_only", "同体积进液单独试算，不含矿物库存"),
        "exchange": ("hypothetical_exchange", "同体积进液替换初始水，保留初始固体，未进行输运"),
    }[panel]
    original_water = (float(original_ct_water_kg[row_index])
                      if original_ct_water_kg is not None
                      and row_index < len(original_ct_water_kg) else None)
    result["water_source"] = dict(
        kind=kind, row=row_index, fluid_key=basis, note=note,
        domain_volume_m3=volume, recipe_solution_m3=solution, recipe_dose_kg=fw,
        tracer_water_mol=float(aq_row[0]), tracer_water_kg=float(aq_row[0]*production.mass),
        components=list(components), water_mol=water_moles, feed_inventory_mol_kgw=dict(feed),
        original_ct_water=dict(
            available=original_water is not None,
            source="grid NPZ free_water_kg (原始 CT 水，未投影)",
            water_kg=original_water,
            differs_from_projected=(bool(original_water is not None
                                         and original_water != fw)),
            ratio_projected_to_original=(fw / original_water
                                         if original_water not in (None, 0.0) else None),
            note="原 CT 水仅用于对照；本预览接触始终采用投影后水量，不用旧值回填。"),
        projected_water=dict(
            source="projected domain volume / recipe solution_m3",
            domain_volume_m3=volume, recipe_solution_m3=solution,
            recipe_dose_kg=fw,
            tracer_water_mol=float(aq_row[0]),
            tracer_water_kg=float(aq_row[0]*production.mass),
            rule="dose_kg = domain_volume_m3 / recipe_solution_m3; tracer_water_mol = free_water_mol * 1000 * domain_volume_m3"))
    result["water_components_mol"] = water_moles
    result["free_water_kg"] = fw
    hyd = ((plan.get("physical") or {}).get("config") or {}).get("hydraulics") or {}
    boundary = ((plan.get("initial") or {}).get("boundary") or {})
    p_pa = table.get("P_Pa")
    result["unit_conversions"] = dict(
        temperature={"C": requested[0], "K": (requested[0] + 273.15
                                              if isinstance(requested[0], (int, float)) else None),
                     "C_to_K": "K = C + 273.15"},
        pressure={"Pa": p_pa,
                  "MPa": (p_pa / 1e6) if isinstance(p_pa, (int, float)) else None,
                  "bar": (p_pa / 1e5) if isinstance(p_pa, (int, float)) else None,
                  "MPa_to_Pa": "Pa = MPa * 1e6", "bar_to_Pa": "Pa = bar * 1e5"},
        amount={"mol_per_kg_water": "native molality; extensive mol = molality * dose_kg",
                "umol": 1e6},
        volume={"m3": 1.0, "cm3": 1e6},
    )
    result["pressure_semantics"] = dict(
        formation_absolute_pressure_Pa=p_pa,
        thermodynamic_reference_pressure_Pa=table.get("P_Pa"),
        thermodynamic_reference_temperature_K=table.get("T_K"),
        phase_state_relative_to_Psat=(
            "single_liquid_P_gt_Psat"
            if isinstance(table.get("Psat_Pa"), (int, float))
            and isinstance(p_pa, (int, float)) and p_pa > table["Psat_Pa"]
            else "outside_single_liquid"),
        Psat_Pa=table.get("Psat_Pa"),
        hydraulic_drive_pressure_delta_Pa=hyd.get("delta_p_Pa"),
        hydraulic_reference_absolute_pressure_Pa=hyd.get("absolute_pressure_Pa"),
        boundary_mode=boundary.get("mode"),
        boundary_inlet_flow_m3_s=boundary.get("inlet_flow_m3_s"),
        boundary_pressure_drop_Pa=boundary.get("pressure_drop_Pa"),
        volume_constraint_multiplier=dict(
            symbol="lambda", unit="J/m3", is_pressure=False,
            note=("孔容约束乘子为共享孔容线性约束的辅助变量（单位 J/m³），"
                  "不是压力输入，不能与地层绝压/热力学参考压/水力驱动压差混用；"
                  "单格预览以 support/film_support 体积预算与相界约束表示。")),
        distinctions=dict(
            formation_absolute_pressure="阶段/样品地层绝压，进入热力学表与原生节点 T/P",
            thermodynamic_reference_pressure="当前导出表 T_K/P_Pa，与有效温压逐项核对",
            hydraulic_drive_pressure="physical.config.hydraulics.delta_p_Pa / boundary 流量边界",
            pore_volume_multiplier="共享孔容约束乘子 λ（J/m³），非压力"),
        note="四类压力/约束语义分别列出，互不替代。")
    if resolved is not None:
        result["pressure_semantics"]["stage_inlet_flow_m3_s"] = resolved["inlet_flow_m3_s"]
    feed_mode = (panel == "feed")
    if feed_mode:
        # Feed-only trial uses its own formal feed solution package and no solid stock.
        result["stock_source"] = dict(kind="feed_only_zero_solid",
                                      package="feed-" + fluid_key)
    else:
        stock_vec = np.asarray(shared.stock[row_index], dtype=float)
        row_stock_ext = {p: float(stock_vec[j]) for j, p in enumerate(phase_names)}
        result["stock_source"] = dict(kind="formal_shared_stock", row=row_index,
                                      stock_mol=row_stock_ext,
                                      initial_row_quartz_mol=float(grid["initial_mol"][cell_id, list(grid["phase"]).index("Quartz")])
                                      if "Quartz" in list(grid["phase"]) else None)
    feed_binding = None
    if feed_mode:
        try:
            from frreact_core.geochemistry.v250 import gem_system as _gs
            from frreact_core.geochemistry.v250.gem_decisions import native_ipm_activity
            from frreact_core.geochemistry.v250.gem_system import parse as _parse
            system_root = None
            if isinstance(tmpl_binding, dict) and tmpl_binding.get("entry"):
                system_root = Path(tmpl_binding["entry"]).parent.parent
            if system_root is None:
                for _rec in (plan.get("systems") or {}).values():
                    _b = (_rec or {}).get("binding") or {}
                    if _b.get("entry"):
                        system_root = Path(_b["entry"]).parent.parent
                        break
            if system_root is None:
                raise ValueError("无法定位原生体系目录")
            feed_entry = system_root / ("feed-" + fluid_key) / "salts.lst"
            if not feed_entry.is_file():
                raise ValueError(f"缺少进液 {fluid_key!r} 的独立原生溶液包: {feed_entry}")
            table_fp = _gs.fingerprint(table)
            feed_binding = _gs.register(
                feed_entry, f"GEMS3K feed solution {fluid_key} {table_fp}",
                model.get("mode", "SIA"))
            if recipe.get("system") and recipe["system"] != feed_binding["sha256"]:
                raise ValueError(f"进液 {fluid_key!r} 原生包摘要与 plan.waters 记录不一致")
            fsystem, fpayload = _gs.verified(feed_binding)
            faq = native_ipm_activity(_parse(fpayload["ipm"], "ipm")[1])
            if (faq.get("background") != model.get("background", "NaCl") or
                    feed_binding.get("mode") != model.get("mode", "SIA")):
                raise ValueError("进液原生包活度模型/背景与模型决策不符")
            want_t = float(table["T_K"]) - 273.15
            ts = [float(x) for x in fsystem.get("temperature_C") or []]
            ps = [float(x) for x in fsystem.get("pressure_Pa") or []]
            if not any(abs(x - want_t) <= 1e-6 for x in ts) or not any(
                    abs(x - float(table["P_Pa"])) <= 1e-3 for x in ps):
                raise ValueError("进液原生包温压与当前热力学表不一致")
            binding = feed_binding
            result["group"] = "feed-" + fluid_key
            result["computed_partition_names"] = ["feed-" + fluid_key]
            result["binding_sha256"] = feed_binding["sha256"]
            result["feed_solution_package"] = dict(
                fluid=fluid_key, entry=str(feed_entry),
                system_sha256=feed_binding["sha256"],
                listing_sha256=fsystem.get("listing_sha256"),
                files=dict(fsystem.get("files") or {}),
                native_model=faq.get("sMod"), background=faq.get("background"))
        except Exception as exc:
            return _fail("feed_solution_package",
                         "进液原生溶液包读取失败: " + str(exc))
    else:
        # Select exact formal partition by row membership (same gem_design.groups).
        try:
            partitions = gem_design.groups(material, layout, shared, initial, table, axes)
        except Exception as exc:
            return _fail("partition_groups", "构建正式分区失败: " + str(exc))
        group = None
        computed = []
        for key, rows in partitions.items():
            name = gem_design.partition_name(key)
            computed.append(name)
            if row_index in set(int(x) for x in rows):
                group = name
                break
        result["computed_partition_names"] = computed
        if group is None or group not in plan["systems"]:
            return _fail(
                "partition_groups",
                f"该格/面板的正式分组 {group or '(无)'} 不在现有原生工单分区中；"
                "需另建满足该元素轴的候选原生包，不能用数值补料或其它分组替代",
                computed_partition_names=computed, group=group,
                fluid=fluid_key)
        result["group"] = group
        rec = plan["systems"][group]
        binding = rec.get("binding")
        identity = rec.get("identity")
        result["binding_sha256"] = (binding or {}).get("sha256")
        result["system_sha256"] = (identity or {}).get("system_sha256")
        result["native_identity"] = deepcopy(identity)
    group_allowed = ([] if feed_mode
                     else list((plan.get("permissions") or {}).get(result["group"]) or []))
    dissolve_keys = []
    try:
        with GemNode(binding) as node:
            tmpl = node.dump()
            audit = Audit(binding, tmpl, table)
            result["native_identity"] = deepcopy(node.identity)
            result["system_sha256"] = (node.identity or {}).get("system_sha256")
            if feed_mode:
                # Feed-only trial: zero solid stock, own water-only native package.
                solid = {}
                solid_budget = {p: 0.0 for p in phase_names}
                stock_ext_by_phase = {p: 0.0 for p in phase_names}
                budget = None
            else:
                # Formal support budget/release/mask and Ledger consistency.
                if domain == "film":
                    budget = film_support(group_allowed,
                                          np.asarray([float(shared.stock[row_index, phase_names.index(k)])
                                                      for k in group_allowed], dtype=float),
                                          np.asarray([float(material.vm[phase_names.index(k)])
                                                      for k in group_allowed], dtype=float),
                                          float(pore[cell_id, site]))
                else:
                    budget = support(shared, row_index, phase_names, group_allowed)
                # Map model phase names -> table keys expected by Audit.trial.
                solid = {k: 0.0 for k in audit.solids}
                solid_budget = {}
                stock_ext_by_phase = {}
                for k in group_allowed:
                    if k not in phase_names:
                        raise ValueError(f"权限相 {k} 不在材料相清单")
                    idx = phase_names.index(k)
                    molal = float(shared.stock[row_index, idx]) / fw
                    mapped = key_by_label.get(k, k)
                    if mapped not in solid:
                        raise ValueError(f"权限相 {k} 不在原生分区 {result['group']} 的固相清单")
                    solid[mapped] = molal
                    solid_budget[k] = molal
                    stock_ext_by_phase[mapped] = float(shared.stock[row_index, idx])
                excluded = [p for p in phase_names if p not in group_allowed]
                if excluded:
                    ex_ids = [phase_names.index(p) for p in excluded]
                    if np.any(np.asarray(shared.stock[row_index])[ex_ids] > 0):
                        raise ValueError("该格存在权限外固相库存（omitted inherited stock），不能静默丢弃")
                # Ledger.validate proves molal*scale == original stock and masks match.
                table_rows = {r["key"]: r for r in table.get("species") or []
                              if r.get("state") == "Solid"}
                ledger = Ledger(budget)
                dissolve_budget = list(model.get("dissolution_only") or [])
                dissolve_keys = [key_by_label.get(k, k) for k in dissolve_budget]
                ledger.validate(fw, solid_budget, table_rows, dissolve_budget)
            # Aqueous input: elements present in this group/system only.
            aq = {}
            names = audit.names[:-1]
            for k in names:
                aq[k] = float(liquid.get(k, 0.0))
            dropped = sorted(set(k for k, v in liquid.items() if v) - set(audit.names[:-1]))
            if dropped:
                raise ValueError("输入元素不在该分区独立组分中: " + "、".join(dropped))
            # Explicit zero-axis refusal; never add a numeric floor.
            n_aq = audit.n
            b = []
            for j, k in enumerate(names):
                total = float(aq.get(k, 0.0))
                for si, phase_key in enumerate(audit.solids):
                    amt = float(solid.get(phase_key, 0.0))
                    if amt:
                        total += amt * float(audit.A[n_aq + si, j])
                b.append(total)
            zero_axes = [k for k, x in zip(names, b) if x <= 0.0]
            result["zero_initial_components"] = zero_axes
            if zero_axes:
                return _fail(
                    "zero_initial_component_axis",
                    "该输入存在零初始组分轴（禁止数值补料）: " + "、".join(zero_axes) +
                    "；应选择包含该组分来源的正式分区或候选新包",
                    zero_initial_components=zero_axes, group=result.get("group"))
            result["input_liquid_molality"] = dict(aq)
            result["input_solid_molality"] = (
                dict(solid_budget) if feed_mode else dict(solid))
            result["input_solid_mol"] = dict(stock_ext_by_phase)
            result["input_stock_mol_kgw"] = dict(solid_budget)
            result["input_bIC"] = b
            result["input_extensive_scale_kg_water"] = fw
            q = audit.trial(tmpl, int(cell_id), aq, solid, [])
            q = dict(q)
            q["dll"] = list(q["dll"])
            q["dul"] = list(q["dul"])
            if feed_mode:
                permissions = {
                    p: dict(in_group=False, dissolve=False, precipitate=False,
                            reason="feed_only_zero_solid", stock_mol=0.0)
                    for p in model_phases}
                missing = [dict(phase=p, reason="feed_only_zero_solid",
                                detail="进液单独试算使用无固相进液原生溶液包")
                           for p in model_phases]
                result["phase_permissions"] = permissions
                result["missing_phases"] = missing
                result["support_budget"] = dict(
                    kind="feed_only_zero_solid", phases=[], available_m3=[],
                    mask=[[], []], release=[[], []], parent=[], molar_volume=[])
            else:
                permissions, missing = _grid_preview_phase_bounds(
                    audit, solid, budget, group_allowed, dissolve_keys, model_phases,
                    set(group_allowed), stock_ext_by_phase)
                result["phase_permissions"] = permissions
                result["missing_phases"] = missing
                result["support_budget"] = dict(
                    phases=list(budget.get("phases") or []),
                    available_m3=budget.get("available"),
                    mask=budget.get("mask"),
                    release=budget.get("release"),
                    parent=list(budget.get("parent") or []),
                    molar_volume=list(budget.get("vm") or []),
                )
            phase_bounds = {}
            for j, phase in enumerate(audit.solids, start=audit.n):
                pm = permissions.get(phase) or {}
                amount = float(solid.get(phase, 0.0))
                dis = bool(pm.get("dissolve"))
                pre = bool(pm.get("precipitate"))
                if phase in dissolve_keys:
                    pre = False
                if dis and pre:
                    q["dll"][j] = 0.0
                    phase_bounds[phase] = dict(lower_mol_kgw=0.0,
                                               upper_mol_kgw=float(q["dul"][j]),
                                               mode="equilibrium")
                elif dis and not pre:
                    q["dll"][j] = 0.0
                    q["dul"][j] = amount
                    phase_bounds[phase] = dict(lower_mol_kgw=0.0,
                                               upper_mol_kgw=amount,
                                               mode="dissolve_only")
                elif pre and not dis:
                    if amount > 0:
                        q["dll"][j] = amount
                        q["dul"][j] = amount
                        phase_bounds[phase] = dict(lower_mol_kgw=amount,
                                                   upper_mol_kgw=amount,
                                                   mode="protected_stock_fixed")
                        result["warnings"].append(
                            f"相 {phase} 有库存但权限预算不允许释放；预览固定库存")
                    else:
                        q["dll"][j] = 0.0
                        phase_bounds[phase] = dict(lower_mol_kgw=0.0,
                                                   upper_mol_kgw=float(q["dul"][j]),
                                                   mode="precipitate_only")
                else:
                    q["dll"][j] = 0.0
                    q["dul"][j] = 0.0
                    phase_bounds[phase] = dict(lower_mol_kgw=0.0, upper_mol_kgw=0.0,
                                               mode="excluded")
            result["phase_bounds"] = phase_bounds
            result["volume_constraint"] = dict(
                model=("feed_only_zero_solid" if feed_mode else
                       ("film_support" if domain == "film" else "shared_body_support")),
                common_pore_volume_m3=(float(pore[cell_id, site])
                                       if site < pore.shape[1] else None),
                available_m3=(list(budget.get("available") or [])
                              if budget is not None else []),
                total_available_m3=(float(sum(budget.get("available") or []))
                                    if budget is not None else 0.0),
                multiplier=dict(symbol="lambda", unit="J/m3", is_pressure=False,
                                active_in_single_cell_preview=False,
                                note="共享孔容线性约束乘子，单位 J/m³；不是压力输入"),
                note=("单格预览使用相界与位点限制，单列可用体积和释放额度。"
                      "共享孔容约束的乘子由 CT 求解，不写入热力学压力。"))
            result["constraints"] = dict(
                temperature_K=table.get("T_K"), pressure_Pa=table.get("P_Pa"),
                node_handle=int(cell_id), domain=domain, panel=panel,
                group=result.get("group"),
                volume_constraint=result["volume_constraint"],
                phase_bounds_mode_counts={
                    mode: sum(1 for v in phase_bounds.values() if v.get("mode") == mode)
                    for mode in sorted({v.get("mode") for v in phase_bounds.values()})},
                zero_initial_components=list(zero_axes),
                note="原生约束：dll <= n <= dul 与互补松弛；相界与体积预算见 phase_bounds/support_budget。")
            result["valid_ic"] = dict(zip(audit.names, q["bIC"]))
            result["bIC"] = list(q["bIC"])
            result["dll"] = list(q["dll"])
            result["dul"] = list(q["dul"])
            result["bIC_fingerprint"] = sha256(json.dumps(
                [round(float(x), 15) for x in q["bIC"]], separators=(",", ":")).encode()).hexdigest()
            result["formal_contact_equivalence"] = dict(
                uses_formal_geometry=True, uses_formal_layout=True,
                uses_formal_shared_body_capacity=not feed_mode,
                uses_formal_groups=not feed_mode,
                uses_formal_support_film_support=not feed_mode,
                uses_feed_solution_package=bool(feed_mode),
                uses_audit_trial=True, zero_axis_floor=None,
                false_material_recipe=False,
                uses_initial_contact_inputs=(panel == "initial"),
                note=note)
            guess_diag = dict(
                requested=guess_mode, native_mode=node.mode,
                parent_supplied=parent_snapshot is not None,
                parent_used=False, parent_rejected_reason=None,
                strategy=("cold_AIA" if guess_mode == "AIA" else
                          "SIA_parent_guess" if node.mode == "SIA" else "cold_AIA"),
                warm_attempted=False, warm_succeeded=False,
                fallback_to_AIA=False, fallback_reason=None,
                original_input_preserved=None,
                input_inventory_fingerprint=result.get("bIC_fingerprint"),
                note=("默认冷启动 AIA；SIA 仅在同一原生体系、同格同域、同库存/温压/界限的"
                      "有效父态下作为初猜；失败后重新载入原始 q 并回退冷 AIA，保留原库存。"))
            result["guess_policy"] = guess_diag
            if not solve:
                result["ok"] = True
                result["preview_only"] = "真实格原生试算输入已构造；未求解"
                return result
            from frreact_core.geochemistry.v250.gem_ct_batch import (
                can_retry_stock, solve_stock_retry)
            def cold_trial():
                try:
                    return node.solve(q, same_domain_guess=False)
                except RuntimeError as exc:
                    if not can_retry_stock(node.mode, dissolve_keys, solid, str(exc),
                                           preview_divergence=True):
                        raise
                    guess_diag["first_error"] = str(exc)
                    guess_diag["retry_method"] = "stock-seed"
                    try:
                        answer = solve_stock_retry(node, binding, audit, tmpl, q, dissolve_keys)
                    except (RuntimeError, ValueError) as retry:
                        raise ValueError(f"首次冷启动失败 {exc}，同格初猜重试失败 {retry}") from retry
                    result["warnings"].append(
                        "冷启动未收敛，已用同格可行初猜重试，并按原始库存和相界重新求解及核验。")
                    return answer

            out = None
            stats = None
            if guess_mode == "SIA":
                if node.mode != "SIA":
                    guess_diag["parent_rejected_reason"] = (
                        f"当前原生分区 mode={node.mode} 非 SIA，禁止使用 SIA 初猜")
                elif parent_snapshot is None:
                    guess_diag["parent_rejected_reason"] = "未提供父态快照，不能使用 SIA 初猜"
                else:
                    try:
                        parent_dbr = node.validate_snapshot(
                            parent_snapshot, int(cell_id), domain)
                        if resolved is not None:
                            payload = parent_snapshot["payload"]
                            if (payload.get("stage_state_sha256") != resolved["state_sha256"]
                                    or payload.get("preview_panel") != panel):
                                raise ValueError("阶段、前序输入或预览面板已变化，请从当前输入冷启动")
                        from frreact_core.geochemistry.v250.gem_finite import (
                            initial_guess as _native_initial_guess)
                        if any(parent_dbr[k] != q[k] for k in ("dll", "dul")):
                            raise ValueError("父态与当前相界不一致")
                        trial_guess = _native_initial_guess(binding, q, parent_dbr)
                    except Exception as exc:
                        guess_diag["parent_rejected_reason"] = (
                            "父态无效或与同格同域/同体系/库存/温压/相界不相容: " + str(exc))
                    else:
                        guess_diag["parent_used"] = True
                        guess_diag["strategy"] = "SIA_parent_guess"
                        guess_diag["warm_attempted"] = True
                        original_bIC = list(q["bIC"])
                        original_dll = list(q["dll"])
                        original_dul = list(q["dul"])
                        try:
                            out, stats = node.solve(trial_guess, same_domain_guess=True)
                        except Exception as exc:
                            guess_diag["fallback_to_AIA"] = True
                            guess_diag["fallback_reason"] = "SIA 求解失败: " + str(exc)
                            out, stats = cold_trial()
                        else:
                            if stats.get("SIA_error"):
                                guess_diag["fallback_to_AIA"] = True
                                guess_diag["fallback_reason"] = (
                                    "SIA 求解失败: " + str(stats.get("SIA_error")))
                                # Reapply the original trial/stock and use cold AIA.
                                out, stats = cold_trial()
                            else:
                                guess_diag["warm_succeeded"] = True
                        guess_diag["original_input_preserved"] = bool(
                            q["bIC"] == original_bIC and q["dll"] == original_dll
                            and q["dul"] == original_dul)
                        if guess_diag["fallback_to_AIA"]:
                            result["warnings"].append(
                                "SIA 初猜失败，已保全原库存并回退冷启动 AIA: "
                                + str(guess_diag["fallback_reason"]))
            if out is None:
                if guess_mode == "SIA":
                    guess_diag["strategy"] = "cold_AIA"
                    guess_diag["fallback_to_AIA"] = True
                    guess_diag["fallback_reason"] = (
                        guess_diag.get("parent_rejected_reason")
                        or "SIA 未使用有效父态，回退冷启动 AIA")
                out, stats = cold_trial()
                guess_diag["original_input_preserved"] = True
                if guess_mode == "SIA":
                    result["warnings"].append(
                        "SIA 未使用有效父态，已保全原库存并回退冷启动 AIA: "
                        + str(guess_diag["fallback_reason"]))
            metrics = None
            audit_error = None
            try:
                metrics = audit.check(q, out, 1.0)
            except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
                audit_error = exc
                if node.mode == "SIA" and str(exc) == "Activity or ionic strength":
                    # Reuse only this cell's feasible iterate as the initial guess.
                    # Validate the original totals, limits, TP and all residuals again.
                    from geochemistry.v250.gem_finite import initial_guess
                    guess_diag.update(audit_first_error=str(exc), retry_method="reseed")
                    try:
                        seed = initial_guess(binding, q, out)
                        out, stats = node.solve(seed, same_domain_guess=True)
                        metrics = audit.check(q, out, 1.0)
                    except (RuntimeError, ValueError, TypeError, KeyError, ZeroDivisionError) as retry:
                        audit_error = retry
                        guess_diag["retry_error"] = str(retry)
                    else:
                        guess_diag["retry_after_audit"] = True
                        audit_error = None
                        result["warnings"].append(
                            "首次活度或离子强度检查未通过。以同格返回值为初猜，按原库存和相界重算并核验通过。")
                elif (node.mode == "SIA"
                        and ("Stock or dual inconsistency" in str(exc)
                             or str(exc).startswith("Affinity "))
                        and any(solid.get(k, 0.) > 0. for k in dissolve_keys)):
                    guess_diag["first_error"] = guess_diag.get("first_error") or (
                        "audit: " + str(exc))
                    guess_diag["retry_method"] = "stock-seed"
                    guess_diag["audit_first_error"] = str(exc)
                    try:
                        out, stats = solve_stock_retry(
                            node, binding, audit, tmpl, q, dissolve_keys)
                    except (RuntimeError, ValueError) as retry:
                        guess_diag["retry_error"] = str(retry)
                    else:
                        guess_diag["retry_after_audit"] = True
                        result["warnings"].append(
                            "原生残差/互补检查首次未通过，已用同格可行初猜重试，"
                            "并按原始库存和相界重新求解及核验。")
                        try:
                            metrics = audit.check(q, out, 1.0)
                            audit_error = None
                        except (ValueError, TypeError, KeyError, ZeroDivisionError) as retry_exc:
                            audit_error = retry_exc
            result["solver_status"] = stats
            if (include_snapshot or guess_mode == "SIA") and audit_error is None:
                snapshot = node.snapshot(int(cell_id), domain)
                if resolved is not None:
                    snapshot["payload"].update(stage_state_sha256=resolved["state_sha256"],
                                               preview_panel=panel)
                    snapshot["sha256"] = fingerprint(snapshot["payload"])
                result["node_snapshot"] = snapshot
                result["node_snapshot_sha256"] = snapshot["sha256"]
            result["status_code"] = out.get("NodeStatusCH")
            result["temperature_C"] = out.get("TK", 273.15) - 273.15
            result["pressure_Pa"] = out.get("P")
            result["temperature_matches_stage"] = (
                abs(result["temperature_C"] - float(stage_T)) < 1e-6
                if isinstance(stage_T, (int, float)) else None)
            result["pH"] = out.get("pH")
            result["ionic_strength"] = out.get("IS")
            result["residual_max_rMB"] = (max(abs(float(x)) for x in out.get("rMB", []))
                                          if out.get("rMB") else None)
            check_ok = False
            if audit_error is None and metrics is not None:
                check_ok = True
                result["residuals"] = dict(
                    mole_charge_balance=metrics[0], oxygen_balance=metrics[1],
                    charge_axis=metrics[2], affinity_gap=metrics[3],
                    rMB_max=result["residual_max_rMB"], passed=True)
                result["check_ok"] = True
                if audit.redox:
                    result["redox"] = audit.redox_state(out)
                    if result["temperature_C"] >= 355.:
                        from frreact_core.geochemistry.v250.gem_redox import HIGH_T_NOTE
                        result["warnings"].append(HIGH_T_NOTE)
            else:
                result["check_ok"] = False
                result["residuals"] = dict(rMB_max=result["residual_max_rMB"],
                                           passed=False, error=str(audit_error))
                _fail("native_audit_check",
                      "原生残差/互补检查未通过: " + str(audit_error))
            xdc = [float(x) for x in out.get("xDC", [])]
            xph = [float(x) for x in out.get("xPH", [])]
            omph = [float(x) for x in out.get("omPH", [])]
            vps = [float(x) for x in out.get("vPS", [])]
            mps = [float(x) for x in out.get("mPS", [])]
            n_aq = audit.n
            aqueous_dc = [dict(species=audit.labels[i],
                               amount_mol_kgw=xdc[i] if i < len(xdc) else None,
                               amount_mol_ext=xdc[i] * fw if i < len(xdc) else None)
                          for i in range(n_aq)]
            solid_dc = [dict(species=audit.labels[i],
                             amount_mol_kgw=xdc[i] if i < len(xdc) else None,
                             amount_mol_ext=xdc[i] * fw if i < len(xdc) else None)
                        for i in range(n_aq, len(audit.labels))]
            result["DC"] = dict(aqueous=aqueous_dc, solid=solid_dc,
                                aqueous_labels=[d["species"] for d in aqueous_dc],
                                solid_labels=[d["species"] for d in solid_dc])
            aqueous_mass = mps[0] if mps else None
            aqueous_volume = vps[0] if vps else None
            solid_mass = (sum(xdc[i] * float(audit.mass[i])
                              for i in range(n_aq, len(xdc)))
                          if len(xdc) == len(audit.mass) else None)
            solid_volume = (sum(xdc[i] * float(audit.volume[i])
                                for i in range(n_aq, len(xdc)))
                            if len(xdc) == len(audit.volume) else None)
            water_mol = xdc[n_aq - 1] if n_aq - 1 < len(xdc) else None
            gam = [float(x) for x in out.get("gam", [])]
            solvent_kg = (xdc[n_aq - 1] * float(audit.mass[n_aq - 1])
                          if n_aq - 1 < len(xdc) and n_aq - 1 < len(audit.mass)
                          else None)
            aqueous_activities = []
            if solvent_kg is not None and solvent_kg > 0:
                for i in range(min(n_aq, len(xdc))):
                    molality = xdc[i] / solvent_kg
                    gamma = gam[i] if i < len(gam) else None
                    activity = gamma * molality if gamma is not None else None
                    aqueous_activities.append(dict(
                        species=audit.labels[i], molality_mol_kgw=molality,
                        gamma=gamma, activity=activity,
                        log10_activity=(math.log10(activity)
                                        if isinstance(activity, (int, float))
                                        and activity > 0 else None)))
            h_idx = audit.labels[:n_aq].index("H+") if "H+" in audit.labels[:n_aq] else None
            pH_from_activity = None
            if h_idx is not None and h_idx < len(aqueous_activities):
                a_h = aqueous_activities[h_idx].get("activity")
                if isinstance(a_h, (int, float)) and a_h > 0:
                    pH_from_activity = -math.log10(a_h)
            water_idx = n_aq - 1 if n_aq >= 1 else None
            water_activity = None
            if water_idx is not None and water_idx < len(gam) and water_idx < len(xdc):
                ssum = sum(max(0.0, x) for x in xdc)
                if ssum > 0:
                    water_activity = gam[water_idx] * xdc[water_idx] / ssum
            result["species_activities"] = dict(
                convention=("a_i = gamma_i * (xDC_i / solvent_kg_basis); "
                            "pH = -log10(a_H+); IS = sum(z_i^2 m_i)/2; "
                            "water_activity = gamma_H2O*xDC_H2O/sum(xDC)"),
                solvent_kg_basis=solvent_kg,
                native_water_basis_mol=water_mol,
                water_molality_mol_kgw=(xdc[water_idx] / solvent_kg
                                        if water_idx is not None and solvent_kg else None),
                pH=out.get("pH"), pH_from_activity=pH_from_activity,
                ionic_strength=out.get("IS"), water_activity=water_activity,
                aqueous=aqueous_activities,
                note=("native xDC 为 GEMS 返回的基准量；逐物种 molality/activity 以实际"
                      "溶剂 kg 基准归一，extensive mol 再乘投影后水量剂量。"))
            result["amounts"] = dict(
                normalization="native mol/kg water scaled by projected recipe dose",
                cell_water_kg=fw, water_mol_kgw=water_mol,
                solvent_kg_basis=solvent_kg,
                water_molality_mol_kgw=result["species_activities"]["water_molality_mol_kgw"],
                aqueous_dc_sum_mol_kgw=sum(xdc[:n_aq]) if xdc else None,
                solid_dc_sum_mol_kgw=sum(xdc[n_aq:]) if xdc else None,
                total_dc_sum_mol_kgw=sum(xdc) if xdc else None,
                aqueous_dc_sum_mol_ext=sum(xdc[:n_aq]) * fw if xdc else None,
                solid_dc_sum_mol_ext=sum(xdc[n_aq:]) * fw if xdc else None,
                aqueous_component_sums_mol_kgw={k: v for k, v in zip(audit.names, q["bIC"])},
                aqueous_component_sums_mol_ext={k: v * fw for k, v in zip(audit.names, q["bIC"])},
            )
            result["mass_kg_per_kg_water"] = dict(
                aqueous=aqueous_mass, solid=solid_mass, total=out.get("Ms"))
            result["volume_m3_per_kg_water"] = dict(
                aqueous=aqueous_volume, solid=solid_volume, total=out.get("Vs"))
            result["mass_kg_extensive"] = dict(
                aqueous=aqueous_mass * fw if aqueous_mass is not None else None,
                solid=solid_mass * fw if solid_mass is not None else None,
                total=out.get("Ms") * fw if isinstance(out.get("Ms"), (int, float)) else None)
            result["volume_m3_extensive"] = dict(
                aqueous=aqueous_volume * fw if aqueous_volume is not None else None,
                solid=solid_volume * fw if solid_volume is not None else None,
                total=out.get("Vs") * fw if isinstance(out.get("Vs"), (int, float)) else None)
            saturation = []
            group_solids = list(audit.solids)
            for phase in model_phases:
                if phase in group_solids:
                    idx = group_solids.index(phase)
                    amount = xph[1 + idx] if 1 + idx < len(xph) else None
                    si = omph[1 + idx] if 1 + idx < len(omph) else None
                    if si is not None and isinstance(si, (int, float)):
                        if amount is not None and amount > 1e-12:
                            state = "present"
                        elif si > 1e-7:
                            state = "supersaturated"
                        elif si >= -1e-7:
                            state = "at_boundary"
                        else:
                            state = "undersaturated"
                    else:
                        state = "unknown"
                    rec_row = next((r for r in table.get("species") or []
                                    if r.get("key") == phase and r.get("state") == "Solid"), {})
                    saturation.append(dict(
                        phase=phase, in_group=True, amount_mol_kgw=amount,
                        amount_mol_ext=(amount * fw if isinstance(amount, (int, float)) else None),
                        saturation_index=si, state=state,
                        stock_mol_kgw=float(solid.get(key_by_label.get(phase, phase), 0.0)),
                        stock_mol_ext=float(stock_ext_by_phase.get(key_by_label.get(phase, phase), 0.0)),
                        bounds=phase_bounds.get(phase),
                        molar_volume_m3_mol=rec_row.get("V_m3_mol"),
                        permission=permissions.get(phase)))
                else:
                    miss = next((m for m in missing if m.get("phase") == phase), None)
                    saturation.append(dict(
                        phase=phase, in_group=False, amount_mol_kgw=None,
                        amount_mol_ext=None, saturation_index=None, state="missing",
                        stock_mol_kgw=None,
                        stock_mol_ext=float(stock_ext_by_phase.get(key_by_label.get(phase, phase), 0.0)),
                        reason=(miss or {}).get("reason", "not_in_domain_group")))
            if not feed_mode and check_ok:
                # Physical mol, in support-budget order. The preview is an
                # independent equilibrium, not a pressure-constrained CT step.
                amounts = np.array([xdc[audit.n + audit.solids.index(key_by_label.get(k, k))]
                                    for k in ledger.phases]) * fw
                gap, space, used = ledger.balance(amounts)
                valid = bool(ledger.valid(amounts, np.zeros(2)))
                result["volume_constraint"].update(
                    remaining_m3=gap.tolist(), growth_m3=used.tolist(),
                    released_m3=(space-ledger.free).tolist(), fits_available_volume=valid)
                if not valid:
                    result["warnings"].append(
                        "原生单格平衡超出可用孔容，需 CT 约束求解，不能作为接受结果。")
            result["saturation"] = saturation
            result["saturation_convention"] = "omPH affinity/ln(10), positive = supersaturated"
            result["native_open"] = dict(
                engine=node.identity.get("chemistry_engine"),
                engine_version=node.identity.get("engine_version"),
                system_sha256=node.identity.get("system_sha256"))
            _am = checked["effective"].get("aqueous_model") or {}
            _eff = _am.get("effective") if isinstance(_am.get("effective"), dict) else None
            if _eff:
                result["effective_aqueous_model"] = dict(
                    _eff,
                    requested_code=_am.get("requested_code"),
                    requested_name=_am.get("requested_name"),
                    conflict=bool(_am.get("conflict")),
                    conflict_reason=_am.get("conflict_reason"),
                    supported=bool(_am.get("supported")),
                )
            else:
                result["effective_aqueous_model"] = {
                    "code": _am.get("code"), "name": _am.get("name"),
                    "requested_code": _am.get("requested_code"),
                    "conflict": bool(_am.get("conflict")),
                    "conflict_reason": _am.get("conflict_reason"),
                    "supported": bool(_am.get("supported")),
                    "effective": None,
                }
            result["ok"] = bool(result.get("status_code") in (2, 6) and check_ok
                                and not result["errors"])
    except (RuntimeError, ValueError, OSError, TypeError, KeyError, IndexError) as exc:
        _fail("native_preview_solve", "真实格预览失败: " + str(exc))
    return result


def preview_summary(result):
    """Compact UI-friendly summary of a preview_cell result."""
    if not isinstance(result, dict):
        return ""
    if not result.get("ok"):
        return "预览未通过：" + "；".join(result.get("errors") or ["未知错误"])
    return (f"{result.get('group')} · {result.get('fluid_key')} · 材料{result.get('material_label')}"
            f" · pH {result.get('pH'):.4g} · I {result.get('ionic_strength'):.4g} · "
            f"残差 {((result.get('residuals') or {}).get('mole_charge_balance')):.3g}")

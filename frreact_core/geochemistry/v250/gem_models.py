"""Native-faithful thermo model registry, parameter sets, and standalone evaluators.

This module is independent of the GUI and of the native bridge.  It records the
native model identifiers, validates parameters before anything is written to a
GEMS3K system, and evaluates the same equations as GEMS3K 5.4.1 so that native
results can be checked without relabelling another kernel.

Supported aqueous models (5.4.1, s_solmod4.cpp):
  D  Davies                 DNNSNNNN
  H  Helgeson EDH           HNNSNNNN
  1  Debye-Huckel limiting  1NNSNNNN
Supported gas models (5.4.1, s_solmod2.cpp):
  -  off (no gas phase generated; dissolved volatiles stay in the liquid)
  I  ideal gas mixture      INNINNNN
  P  PRSV cubic EoS         PNNSNNNN
  7  PR78 cubic EoS         7NNSNNNN

Catalog-only models (for example 2/3/Y or E/SRK/F/CG) have explicit reasons
and are never silently mapped onto a supported model.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

SCHEMA = "frreact.thermo-model-params/1"
R_CONST = 8.31451                 # GEMS3K 5.4.1 R_CONST, J/mol/K
LN10 = math.log(10.0)
SQRT2 = math.sqrt(2.0)
SQRT8 = math.sqrt(8.0)
M_H2O_DEFAULT = 18.01528          # GEMS3K_H2O_MOLAR_MASS, g/mol
H2O_MOL_TO_KG = 55.50837344       # GEMS3K_H2O_MOL_PER_KG

AQUEOUS = {
    "D": {
        "code": "D", "name": "Davies", "family": "debye_huckel_davies",
        "native_key": "AQELIA/aq_gen/Davies", "sMod": "DNNSNNNN",
        "LsMod": [2, 0, 4], "LsMdc": 0, "phase_code": "a+----",
        "engine_code": "Davies", "generator_key": "Davies",
        "parameter_names": ["reserved0", "reserved1", "reserved2",
                            "flagH2O", "reserved4"],
        "default_params": [0.0, 0.0, 0.0, 1.0, 0.0],
        "editable": [3],
        "description": "Davies equation with optional 0.3 I term and GEMS water activity term.",
        "validity": {"ionic_strength_mol_kg": [0.0, 0.5]},
        "warning": "Davies is an empirical extension; use within moderate ionic strength, not as a high-salinity law.",
    },
    "H": {
        "code": "H", "name": "EDH_H", "family": "debye_huckel_helgeson",
        "native_key": "AQELIA/aq_gen/EDH_H", "sMod": "HNNSNNNN",
        "LsMod": [2, 0, 4], "LsMdc": 0, "phase_code": "a+----",
        "engine_code": "EDH_H", "generator_key": "EDH_H",
        "parameter_names": ["b_gamma", "a_size", "flagNeut", "flagH2O",
                            "flagElect"],
        "default_params": [0.03, 3.72, 1.0, 1.0, 1.0],
        "editable": [0, 1, 2, 3, 4],
        "description": "B-dot extended Debye-Huckel (Helgeson) with optional TP-dependent NaCl/KCl/NaOH/KOH parameters.",
        "validity": {"ionic_strength_mol_kg": [0.0, 3.0]},
        "warning": "Helgeson EDH is an empirical ion-association extension; b_gamma/a_size are not first-principles constants.",
    },
    "1": {
        "code": "1", "name": "DH_LL", "family": "debye_huckel_limiting_law",
        "native_key": "AQELIA/aq_gen/DH_LL", "sMod": "1NNSNNNN",
        "LsMod": [2, 0, 4], "LsMdc": 0, "phase_code": "a+----",
        "engine_code": "DH_LL", "generator_key": "DH_LL",
        "parameter_names": ["reserved0", "reserved1", "flagNeut_unused",
                            "flagH2O", "reserved4"],
        "default_params": [0.0, 0.0, 0.0, 1.0, 0.0],
        "editable": [3],
        "description": "Debye-Huckel limiting law with GEMS water activity term.",
        "validity": {"ionic_strength_mol_kg": [0.0, 0.01]},
        "warning": "Limiting law is only physically appropriate at very low ionic strength (empirical extrapolation above about 0.01 mol/kg).",
    },
}

GAS = {
    "-": {
        "code": "-", "name": "off", "family": "disabled",
        "native_key": None, "sMod": None, "phase_name": None,
        "description": "Do not generate a gas/fluid phase; dissolved volatiles remain in the aqueous phase and element budgets are retained.",
    },
    "I": {
        "code": "I", "name": "Ideal", "family": "ideal_gas_mixture",
        "native_key": "GASMXID/gas_gen/gm Ideal", "sMod": "INNINNNN",
        "LsMod": [0, 0, 0], "LsMdc": 0, "phase_code": "g-----",
        "phase_name": "gas_gen",
        "engine_code": "Ideal", "generator_key": "Ideal",
        "mixing_rule": "ideal", "requires_dmc": False,
        "description": "Ideal gas mixture; phi_i=1 and Z=1. Native GEMSGUI sets the unused Pparc array to total P as a placeholder; physical fugacity is x_i*P.",
        "validity": {"temperature_K": [200.0, 2000.0], "pressure_bar": [0.0, 1000.0]},
    },
    "P": {
        "code": "P", "name": "PRSV", "family": "peng_robinson_sv",
        "native_key": "PRSV/fluid_gen/PRSV_EoS", "sMod": "PNNSNNNN",
        "LsMod": [2, 2, 2], "LsMdc": 7, "phase_code": "f++---",
        "phase_name": "fluid_gen",
        "engine_code": "PRSV_EoS", "generator_key": "PRSV_EoS",
        "mixing_rule": "van_der_waals", "requires_dmc": True,
        "dmc_columns": 7,
        "dmc_names": ["Tcrit_K", "Pcrit_bar", "omega", "k1", "k2", "k3", "reserved"],
        "description": "Peng-Robinson-Stryjek-Vera cubic EoS (native code P = PRSV).",
        "validity": {"temperature_K": [200.0, 2000.0], "pressure_bar": [0.0, 1000.0]},
    },
    "7": {
        "code": "7", "name": "PR78", "family": "peng_robinson_1978",
        "native_key": "PR/fluid_gen/PR_EoS", "sMod": "7NNSNNNN",
        "LsMod": [2, 2, 2], "LsMdc": 7, "phase_code": "f++---",
        "phase_name": "fluid_gen",
        "engine_code": "PR_EoS", "generator_key": "PR_EoS",
        "mixing_rule": "van_der_waals", "requires_dmc": True,
        "dmc_columns": 7,
        "dmc_names": ["Tcrit_K", "Pcrit_bar", "omega", "N_unused", "reserved4", "reserved5", "reserved6"],
        "description": "Peng-Robinson 1978 cubic EoS (native code 7 = PR78).",
        "validity": {"temperature_K": [200.0, 2000.0], "pressure_bar": [0.0, 1000.0]},
    },
}

CATALOG_ONLY = {
    "2": ("aqueous", "Debye-Huckel model 2 requires per-species ion-size DMc parameters; the headless generator does not create them."),
    "3": ("aqueous", "Karpov EDH model 3 requires per-species parameters/DMc and was not certified."),
    "Y": ("aqueous", "Shvarov EDH model Y requires per-species parameters/DMc and was not certified."),
    "F": ("gas", "CG fluid EoS F is catalog-only; parameters/model were not verified for FRReact cells."),
    "E": ("gas", "SRK fluid EoS E is catalog-only; not part of the certified PRSV/PR78 path."),
    "C": ("gas", "CORK fluid EoS C is catalog-only; not certified in this build."),
    "U": ("either", "User-provided/scripted model is catalog-only and cannot be solved by the native closed-cell path."),
}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def model_info(kind, code):
    table = AQUEOUS if kind == "aqueous" else GAS
    if code in table:
        return deepcopy(table[code])
    if code in CATALOG_ONLY:
        raise ValueError(f"模型 {code} 仅登记目录，未实现：{CATALOG_ONLY[code][1]}")
    raise ValueError(f"未登记的{kind}模型代码 {code!r}")


def support_status(kind, code):
    table = AQUEOUS if kind == "aqueous" else GAS
    if code in table:
        return {"code": code, "supported": True, "name": table[code]["name"],
                "family": table[code]["family"], "reason": None,
                "warning": table[code].get("warning")}
    if code in CATALOG_ONLY:
        family, reason = CATALOG_ONLY[code]
        return {"code": code, "supported": False, "name": code,
                "family": family, "reason": reason, "status": "catalog_only"}
    return {"code": code, "supported": False, "name": code, "family": None,
            "reason": "未登记的模型代码", "status": "unsupported_code"}


def list_models(kind):
    table = AQUEOUS if kind == "aqueous" else GAS
    out = []
    for code in table:
        item = model_info(kind, code)
        item["supported"] = True
        item["status"] = "supported"
        item["reason"] = None
        out.append(item)
    for code, (family, reason) in CATALOG_ONLY.items():
        if (kind == "aqueous" and family == "aqueous") or (kind == "gas" and family == "gas"):
            out.append({"code": code, "name": code, "family": family,
                        "supported": False, "status": "catalog_only", "reason": reason})
    return out


def native_contract(kind, code):
    info = model_info(kind, code)
    return {"code": info["code"], "name": info["name"], "family": info["family"],
            "native_key": info["native_key"], "sMod": info["sMod"],
            "LsMod": list(info["LsMod"]) if info.get("LsMod") is not None else None,
            "LsMdc": info["LsMdc"], "phase_code": info.get("phase_code")}


def validate_aqueous_params(code, params):
    """Validate a PMc[0:5] vector and return (normalized list, warnings)."""
    info = model_info("aqueous", code)
    if not isinstance(params, (list, tuple)) or len(params) != 5:
        raise ValueError("水溶液活度参数必须是长度 5 的列表（对应原生 PMc 前五项）")
    vals = []
    for i, v in enumerate(params):
        if not _finite(v):
            raise ValueError(f"水溶液活度参数[{i}]必须为有限数值")
        vals.append(float(v))
    if code == "H":
        b, a, fn, fw, fe = vals
        if b < -5.0 or b > 5.0:
            raise ValueError("Helgeson b_gamma 超出合理范围 [-5, 5]")
        if a < 0.0 or a > 30.0:
            raise ValueError("Helgeson 离子尺寸 a_size 必须在 [0, 30] Å")
        if fn not in (0.0, 1.0) or fw not in (0.0, 1.0):
            raise ValueError("Helgeson flagNeut/flagH2O 只能为 0 或 1")
        if fe not in (0.0, 1.0, 2.0, 3.0, 4.0):
            raise ValueError("Helgeson flagElect 只能为 0(constant),1(NaCl),2(KCl),3(NaOH),4(KOH)")
    else:
        fw = vals[3]
        if fw not in (0.0, 1.0):
            raise ValueError("水活度开关 flagH2O 只能为 0 或 1")
        # Native models ignore these slots; require explicit zero instead of
        # accepting arbitrary hidden values.
        allowed = {3}
        for i, v in enumerate(vals):
            if i not in allowed and v != 0.0:
                raise ValueError(f"模型 {code} 不使用 PMc[{i}]，必须显式置 0（禁止静默忽略参数）")
        if code == "D":
            # TDavies reads flagMol from aIPc[5] and flagGD from pa_DaviesWaterActivity;
            # PMc[4] is not used.  Reserved fields are checked above.
            pass
    warnings = []
    if code in ("D", "1") and vals[3] == 0.0:
        warnings.append("flagH2O=0：水活度系数按原生规则固定为 1，仅适用极稀/理想化测试。")
    return vals, warnings


def _f(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_gas_params(code, species_params, *, units=None, bips=None,
                        mixing_rule=None, require_all=True):
    """Validate independent gas EoS parameters without silent filling.

    species_params: mapping species_name -> length-7 DMc vector
                    (or list of dicts with name+dmc/parameters).
    Returns normalized dict with explicit units/mixing_rule/bips and warnings.
    """
    info = model_info("gas", code)
    if code == "-":
        if species_params not in (None, {}, []):
            warnings = ["gas=- 表示禁用气相，不读取 EOS 参数；已有溶解挥发分保留在液相。"]
            return {"model": "-", "species": {}, "mixing_rule": None,
                    "bips": {}, "units": {"temperature": "K", "pressure": "bar"},
                    "warnings": warnings}
        return {"model": "-", "species": {}, "mixing_rule": None,
                "bips": {}, "units": {"temperature": "K", "pressure": "bar"},
                "warnings": []}
    explicit_units = {"temperature": "K", "pressure": "bar", "volume": "cm3/mol",
                      "fugacity": "bar", "energy": "J/mol"}
    if units is not None:
        if not isinstance(units, dict):
            raise ValueError("units 必须为对象，例如 {'temperature':'K','pressure':'bar'}")
        for key, expected in explicit_units.items():
            if key in units and units[key] != expected:
                raise ValueError(f"单位不匹配：{key} 必须为 {expected}，收到 {units[key]!r}")
    got_mixing = mixing_rule or info["mixing_rule"]
    if got_mixing not in ("van_der_waals", "ideal"):
        raise ValueError(f"不支持的混合规则 {got_mixing!r}（当前已核验 van_der_waals/ideal）")
    if code == "I" and got_mixing != "ideal":
        raise ValueError("理想气体模型 I 只接受 mixing_rule=ideal")
    if code in ("P", "7") and got_mixing != "van_der_waals":
        raise ValueError("PRSV/PR78 当前仅核验 van_der_waals 与常数 kij 的 BIP 扩展")
    bips_norm = {}
    if bips is None:
        bips = {}
    if isinstance(bips, list):
        for item in bips:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                raise ValueError("BIP 列表项须为 [species1, species2, kij]")
            a, b, k = item[0], item[1], item[2]
            bips_norm[(min(str(a), str(b)), max(str(a), str(b)))] = k
    elif isinstance(bips, dict):
        for key, k in bips.items():
            if isinstance(key, str) and (":" in key or "/" in key):
                parts = key.replace("/", ":").split(":")
                if len(parts) != 2:
                    raise ValueError(f"无法解析 BIP 键 {key!r}")
                a, b = parts
            elif isinstance(key, (list, tuple)) and len(key) == 2:
                a, b = key
            else:
                raise ValueError("BIP 键须为 'species1:species2' 或二元组")
            bips_norm[(min(str(a), str(b)), max(str(a), str(b)))] = k
    else:
        raise ValueError("bips 必须为对象或 [a,b,kij] 列表")
    for (a, b), k in bips_norm.items():
        if not _f(k):
            raise ValueError(f"BIP {a}-{b} 的 kij 非有限数值")
        if abs(k) > 1.0:
            raise ValueError(f"BIP {a}-{b} 的 kij={k} 超出 [-1, 1]")
        if (a, b) not in ((a, a),):
            pass
    # Normalize species list
    items = []
    if isinstance(species_params, dict):
        items = [(str(k), v) for k, v in species_params.items()]
    elif isinstance(species_params, list):
        for rec in species_params:
            if not isinstance(rec, dict) or "name" not in rec:
                raise ValueError("气相物种参数项须包含 name 和 dmc/parameters")
            vec = rec.get("dmc", rec.get("parameters"))
            items.append((str(rec["name"]), vec))
    else:
        if require_all and code != "I":
            raise ValueError("气相 EOS 参数必须按物种显式给出，不能为空")
        items = []
    if require_all and not items and code != "I":
        raise ValueError("气相 EOS 参数不能为空（禁止静默补零或回落理想气体）")
    normalized = {}
    warnings = []
    for name, vec in items:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("气相物种名称不能为空")
        if code == "I":
            # Ideal gas has no DMc; reject misleading parameter tables rather
            # than silently ignoring them.
            if vec not in (None, [], {}):
                if isinstance(vec, dict) and all(v == 0 for v in vec.values()):
                    warnings.append(f"理想气体物种 {name} 的零参数表已忽略；原生 I 模型不使用 DMc。")
                else:
                    raise ValueError(f"理想气体模型 I 不应带非零 DMc 参数（{name}）")
            normalized[name] = None
            continue
        if not isinstance(vec, (list, tuple)) or len(vec) != 7:
            raise ValueError(f"物种 {name} 必须显式给出 7 项 DMc [Tc(K),Pc(bar),omega,k1/k2/k3/N/reserved]，实际长度 {0 if not isinstance(vec,(list,tuple)) else len(vec)}")
        vals = []
        for i, v in enumerate(vec):
            if not _f(v):
                raise ValueError(f"物种 {name} DMc[{i}] 非有限数值")
            vals.append(float(v))
        tc, pc, omg = vals[0], vals[1], vals[2]
        if tc <= 0:
            raise ValueError(f"物种 {name} 临界温度 Tc 必须 >0 K（单位 K，非 °C）")
        if pc <= 0:
            raise ValueError(f"物种 {name} 临界压力 Pc 必须 >0 bar（单位 bar，非 Pa）")
        if not (-1.0 <= omg <= 2.0):
            raise ValueError(f"物种 {name} 偏心因子 omega 超出 [-1,2]")
        if code == "P":
            if vals[6] != 0.0:
                raise ValueError(f"PRSV 物种 {name} DMc[6] 为保留列，必须显式置 0")
            # k1,k2,k3 are finite (already checked).  Native ignores k3 in the
            # alpha expression with k2==0 but requires it to be present.
        elif code == "7":
            # Native TPR78calc uses DMc[0..2] (Tc,Pc,omega) and ignores
            # columns 3..6.  The database supplies the same 7 columns as PRSV
            # (including a signed k1), so they must be present and finite but
            # are explicitly reported as ignored by PR78 rather than rejected
            # or silently invented.
            if any(v != 0.0 for v in vals[3:7]):
                warnings.append(f"PR78 物种 {name} 的 DMc[3:7] 会被原生 7 模型忽略（按数据库原值保留读回）。")
        if tc < 20.0 or tc > 2000.0:
            warnings.append(f"物种 {name} 的 Tc={tc} K 超出常规 EOS 核验范围 [20,2000] K。")
        normalized[name] = vals
    # Validate BIP species names and duplicates
    for (a, b) in bips_norm:
        if normalized and (a not in normalized or b not in normalized):
            raise ValueError(f"BIP 物种 {a}:{b} 不在气相物种集合中")
        if a == b and bips_norm[(a, b)] != 0.0:
            raise ValueError(f"同一物种 BIP {a} 必须为 0")
    # PRSV/PR78 native generator currently writes no IPxPH/PMc BIP table.
    if any(k != 0.0 for k in bips_norm.values()) and code in ("P", "7"):
        warnings.append("非零 BIP 可由独立数值核验调用，但当前原生 headless 生成器不写 IPxPH/PMc；写入原生体系前必须拒绝或另行实现编译，不能静默按零处理。")
    return {"model": code, "species": normalized,
            "mixing_rule": got_mixing,
            "bips": {f"{a}:{b}": float(k) for (a, b), k in sorted(bips_norm.items())},
            "units": explicit_units, "warnings": warnings}


def make_parameter_set(kind, code, *, name=None, species_params=None,
                       aqueous_params=None, source=None, database=None,
                       t_range=None, p_range=None, mixing_rule=None,
                       bips=None, units=None, notes=None, extra=None):
    """Create a canonical, hash-addressed parameter set (never auto-fill)."""
    if kind == "aqueous":
        params, warnings = validate_aqueous_params(code, aqueous_params)
        info = model_info("aqueous", code)
        payload = {"model": code, "name": info["name"], "family": info["family"],
                   "native_key": info["native_key"], "sMod": info["sMod"],
                   "parameters": params, "parameter_names": info["parameter_names"],
                   "units": {"PMc": "native PMc[0:5]"},
                   "validity": info.get("validity", {}),
                   "warnings": warnings + ([info["warning"]] if info.get("warning") else [])}
    elif kind == "gas_eos":
        norm = validate_gas_params(code, species_params, units=units, bips=bips,
                                   mixing_rule=mixing_rule)
        info = model_info("gas", code)
        payload = dict(norm)
        payload.update({"name": info["name"], "family": info["family"],
                        "native_key": info["native_key"], "sMod": info["sMod"],
                        "validity": info.get("validity", {})})
        payload["warnings"] = list(norm.get("warnings", []))
    else:
        raise ValueError("kind 必须为 aqueous 或 gas_eos")
    rec = {
        "schema": SCHEMA, "kind": kind, "created_by": "frreact.gem_models",
        "name": name or f"{kind}:{code}:parameter-set",
        "source": source, "database": database,
        "temperature_range_K": list(t_range) if t_range is not None else None,
        "pressure_range_bar": list(p_range) if p_range is not None else None,
        "payload": payload,
    }
    if notes:
        rec["notes"] = notes
    if extra:
        rec["extra"] = extra
    validate_parameter_set(rec, verify_sha=False)
    rec["sha256"] = fingerprint(rec)
    validate_parameter_set(rec)
    return rec


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def fingerprint(data):
    body = {k: v for k, v in data.items() if k != "sha256"}
    return hashlib.sha256(canonical(body)).hexdigest()


def validate_parameter_set(record, *, verify_sha=True):
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise ValueError("参数集 schema 必须为 " + SCHEMA)
    if verify_sha and record.get("sha256") != fingerprint(record):
        raise ValueError("参数集 sha256 校验失败")
    kind, payload = record.get("kind"), record.get("payload")
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
        raise ValueError("参数集缺少 payload.model")
    code = payload["model"]
    if kind == "aqueous":
        params, _ = validate_aqueous_params(code, payload.get("parameters"))
        info = model_info("aqueous", code)
        if payload.get("sMod") != info["sMod"]:
            raise ValueError("参数集 sMod 与登记模型不符")
    elif kind == "gas_eos":
        sp = payload.get("species")
        bips = payload.get("bips")
        norm = validate_gas_params(code, sp, units=payload.get("units"),
                                   bips=bips, mixing_rule=payload.get("mixing_rule"))
        warnings = norm.get("warnings", [])
        # Saved sets may carry a non-zero BIP warning only if it is explicit;
        # native write path will check again.
    else:
        raise ValueError("未知参数集 kind")
    tr, pr = record.get("temperature_range_K"), record.get("pressure_range_bar")
    for label, rng in (("temperature_range_K", tr), ("pressure_range_bar", pr)):
        if rng is not None:
            if not isinstance(rng, list) or len(rng) != 2 or not all(_finite(x) for x in rng) or rng[0] > rng[1]:
                raise ValueError(f"{label} 必须为递增的 [min,max] 有限数值")
    return True


def save_parameter_set(path, record):
    validate_parameter_set(record)
    if "sha256" not in record:
        record = deepcopy(record)
        record["sha256"] = fingerprint(record)
    validate_parameter_set(record)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return p


def load_parameter_set(path):
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    validate_parameter_set(raw)
    return raw


def edit_parameter_set(record, **changes):
    rec = deepcopy(record)
    payload = rec["payload"]
    if rec["kind"] == "aqueous":
        if "parameters" in changes:
            payload["parameters"] = list(changes["parameters"])
        if "name" in changes:
            rec["name"] = changes["name"]
    else:
        if "species_params" in changes:
            payload["species"] = changes["species_params"]
        if "bips" in changes:
            payload["bips"] = changes["bips"]
        if "mixing_rule" in changes:
            payload["mixing_rule"] = changes["mixing_rule"]
        if "name" in changes:
            rec["name"] = changes["name"]
    rec.pop("sha256", None)
    validate_parameter_set(rec, verify_sha=False)
    rec["sha256"] = fingerprint(rec)
    return rec


def _cond_issues(model, T_K, P_bar, validity, warnings):
    if not _f(T_K) or T_K <= 0:
        raise ValueError("温度必须为 >0 K 的有限数值（注意不要传 °C）")
    if not _f(P_bar) or P_bar <= 0:
        raise ValueError("绝对压力必须为 >0 bar 的有限数值（注意不要传 Pa）")
    for label, val in (("temperature_K", T_K), ("pressure_bar", P_bar)):
        rng = validity.get(label)
        if rng and not (rng[0] <= val <= rng[1]):
            warnings.append(f"{label}={val:g} 超出登记适用范围 {rng}")


def _myers_var(val, attr):
    return getattr(val, attr) if hasattr(val, attr) else val.get(attr)


def evaluate_aqueous(code, params, *, temperature_K, pressure_Pa,
                     x, species, density=None, denW=None, epsilon=None,
                     epsW=None, water_index=None, water_molar_mass=None,
                     flags=None, return_state=False):
    """Evaluate native 5.4.1 aqueous activity equations from a loaded state.

    x: non-negative phase species amounts (any common scale).
    species: list of dicts {name, charge}; for pH pass name 'H+' or hydrogen_index.
    density: water density in kg/m3 (DCH denW[0]); denW may be the 5-point
    DCH vector (kg/m3 and derivatives). epsilon: dielectric constant; epsW may
    be the 5-point DCH vector.  The equations use rho=density/1000 g/cm3 and A,B
    exactly as GEMS3K s_solmod4.cpp.
    """
    info = model_info("aqueous", code)
    pmc, warns = validate_aqueous_params(code, params)
    if water_index is None:
        water_index = len(x) - 1
    n = len(x)
    if n < 1 or len(species) != n:
        raise ValueError("x 与 species 长度必须一致且非空")
    if not (0 <= water_index < n):
        raise ValueError("water_index 越界")
    if water_index != n - 1:
        raise ValueError("GEMS3K 5.4.1 原生假定水为水相最后一个物种（NComp-1），不支持自定义 water_index")
    xs = []
    for v in x:
        if not _f(v) or v < 0:
            raise ValueError("xDC 必须为有限非负数")
        xs.append(float(v))
    total = sum(xs)
    if total <= 0:
        raise ValueError("水相总量必须 >0")
    xw = xs[-1] / total
    if not (0 < xw <= 1):
        raise ValueError("水摩尔分数 xw 必须在 (0,1]")
    charges = []
    for rec in species:
        if not isinstance(rec, dict) or "charge" not in rec:
            raise ValueError("species 每项须含 name/charge")
        z = rec["charge"]
        if not _f(z):
            raise ValueError("物种电荷必须为有限数值")
        charges.append(float(z))
    T = float(temperature_K)
    Pbar = float(pressure_Pa) / 1e5
    if not _f(T) or T <= 0:
        raise ValueError("温度必须为 >0 K 的有限数值（注意不要传 °C）")
    if not _f(Pbar) or Pbar <= 0:
        raise ValueError("绝对压力必须为 >0 bar 的有限数值（注意不要传 Pa）")
    if flags is None:
        flags = {}
    if density is None:
        if denW is None:
            raise ValueError("缺少水密度 density（kg/m3）或 denW 五元数组")
        density = denW[0]
    if not _f(density) or density <= 0:
        raise ValueError("水密度必须 >0 kg/m3")
    if epsilon is None:
        if epsW is None:
            raise ValueError("缺少水介电常数 epsilon 或 epsW 五元数组")
        epsilon = epsW[0]
    if not _f(epsilon) or epsilon <= 0:
        raise ValueError("水介电常数必须 >0")
    rho = float(density) / 1000.0
    eps = float(epsilon)
    Tk = T
    A = 1.82483e6 * math.sqrt(rho) / (Tk * eps) ** 1.5
    B = 50.2916 * math.sqrt(rho) / math.sqrt(Tk * eps)
    if abs(A) < 1e-9 or abs(B) < 1e-9:
        raise RuntimeError("Debye-Huckel A/B 计算失败")
    # DCH DCmm values are kg/mol; solvent molar mass in g/mol.
    if water_molar_mass is None:
        if flags.get("DCmm_water") is not None:
            water_molar_mass = float(flags["DCmm_water"]) * 1000.0
        else:
            # The native converter uses X_j/(DCmm[w]*X_w).  With x in moles,
            # molarity factor is 1/(DCmm[w]*Xw).  Default pure water mass.
            water_molar_mass = M_H2O_DEFAULT
    MwH2O = float(water_molar_mass)
    if not _f(MwH2O) or MwH2O <= 0:
        raise ValueError("水的摩尔质量必须 >0 g/mol")
    # Solute molalities: m_j = X_j / (DCmm_w * X_w) where DCmm_w = MwH2O/1000 kg/mol.
    # Equivalently X_j * 1000/(MwH2O * X_w).
    xw_moles = xs[-1]
    if xw_moles <= 0:
        raise ValueError("水的水相量必须 >0")
    molality = [xs[j] * 1000.0 / (MwH2O * xw_moles) for j in range(n - 1)]
    molT = sum(molality)
    Nw = 1000.0 / MwH2O
    # Native IonicStrength loops j < NComp-1, excluding water (last).
    IS = 0.5 * sum(molality[j] * charges[j] ** 2 for j in range(n - 1))
    sqI = math.sqrt(IS)
    Lgam = math.log10(xw)
    if Lgam < -0.7:
        Lgam = -0.7
    lnxw = math.log(xw)
    # Effective parameters for Helgeson (s_solmod4.cpp BgammaTP/IonsizeTP)
    bgam, ao = pmc[0], pmc[1]
    flagNeut = int(pmc[2]) if code == "H" else 0
    flagH2O = int(pmc[3])
    flagMol = 0
    eff_warnings = list(warns)
    if code == "H":
        flagElect = int(pmc[4])
        if flagElect != 0:
            # Native PTparam gets RhoW already scaled by /1e3 from DCH
            # (ms_multi_diff.cpp), while epsW is passed unchanged.  RhoW[1:4]
            # are scaled with RhoW[0], matching native derivatives.
            if denW is not None:
                rhoW = [float(v) / 1000.0 for v in denW[:5]]
            else:
                rhoW = [float(density) / 1000.0, 0.0, 0.0, 0.0, 0.0]
            if epsW is not None:
                use_eps = list(epsW[:5])
            else:
                use_eps = [float(epsilon), 0.0, 0.0, 0.0, 0.0]
            while len(rhoW) < 5:
                rhoW.append(0.0)
            while len(use_eps) < 5:
                use_eps.append(0.0)
            if (denW is None or all(v == 0.0 for v in rhoW[1:5])) and \
               (epsW is None or all(v == 0.0 for v in use_eps[1:5])):
                if abs(T - 298.15) > 1e-6 or abs(Pbar - 1.0) > 1e-6:
                    eff_warnings.append("Helgeson flagElect!=0 需要 denW/epsW 导数才能精确计算 TP 依赖参数；导数缺失时结果不可作验收数值。")
            bgam, ao = _helgeson_tp_params(flagElect, Tk, Pbar, rhoW,
                                           use_eps, pmc[1])
        else:
            bgam = pmc[0]
            ao = pmc[1]
    elif code == "D":
        flagMol = 0 if flags.get("flagMol", 0) == 0 else 1
    elif code == "1":
        flagMol = 0
    # Effective ionic strength diagnostics
    condition_warnings = list(eff_warnings)
    _cond_issues(code, Tk, Pbar, info.get("validity", {}), condition_warnings)
    I_range = info.get("validity", {}).get("ionic_strength_mol_kg")
    if I_range and not (I_range[0] <= IS <= I_range[1]):
        condition_warnings.append(f"I={IS:.6g} mol/kg 超出模型 {code} 的经验适用范围 {I_range}")
    # Compute internal lnGamma
    lnGamma = [0.0] * n
    if code in ("D", "H", "1"):
        if code == "D":
            for j in range(n - 1):
                if charges[j] != 0:
                    lgGam = (-A * charges[j] ** 2) * (sqI / (1.0 + sqI) - 0.3 * IS)
                else:
                    lgGam = 0.0
                lnGamma[j] = (lgGam + Lgam) * LN10 if flagMol == 0 else lgGam * LN10
            if flagH2O == 1:
                if IS > 0 and sqI > 0:
                    zt = sum(molality[k] * charges[k] ** 2 for k in range(n - 1))
                    zz = zt / molT if molT > 0 else 0.0
                    sig = 3.0 / sqI * (1.0 + sqI - 1.0 / (1.0 + sqI) - 2.0 * math.log(1.0 + sqI))
                    flagGD = flags.get("DaviesWaterActivity", 1)
                    if flagGD == 1:
                        lgaw = (1.0 / Nw) * (-molT / LN10 + (2.0 / 3.0) * A * sqI * sig - 0.3 * A * IS * IS)
                    else:
                        if zz == 0:
                            lgaw = (1.0 / Nw) * (-molT / LN10 + (2.0 / 3.0) * A * sqI * sig)
                        else:
                            lgaw = (1.0 / Nw) * (-molT / LN10 + (2.0 / 3.0) * A * sqI * sig - 2.0 * (-0.3 / zz) * A * IS * IS)
                    if flagMol == 0:
                        lgaw += molT / Nw / LN10 + lnxw / LN10
                    lnaw = lgaw * LN10
                    lnGamma[-1] = lnaw - lnxw
                else:
                    lnGamma[-1] = 0.0
            else:
                lnGamma[-1] = 0.0
        elif code == "H":
            for j in range(n - 1):
                z = charges[j]
                if z != 0:
                    lgGam = (-A * sqI * z * z) / (1.0 + B * ao * sqI) + bgam * IS
                else:
                    lgGam = bgam * IS if flagNeut == 1 else 0.0
                lnGamma[j] = (lgGam + Lgam) * LN10
            if flagH2O == 1:
                if IS > 0 and sqI > 0 and molT > 0:
                    Lam = 1.0 + (ao * B) * sqI
                    sig = 3.0 / ((ao ** 3) * (B ** 3) * (IS ** 1.5)) * (Lam - 1.0 / Lam - 2.0 * math.log(Lam))
                    Phit = 0.0
                    for k in range(n - 1):
                        z = charges[k]
                        if z == 0 and flagNeut == 0:
                            term = (z * z * A * sqI * sig) / 3.0 + Lgam / ((MwH2O / 1000.0) * molT)
                        else:
                            term = (z * z * A * sqI * sig) / 3.0 + Lgam / ((MwH2O / 1000.0) * molT) - bgam * IS / 2.0
                        Phit += -LN10 * molality[k] * term
                    Phi = Phit / molT
                    lnaw = -Phi * molT / Nw
                    lnGamma[-1] = lnaw - lnxw
                else:
                    lnGamma[-1] = 0.0
            else:
                lnGamma[-1] = 0.0
        else:  # '1' limiting law
            for j in range(n - 1):
                z = charges[j]
                lgGam = -A * z * z * sqI if z != 0 else 0.0
                lnGamma[j] = (lgGam + Lgam) * LN10
            if flagH2O == 1:
                if IS > 0 and sqI > 0 and molT > 0:
                    Phit = 0.0
                    for k in range(n - 1):
                        z = charges[k]
                        term = (z * z * A * sqI) / 3.0 + Lgam / ((MwH2O / 1000.0) * molT)
                        Phit += -LN10 * molality[k] * term
                    Phi = Phit / molT
                    lnaw = -Phi * molT / Nw
                    lnGamma[-1] = lnaw - lnxw
                else:
                    lnGamma[-1] = 0.0
            else:
                lnGamma[-1] = 0.0
    # External gamma with GEMS asymmetry corrections
    nonlog_solute = 1.0 - xw
    nonlog_water = 2.0 - xw - 1.0 / xw
    gamma = []
    for j in range(n):
        lnS = lnGamma[j] + (nonlog_water if j == n - 1 else nonlog_solute)
        gamma.append(1.0 if abs(lnS) >= 706.8936 else math.exp(lnS))
    water_internal = lnGamma[-1]
    lnaw = water_internal + lnxw if flagH2O == 1 else 0.0
    aw = math.exp(lnaw)
    water_activity = aw
    # pH from H+ if present
    h_index = None
    for j, rec in enumerate(species):
        if j < n - 1 and (rec.get("name") == "H+" or rec.get("is_proton")):
            h_index = j
            break
    if h_index is None:
        for j, rec in enumerate(species):
            if j < n - 1 and rec.get("name") in ("H+", "H+1"):
                h_index = j
                break
    pH = None
    if h_index is not None:
        mH = molality[h_index]
        aH = mH * gamma[h_index]
        if aH > 0:
            pH = -math.log10(aH)
    result = {
        "model": code, "name": info["name"], "sMod": info["sMod"],
        "temperature_K": Tk, "pressure_bar": Pbar,
        "A_DH": A, "B_DH": B, "density_g_cm3": rho, "epsilon": eps,
        "ionic_strength": IS, "xw": xw, "mw_water_g_mol": MwH2O,
        "effective_b_gamma": bgam, "effective_a_size": ao,
        "flagNeut": flagNeut, "flagH2O": flagH2O, "flagMol": flagMol,
        "molalities": molality,
        "lnGamma_internal": lnGamma,
        "gamma": gamma,
        "water_activity": water_activity,
        "water_gamma_internal": gamma[-1],
        "pH": pH,
        "warnings": condition_warnings,
        "validity": info.get("validity", {}),
    }
    if return_state:
        result["species"] = [dict(rec) for rec in species]
        result["x"] = xs
    return result


def _helgeson_tp_params(flagElect, Tk, Pbar, rhoW, epsW, ac):
    """Exact THelgeson::Gfunction + BgammaTP + IonsizeTP effective values.

    rhoW is the native RhoW array (RhoW[0] in g/cm3 and derivatives, already
    divided by 1e3 for DCH input); epsW is the native EpsW array.
    Returns (bgam, ao).
    """
    rho = rhoW[0]
    alpha = -rhoW[1] / rho if rho else 0.0
    daldT = alpha * alpha - rhoW[2] / rho if rho else 0.0
    beta = rhoW[3] / rho if rho else 0.0
    D = rho
    Tc = Tk - 273.15
    P = Pbar
    if D >= 1.3:
        raise ValueError("Helgeson G-function 要求密度 <1.3 g/cm3")
    C = [-0.2037662e+01, 0.5747000e-02, -0.6557892e-05,
         0.6107361e+01, -0.1074377e-01, 0.1268348e-04]
    cC = [0.3666666e+02, -0.1504956e-09, 0.5017997e-13]
    pw = abs(1.0 - D)
    if pw == 0.0:
        raise ValueError(
            "Helgeson G-function 在密度恰为 1.000 g/cm3 时导数奇异；"
            "请提供该温压下的实际水密度（例如 25 C 时约 0.997 g/cm3）")
    a = C[0] + C[1] * Tc + C[2] * Tc * Tc
    b = C[3] + C[4] * Tc + C[5] * Tc * Tc
    g = a * (pw ** b)
    dgdD = -a * b * (pw ** (b - 1.0))
    dadT = C[1] + 2.0 * C[2] * Tc
    dadTT = 2.0 * C[2]
    dbdT = C[4] + 2.0 * C[5] * Tc
    dbdTT = 2.0 * C[5]
    dDdT = -D * alpha
    dDdP = D * beta
    dDdTT = -D * (daldT - alpha * alpha)
    Db = pw ** b
    dDbdT = -b * (pw ** (b - 1.0)) * dDdT + math.log(pw) * Db * dbdT
    dDbdTT = (-(b * (pw ** (b - 1.0)) * dDdTT
                + (pw ** (b - 1.0)) * dDdT * dbdT
                + b * dDdT * (-(b - 1.0) * (pw ** (b - 2.0)) * dDdT
                              + math.log(pw) * (pw ** (b - 1.0)) * dbdT))
              + math.log(pw) * (pw ** b) * dbdTT
              - (pw ** b) * dbdT * dDdT / (1.0 - D)
              + math.log(pw) * dbdT * dDbdT)
    dgdP = dgdD * dDdP
    dgdT = a * dDbdT + Db * dadT
    d2gdT2 = a * dDbdTT + 2.0 * dDbdT * dadT + Db * dadTT
    if (Tc < 155.0) or (P > 1000.0) or (Tc > 355.0):
        Gf, dGfdP, dGfdT, d2GfdT2 = g, dgdP, dgdT, d2gdT2
    else:
        tempy = (Tc - 155.0) / 300.0
        ft = tempy ** 4.8 + cC[0] * tempy ** 16.0
        dftdT = 4.8 / 300.0 * tempy ** 3.8 + 16.0 / 300.0 * cC[0] * tempy ** 15.0
        dftdTT = (3.8 * 4.8 / (300.0 * 300.0) * tempy ** 2.8
                  + 15.0 * 16.0 / (300.0 * 300.0) * cC[0] * tempy ** 14.0)
        fp = cC[1] * (1000.0 - P) ** 3 + cC[2] * (1000.0 - P) ** 4
        dfpdP = -3.0 * cC[1] * (1000.0 - P) ** 2 - 4.0 * cC[2] * (1000.0 - P) ** 3
        f = ft * fp
        dfdP = ft * dfpdP
        dfdT = fp * dftdT
        d2fdT2 = fp * dftdTT
        Gf = g - f
        dGfdP = dgdP - dfdP
        dGfdT = dgdT - dfdT
        d2GfdT2 = d2gdT2 - d2fdT2
    switch = {
        1: (2., 1., 1., 1., -1., 0.030056, -202.55, -2.9092, 20302, -0.206,
            -1.50, 53300., 178650., -174.623, 2.164, 0.97, 1.81),
        2: (2., 1., 1., 1., -1., 0.0172, -115.36, -1.1857, 13854.2, -0.262,
            -2.53, 38628.4, 164870., -70.0, 1.727, 1.33, 1.81),
        3: (2., 1., 1., 1., -1., 0.030056, -202.55, -2.9092, 20302, -0.206,
            -1.50, 53300., 205520., -267.4, 1.836, 0.97, 1.40),
        4: (2., 1., 1., 1., -1., 0.0172, -115.36, -1.1857, 13854.2, -0.262,
            -2.53, 38628.4, 191730., -335.7, 1.26, 1.33, 1.40),
    }
    if flagElect not in switch:
        raise ValueError("不支持的 Helgeson flagElect")
    (ni, nc, na, zc, za, a1, a2, a3, a4, a5, c1, c2, omg, bg1, bs, rc, ra) = switch[flagElect]
    eta = 1.66027e5
    rec = rc + abs(zc) * (0.94 + Gf)
    rea = ra + abs(za) * Gf
    X1 = (-eta * nc * (abs(zc ** 3) / rec ** 2 - zc / (3.082 + Gf) ** 2)
          - eta * na * (abs(za ** 3) / rea ** 2 - za / (3.082 + Gf) ** 2))
    X2 = (2.0 * eta * nc * (abs(zc ** 4) / rec ** 3 - zc / (3.082 + Gf) ** 3)
          + 2.0 * eta * nc * (abs(zc ** 4) / rec ** 3 - zc / (3.082 + Gf) ** 3))
    omgpt = eta * (nc * zc * zc / rec + na * za * za / rea)
    eps = epsW[0]
    yborn = 1.0 / (eps ** 2) * epsW[1]
    xborn = 1.0 / (eps ** 2) * (epsW[2] - 2.0 / eps * epsW[1] ** 2)
    qborn = 1.0 / (eps ** 2) * epsW[3]
    domdt = X1 * dGfdT
    d2omdt2 = X2 * dGfdT ** 2 + X1 * d2GfdT2
    domdp = X1 * dGfdP
    nbg = (-ni * bg1 / 2.0 + ni * bs * (Tk - 298.15) / 2.0
           - c1 * (Tk * math.log(Tk / 298.15) - Tk + 298.15)
           + a1 * (Pbar - 1.0) + a2 * math.log((2600.0 + Pbar) / (2600.0 + 1.0))
           - c2 * ((1.0 / (Tk - 228.0) - 1.0 / (298.15 - 228.0)) * (228.0 - Tk) / 228.0
                   - Tk / (228.0 * 228.0) * math.log((298.15 * (Tk - 228.0)) / (Tk * (298.15 - 228.0))))
           + 1.0 / (Tk - 228.0) * (a3 * (Pbar - 1.0) + a4 * math.log((2600.0 + Pbar) / (2600.0 + 1.0)))
           + a5 * (omgpt * (1.0 / eps - 1.0) - omg * (1.0 / 78.24513795 - 1.0)
                   + (-5.798650444e-5) * omg * (Tk - 298.15)))
    bgam = nbg / (2.0 * LN10 * 1.98721 * Tk) * 2.0 / ni
    c = 2.0 / ni * (nc * abs(zc) + na * abs(za))
    ao = ac + c * Gf
    return bgam, ao


def evaluate_gas(code, species_params, x, *, temperature_K, pressure_Pa,
                 bips=None, mixing_rule=None, return_state=False):
    """Evaluate native 5.4.1 gas fugacity/compressibility/molar volume.

    species_params: mapping species -> DMc length-7 vector (I may use {name: None})
    x: mole fractions (non-negative; normalized internally, must sum ~1).
    Returns native-compatible gamma (phi_i/phi_pure_i), native Pparc
    (native placeholder total P for ideal gas; phi_pure_i*P_bar for cubic),
    physical fugacity f_i=x_i*phi_i*P_bar, Z, and molar volume in cm3/mol.
    """
    info = model_info("gas", code)
    if code == "-":
        raise ValueError("gas=- 表示禁用气相，不能调用气相 EOS 数值求值")
    norm = validate_gas_params(code, species_params, bips=bips, mixing_rule=mixing_rule,
                               require_all=False)
    if not isinstance(species_params, dict) and not isinstance(species_params, (list, tuple)):
        raise ValueError("species_params 必须为物种参数集合")
    # Build ordered list of species names from dict or list
    if isinstance(species_params, dict):
        names = list(species_params.keys())
    else:
        names = [str(rec["name"]) for rec in species_params]
    if len(x) != len(names):
        raise ValueError("x 长度必须与 species_params 物种数一致")
    vals = []
    for v in x:
        if not _f(v) or v < 0:
            raise ValueError("气相摩尔分数必须为非负有限数")
        vals.append(float(v))
    s = sum(vals)
    if not (abs(s - 1.0) <= 1e-8 or s > 0):
        raise ValueError("气相摩尔分数之和必须 >0")
    if abs(s - 1.0) > 1e-8:
        # normalize only if caller passed amounts; record explicit flag
        total = s
        xf = [v / total for v in vals]
    else:
        total = 1.0
        xf = vals
    T = float(temperature_K)
    Pbar = float(pressure_Pa) / 1e5
    warns = list(norm.get("warnings", []))
    _cond_issues(code, T, Pbar, info.get("validity", {}), warns)
    if code == "I":
        result = {
            "model": "I", "name": "Ideal", "sMod": info["sMod"],
            "temperature_K": T, "pressure_bar": Pbar,
            "x": xf, "species": names,
            "phi": [1.0] * len(names),
            "phi_pure": [1.0] * len(names),
            "gamma_native": [1.0] * len(names),
            "pparc_native_bar": [Pbar] * len(names),
            "fugacity_coeff_mix": [1.0] * len(names),
            "fugacity_bar": [xf[i] * Pbar for i in range(len(names))],
            "fDQF_native": [0.0] * len(names),
            "Z": 1.0, "molar_volume_cm3": R_CONST * T / Pbar * 10.0,
            "native_pparc_is_placeholder": True,
            "warnings": warns,
        }
        if return_state:
            result["species_params"] = deepcopy(species_params)
        return result
    # P or 7
    if not isinstance(species_params, dict):
        sp_map = {str(rec["name"]): rec.get("dmc", rec.get("parameters")) for rec in species_params}
    else:
        sp_map = species_params
    if set(sp_map.keys()) != set(names):
        raise ValueError("species_params 与 x 物种不一致")
    # Ensure all explicit
    dmcs = []
    for nm in names:
        if nm not in norm["species"] or norm["species"][nm] is None:
            raise ValueError(f"缺少气相物种 {nm} 的 DMc 参数（禁止静默补零或回落理想）")
        dmcs.append(norm["species"][nm])
    bips_norm = {}
    for key, k in norm["bips"].items():
        a, b = key.split(":")
        bips_norm[(a, b)] = k
        bips_norm[(b, a)] = k
    # Pure component a,b + residual pure fugacity coefficient
    a_pure, b_pure, phi_pure, ln_phi_pure, vol_pure = [], [], [], [], []
    for nm, dmc in zip(names, dmcs):
        Tc, Pc, omg = dmc[0], dmc[1], dmc[2]
        Tred = T / Tc
        if code == "P":
            k1, k2, k3 = dmc[3], dmc[4], dmc[5]
            k0 = 0.378893 + 1.4897153 * omg - 0.17131848 * omg ** 2 + 0.0196554 * omg ** 3
            if T >= Tc:
                k1 = k2 = k3 = 0.0
            k = k0 + (k1 + k2 * (k3 - Tred) * (1.0 - math.sqrt(Tred))) * (1.0 + math.sqrt(Tred)) * (0.7 - Tred)
            ac = 0.457235 * R_CONST ** 2 * Tc ** 2 / Pc
            bp = 0.077796 * R_CONST * Tc / Pc
        else:
            if omg <= 0.491:
                k = 0.37464 + 1.54226 * omg - 0.26992 * omg ** 2
            else:
                k = 0.379642 + 1.48503 * omg - 0.164423 * omg ** 2 + 0.0166666 * omg ** 3
            ac = 0.457235529 * R_CONST ** 2 * Tc ** 2 / Pc
            bp = 0.0777960739 * R_CONST * Tc / Pc
        alph = (1.0 + k * (1.0 - math.sqrt(Tred))) ** 2
        ap = alph * ac
        a_pure.append(ap)
        b_pure.append(bp)
        # pure fugacity coefficient at T,Pbar using same cubic root selection
        A_p = ap * Pbar / (R_CONST ** 2 * T * T)
        B_p = bp * Pbar / (R_CONST * T)
        z1, z2, z3 = _cardano(B_p - 1.0, A_p - 3.0 * B_p ** 2 - 2.0 * B_p,
                              B_p ** 3 + B_p ** 2 - A_p * B_p)
        zp, lnfp = _select_root(z1, z2, z3, A_p, B_p, threshold_mode="pure")
        if zp is None:
            raise RuntimeError(f"纯组分 {nm} 的 PR 立方根求解失败")
        phi_p = math.exp(lnfp)
        phi_pure.append(phi_p)
        ln_phi_pure.append(lnfp)
        vol_pure.append(zp * R_CONST * T / Pbar * 10.0)
    # Mixing with optional constant BIPs
    N = len(names)
    AA = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i == j:
                kij = 0.0
            else:
                kij = bips_norm.get((names[i], names[j]), 0.0)
            AA[i][j] = math.sqrt(a_pure[i] * a_pure[j]) * (1.0 - kij)
    amix = sum(xf[i] * xf[j] * AA[i][j] for i in range(N) for j in range(N))
    bmix = sum(xf[i] * b_pure[i] for i in range(N))
    A = amix * Pbar / (R_CONST ** 2 * T * T)
    B = bmix * Pbar / (R_CONST * T)
    z1, z2, z3 = _cardano(B - 1.0, A - 3.0 * B ** 2 - 2.0 * B,
                          B ** 3 + B ** 2 - A * B)
    zmix, lnfmix = _select_root(z1, z2, z3, A, B, threshold_mode="mix")
    if zmix is None:
        raise RuntimeError("气相混合物 PR 立方根求解失败")
    phi_mix = []
    gamma_native = []
    for i in range(N):
        sm = sum(xf[j] * AA[i][j] for j in range(N))
        lnfci = ((b_pure[i] / bmix) * (zmix - 1.0) - math.log(zmix - B)
                 + A / (SQRT8 * B) * (2.0 * sm / amix - b_pure[i] / bmix)
                 * math.log((zmix + B * (1.0 - SQRT2)) / (zmix + B * (1.0 + SQRT2))))
        fci = math.exp(lnfci)
        phi_mix.append(fci)
        if xf[i] > 1.0e-20:
            gamma_native.append(fci / phi_pure[i])
        else:
            gamma_native.append(1.0)
    pparc = [phi_pure[i] * Pbar for i in range(N)]
    fugacity = [xf[i] * phi_mix[i] * Pbar for i in range(N)]
    fDQF = list(ln_phi_pure)  # native PM.fDQF for cubic gas = ln(phi_pure)
    result = {
        "model": code, "name": info["name"], "sMod": info["sMod"],
        "temperature_K": T, "pressure_bar": Pbar,
        "x": xf, "species": names,
        "a_pure": a_pure, "b_pure": b_pure,
        "phi_pure": phi_pure, "ln_phi_pure": ln_phi_pure,
        "a_mix": amix, "b_mix": bmix, "A": A, "B": B,
        "phi": phi_mix,
        "fugacity_coeff_mix": phi_mix,
        "gamma_native": gamma_native,
        "pparc_native_bar": pparc,
        "fugacity_bar": fugacity,
        "fDQF_native": fDQF,
        "Z": zmix, "molar_volume_cm3": zmix * R_CONST * T / Pbar * 10.0,
        "molar_volume_pure_cm3": vol_pure,
        "mixing_rule": norm["mixing_rule"],
        "bips": norm["bips"],
        "native_pparc_is_placeholder": False,
        "warnings": warns,
    }
    if return_state:
        result["species_params"] = deepcopy(species_params)
    return result


def _cardano(a2, a1, a0):
    q = (a2 * a2 - 3.0 * a1) / 9.0
    rc = (2.0 * a2 ** 3 - 9.0 * a2 * a1 + 27.0 * a0) / 54.0
    q3 = q ** 3
    rc2 = rc * rc
    if q == 0 and rc == 0:
        return -a2 / 3.0, -a2 / 3.0, -a2 / 3.0
    if rc2 < q3:
        theta = math.acos(max(-1.0, min(1.0, rc / math.sqrt(q3))))
        z1 = -2.0 * math.sqrt(q) * math.cos(theta / 3.0) - a2 / 3.0
        z2 = -2.0 * math.sqrt(q) * math.cos(theta / 3.0 + 2.0 / 3.0 * 3.1415927) - a2 / 3.0
        z3 = -2.0 * math.sqrt(q) * math.cos(theta / 3.0 - 2.0 / 3.0 * 3.1415927) - a2 / 3.0
    else:
        if rc == 0:
            ac = 0.0
        else:
            ac = (-1.0 if rc > 0 else 1.0) * (abs(rc) + math.sqrt(max(0.0, rc2 - q3))) ** (1.0 / 3.0)
        bc = q / ac if ac != 0 else 0.0
        z1 = z2 = z3 = ac + bc - a2 / 3.0
    return z1, z2, z3


def _select_root(z1, z2, z3, A, B, threshold_mode="mix"):
    # Match native cardano/log evaluation; B>0 always for our P>0.
    def lnf_root(z):
        if z <= B:
            return 1000.0 if threshold_mode == "pure" else 100.0
        if B == 0:
            return z - 1.0
        return (-math.log(z - B)
                - A / (B * SQRT8) * math.log((z + (1.0 + SQRT2) * B) / (z + (1.0 - SQRT2) * B))
                + z - 1.0)
    l1, l2, l3 = lnf_root(z1), lnf_root(z2), lnf_root(z3)
    if l2 < l1:
        z, lf = z2, l2
    else:
        z, lf = z1, l1
    if l3 < lf:
        z, lf = z3, l3
    if abs(lf) >= 700:
        return None, lf
    return z, lf


def native_check_from_system(summary, payload, node, *, phase_index=0,
                             gas_index=None, model_code=None, gas_code=None):
    """Compare standalone evaluators with native DBR/IPM/DCH readback.

    payload is inspect_system() payload (raw bytes); node is a DBR dict from
    GemNode.dump() or GEM JSON.  Returns a structured comparison report.
    """
    import json as _json
    dch = _json.loads(payload["dch"])[0]["dch"]
    ipm = _json.loads(payload["ipm"])[0]["ipm"]
    ni = dch["nIC"]
    nc = dch["nDC"]
    counts = dch["nDCinPH"]
    phases = summary["phases"]
    # charge axis
    charge_ic = None
    for idx, code in enumerate(dch["ccIC"]):
        if code == "z":
            charge_ic = idx
            break
    if charge_ic is None:
        raise ValueError("DCH 缺少电荷独立组分（ccIC='z'）")
    def charge_of(j):
        return dch["A"][j * ni + charge_ic]
    def phase_slice(k):
        start = sum(counts[:k])
        sel = list(range(start, start + counts[k]))
        return sel
    sel = phase_slice(phase_index)
    x_phase = [node["xDC"][j] for j in sel]
    species = [{"name": summary["species"][j], "charge": charge_of(j)} for j in sel]
    # Water molar mass selected phase water last species
    w_index_global = sel[-1]
    dcmm_w = dch["DCmm"][w_index_global]
    # find denW/epsW point closest/clamped matching node TK/P
    nTp, nPp = dch["nTp"], dch["nPp"]
    Tvals, Pvals = dch["TKval"], dch["Pval"]
    best = None
    for ip in range(nPp):
        for it in range(nTp):
            idx = ip * nTp + it  # native check_grid_TP order
            diff = abs(Tvals[it] - node["TK"]) + abs(Pvals[ip] - node.get("P", dch["Pval"][ip])) / 1e6
            if best is None or diff < best[0]:
                best = (diff, idx)
    pt = best[1] if best else 0
    grid = nTp * nPp
    def _dch_vec(name):
        arr = dch.get(name, [])
        if len(arr) >= 5 * grid:
            return [arr[k * grid + pt] for k in range(5)]
        if len(arr) >= 5:
            return list(arr[:5])
        raise ValueError(f"DCH 缺少 {name} 五元数组")
    denW = _dch_vec("denW")
    epsW = _dch_vec("epsW")
    smod = ipm["sMod"][phase_index]
    acode = model_code or (smod[0] if smod and smod[0] in AQUEOUS else None)
    if acode not in AQUEOUS:
        raise ValueError(f"原生体系 {phases[phase_index]} 的模型代码 {smod!r} 未认证")
    # PMc is a per-solution-phase concatenation of LsMod[k*3]*LsMod[k*3+2]
    pmc_start = sum(ipm["LsMod"][q * 3] * ipm["LsMod"][q * 3 + 2] for q in range(phase_index))
    pmc_len = ipm["LsMod"][phase_index * 3] * ipm["LsMod"][phase_index * 3 + 2]
    pmc_full = list(ipm.get("PMc", [])[pmc_start:pmc_start + pmc_len])
    if len(pmc_full) < 5:
        raise ValueError("IPM 缺少 PMc 水溶液参数段")
    pmc = pmc_full[:5]
    flag_mol = int(pmc_full[5]) if len(pmc_full) > 5 else 0
    flags = {"DCmm_water": dcmm_w, "flagMol": flag_mol,
             "DaviesWaterActivity": 1}
    aq = evaluate_aqueous(acode, pmc, temperature_K=node["TK"],
                          pressure_Pa=node.get("P", 1e5),
                          x=x_phase, species=species,
                          denW=denW, epsW=epsW, water_molar_mass=dcmm_w * 1000.0,
                          flags=flags)
    # Compare external gamma, water gamma, pH, IS
    native_gam = [node["gam"][j] for j in sel]
    diffs = [abs(aq["gamma"][i] - native_gam[i]) / max(1.0, abs(native_gam[i]))
             for i in range(len(sel))]
    # Native water activity derived from external Gamma_water:
    # ln(Gamma_ext,w) = lnGamma_internal,w + NonLogTermW
    xw = x_phase[-1] / sum(x_phase) if sum(x_phase) > 0 else 0.0
    water_activity_native = None
    if xw > 0 and native_gam[-1] > 0:
        nonlog_w = 2.0 - xw - 1.0 / xw
        if pmc[3] == 1.0:
            water_activity_native = math.exp(math.log(native_gam[-1]) - nonlog_w) * xw
        else:
            water_activity_native = 1.0
    report = {
        "phase": phases[phase_index], "model": acode,
        "sMod_native": smod, "sMod_expected": AQUEOUS[acode]["sMod"],
        "LsMod_native": list(ipm["LsMod"][phase_index * 3:phase_index * 3 + 3]),
        "PMc": pmc_full, "PMc_effective5": pmc, "flagMol": flag_mol,
        "ionic_strength_native": node.get("IS"),
        "ionic_strength_eval": aq["ionic_strength"],
        "ionic_strength_abs_diff": abs((node.get("IS") or 0.0) - aq["ionic_strength"]),
        "pH_native": node.get("pH"),
        "pH_eval": aq["pH"],
        "pH_abs_diff": abs((node.get("pH") or 0.0) - aq["pH"]) if aq["pH"] is not None else None,
        "gamma_max_abs_diff": max(diffs) if diffs else 0.0,
        "gamma_native": native_gam, "gamma_eval": aq["gamma"],
        "water_gamma_native": native_gam[-1],
        "water_gamma_eval": aq["gamma"][-1],
        "water_activity_native": water_activity_native,
        "water_activity_eval": aq["water_activity"],
        "water_activity_abs_diff": (abs(water_activity_native - aq["water_activity"])
                                    if water_activity_native is not None else None),
        "effective_b_gamma": aq["effective_b_gamma"],
        "effective_a_size": aq["effective_a_size"],
        "warnings": aq["warnings"],
    }
    if gas_index is not None:
        sel_g = phase_slice(gas_index)
        gsmod = ipm["sMod"][gas_index]
        gcode = gas_code or (gsmod[0] if gsmod and gsmod[0] in GAS else None)
        if gcode not in GAS or gcode == "-":
            raise ValueError(f"原生气相模型 {gsmod!r} 未认证")
        xg = [node["xDC"][j] for j in sel_g]
        total_g = sum(xg)
        if total_g > 0:
            xg_frac = [v / total_g for v in xg]
        else:
            xg_frac = [0.0] * len(xg)
        # DMc slice
        col = ipm["LsMdc"][gas_index * 3]
        start = sum(ipm["LsMdc"][q * 3] * counts[q] for q in range(gas_index))
        nsp = counts[gas_index]
        dmc_slice = ipm.get("DMc", [])[start:start + col * nsp]
        sp_map = {}
        for i, j in enumerate(sel_g):
            nm = summary["species"][j]
            if gcode == "I":
                sp_map[nm] = None
            else:
                row = dmc_slice[i * col:(i + 1) * col]
                if len(row) != 7:
                    raise ValueError(f"气相物种 {nm} 的 DMc 长度 {len(row)} 不为 7")
                sp_map[nm] = list(row)
        # native pparc and fDQF slices
        gasrep = evaluate_gas(gcode, sp_map, xg_frac,
                              temperature_K=node["TK"],
                              pressure_Pa=node.get("P", 1e5))
        ngam = [node["gam"][j] for j in sel_g]
        npparc = [ipm["Pparc"][j] for j in sel_g] if "Pparc" in ipm else None
        nfdqf = [ipm["fDQF"][j] for j in sel_g] if "fDQF" in ipm else None
        report["gas"] = {
            "phase": phases[gas_index], "model": gcode,
            "sMod_native": gsmod, "sMod_expected": GAS[gcode]["sMod"],
            "LsMod_native": list(ipm["LsMod"][gas_index * 3:gas_index * 3 + 3]),
            "LsMdc_native": list(ipm["LsMdc"][gas_index * 3:gas_index * 3 + 3]),
            "species": [summary["species"][j] for j in sel_g],
            "x": xg_frac,
            "gamma_native": ngam,
            "gamma_eval": gasrep["gamma_native"],
            "gamma_max_abs_diff": max(abs(a - b) for a, b in zip(ngam, gasrep["gamma_native"])) if ngam else 0.0,
            "pparc_native_bar": npparc,
            "pparc_eval_bar": gasrep["pparc_native_bar"],
            "fDQF_native": nfdqf,
            "fDQF_eval": gasrep["fDQF_native"],
            "fugacity_bar": gasrep["fugacity_bar"],
            "phi": gasrep["phi"],
            "Z": gasrep["Z"],
            "molar_volume_cm3": gasrep["molar_volume_cm3"],
            "native_pparc_is_placeholder": gasrep.get("native_pparc_is_placeholder"),
            "warnings": gasrep.get("warnings", []),
        }
    return report


def native_write_check(record, *, native_gas_species=None, tolerance=1.0e-4):
    """Gate a validated parameter set before writing a native GEMS3K system.

    The native headless generator (GEMSGUI 3.14.0 + patch 0002/0003) takes
    aqueous PMc and gas model codes from environment variables, but takes
    cubic gas DMc columns from the selected database DComp records.  Therefore
    a non-zero BIP or a cubic parameter table that differs from the native
    readback must be rejected explicitly instead of being silently ignored.
    For aqueous models and ideal gas, the generator writes the exact validated
    values.  For PRSV/PR78, call this helper again with the native DMc rows
    read back from IPM before solving.
    """
    validate_parameter_set(record)
    kind = record["kind"]
    payload = record["payload"]
    code = payload["model"]
    if kind == "aqueous":
        params = [float(v) for v in payload["parameters"]]
        return {
            "schema": record["schema"], "kind": kind, "model": code,
            "parameter_set_sha256": record["sha256"],
            "status": "native_generator_environment",
            "native_key": payload.get("native_key"),
            "sMod": payload.get("sMod"),
            "expected_native_PMc": params,
            "checks": ["params_validated_before_write", "native_PMc_readback_required"],
        }
    if code == "-":
        return {
            "schema": record["schema"], "kind": kind, "model": "-",
            "parameter_set_sha256": record["sha256"],
            "status": "gas_phase_disabled",
            "expected_native_phases": [],
            "checks": ["no_gas_phase_expected", "dissolved_volatiles_retained_in_liquid"],
        }
    if code == "I":
        non_empty = [k for k in (payload.get("species") or {})]
        if non_empty:
            # Ideal gas has no DMc; validate_gas_params may have accepted
            # explicit None entries, which are harmless placeholders.
            for nm in non_empty:
                if payload["species"].get(nm) is not None:
                    raise ValueError(f"理想气体物种 {nm} 带非零 DMc 参数，拒绝写入原生体系")
        return {
            "schema": record["schema"], "kind": kind, "model": "I",
            "parameter_set_sha256": record["sha256"],
            "status": "native_generator_environment",
            "native_key": payload.get("native_key"),
            "sMod": payload.get("sMod"),
            "expected_native_LsMod": GAS["I"]["LsMod"],
            "checks": ["no_DMc_expected", "ideal_placeholder_Pparc_requires_xP_fugacity"],
        }
    # PRSV / PR78 cubic
    bips = payload.get("bips") or {}
    nonzero = {k: v for k, v in bips.items() if float(v) != 0.0}
    if nonzero:
        raise ValueError(
            "原生 headless 生成器不能写入非零气相 BIP（IPxPH/PMc）；"
            f"拒绝写入 {sorted(nonzero)}。可保留参数集用于独立数值调用，"
            "但不得生成声称使用该 BIP 的原生体系。")
    species = payload.get("species") or {}
    if not species:
        raise ValueError("PRSV/PR78 参数集缺少气相物种 DMc")
    if native_gas_species is None:
        return {
            "schema": record["schema"], "kind": kind, "model": code,
            "parameter_set_sha256": record["sha256"],
            "status": "awaiting_native_DMc_readback",
            "native_key": payload.get("native_key"),
            "sMod": payload.get("sMod"),
            "expected_native_LsMod": GAS[code]["LsMod"],
            "expected_native_DMc": {k: list(v) for k, v in species.items()},
            "requires_native_DMc_readback": True,
            "checks": ["bips_zero_explicit", "DMc_vs_native_readback_required"],
        }
    # native_gas_species: mapping name -> 7-value row from native IPM DMc
    mismatches = []
    for nm, expected in species.items():
        if nm not in native_gas_species:
            mismatches.append(f"原生 DMc 缺少物种 {nm}")
            continue
        got = list(native_gas_species[nm] or [])
        if len(got) != 7:
            mismatches.append(f"原生 DMc 物种 {nm} 长度 {len(got)} 不为 7")
            continue
        diffs = [abs(float(a) - float(b)) for a, b in zip(expected, got)]
        if max(diffs) > tolerance:
            mismatches.append(
                f"物种 {nm} 参数集与原生 DMc 不一致（max diff {max(diffs):.6g} > {tolerance:g}）："
                f"requested={expected} native={got}")
    extra = sorted(set(native_gas_species) - set(species))
    if extra:
        mismatches.append(f"原生 DMc 多出参数集未声明的物种 {extra}")
    if mismatches:
        raise ValueError("；".join(mismatches))
    return {
        "schema": record["schema"], "kind": kind, "model": code,
        "parameter_set_sha256": record["sha256"],
        "status": "native_database_verified",
        "native_key": payload.get("native_key"),
        "sMod": payload.get("sMod"),
        "expected_native_LsMod": GAS[code]["LsMod"],
        "expected_native_DMc": {k: list(v) for k, v in species.items()},
        "max_dmc_abs_diff": max(
            abs(float(a) - float(b))
            for nm, vals in species.items()
            for a, b in zip(vals, native_gas_species[nm])),
        "checks": [
            "requested_DMc_equals_native_readback",
            "requested_model_equals_solver_sMod",
            "zero_bips_explicit",
        ],
    }


def evaluate_parameter_set(record, *, temperature_K, pressure_Pa, x=None,
                           species=None, density=None, denW=None, epsilon=None,
                           epsW=None, water_molar_mass=None, flags=None,
                           return_state=False):
    """Standalone numeric call driven only by a saved/loaded parameter set.

    The returned dict carries the parameter-set fingerprint and any T/P range
    warnings so callers can distinguish a real evaluation from a label test.
    """
    validate_parameter_set(record)
    kind = record["kind"]
    payload = record["payload"]
    code = payload["model"]
    warns = list(payload.get("warnings", []))
    tr = record.get("temperature_range_K")
    pr = record.get("pressure_range_bar")
    if tr and not (float(tr[0]) <= float(temperature_K) <= float(tr[1])):
        warns.append(f"temperature_K={temperature_K} 超出参数集登记范围 {tr}")
    if pr and not (float(pr[0]) <= float(pressure_Pa) / 1e5 <= float(pr[1])):
        warns.append(f"pressure_bar={float(pressure_Pa) / 1e5:g} 超出参数集登记范围 {pr}")
    if kind == "aqueous":
        res = evaluate_aqueous(
            code, payload["parameters"],
            temperature_K=temperature_K, pressure_Pa=pressure_Pa,
            x=x, species=species, density=density, denW=denW,
            epsilon=epsilon, epsW=epsW, water_molar_mass=water_molar_mass,
            flags=flags, return_state=return_state)
        res["warnings"] = warns + [w for w in res.get("warnings", []) if w not in warns]
    elif kind == "gas_eos":
        if x is None:
            raise ValueError("气相参数集数值求值需要显式摩尔分数 x")
        res = evaluate_gas(
            code, payload["species"], x,
            temperature_K=temperature_K, pressure_Pa=pressure_Pa,
            bips=payload.get("bips"), mixing_rule=payload.get("mixing_rule"),
            return_state=return_state)
        res["warnings"] = warns + [w for w in res.get("warnings", []) if w not in warns]
    else:
        raise ValueError("未知参数集 kind")
    res["parameter_set"] = {
        "schema": record["schema"], "name": record.get("name"),
        "sha256": record["sha256"], "kind": kind, "model": code,
        "source": record.get("source"), "database": record.get("database"),
    }
    return res

"""Source-bound chemical design, independent of rock, grids and projects."""
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from geochemistry.v250 import gem_models
from geochemistry.v250.gem_decisions import activity_contract

from . import gem_source_registry as registry, modeling_workspace as workspace
from .gem_mines import inspect_mines
from .gem_mines_workflow import _pairs, _read_regular
from .modeling_decisions import AQUEOS, GAS_EOS

SCHEMA = "frreact.gem-chemical-design/2"
LEGACY_SCHEMA = "frreact.gem-chemical-design/1"
AQUEOUS_CODES = ("D", "H", "1")
GAS_CODES = ("-", "I", "P", "7")


@dataclass(frozen=True)
class Candidate:
    key: str
    label: str
    atoms: frozenset
    formula: str
    note: str = ""
    unavailable: str = ""


def _mines_candidates(info, solid_stages=("s",)):
    formulas = info["formulas"]
    aq, minerals = [], []
    for group, rows in formulas.items():
        for key, formula in rows.items():
            if key.startswith("a:"):
                aq.append(Candidate(key, key.split(":")[2],
                                    frozenset(re.findall("[A-Z][a-z]?", formula)), formula, group))
    for phase in info["phases"]:
        key = phase["key"]
        if not key.startswith("s:"):
            continue
        # A non-exact link may inform a draft. Never remap the key or claim
        # that a native engine will resolve that record in the same way.
        notes, members, error = [], [], ""
        if key.split(":")[3] not in solid_stages or len(phase["references"]) != 1:
            error = "闭合单格只支持单端元纯固相"
        for ref in phase["references"]:
            hit = ref["stored"]
            if ref["match"] != "exact":
                options = ref.get("candidates_only", [])
                if len(options) != 1:
                    error = "端元引用缺失或有歧义"
                    break
                hit = options[0]
                notes.append(f"版本待原生核验 {ref['stored']} → {hit}")
            group = "dcomp" if ref["code"] == "d" else "reacdc"
            formula = formulas[group].get(hit)
            if not formula:
                error = "未找到端元化学式"
                break
            members.append(formula)
        formula = " / ".join(members)
        minerals.append(Candidate(key, key.split(":")[2],
                                  frozenset(re.findall("[A-Z][a-z]?", formula)),
                                  formula, "；".join(notes), error))
    return aq, minerals




def _legacy_to_v2(catalogue, design):
    """Convert a pre-parameter-set draft without losing original choices."""
    if not isinstance(design, dict):
        raise ValueError("旧草稿格式无效")
    legacy = design.get("parameters")
    code = design.get("aqueous_model")
    params = None
    background = None
    gas = "-"
    if isinstance(legacy, dict):
        params = legacy.get("params")
        background = legacy.get("background")
        gas = legacy.get("gas", "-")
        if code is None:
            code = legacy.get("code")
    if params is None:
        params = deepcopy(catalogue.default_params)
    if code in catalogue.aqueous_descriptors:
        try:
            vals, _warn = gem_models.validate_aqueous_params(code, params)
            contract = activity_contract(background, "SIA", code=code, params=vals)
            background = contract["effective"]["background"]
            params = vals
        except ValueError:
            background = catalogue.default_background_for(code)
    converted = catalogue.draft()
    converted.update(
        schema=SCHEMA,
        source=design.get("source"),
        elements=list(design.get("elements") or []),
        phase_classes=[p for p in design.get("phase_classes", [])
                       if p in ("aqueous", "solid")],
        aqueous_species=list(design.get("aqueous_species") or []),
        minerals=list(design.get("minerals") or []),
        temperature_C=design.get("temperature_C"),
        pressure_Pa=design.get("pressure_Pa"),
        aqueous_model=code if code in catalogue.aqueous_descriptors else None,
        aqueous_params=list(params),
        aqueous_background=background or catalogue.default_background,
        aqueous_mode="SIA",
        gas_eos=gas if gas in catalogue.supported_gas_codes else "-",
        gas_parameters=None,
    )
    if converted["gas_eos"] != "-":
        converted["phase_classes"].append("gas")
    return converted


class Catalogue:
    def __init__(self, entry):
        self.mines = entry.get("kind") == "mines"
        self.gemsdb = entry.get("kind") == "gemsdb"
        if (not self.mines and not self.gemsdb
                and entry.get("source_kind") == "gemsdb" and "id" in entry):
            self.gemsdb = True
        record = (entry.get("record") if "record" in entry
                  and (self.mines or self.gemsdb) else entry)
        self.record = record
        self.source = dict(id=record["id"] if (self.mines or self.gemsdb)
                           else record["source_id"],
                           path=str(record["path"]), branch=record.get("branch"),
                           sha256=record["sha256"])
        self.cap = registry.capability(record, "closed_cell")
        self.window = registry.tp_window(record, "closed_cell")
        # Backward-compatible default block; new schema stores explicit fields.
        self.params = deepcopy(self.cap.get("aqueous") or {})
        aq_models = self.cap.get("aqueous_models") or []
        self.aqueous_descriptors = {}
        for row in aq_models:
            if isinstance(row, dict) and row.get("code") in AQUEOS:
                self.aqueous_descriptors[row["code"]] = deepcopy(row)
        default_code = (self.cap.get("aqueous") or {}).get("code", "H")
        if default_code in AQUEOS and default_code not in self.aqueous_descriptors:
            self.aqueous_descriptors[default_code] = dict(
                code=default_code, name=AQUEOS[default_code]["name"],
                model=AQUEOS[default_code]["name"],
                native_key=AQUEOS[default_code].get("key"),
                sMod=AQUEOS[default_code].get("sMod"),
                default_params=list(AQUEOS[default_code].get("default_params") or []),
                background=(self.cap.get("aqueous") or {}).get("background", "NaCl"),
                mode="SIA", editable=list(AQUEOS[default_code].get("editable") or []))
        self.supported_aqueous_codes = [c for c in AQUEOUS_CODES
                                        if c in self.aqueous_descriptors]
        self.default_code = default_code if default_code in self.supported_aqueous_codes else (
            self.supported_aqueous_codes[0] if self.supported_aqueous_codes else None)
        default_vals = (self.aqueous_descriptors.get(self.default_code, {}).get(
            "default_params") or (self.cap.get("aqueous") or {}).get("params")
            or [0.03, 3.72, 1., 1., 1.])
        self.default_params = list(default_vals)
        self.default_background = self.default_background_for(self.default_code)
        gas_cap = self.cap.get("supported_gas_codes")
        if gas_cap is None:
            gas_cap = ["-"]
        self.supported_gas_codes = [c for c in GAS_CODES if c in gas_cap]
        if "-" not in self.supported_gas_codes:
            self.supported_gas_codes.insert(0, "-")
        self.gas_models = {}
        listed_gas = self.cap.get("gas_eos_models") or []
        by_code = {row.get("code"): row for row in listed_gas if isinstance(row, dict)}
        for code in GAS_CODES:
            if code in self.supported_gas_codes:
                self.gas_models[code] = deepcopy(by_code.get(code) or {
                    "code": code, "name": GAS_EOS[code]["name"],
                    "model": GAS_EOS[code].get("family"),
                    "phase_name": GAS_EOS[code].get("phase_name"),
                    "requires_dmc": GAS_EOS[code].get("requires_dmc", False)})
        data = self.verify()
        if self.mines:
            self.version = "MINES DB19.1 · ver2019"
            self.elements = set(data["ic_symbols"])
            aq, minerals = _mines_candidates(data)
            self.compositions = sorted(key.split(":")[0] for name, info in data["files"].items()
                                       if name.startswith("compos.")
                                       for key, offset in info["keys_and_pdb_offsets"])
            self.compos_totals = {key.split(":")[0]: values for key, values in data["compos_totals"].items()
                                  if self.compositions.count(key.split(":")[0]) == 1}
        elif self.gemsdb:
            self.version = str(record.get("version") or data.get("version_label")
                               or self.source["id"])
            self.title = str(record.get("title") or self.version)
            self.profile = record.get("profile")
            self.gaps = list(record.get("gaps") or data.get("warnings") or [])
            self.license = record.get("license")
            self.license_status = record.get("license_status")
            self.elements = set(data["ic_symbols"])
            aq, minerals = _mines_candidates(data, solid_stages=("s", "c"))
            all_compos = data.get("compos_totals") or {}
            names = [key.split(":")[0] for key in all_compos]
            self.compositions = sorted(set(names))
            self.compos_totals = {
                key.split(":")[0]: values for key, values in all_compos.items()
                if names.count(key.split(":")[0]) == 1 and values is not None}
        else:
            self.version = f"{data['table']['database']} · {data['table']['version']}"
            rows = data["table"]["species"]
            self.elements = {el for row in rows for el in row["atoms"]}
            if "H" in self.elements and "O" in self.elements:
                self.elements.add("Zz")
            aq, minerals = [], []
            for row in rows:
                if row["state"] in ("Aqueous", "Solid"):
                    group = aq if row["state"] == "Aqueous" else minerals
                    formula = " ".join(f"{k} {v:g}" for k, v in row["atoms"].items())
                    group.append(Candidate(row["key"], row["label"], frozenset(row["atoms"]), formula))
        self.rows = {"aqueous_species": aq, "minerals": minerals}
        phase_choices = {"aqueous", "solid"}
        if any(c != "-" for c in self.supported_gas_codes):
            phase_choices.add("gas")
        self.choices = dict(elements=self.elements, phase_classes=phase_choices,
                            **{name: {row.key for row in rows} for name, rows in self.rows.items()})

    def default_background_for(self, code):
        info = self.aqueous_descriptors.get(code) or {}
        if isinstance(info.get("background"), str):
            return info["background"]
        if code == "H":
            return "NaCl"
        return "none"

    def aqueous_descriptor(self, code):
        """Return merged UI/validation descriptor with explicit source support."""
        base = dict(AQUEOS.get(code) or {})
        cap = self.aqueous_descriptors.get(code)
        if code in self.supported_aqueous_codes and cap is not None:
            base.update(
                supported_source=True, source_supported=True,
                default_params=list(cap.get("default_params") or base.get("default_params") or []),
                background=cap.get("background", self.default_background_for(code)),
                native_key=cap.get("native_key", base.get("key")),
                sMod=cap.get("sMod", base.get("sMod")),
                source_reason=None)
        else:
            base.update(supported_source=False, source_supported=False,
                        source_reason=(f"当前数据源未登记水相模型 {code} 的原生生成与参数能力"))
        return base

    def gas_descriptor(self, code):
        base = dict(GAS_EOS.get(code) or {})
        if code in self.supported_gas_codes:
            base.update(source_supported=True, source_reason=None)
        else:
            base.update(source_supported=False,
                        source_reason=(f"当前数据源未登记独立气相模型 {code}（仅支持 "
                                       + "/".join(self.supported_gas_codes) + "）"))
        return base

    def verify(self):
        src = self.source
        if self.mines:
            info = inspect_mines(src["path"], src["branch"])
            if info["fingerprint"] != src["sha256"]:
                raise ValueError("MINES 目录内容已变化，请重新核验所选分支")
            return info
        if self.gemsdb:
            from . import gem_gembase as gembase
            info = gembase.inspect_source(src["path"], src["id"], src["branch"])
            if info["fingerprint"] != src["sha256"]:
                raise ValueError("GEMBASE 目录内容已变化，请重新核验所选分支")
            return info
        data = registry.resolve_ct_source(src, require_supported=False)
        if (data["source_id"] != src["id"] or data.get("branch") != src["branch"]
                or registry.capability(data, "closed_cell") != self.cap):
            raise ValueError("热力学源登记已变化，请重新选库")
        return data

    def draft(self):
        return dict(schema=SCHEMA, source=self.source.copy(), elements=[], phase_classes=[],
                    aqueous_species=[], minerals=[], temperature_C=None, pressure_Pa=None,
                    aqueous_model=None, aqueous_params=deepcopy(self.default_params),
                    aqueous_background=self.default_background, aqueous_mode="SIA",
                    gas_eos="-", gas_parameters=None)

    def activity_contract_for(self, d):
        code = d.get("aqueous_model")
        if not code:
            raise ValueError("请选择水相活度模型")
        if code not in self.supported_aqueous_codes:
            raise ValueError(self.aqueous_descriptor(code)["source_reason"])
        params, _warn = gem_models.validate_aqueous_params(code, d.get("aqueous_params"))
        contract = activity_contract(d.get("aqueous_background"), d.get("aqueous_mode"),
                                     code=code, params=params)
        return contract["effective"]

    def validate_gas_selection(self, d):
        code = d.get("gas_eos")
        if code not in GAS_EOS or code not in self.supported_gas_codes:
            raise ValueError(self.gas_descriptor(code)["source_reason"]
                             if code in GAS_EOS else f"未知气相 EOS 代码 {code!r}")
        params = d.get("gas_parameters")
        if code == "-":
            if params is not None:
                raise ValueError("独立气相关闭时不能携带气相参数集；请先启用 EOS 或清除旧参数")
            return None
        if "gas" not in d.get("phase_classes", []):
            raise ValueError("已选择气相 EOS 但未启用独立气相相类")
        if params is None:
            return None
        if not isinstance(params, dict):
            raise ValueError("gas_parameters 须为参数集对象或 null")
        gem_models.validate_parameter_set(params)
        if params.get("kind") != "gas_eos" or params.get("payload", {}).get("model") != code:
            raise ValueError("气相参数集模型与所选 EOS 不符")
        gem_models.native_write_check(params, native_gas_species=None)
        return params

    def gas_parameter_set(self, d, *, allow_default=False):
        """Serialize draft gas parameters; source-default DMc is derived only on run."""
        code = d.get("gas_eos")
        if code == "-":
            return gem_models.make_parameter_set(
                "gas_eos", "-", name="gas off", species_params=None,
                source=f"{self.source['id']}:{self.source['sha256']}",
                database=self.version, notes="Independent gas disabled.")
        if d.get("gas_parameters") is not None:
            rec = deepcopy(d["gas_parameters"])
            gem_models.validate_parameter_set(rec)
            return rec
        if code == "I":
            return gem_models.make_parameter_set(
                "gas_eos", "I", name="ideal gas mixture (no DMc)",
                species_params={}, source=f"{self.source['id']}:{self.source['sha256']}",
                database=self.version, mixing_rule="ideal")
        if allow_default:
            return None
        raise ValueError(
            f"气相 EOS {code} 需要显式参数集（导入或由单格原生 DMc 读回生成）；"
            "不能静默编造临界参数")

    def aqueous_parameter_set(self, d):
        eff = self.activity_contract_for(d)
        rec = gem_models.make_parameter_set(
            "aqueous", eff["code"], name=f"{eff['code']} {eff['name']}",
            aqueous_params=eff["params"],
            source=f"{self.source['id']}:{self.source['sha256']}",
            database=self.version,
            notes=f"background={eff['background']}; mode={eff['mode']}",
            extra=dict(background=eff["background"], mode=eff["mode"],
                       native_key=eff["native_key"], sMod=eff["sMod"]))
        return rec

    def parameter_tables(self, d):
        """Return readback-ready parameter sets and validation warnings."""
        result = {"aqueous": None, "gas": None, "warnings": [], "errors": []}
        try:
            aq = self.aqueous_parameter_set(d)
            result["aqueous"] = aq
            result["warnings"].extend(aq["payload"].get("warnings", []))
        except ValueError as exc:
            result["errors"].append(str(exc))
        try:
            self.validate_gas_selection(d)
            if d["gas_eos"] == "-":
                result["gas"] = self.gas_parameter_set(d)
            elif d["gas_eos"] == "I":
                result["gas"] = self.gas_parameter_set(d)
            elif d.get("gas_parameters") is not None:
                result["gas"] = self.gas_parameter_set(d)
            else:
                result["gas"] = {
                    "status": "source_native_DMc_pending_readback",
                    "model": d["gas_eos"],
                    "message": (f"{d['gas_eos']} 使用来源数据库原生 DMc；"
                                "单格运行后冻结为带 sha256 的参数集并校验读回"),
                }
            if isinstance(result["gas"], dict) and "payload" in result["gas"]:
                result["warnings"].extend(result["gas"]["payload"].get("warnings", []))
        except ValueError as exc:
            result["errors"].append(str(exc))
        return result

    def import_parameter_set(self, d, record, *, mode="replace"):
        """Import/validate an aqueous or gas parameter set into a draft copy."""
        gem_models.validate_parameter_set(record)
        out = deepcopy(d)
        kind = record["kind"]
        payload = record["payload"]
        code = payload["model"]
        if kind == "aqueous":
            if code not in self.supported_aqueous_codes:
                raise ValueError(f"参数集模型 {code} 不被当前数据源支持")
            params, _ = gem_models.validate_aqueous_params(code, payload.get("parameters"))
            background = None
            extra = record.get("extra") if isinstance(record.get("extra"), dict) else {}
            background = extra.get("background")
            contract = activity_contract(background, "SIA", code=code, params=params)
            out.update(aqueous_model=code, aqueous_params=list(params),
                       aqueous_background=contract["effective"]["background"],
                       aqueous_mode="SIA")
            return out
        if kind == "gas_eos":
            if code not in self.supported_gas_codes:
                raise ValueError(f"气相参数集模型 {code} 不被当前数据源支持")
            if code == "-":
                if "gas" in out.get("phase_classes", []):
                    out["phase_classes"] = [p for p in out["phase_classes"] if p != "gas"]
                out.update(gas_eos="-", gas_parameters=None)
                return out
            # Validate before applying; source writes still reject nonzero BIPs.
            gem_models.native_write_check(record, native_gas_species=None)
            if "gas" not in out["phase_classes"]:
                out["phase_classes"].append("gas")
            out.update(gas_eos=code, gas_parameters=deepcopy(record))
            return out
        raise ValueError("未知参数集类型")

    def model_reason(self, d, code):
        if "aqueous" not in d["phase_classes"]:
            return "尚未启用水相"
        if not code or code not in self.supported_aqueous_codes:
            return (self.aqueous_descriptor(code)["source_reason"] if code in AQUEOS
                    else "当前来源未登记此模型的参数与单格编译能力")
        missing = sorted({"H", "O", "Zz"} - set(d["elements"]))
        if missing:
            return "水相需要 " + "、".join(missing)
        if self.window:
            t, p = d["temperature_C"], d["pressure_Pa"]
            lo, hi, p0, p1 = self.window
            if t is None or p is None or not (lo <= t <= hi and p0 <= p <= p1):
                return f"已验证单格范围 {lo:g}–{hi:g} °C，{p0/1e6:g}–{p1/1e6:g} MPa"
        try:
            self.activity_contract_for(d)
        except ValueError as exc:
            return str(exc)
        return ""

    def gas_reason(self, d, code=None):
        code = d.get("gas_eos") if code is None else code
        if code == "-":
            if "gas" in d.get("phase_classes", []):
                return "已启用独立气相相类，但气相 EOS 关闭"
            return ""
        if code not in GAS_EOS:
            return f"未知气相 EOS 代码 {code}"
        if code not in self.supported_gas_codes:
            return self.gas_descriptor(code)["source_reason"]
        if "gas" not in d.get("phase_classes", []):
            return "请先启用独立气相相类或选择关闭气相"
        try:
            self.validate_gas_selection(dict(d, gas_eos=code))
        except ValueError as exc:
            return str(exc)
        return ""

    def gas_warnings(self, d, temperature_K=None, pressure_Pa=None):
        code = d.get("gas_eos")
        out = []
        if code in ("I", "P", "7"):
            info = gem_models.GAS[code]
            validity = info.get("validity", {})
            if temperature_K is not None:
                tr = validity.get("temperature_K")
                if tr and not (tr[0] <= temperature_K <= tr[1]):
                    out.append(f"{code} 温度 {temperature_K:g} K 超出登记范围 {tr}")
            if pressure_Pa is not None:
                pr = validity.get("pressure_bar")
                if pr and not (pr[0] <= pressure_Pa / 1e5 <= pr[1]):
                    out.append(f"{code} 压力 {pressure_Pa/1e5:g} bar 超出登记范围 {pr}")
        return out

    def issues(self, d):
        issues = []
        if d["temperature_C"] is None or d["pressure_Pa"] is None:
            issues.append("请填写温度与绝压")
        selected = set(d["elements"])
        if not selected:
            issues.append("请从元素表选择独立组分")
        for group, phase in (("aqueous_species", "aqueous"), ("minerals", "solid")):
            keys = set(d[group])
            for row in self.rows[group]:
                if row.key in keys:
                    if phase not in d["phase_classes"]:
                        issues.append(row.label + " 的相类型已关闭")
                    if row.unavailable:
                        issues.append(row.label + " " + row.unavailable)
                    if not row.atoms <= selected:
                        issues.append(row.label + " 缺 " + "、".join(sorted(row.atoms - selected)))
        if "aqueous" in d["phase_classes"]:
            reason = self.model_reason(d, d["aqueous_model"] or self.default_code)
            if reason:
                issues.append(reason)
            elif not d["aqueous_model"]:
                issues.append("请选择水相活度模型")
        reason = self.gas_reason(d)
        if reason:
            issues.append(reason)
        if d["gas_eos"] != "-":
            if d["temperature_C"] is not None and d["pressure_Pa"] is not None:
                issues.extend(self.gas_warnings(
                    d, d["temperature_C"] + 273.15, d["pressure_Pa"]))
        return issues

    @staticmethod
    def restriction(row, enabled, selected):
        if not enabled:
            return "请先启用对应相类"
        if row.unavailable:
            return row.unavailable
        missing = sorted(row.atoms - selected)
        return "缺 " + "、".join(missing) if missing else ""

    def exclusions(self, d):
        selected = set(d["elements"])
        result = {}
        for group, phase in (("aqueous_species", "aqueous"), ("minerals", "solid")):
            enabled = phase in d["phase_classes"]
            choices = set(d[group])
            skipped = {}
            for row in self.rows[group]:
                if row.key in choices:
                    continue
                reason = self.restriction(row, enabled, selected)
                # Empty aqueous list delegates the compatible set to the engine.
                if reason or choices or group == "minerals":
                    skipped[row.key] = reason or "未勾选"
            result[group] = skipped
        return result

    def validate(self, d):
        if not isinstance(d, dict):
            raise ValueError("草稿格式无效")
        if d.get("schema") == LEGACY_SCHEMA:
            return self.validate(_legacy_to_v2(self, d))
        if (set(d) != set(self.draft()) or d["schema"] != SCHEMA
                or d["source"] != self.source):
            raise ValueError("草稿格式、热力学来源、分支或指纹不符，请选回对应来源")
        for name, allowed in self.choices.items():
            items = d[name]
            if (not isinstance(items, list) or not all(isinstance(x, str) for x in items)
                    or len(items) != len(set(items)) or not set(items) <= allowed):
                raise ValueError("草稿含未知或重复选项 " + name)
        model = d["aqueous_model"]
        if model is not None:
            if model not in AQUEOS or model not in self.supported_aqueous_codes:
                raise ValueError("水相活度模型未知或当前来源未登记: " + str(model))
        params = d["aqueous_params"]
        if (not isinstance(params, list) or len(params) != 5
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in params)):
            raise ValueError("水相活度参数 aqueous_params 须为 5 项有限数值")
        if model is not None:
            self.activity_contract_for(d)
        if d["aqueous_mode"] != "SIA":
            raise ValueError("当前仅支持 SIA 水相模式")
        if d["gas_eos"] not in GAS_EOS or d["gas_eos"] not in self.supported_gas_codes:
            raise ValueError(self.gas_descriptor(d["gas_eos"])["source_reason"]
                             if d["gas_eos"] in GAS_EOS else "气相 EOS 代码未知")
        self.validate_gas_selection(d)
        if (d["gas_eos"] != "-") != ("gas" in d["phase_classes"]):
            raise ValueError("独立气相相类与气相 EOS 开关不一致")
        for key, minimum in [("temperature_C", -273.15), ("pressure_Pa", 0)]:
            v = d[key]
            if v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v <= minimum):
                raise ValueError("温度须高于绝对零度，绝压须为正数")
        return True

    def save(self, path, d, recipe_text):
        self.verify()
        d = _legacy_to_v2(self, d) if isinstance(d, dict) and d.get("schema") == LEGACY_SCHEMA else d
        self.validate(d)
        path = Path(path)
        if path.is_symlink() or path.exists():
            raise ValueError("请使用新的文件名，保留已有文件")
        workspace._assert_not_protected(path)
        if self.mines and Path(self.source["path"]).resolve() in path.resolve().parents:
            raise ValueError("请将草稿保存至 MINES 数据目录以外")
        if self.gemsdb and Path(self.source["path"]).resolve() in path.resolve().parents:
            raise ValueError("请将草稿保存至 GEMBASE 数据目录以外")
        payload = dict(design=d, recipe_text=recipe_text, issues=self.issues(d),
                       version=self.version, exclusions=self.exclusions(d))
        data = workspace._json_bytes(dict(payload=payload, sha256=workspace.canonical_checksum(payload)))
        if len(data) > 1_000_000:
            raise ValueError("草稿文件过大")
        with path.open("xb") as stream:
            stream.write(data)

    def load(self, path):
        self.verify()
        doc = json.loads(_read_regular(path), object_pairs_hook=_pairs)
        payload = doc.get("payload") if isinstance(doc, dict) else None
        if (not isinstance(payload, dict) or payload.get("version") != self.version
                or set(payload) != {"design", "recipe_text", "issues", "version", "exclusions"}
                or not isinstance(payload["recipe_text"], str)
                or doc.get("sha256") != workspace.canonical_checksum(payload)):
            raise ValueError("草稿摘要或格式不符")
        design = payload["design"]
        if isinstance(design, dict) and design.get("schema") == LEGACY_SCHEMA:
            design = _legacy_to_v2(self, design)
        self.validate(design)
        if payload["exclusions"] != self.exclusions(design):
            raise ValueError("物种与矿物排除原因发生变化，请复核来源和组分")
        return design, payload["recipe_text"]

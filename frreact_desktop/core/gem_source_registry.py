"""Registered GEMS thermodynamic sources and their explicit capabilities.

The registry validates the actual files supplied by a caller.  It never
selects a database, substitutes a template, or widens a compiler window on its
own.  Capabilities describe what a *compiler* is verified to do with a source,
not a claim about the complete thermodynamic validity range of a database.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path

SCHEMA = "frreact.source-capabilities/1"
SUPCRTBL_ID = "gems:supcrtbl"
SUPCRTBL_DATABASE = "databases/reaktoro/supcrtbl.json"
SUPCRTBL_VERSION = "2.13.0"
SUPCRTBL_EMBEDDED_SHA256 = "d74e179fdff9b193e9622deb2f17117cb7af4f13ba91a467e24dc5d8adbb8d78"
SUPCRTBL_T_C = (250.0, 300.0)
SUPCRTBL_P_PA = (17_000_000.0, 20_000_000.0)
MINES_AQUEOUS = dict(phase="aq_gen", code="H", params=[0.03, 3.72, 1, 1, 1], gas="-")

# Native generation contracts shared with modeling_decisions/gem_models.  The
# default remains H/THelgeson + disabled gas for backward-compatible recipes;
# D/Davies and 1/DH_LL and independent gas off/I/P/7 are explicit capabilities.
AQUEOUS_NATIVE_MODELS = [
    dict(code="D", name="Davies", model="Davies", native_name="Davies",
         native_key="AQELIA/aq_gen/Davies", sMod="DNNSNNNN",
         default_params=[0.0, 0.0, 0.0, 1.0, 0.0], editable=[3],
         background="none", mode="SIA"),
    dict(code="H", name="THelgeson", model="THelgeson", native_name="EDH_H",
         native_key="AQELIA/aq_gen/EDH_H", sMod="HNNSNNNN",
         default_params=[0.03, 3.72, 1.0, 1.0, 1.0], editable=[0, 1, 2, 3, 4],
         background="NaCl", mode="SIA"),
    dict(code="1", name="DH_LL", model="DH_LL", native_name="DH_LL",
         native_key="AQELIA/aq_gen/DH_LL", sMod="1NNSNNNN",
         default_params=[0.0, 0.0, 0.0, 1.0, 0.0], editable=[3],
         background="none", mode="SIA"),
]
GAS_NATIVE_MODELS = [
    dict(code="-", name="Disabled", model="Disabled", native_sMod=None,
         phase_name=None, requires_dmc=False),
    dict(code="I", name="Ideal", model="Ideal", native_name="Ideal",
         native_key="GASMXID/gas_gen/gm Ideal", native_sMod="INNINNNN",
         phase_name="gas_gen", requires_dmc=False),
    dict(code="P", name="PRSV_EoS", model="PRSV", native_name="PRSV",
         native_key="PRSV/fluid_gen/PRSV_EoS", native_sMod="PNNSNNNN",
         phase_name="fluid_gen", requires_dmc=True),
    dict(code="7", name="PR78_EoS", model="PR78", native_name="PR78",
         native_key="PR/fluid_gen/PR_EoS", native_sMod="7NNSNNNN",
         phase_name="fluid_gen", requires_dmc=True),
]
AQUEOUS_BY_CODE = {row["code"]: row for row in AQUEOUS_NATIVE_MODELS}
GAS_BY_CODE = {row["code"]: row for row in GAS_NATIVE_MODELS}


def _file_sha(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_species(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("SUPCRTBL 标准表未经核验：缺少物种记录")
    keys, labels = set(), set()
    for index, rec in enumerate(rows):
        if not isinstance(rec, dict):
            raise ValueError(f"SUPCRTBL 标准表未经核验：物种 {index} 不是对象")
        for field in ("key", "label", "state", "atoms", "charge", "mass_kg_mol",
                      "G_J_mol", "V_m3_mol", "model"):
            if field not in rec:
                raise ValueError(f"SUPCRTBL 标准表未经核验：物种 {index} 缺 {field}")
        key, label = rec["key"], rec["label"]
        if (not isinstance(key, str) or not key or not isinstance(label, str) or not label
                or key in keys or label in labels):
            raise ValueError(f"SUPCRTBL 标准表未经核验：物种键或标签重复/为空 {key!r}")
        keys.add(key)
        labels.add(label)
        if rec["state"] not in ("Aqueous", "Solid"):
            raise ValueError(f"SUPCRTBL 标准表未经核验：物种状态非法 {key}")
        if not _finite(rec["charge"]) or not _finite(rec["mass_kg_mol"]) or rec["mass_kg_mol"] <= 0:
            raise ValueError(f"SUPCRTBL 标准表未经核验：电荷或质量非法 {key}")
        if not _finite(rec["G_J_mol"]) or not _finite(rec["V_m3_mol"]):
            raise ValueError(f"SUPCRTBL 标准表未经核验：标准态数值非法 {key}")
        if rec["state"] == "Solid" and rec["V_m3_mol"] <= 0:
            raise ValueError(f"SUPCRTBL 标准表未经核验：固相摩尔体积非法 {key}")
        atoms = rec["atoms"]
        if (not isinstance(atoms, dict) or not atoms or any(
                not isinstance(el, str) or not el or not _finite(n) or n <= 0
                for el, n in atoms.items())):
            raise ValueError(f"SUPCRTBL 标准表未经核验：原子数非法 {key}")
        model = rec["model"]
        if not isinstance(model, (str, dict)) or not model:
            raise ValueError(f"SUPCRTBL 标准表未经核验：标准态模型缺失 {key}")


def validate_supcrtbl_table(path, expected_sha256=None, plan_table=None):
    """Validate the canonical serialized SUPCRTBL projection template.

    The file digest is supplied by the caller (or derived); membership in a
    fixed digest list is deliberately not used.  A valid template is accepted
    when its bytes are the canonical JSON serialization and its embedded
    database identity and species schema are internally consistent.
    """
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"SUPCRTBL 标准表文件缺失 {path.name}") from exc
    except OSError as exc:
        raise ValueError(f"SUPCRTBL 标准表无法读取 {path.name}: {exc}") from exc
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"文件摘要不符 {path.name}")
    try:
        table = json.loads(data)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"记录格式无效 {path.name}") from exc
    if not isinstance(table, dict):
        raise ValueError(f"记录格式无效 {path.name}")
    # A trailing space or arbitrary re-indentation is an unverified modification
    # even if a caller updated the outer file digest.
    try:
        canonical = canonical_json_bytes(table)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"SUPCRTBL 标准表未经核验：无法规范序列化 {exc}") from exc
    if canonical != data:
        raise ValueError("SUPCRTBL 标准表摘要未经核验：文件不是规范序列化模板")
    required = ("database", "version", "sha256", "kg_mol", "valence", "species",
                "T_K", "P_Pa", "denW", "epsW")
    if any(k not in table for k in required):
        raise ValueError("SUPCRTBL 库身份不完整")
    if "database_file" in table:
        raise ValueError("SUPCRTBL 标准表未经核验：不允许外部库引用")
    if (table.get("database") != SUPCRTBL_DATABASE
            or str(table.get("version")) != SUPCRTBL_VERSION
            or table.get("sha256") != SUPCRTBL_EMBEDDED_SHA256):
        raise ValueError("SUPCRTBL 库身份与登记数据库不符")
    if (not _finite(table.get("T_K")) or table["T_K"] <= 0
            or not _finite(table.get("P_Pa")) or table["P_Pa"] <= 0):
        raise ValueError("SUPCRTBL 库身份：温压头非法")
    if (not isinstance(table.get("kg_mol"), dict)
            or not isinstance(table.get("valence"), dict)
            or any(not isinstance(k, str) or not _finite(v) or v <= 0
                   for k, v in table["kg_mol"].items())):
        raise ValueError("SUPCRTBL 库身份：元素质量非法")
    _validate_species(table["species"])
    if table.get("balance_basis") is not None:
        from geochemistry.v250 import gem_redox
        gem_redox.validate(table)
    if plan_table is not None:
        if not isinstance(plan_table, dict):
            raise ValueError("SUPCRTBL 库身份与当前体系不符")
        if any(plan_table.get(k) != table.get(k) for k in
               ("database", "version", "sha256", "balance_basis", "alunite")):
            raise ValueError("SUPCRTBL 库身份与当前体系不符")
        if plan_table.get("T_K") is not None and not _finite(plan_table.get("T_K")):
            raise ValueError("SUPCRTBL 库身份与当前体系不符")
        if plan_table.get("P_Pa") is not None and not _finite(plan_table.get("P_Pa")):
            raise ValueError("SUPCRTBL 库身份与当前体系不符")
    return table


def read_supcrtbl_table(ref, plan_table=None):
    """Read a template reference dict ``{path, sha256}`` through the registry."""
    if not isinstance(ref, dict) or not ref.get("path"):
        raise ValueError("SUPCRTBL 标准表文件缺失")
    path = Path(ref["path"])
    if not path.is_file():
        raise ValueError(f"SUPCRTBL 标准表文件缺失 {path.name}")
    expected = ref.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("SUPCRTBL 标准表摘要未经核验")
    table = validate_supcrtbl_table(path, expected_sha256=expected, plan_table=plan_table)
    return table, path


def supcrtbl_capabilities(table=None):
    from geochemistry.v250.gem_redox import finite
    if table and finite(table):
        result = supcrtbl_capabilities()
        for key in ('closed_cell', 'ct_projection'):
            result['capabilities'][key].update(
                temperature_window_C=[25.,370.], pressure_window_Pa=[1e5,50e6],
                note='有限氧化还原研究模型。逐点核验物性、单液相和原生残差。明矾石为候选端元。')
        result['capabilities']['closed_cell'].update(
            compiler='frreact.gem_supcrtbl_full', shared_recipe=False,
            scope='finite_redox_subset')
        ct = result['capabilities']['ct_projection']
        ct['window_scope'] = 'research_pointwise_single_liquid'
        ct['thermal_coverage'].update(note=ct['note'], high_temperature_window_extension_supported=True)
        return result
    return {
        "schema": SCHEMA,
        "source_role": "registered_projection_template",
        "capabilities": {
            "browse_catalog": True,
            "native_readback": True,
            "closed_cell": {
                "supported": True,
                "schema": "frreact.closed-cell-shared/1",
                "compiler": "gem_closed_cells.supcrtbl_closed_cell",
                "shared_recipe": True,
                "temperature_window_C": list(SUPCRTBL_T_C),
                "pressure_window_Pa": list(SUPCRTBL_P_PA),
                "aqueous": {
                    "code": "H", "model": "THelgeson",
                    "native_key": "AQELIA/aq_gen/EDH_H",
                    "background": "NaCl", "mode": "SIA",
                },
                "aqueous_models": deepcopy(AQUEOUS_NATIVE_MODELS),
                "supported_aqueous_codes": [r["code"] for r in AQUEOUS_NATIVE_MODELS],
                "parameter_sets": True,
                "gas": "disabled",
                "supported_gas_codes": ["-"],
                "gas_eos": {
                    "supported": False, "codes": ["-"],
                    "reason": ("已登记 SUPCRTBL 导出表缺少气/流体 DC 记录，"
                               "闭合单格仅支持关闭独立气相；MINES 数据源支持 off/I/P/7"),
                },
                "scope": "closed_single_cell_common_recipe_from_registered_table",
                "note": ("仅共用闭合单格白名单配方（水、NaCl、CaCl2、NaHCO3、Quartz）；"
                         "水相支持 D/H/1 及参数集（默认 H/NaCl），气相关闭；"
                         "不授予任意组分闭合单格或通用 CT 投影能力"),
            },
            "ct_projection": {
                "supported": True,
                "compiler": "standard_state+gem_design",
                "schema": "frreact.gem-ct/1",
                "temperature_window_C": list(SUPCRTBL_T_C),
                "pressure_window_Pa": list(SUPCRTBL_P_PA),
                "window_scope": "compiler_verified_single_liquid",
                "aqueous": {"code": "H", "model": "THelgeson", "background": "NaCl"},
                "aqueous_models": deepcopy(AQUEOUS_NATIVE_MODELS),
                "supported_aqueous_codes": [r["code"] for r in AQUEOUS_NATIVE_MODELS],
                "parameter_sets": True,
                "gas": "disabled",
                "supported_gas_codes": ["-"],
                "phase_order_constraint": False,
                "fixed_template_digests": False,
                "thermal_coverage": {
                    "audit": "standard_state.record_coverage",
                    "scope": "template_species_records_pointwise",
                    "record_bounds_required": True,
                    "psat_single_liquid_required": True,
                    "source_backed_extension_required": True,
                    "high_temperature_window_extension_supported": False,
                    "observed_families": {
                        "HKF": {"explicit_Tmin_Tmax": False},
                        "WaterHKF": {"explicit_Tmin_Tmax": False},
                        "HollandPowell": {
                            "declared_Tmax_K": 9999.0,
                            "qualified_high_temperature_coverage": False,
                        },
                    },
                    "temperature_window_change_forbidden_without_source_audit": True,
                    "note": ("编译窗口为 250–300 °C/17–20 MPa；HKF/WaterHKF 记录未声明 Tmin/Tmax，"
                             "HollandPowell 的 Tmax=9999 不是经核验的高温覆盖。任何高温假设须以"
                             "逐点记录审计、Psat/单液相、水物性/活度盐度及原生冷读回建立覆盖，"
                             "不得仅修改窗口上限。"),
                },
                "note": "窗口来自当前 standard_state/gem_design 编译能力；不是数据库全局适用温压范围",
            },
        },
        "limits_scope": "compiler_verified_single_liquid",
    }


def source_capabilities(source):
    if isinstance(source, dict):
        if isinstance(source.get("capabilities"), dict):
            value = source["capabilities"]
            if isinstance(value.get("capabilities"), dict):
                # A stored public capability envelope (or a source record whose
                # ``capabilities`` field holds that envelope).
                out = {"schema": value.get("schema", source.get("schema", SCHEMA)),
                       "capabilities": deepcopy(value["capabilities"])}
                for key in ("source_role", "limits_scope"):
                    val = value.get(key, source.get(key))
                    if val is not None:
                        out[key] = val
                return out
            inner = deepcopy(value)
            out = {"schema": source.get("schema", SCHEMA),
                   "capabilities": inner}
            for key in ("source_role", "limits_scope"):
                if source.get(key) is not None:
                    out[key] = source.get(key)
            return out
        if source.get("id") == SUPCRTBL_ID:
            return supcrtbl_capabilities()
        if any(k in source for k in ("browse_catalog", "ct_projection", "closed_cell",
                                    "native_readback")):
            return {"schema": SCHEMA, "capabilities": deepcopy(source)}
        return {"schema": SCHEMA, "capabilities": {
            "browse_catalog": True, "native_readback": False,
            "ct_projection": {"supported": False,
                              "reason": "该数据源未登记 GEMS3K CT 投影编译能力"}}}
    return {"schema": SCHEMA, "capabilities": {}}


def capability(source, name):
    caps = source_capabilities(source).get("capabilities") or {}
    value = caps.get(name)
    return value if isinstance(value, dict) else {"supported": bool(value)}


def supports(source, name):
    return bool(capability(source, name).get("supported"))


def tp_window(source, capability_name="ct_projection"):
    cap = capability(source, capability_name)
    t = cap.get("temperature_window_C")
    p = cap.get("pressure_window_Pa")
    if (isinstance(t, (list, tuple)) and len(t) == 2 and isinstance(p, (list, tuple))
            and len(p) == 2):
        return float(t[0]), float(t[1]), float(p[0]), float(p[1])
    return None


def within_tp(source, temperature_C, pressure_Pa, capability_name="ct_projection"):
    window = tp_window(source, capability_name)
    if (window is None or not _finite(temperature_C) or not _finite(pressure_Pa)):
        return False
    t0, t1, p0, p1 = window
    return t0 <= temperature_C <= t1 and p0 <= pressure_Pa <= p1


def mines_runtime_record():
    from frreact_desktop.core import gem_mines_native as native
    return native.runtime_manifest()


def mines_source_record(directory, branch="withoutss"):
    """Register an actual MINES directory/branch without modifying it."""
    from frreact_desktop.core.gem_mines import inspect_mines
    directory = Path(directory).expanduser().resolve()
    info = inspect_mines(directory, branch)
    if info.get("branch") != branch:
        raise ValueError(f"MINES 源分支不符 {branch}")
    fingerprint = info["fingerprint"]
    dcomp = list(info.get("dcomp_keys") or [])
    phases = list(info.get("phase_keys") or [])
    gcd = list(info.get("gas_keys") or [])
    fluid = list(info.get("fluid_phase_keys") or [])
    aq_dc = [k for k in dcomp if k.startswith("a:")]
    solid_dc = [k for k in dcomp if k.startswith("s:")]
    gas_dc = [k for k in dcomp if k.startswith("g:")]
    phase_names = [k.rsplit(":", 1)[-1] if ":" in k else k for k in phases]
    source_id = f"gems:mines:{branch}"
    license_components = [
        {"component": "GEMS3K engine", "license": "see native distribution license",
         "evidence": None, "status": "unverified"},
        {"component": f"MINES local database {directory.name} [{branch}] {fingerprint}",
         "license": "unverified", "evidence": None,
         "status": "no_bound_license_record"},
    ]
    caps = {
        "schema": SCHEMA,
        "source_role": "mines_readonly_catalog+closed_cell",
        "capabilities": {
            "browse_catalog": True,
            "native_readback": True,
            "closed_cell": {
                "supported": True,
                "schema": "frreact.mines-cell/1",
                "compiler": "gem_mines_native.compile_cell",
                "runtime_version": "3.14.0",
                "aqueous": deepcopy(MINES_AQUEOUS),
                "aqueous_models": deepcopy(AQUEOUS_NATIVE_MODELS),
                "supported_aqueous_codes": [r["code"] for r in AQUEOUS_NATIVE_MODELS],
                "parameter_sets": True,
                "phase_branch": branch,
                "branch_specific": True,
                "temperature_scope": "per_recipe_equilibrium_no_global_window",
                "gas": "disabled",
                "supported_gas_codes": ["-", "I", "P", "7"] if (gcd or fluid) else ["-"],
                "gas_eos_models": deepcopy(GAS_NATIVE_MODELS)
                    if (gcd or fluid) else deepcopy(GAS_NATIVE_MODELS[:1]),
                "gas_note": ("独立气相/流体相支持 off/I/P/7（含原生 DMc 临界参数读回、"
                             "理想/PRSV/PR78 EOS 校验）；需所选配方相与源气相/流体记录一致"
                             if (gcd or fluid) else
                             "该 MINES 分支缺少气相/流体记录，仅支持 gas=-"),
                "scope": "closed single-cell recipe with verified native readback",
            },
            "ct_projection": {
                "supported": False,
                "reason": ("MINES 当前登记为只读目录核验与闭合单格原生编译；"
                           "尚无已验证的通用 CT 空间投影/网格编译能力"),
                "branch_specific": True,
                "phase_order_constraint": None,
                "temperature_window_C": None,
                "pressure_window_Pa": None,
            },
        },
        "limits_scope": "none_global_per_compiler",
    }
    return dict(
        id=source_id,
        source_kind="mines_raw",
        source_role=caps["source_role"],
        engine="GEMS3K",
        engine_flavor="GEM-Selektor / GEMS3K",
        name=f"{directory.name} · {branch}",
        title=f"MINES · {directory.name} · {branch}",
        version=f"local:{fingerprint[:16]}",
        branch=branch,
        fingerprint=fingerprint,
        path=str(directory),
        sha256=fingerprint,
        exists=True,
        license=("No local license evidence is bound to this GEM-Selektor/MINES database "
                 "snapshot; engine license and data license are distinct."),
        license_status="unbound_no_local_license_evidence",
        license_components=license_components,
        sublibraries=["IC", "DComp", "Phase", "ReacDC"],
        sublibrary_summary=[
            {"id": "IC", "label": "独立组分 IC", "count": len(info.get("ic_keys") or [])},
            {"id": "DComp", "label": "水相/固相/气体 DC", "count": len(dcomp)},
            {"id": "Phase", "label": "相", "count": len(phases)},
            {"id": "ReacDC", "label": "反应 ReacDC", "count": len(info.get("reacdc_keys") or [])},
        ],
        record_counts=dict(
            ic=len(info.get("ic_keys") or []), dcomp=len(dcomp), aqueous_dc=len(aq_dc),
            solid_dc=len(solid_dc), gas_dc=len(gas_dc), phases=len(phases),
            gas_keys=len(gcd), fluid_phases=len(fluid),
            reacdc=len(info.get("reacdc_keys") or []),
        ),
        phase_classes=[
            {"id": "aqueous", "label": "水相 DC", "count": len(aq_dc)},
            {"id": "solid", "label": "固相 DC/相", "count": len(solid_dc) + len(phases)},
            {"id": "gas", "label": "气体 DC/相", "count": len(gas_dc) + len(gcd)},
        ],
        elements=list(info.get("ic_symbols") or []),
        valence={},
        aqueous_species=aq_dc,
        minerals=phases,
        gas_phases=gcd,
        ic_keys=list(info.get("ic_keys") or []),
        dcomp_keys=dcomp,
        phase_keys=phases,
        phase_names=phase_names,
        reacdc_keys=list(info.get("reacdc_keys") or []),
        fluid_phase_keys=fluid,
        files=deepcopy(info.get("files") or {}),
        conflicts=deepcopy(info.get("conflicts") or []),
        warnings=deepcopy(info.get("warnings") or []),
        status=info.get("status"),
        executable=info.get("executable"),
        models=[],
        duplicate_solutions=[],
        aqueous_models=[],
        default_aqueous_code=None,
        default_aqueous_model=None,
        default_aqueous_background=None,
        temperature_dependence={},
        gas_eos_parameters={
            "gas_phase_count": len(gcd) + len(gas_dc),
            "gas_keys": gcd, "fluid_phases": fluid,
            "supported_gas_codes": ["-", "I", "P", "7"] if (gcd or fluid) else ["-"],
            "models": deepcopy(GAS_NATIVE_MODELS) if (gcd or fluid) else deepcopy(GAS_NATIVE_MODELS[:1]),
            "note": ("MINES 原生 gas/fluid keys 与 DComp DMc 表；闭合单格配方 aqueous.gas "
                     "显式选择 off/I/P/7 并冷读回校验"),
        },
        issues=[dict(kind="citation_conflict", level="warning", scope="data_source",
                     message=str(text), items=[branch])
                for text in (info.get("conflicts") or [])]
        + [dict(kind="catalog_only_notice", level="info", scope="data_source",
                message=str(text), items=[branch])
           for text in (info.get("warnings") or [])],
        capabilities=caps,
    )


def discover_gems_db_directory():
    """Locate the local GEMS-Selektor DB.default directory for GEMBASE profiles."""
    for key in ("FRREACT_GEMS_DB_DIR",):
        value = os.environ.get(key)
        if value:
            path = Path(value)
            if path.is_dir():
                return path
    root = Path(__file__).resolve().parents[2]
    for candidate in (
            root / "reference/GEMSGUI/Resources/DB.default",
            Path("./GEMs/DB.default")):
        if candidate.is_dir():
            return candidate
    return None


def gembase_source_record(directory, source_id, branch=None):
    """Register one exact GEMBASE profile (SUPCRT ver1998 / PSI-Nagra 2020)."""
    from frreact_desktop.core import gem_gembase as gembase
    directory = Path(directory).expanduser().resolve()
    info = gembase.inspect_source(directory, source_id, branch)
    profile = gembase.PROFILES[source_id]
    branch = info["branch"]
    fingerprint = info["fingerprint"]
    dcomp = list(info.get("dcomp_keys") or [])
    phases = list(info.get("phase_keys") or [])
    gcd = list(info.get("gas_keys") or [])
    fluid = list(info.get("fluid_phase_keys") or [])
    aq_dc = [k for k in dcomp if k.startswith("a:")]
    solid_dc = [k for k in dcomp if k.startswith("s:")]
    gas_dc = [k for k in dcomp if k.startswith("g:")]
    phase_names = [k.split(":")[2] if k.count(":") >= 2 else k for k in phases]
    source_id = profile["source_id"]
    caps = {
        "schema": SCHEMA,
        "source_role": "gembase_readonly_profile+closed_cell",
        "capabilities": {
            "browse_catalog": True,
            "native_readback": True,
            "closed_cell": {
                "supported": True,
                "schema": "frreact.gembase-cell/1",
                "compiler": "gem_mines_native.compile_cell",
                "runtime_version": "3.14.0",
                "aqueous": deepcopy(MINES_AQUEOUS),
                "aqueous_models": deepcopy(AQUEOUS_NATIVE_MODELS),
                "supported_aqueous_codes": [r["code"] for r in AQUEOUS_NATIVE_MODELS],
                "parameter_sets": True,
                "phase_branch": branch,
                "branch_specific": True,
                "temperature_scope": "per_recipe_equilibrium_no_global_window",
                "gas": "disabled",
                "supported_gas_codes": ["-"],
                "gas_eos_models": deepcopy(GAS_NATIVE_MODELS[:1]),
                "gas_note": "该 GEMBASE 来源仅登记 gas=-；独立气相 EOS 见 MINES/其他已登记源",
                "scope": "closed single-cell recipe with verified native readback",
                "gaps": list(profile["gaps"]),
            },
            "ct_projection": {
                "supported": False,
                "reason": ("该 GEMBASE 来源当前登记为只读目录核验与闭合单格原生编译；"
                           "尚无已验证的通用 CT 空间投影/网格编译能力"),
                "branch_specific": True,
                "phase_order_constraint": None,
                "temperature_window_C": None,
                "pressure_window_Pa": None,
            },
        },
        "limits_scope": "none_global_per_compiler",
    }
    license_components = [
        {"component": "GEMS3K engine", "license": "see native distribution license",
         "evidence": None, "status": "unverified"},
        {"component": (f"{profile['title']} local database {directory.name} "
                       f"[{branch}] {fingerprint}"),
         "license": "unverified", "evidence": None,
         "status": profile["license_status"]},
    ]
    details = deepcopy(info.get("conflict_details") or [])
    issues = [
        dict(kind="catalog_gap", level="info", scope="data_source",
             message=str(text), items=[branch])
        for text in profile["gaps"]
    ] + [
        dict(kind="citation_conflict", level="warning", scope="data_source",
             message=str(text), items=sorted({
                 row["record_key"] for row in details
                 if text.startswith(row["kind"] + " ")} ) or [branch])
        for text in (info.get("conflicts") or [])
    ]
    return dict(
        id=source_id,
        source_kind="gemsdb",
        source_role=caps["source_role"],
        engine="GEMS3K",
        engine_flavor="GEM-Selektor / GEMS3K",
        name=f"{profile['title']} · {branch}",
        title=profile["title"],
        version=profile["version_label"],
        branch=branch,
        profile=profile["profile"],
        filter=profile["filter"],
        fingerprint=fingerprint,
        path=str(directory),
        sha256=fingerprint,
        exists=True,
        license=profile["license"],
        license_status=profile["license_status"],
        license_components=license_components,
        sublibraries=["IC", "DComp", "Phase", "ReacDC", "Compos", "SDref"],
        sublibrary_summary=[
            {"id": "IC", "label": "独立组分 IC", "count": len(info.get("ic_keys") or [])},
            {"id": "DComp", "label": "水相/固相/气体 DC", "count": len(dcomp)},
            {"id": "Phase", "label": "相", "count": len(phases)},
            {"id": "ReacDC", "label": "反应 ReacDC", "count": len(info.get("reacdc_keys") or [])},
            {"id": "Compos", "label": "Compos 投料记录", "count": len(info.get("compos_totals") or {})},
        ],
        record_counts=dict(
            ic=len(info.get("ic_keys") or []), dcomp=len(dcomp),
            aqueous_dc=len(aq_dc), solid_dc=len(solid_dc), gas_dc=len(gas_dc),
            phases=len(phases), gas_keys=len(gcd), fluid_phases=len(fluid),
            reacdc=len(info.get("reacdc_keys") or []),
            compos=len(info.get("compos_totals") or {}),
        ),
        phase_classes=[
            {"id": "aqueous", "label": "水相 DC", "count": len(aq_dc)},
            {"id": "solid", "label": "固相 DC/相", "count": len(solid_dc) + len(phases)},
            {"id": "gas", "label": "气体 DC/相", "count": len(gas_dc) + len(gcd)},
        ],
        elements=list(info.get("ic_symbols") or []),
        valence={},
        aqueous_species=aq_dc,
        minerals=phases,
        gas_phases=gcd,
        ic_keys=list(info.get("ic_keys") or []),
        dcomp_keys=dcomp,
        phase_keys=phases,
        phase_names=phase_names,
        reacdc_keys=list(info.get("reacdc_keys") or []),
        fluid_phase_keys=fluid,
        files=deepcopy(info.get("files") or {}),
        conflicts=deepcopy(info.get("conflicts") or []),
        conflict_details=deepcopy(info.get("conflict_details") or []),
        warnings=list(profile["gaps"]),
        status=info.get("status"),
        executable=info.get("executable"),
        models=[],
        duplicate_solutions=[],
        aqueous_models=[],
        default_aqueous_code=None,
        default_aqueous_model=None,
        default_aqueous_background=None,
        temperature_dependence={},
        gas_eos_parameters={
            "gas_phase_count": len(gcd) + len(gas_dc),
            "gas_keys": gcd, "fluid_phases": fluid,
            "supported_gas_codes": ["-"],
            "models": deepcopy(GAS_NATIVE_MODELS[:1]),
            "note": "GEMBASE 来源仅登记 gas=-；独立气相 EOS 见 MINES 等已登记源",
        },
        issues=issues,
        gaps=list(profile["gaps"]),
        capabilities=caps,
    )


def list_gembase_sources(root=None):
    from frreact_desktop.core import gem_gembase as gembase
    directory = Path(root) if root is not None else discover_gems_db_directory()
    if directory is None or not Path(directory).is_dir():
        return []
    out = []
    for source_id, profile in gembase.PROFILES.items():
        try:
            out.append(gembase_source_record(directory, source_id, profile["branch"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def discover_mines_directory(root=None):
    candidates = []
    for key in ("FRREACT_TEST_MINES_DIR", "FRREACT_MINES_DIR"):
        value = os.environ.get(key)
        if value:
            candidates.append(Path(value))
    if not candidates:
        candidates.append(Path("./GEMs/DB19.1.default"))
    for path in candidates:
        if path.is_dir():
            return path
    return None


def list_mines_sources(root=None):
    directory = discover_mines_directory(root)
    if directory is None:
        return []
    out = []
    for branch in ("withoutss", "withss"):
        try:
            out.append(mines_source_record(directory, branch))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def mines_feed_diagnostics(source, recipes):
    """Per-fluid diagnostics. Missing old-feed elements block only that fluid use."""
    symbols = set(source.get("elements") or source.get("ic_symbols") or [])
    records = []
    for name, water in (recipes or {}).items():
        axes = {k for k, value in ((water or {}).get("composition") or {}).items() if value}
        redox = "Sred" in axes
        lookup = (axes - {"Sred"}) | ({"S"} if redox else set())
        missing = sorted(lookup - symbols)
        if missing or redox:
            records.append(dict(
                fluid=name,
                missing_elements=missing,
                redox_pseudo_species=["Sred"] if redox else [],
                blocks=[f"fluid:{name}"] if missing else [],
                warnings=(["Sred 需重建硫价态与电荷收支"] if redox else []),
                message=(f"{name} 缺 " + "、".join(missing)) if missing else "",
            ))
    return records


def source_identity(source):
    """Stable identity tuple used in diagnostics and saved decision records."""
    if not isinstance(source, dict):
        return None
    return {k: deepcopy(source.get(k)) for k in (
        "id", "engine", "version", "sha256", "path", "branch", "fingerprint",
        "license_status") if k in source}
def validate_template_table(path, expected_sha256=None, plan_table=None):
    """Validate any canonical thermodynamic template without binding to a file name.

    SUPCRTBL tables retain the exact registered database identity.  Other
    canonical tables pass structural validation but are not granted a compiler
    capability here; capability is a separate, explicit decision.
    """
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"标准表文件缺失 {path.name}") from exc
    except OSError as exc:
        raise ValueError(f"标准表无法读取 {path.name}: {exc}") from exc
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"文件摘要不符 {path.name}")
    try:
        table = json.loads(data)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"记录格式无效 {path.name}") from exc
    if (not isinstance(table, dict)
            or table.get("database") == SUPCRTBL_DATABASE):
        # Preserve the exact legacy SUPCRTBL errors and registered identity.
        result = validate_supcrtbl_table(path, expected_sha256=expected_sha256,
                                         plan_table=plan_table)
        return result
    try:
        canonical = canonical_json_bytes(table)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"标准表未经核验：无法规范序列化 {exc}") from exc
    if canonical != data:
        raise ValueError("标准表摘要未经核验：文件不是规范序列化模板")
    required = ("database", "version", "sha256", "kg_mol", "valence", "species",
                "T_K", "P_Pa", "denW", "epsW")
    if any(k not in table for k in required):
        raise ValueError("标准表库身份不完整")
    if (not isinstance(table.get("database"), str) or not table["database"]
            or not isinstance(table.get("version"), str) or not table["version"]
            or not isinstance(table.get("sha256"), str) or len(table["sha256"]) != 64):
        raise ValueError("标准表库身份非法")
    if "database_file" in table:
        ref = table["database_file"]
        if (not isinstance(ref, dict) or set(ref) != {"path", "sha256"}
                or not isinstance(ref.get("path"), str) or not ref["path"]
                or not Path(ref["path"]).is_absolute()
                or ref.get("sha256") != table["sha256"]):
            raise ValueError("标准表库身份非法：外部库引用无效")
    if (not _finite(table.get("T_K")) or table["T_K"] <= 0
            or not _finite(table.get("P_Pa")) or table["P_Pa"] <= 0):
        raise ValueError("标准表库身份：温压头非法")
    if (not isinstance(table.get("kg_mol"), dict)
            or not isinstance(table.get("valence"), dict)
            or any(not isinstance(k, str) or not _finite(v) or v <= 0
                   for k, v in table["kg_mol"].items())):
        raise ValueError("标准表库身份：元素质量非法")
    _validate_species(table["species"])
    if table.get("balance_basis") is not None:
        raise ValueError("有限氧化还原模板须使用已登记 SUPCRTBL 来源")
    if plan_table is not None:
        if not isinstance(plan_table, dict):
            raise ValueError("标准表库身份与当前体系不符：gem_ct.table 不是对象")
        changed = [k for k in ("database", "version", "sha256")
                   if plan_table.get(k) != table.get(k)]
        if changed:
            detail = "、".join(
                f"{k}={plan_table.get(k)!r}（源为 {table.get(k)!r}）" for k in changed
            )
            raise ValueError(f"标准表库身份与当前体系不符：gem_ct.table.{detail}")
        if plan_table.get("T_K") is not None and not _finite(plan_table.get("T_K")):
            raise ValueError("标准表库身份与当前体系不符：gem_ct.table.T_K 非有限值")
        if plan_table.get("P_Pa") is not None and not _finite(plan_table.get("P_Pa")):
            raise ValueError("标准表库身份与当前体系不符：gem_ct.table.P_Pa 非有限值")
    return table


def registration_path(path):
    """Sidecar registration descriptor bound to the exact template bytes."""
    path = Path(path)
    return path.with_name(path.name + ".capabilities.json")


def _unregistered_capabilities(reason="该标准表尚未登记 CT 投影编译能力",
                               role="unregistered_template", closed_reason="该标准表尚未登记闭合单格生成能力"):
    return {
        "schema": SCHEMA,
        "source_role": role,
        "capabilities": {
            "browse_catalog": True,
            "native_readback": False,
            "closed_cell": {
                "supported": False,
                "reason": closed_reason,
            },
            "ct_projection": {
                "supported": False,
                "reason": reason,
                "temperature_window_C": None,
                "pressure_window_Pa": None,
            },
        },
        "limits_scope": "none_global_per_compiler",
    }


def _source_identity_from_table(table):
    is_supcrtbl = isinstance(table, dict) and table.get("database") == SUPCRTBL_DATABASE
    database = str(table.get("database", "source"))
    return (SUPCRTBL_ID if is_supcrtbl else "gems:" + Path(database).stem,
            "SUPCRTBL" if is_supcrtbl else database, is_supcrtbl)


def _registered_descriptor(path, table, digest):
    """Validate a sidecar registration; reject stale, malformed or widening claims."""
    sidecar = registration_path(path)
    source_id, source_name, is_supcrtbl = _source_identity_from_table(table)
    builtin = supcrtbl_capabilities(table) if is_supcrtbl else None
    if not sidecar.exists():
        if is_supcrtbl:
            return builtin, False
        return _unregistered_capabilities(), False
    if not sidecar.is_file():
        raise ValueError(f"数据源能力登记无效：{sidecar.name} 不是文件")
    try:
        if sidecar.stat().st_size > 1_000_000:
            raise ValueError("文件过大")
        raw = sidecar.read_bytes()
        record = json.loads(raw)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"数据源能力登记无效：{sidecar.name} 无法读取或格式错误") from exc
    if not isinstance(record, dict):
        raise ValueError(f"数据源能力登记无效：{sidecar.name} 不是对象")
    try:
        canonical = canonical_json_bytes(record)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"数据源能力登记无效：{sidecar.name} 无法规范序列化") from exc
    if canonical != raw:
        raise ValueError(f"数据源能力登记无效：{sidecar.name} 不是规范序列化")
    if record.get("schema") != SCHEMA:
        raise ValueError("数据源能力登记无效：schema 不匹配")
    if record.get("template_sha256") != digest:
        raise ValueError("数据源能力登记已过期：模板摘要与登记不符")
    if record.get("source_id") != source_id:
        raise ValueError("数据源能力登记无效：来源标识与模板不符")
    if record.get("source_name", source_name) != source_name or not isinstance(record.get("source_name", source_name), str):
        raise ValueError("数据源能力登记无效：来源名称与模板不符")
    branch = record.get("branch")
    if branch is not None and (not isinstance(branch, str) or not branch.strip()):
        raise ValueError("数据源能力登记无效：来源分支非法")
    fingerprint = record.get("fingerprint", digest)
    if fingerprint != digest:
        raise ValueError("数据源能力登记无效：来源指纹与模板摘要不符")
    caps = record.get("capabilities")
    if not isinstance(caps, dict):
        raise ValueError("数据源能力登记无效：capabilities 不是对象")
    if is_supcrtbl:
        expected = builtin["capabilities"]
        if record.get("source_role") != builtin["source_role"] or caps != expected:
            raise ValueError("数据源能力登记不得改写 SUPCRTBL 已核验编译范围")
        if branch is not None:
            raise ValueError("SUPCRTBL 来源分支不一致")
        if record.get("limits_scope", builtin["limits_scope"]) != builtin["limits_scope"]:
            raise ValueError("数据源能力登记不得改写 SUPCRTBL 已核验范围")
        result = deepcopy(builtin)
        result["branch"] = None
        result["fingerprint"] = digest
        result["registration"] = dict(path=str(sidecar.resolve()), sha256=_file_sha(sidecar))
        return result, True
    role = record.get("source_role")
    if role != "registered_projection_template":
        raise ValueError("数据源能力登记无效：source_role 未登记")
    for key in ("browse_catalog", "native_readback"):
        if key in caps and type(caps[key]) is not bool:
            raise ValueError(f"数据源能力登记无效：{key} 必须为布尔值")
    ct = caps.get("ct_projection")
    if not isinstance(ct, dict) or type(ct.get("supported")) is not bool:
        raise ValueError("数据源能力登记无效：缺少 ct_projection.supported")
    normalized = deepcopy(caps)
    normalized.setdefault("browse_catalog", True)
    normalized.setdefault("native_readback", True)
    normalized.setdefault("closed_cell", {
        "supported": False,
        "reason": "该登记来源未登记闭合单格生成能力",
    })
    if not isinstance(normalized["closed_cell"], dict) or type(normalized["closed_cell"].get("supported")) is not bool:
        raise ValueError("数据源能力登记无效：closed_cell 未登记")
    if ct["supported"]:
        if ct.get("compiler") != "standard_state+gem_design":
            raise ValueError("数据源能力登记无效：未登记的 CT 投影编译实现")
        if ct.get("schema") != "frreact.gem-ct/1":
            raise ValueError("数据源能力登记无效：CT 模型 schema 不受支持")
        if ct.get("gas") != "disabled":
            raise ValueError("数据源能力登记无效：CT 编译仅支持禁用独立气相")
        if ct.get("phase_order_constraint", False) is not False:
            raise ValueError("数据源能力登记无效：未支持的相序约束")
        if ct.get("fixed_template_digests", False) is not False:
            raise ValueError("数据源能力登记无效：不允许固定模板摘要假设")
        t = ct.get("temperature_window_C")
        pr = ct.get("pressure_window_Pa")
        if (not isinstance(t, list) or len(t) != 2 or not all(_finite(v) for v in t)
                or not (t[0] > -273.15 and t[0] < t[1])):
            raise ValueError("数据源能力登记无效：温度窗口非法")
        if (not isinstance(pr, list) or len(pr) != 2 or not all(_finite(v) for v in pr)
                or not (pr[0] > 0 and pr[0] < pr[1])):
            raise ValueError("数据源能力登记无效：压力窗口非法")
        aq = ct.get("aqueous")
        aq_ok = False
        if isinstance(aq, dict):
            code = aq.get("code")
            expected_model = AQUEOUS_BY_CODE.get(code)
            if expected_model is not None:
                model_names = {expected_model["name"], expected_model["model"],
                               expected_model.get("native_name")}
                bg = aq.get("background")
                if (aq.get("model") in model_names and
                        (bg == expected_model["background"] or
                         (code == "H" and bg in ("NaCl", "constant", "KCl", "NaOH", "KOH", "none")))):
                    aq_ok = True
        if not aq_ok:
            raise ValueError("数据源能力登记无效：水相活度模型未登记为 D/H/1 合法组合")
        listed = ct.get("aqueous_models")
        if listed is not None:
            if not isinstance(listed, list) or not listed:
                raise ValueError("数据源能力登记无效：水相活度模型列表无效")
            seen = {}
            for row in listed:
                if not isinstance(row, dict) or row.get("code") not in AQUEOUS_BY_CODE:
                    raise ValueError("数据源能力登记无效：水相活度模型列表含未登记代码")
                expected = AQUEOUS_BY_CODE[row["code"]]
                if (row.get("native_key") != expected["native_key"]
                        or row.get("sMod") != expected["sMod"]):
                    raise ValueError("数据源能力登记无效：水相活度模型列表与原生合同不符")
                seen[row["code"]] = row
            if aq.get("code") not in seen:
                raise ValueError("数据源能力登记无效：水相活度模型未包含在列表中")
        if ct.get("parameter_sets") is not None and ct.get("parameter_sets") is not True:
            raise ValueError("数据源能力登记无效：parameter_sets 仅支持 true")
        if not isinstance(ct.get("window_scope"), str) or not ct.get("window_scope"):
            raise ValueError("数据源能力登记无效：窗口适用范围未声明")
    elif not isinstance(ct.get("reason"), str) or not ct.get("reason"):
        raise ValueError("数据源能力登记无效：未支持原因缺失")
    limits = record.get("limits_scope", "compiler_verified_single_liquid")
    if not isinstance(limits, str) or not limits:
        raise ValueError("数据源能力登记无效：limits_scope 缺失")
    result = dict(schema=SCHEMA, source_role=role, capabilities=normalized,
                  limits_scope=limits, branch=branch, fingerprint=digest,
                  registration=dict(path=str(sidecar.resolve()), sha256=_file_sha(sidecar)))
    return result, True


def _resolve_capabilities(table, path=None, digest=None):
    """Return (public capabilities record, registration metadata)."""
    if not isinstance(table, dict) or table.get("database") != SUPCRTBL_DATABASE:
        if path is not None:
            path = Path(path)
            if digest is None:
                digest = _file_sha(path)
            caps, registered = _registered_descriptor(path, table, digest)
            if registered:
                meta = dict(source_role=caps.get("source_role"),
                            branch=caps.get("branch"),
                            fingerprint=caps.get("fingerprint"),
                            registration=caps.get("registration"))
                public = {k: v for k, v in caps.items()
                          if k not in ("branch", "fingerprint", "registration")}
                return public, meta
            return caps, dict(source_role=caps.get("source_role"), branch=None,
                              fingerprint=None, registration=None)
        caps = _unregistered_capabilities()
        return caps, dict(source_role=caps.get("source_role"), branch=None,
                          fingerprint=None, registration=None)
    if path is not None:
        path = Path(path)
        if digest is None:
            digest = _file_sha(path)
        caps, registered = _registered_descriptor(path, table, digest)
        if registered:
            meta = dict(source_role=caps.get("source_role"),
                        branch=caps.get("branch"),
                        fingerprint=caps.get("fingerprint"),
                        registration=caps.get("registration"))
            public = {k: v for k, v in caps.items()
                      if k not in ("branch", "fingerprint", "registration")}
            return public, meta
        return caps, dict(source_role=caps.get("source_role"), branch=None,
                          fingerprint=None, registration=None)
    caps = supcrtbl_capabilities(table)
    return caps, dict(source_role=caps.get("source_role"), branch=None,
                      fingerprint=None, registration=None)


def template_capabilities(table, *, path=None, digest=None):
    """Capabilities are declared per source identity, never inferred from a filename.

    A sidecar ``<template>.capabilities.json`` registered beside a template is
    validated against the exact template bytes.  Built-in SUPCRTBL capability is
    preserved; any malformed or stale sidecar fails closed.
    """
    return _resolve_capabilities(table, path, digest)[0]


def _capability_metadata(table, caps):
    return dict(
        source_role=caps.get("source_role"),
        branch=caps.get("branch"),
        fingerprint=caps.get("fingerprint"),
        registration=caps.get("registration"),
    )


def resolve_ct_source(ref, *, plan_table=None, require_supported=True):
    """Resolve a source reference and enforce its declared CT compiler capability."""
    if isinstance(ref, dict):
        if not ref.get("path"):
            raise ValueError("标准表文件缺失")
        path = Path(ref["path"])
        expected = ref.get("sha256")
        if expected is not None and (not isinstance(expected, str) or len(expected) != 64):
            raise ValueError("标准表摘要未经核验")
    else:
        path, expected = Path(ref), None
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"标准表文件缺失 {path.name}") from exc
    if not resolved.is_file():
        raise ValueError(f"标准表文件缺失 {path.name}")
    table = validate_template_table(resolved, expected_sha256=expected, plan_table=plan_table)
    raw = resolved.read_bytes()
    digest = sha256(raw).hexdigest()
    caps, meta = _resolve_capabilities(table, resolved, digest)
    supported = bool(capability(caps, "ct_projection").get("supported"))
    if require_supported and not supported:
        reason = capability(caps, "ct_projection").get("reason") or "未登记 CT 投影编译能力"
        raise ValueError(f"数据源未登记 CT 投影编译能力：{reason}")
    source_id, source_name, _ = _source_identity_from_table(table)
    return dict(path=str(resolved), sha256=digest, table=table,
                capabilities=caps, source_id=source_id, source_name=source_name,
                source_role=meta["source_role"], branch=meta["branch"],
                fingerprint=meta["fingerprint"] or digest,
                registration=meta["registration"],
                supported=supported)


def discover_templates(roots=None, *, project_root=None):
    """Bounded discovery of canonical templates in explicit project roots."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    if roots is None:
        roots = []
        env = os.environ.get("FRREACT_CT_TEMPLATE_DIRS")
        if env:
            roots.extend(Path(v) for v in env.split(os.pathsep) if v)
        roots.extend([
            root / "var/runtime/chemistry/templates",
            root / "frreact_core/geochemistry/v250/templates",
            root / "var/optional/registered/analysis/GEM-R1-water",
        ])
    seen, out = set(), []
    limit = 256
    for base in roots:
        base = Path(base)
        if not base.is_dir():
            continue
        for directory, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs
                             if d not in (".git", "runs", ".tmp", "venv", "__pycache__",
                                          "node_modules", "systems"))
            if len(out) >= limit:
                break
            for name in sorted(files):
                if not name.endswith(".json") or name.endswith(".capabilities.json") or len(out) >= limit:
                    continue
                path = Path(directory) / name
                try:
                    if path.stat().st_size > 16_000_000 or path.stat().st_size < 256:
                        continue
                    with path.open("rb") as stream:
                        head = stream.read(2048)
                    if b'"database"' not in head or b'"species"' not in head:
                        continue
                    table = validate_template_table(path)
                    digest = sha256(path.read_bytes()).hexdigest()
                except (OSError, ValueError, TypeError, KeyError):
                    continue
                if digest in seen:
                    continue
                seen.add(digest)
                resolved = path.resolve()
                error = None
                try:
                    caps, meta = _resolve_capabilities(table, resolved, digest)
                except (OSError, ValueError) as exc:
                    error = str(exc)
                    caps = _unregistered_capabilities(
                        reason="能力登记无效：" + error, role="invalid_capability_registration")
                    meta = dict(source_role=caps.get("source_role"), branch=None,
                                fingerprint=None, registration=None)
                source_id, source_name, _ = _source_identity_from_table(table)
                out.append(dict(
                    path=str(resolved), sha256=digest, table=table,
                    capabilities=caps, source_id=source_id, source_name=source_name,
                    source_role=meta["source_role"], branch=meta["branch"],
                    fingerprint=meta["fingerprint"] or digest,
                    registration=meta["registration"], registration_error=error,
                    supported=(error is None and
                               bool(capability(caps, "ct_projection").get("supported"))),
                ))
    out.sort(key=lambda row: (bool(row["table"].get("balance_basis")),
                              -float(row["table"].get("T_K", 0.)), row["path"]))
    return out

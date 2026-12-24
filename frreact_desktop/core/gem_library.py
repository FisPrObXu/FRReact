"""Shared thermodynamic library catalogue and SUPCRTBL raw subset compiler.

The catalogue is a view over four independently verified sources.  It never
merges similarly named libraries, never writes into a distribution directory,
and keeps the legacy 19-element SUPCRTBL table only as an explicitly inherited
derived table.  The complete SUPCRTBL release is read from Reaktoro 2.13.0's
embedded raw JSON into a rebuildable cache owned by this workspace.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess

from . import gem_source_registry as registry

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "frreact.thermo-library/1"
CACHE_SCHEMA = "frreact.thermo-cache/1"
USER_SCHEMA = "frreact.thermo-user-library/1"
RAW_SHA256 = registry.SUPCRTBL_EMBEDDED_SHA256
RAW_DATABASE = registry.SUPCRTBL_DATABASE
RAW_VERSION = registry.SUPCRTBL_VERSION
DERIVED_TABLES = (
    ("table-25.json", "SUPCRTBL · 25 °C 派生表（旧 19 元素模板）"),
    ("table-250.json", "SUPCRTBL · 250 °C 派生表（旧 19 元素模板）"),
    ("table-300.json", "SUPCRTBL · 300 °C 派生表（旧 19 元素模板）"),
)
# Reference oxidation states for the legacy oxide-basis compiler.
# They are explicit model parameters, not a property inferred from a name.
BASE_VALENCE = {
    "H": 1, "Li": 1, "Be": 2, "B": 3, "C": 4, "N": 5, "O": -2, "F": -1,
    "Na": 1, "Mg": 2, "Al": 3, "Si": 4, "P": 5, "S": 6, "Cl": -1,
    "K": 1, "Ca": 2, "Sc": 3, "Ti": 4, "V": 5, "Cr": 3, "Mn": 2, "Fe": 2,
    "Co": 2, "Ni": 2, "Cu": 2, "Zn": 2, "Ga": 3, "Ge": 4, "As": 3, "Se": 4,
    "Br": -1, "Rb": 1, "Sr": 2, "Y": 3, "Zr": 4, "Nb": 5, "Mo": 6,
    "Ru": 3, "Rh": 3, "Pd": 2, "Ag": 1, "Cd": 2, "In": 3, "Sn": 4,
    "Sb": 3, "Te": 4, "I": -1, "Cs": 1, "Ba": 2, "La": 3, "Ce": 3, "Pr": 3,
    "Nd": 3, "Sm": 2, "Eu": 2, "Gd": 3, "Tb": 3, "Dy": 3, "Ho": 3, "Er": 3,
    "Tm": 3, "Yb": 2, "Lu": 3, "Hf": 4, "Ta": 5, "W": 6, "Re": 4, "Os": 4,
    "Ir": 3, "Pt": 2, "Au": 1, "Hg": 2, "Tl": 1, "Pb": 2, "Bi": 3, "Th": 4,
    "U": 4, "Ra": 2, "Ac": 3, "Am": 3, "Cm": 3, "Np": 4, "Pu": 4, "Po": 2,
    "Tc": 4, "Pa": 4, "Cf": 3, "Nia": 2, "Vol": 0, "Zz": 0,
}


def canonical_bytes(value):
    return registry.canonical_json_bytes(value)


# Legacy native names kept for the frozen R1 projection; any other database
# key is used verbatim when it fits GEMS3K's 15-byte DC label limit.
LEGACY_NATIVE_LABELS = {
    "Clinochlore,ordered": "Clinochlore-ord",
    "Montmorillonite-Na": "Mont-Na",
    "Al-Free-Chlorite": "Al-Free-Chl",
}


def native_phase_label(key):
    if not isinstance(key, str) or not key:
        raise ValueError("无效数据库相键 " + repr(key))
    if key in LEGACY_NATIVE_LABELS:
        return LEGACY_NATIVE_LABELS[key]
    if len(key.encode("utf-8")) <= 15:
        return key
    return "s" + sha256(key.encode("utf-8")).hexdigest()[:14]


def native_labels(keys):
    out, used = {}, {"water"}
    for key in keys:
        label = native_phase_label(key)
        if label in used:
            raise ValueError("原生记录短名冲突 " + label)
        used.add(label)
        out[key] = label
    return out


def _sha_file(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_root():
    override = os.environ.get("FRREACT_THERMO_CACHE")
    return Path(override).expanduser().resolve() if override else (
        ROOT / "var/runtime/chemistry/thermo-cache")


def _runtime_lib():
    return ROOT / "var/development/GEM-R1/third-party/rkt/env/lib"


def _rkt_env():
    lib = _runtime_lib()
    return dict(os.environ, LD_LIBRARY_PATH=str(lib) + os.pathsep
                + os.environ.get("LD_LIBRARY_PATH", ""),
                PYTHONPATH=str(lib / "python3.12/site-packages"))


def _run_rkt(args, *, stdin=None):
    run = subprocess.run(["/usr/bin/python3.12", "-B", *args], input=stdin,
                         env=_rkt_env(), capture_output=True)
    if run.returncode:
        raise ValueError("Reaktoro 子进程失败：" + run.stderr.decode()[-800:])
    return run.stdout


def raw_supcrtbl_path(*, refresh=False):
    """Return the exact cached raw database bytes; rebuild only if absent."""
    path = cache_root() / "reaktoro-2.13.0" / "supcrtbl.json"
    if path.is_file() and not refresh:
        if _sha_file(path) == RAW_SHA256:
            return path
        raise ValueError("缓存的 SUPCRTBL raw 摘要改变；拒绝使用损坏缓存")
    script = (
        "import reaktoro as rt,sys;"
        "sys.stdout.buffer.write(rt.Embedded.getAsString("
        "'databases/reaktoro/supcrtbl.json').encode('utf-8'))")
    data = _run_rkt(["-c", script])
    if sha256(data).hexdigest() != RAW_SHA256:
        raise ValueError("Reaktoro 内嵌 SUPCRTBL raw 摘要与登记不符")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


def _parse_elements(text):
    atoms = {}
    for part in str(text or "").split():
        count, symbol = part.split(":", 1)
        atoms[symbol] = atoms.get(symbol, 0.0) + float(count)
    return atoms


def _raw_records():
    path = raw_supcrtbl_path()
    doc = json.loads(path.read_text())
    if sorted(doc) != ["Species"] or len(doc["Species"]) != 1108:
        raise ValueError("SUPCRTBL raw 目录结构改变")
    return path, doc["Species"]


def split_gemsdb_elements(row):
    """Separate real chemical elements from GEMS auxiliary IC categories."""
    symbols = [e for e in row.get("elements") or [] if e != "Zz"]
    keys = [k for k in row.get("ic_keys") or [] if k != "Zz"]
    types = {str(k).split(":")[1] for k in keys if ":" in str(k)}
    extras = sorted(e for e in symbols if e in ("Nia", "Vol") or e in types - {"e"})
    return sorted(e for e in symbols if e not in extras), extras


def supcrtbl_catalog():
    """Complete embedded SUPCRTBL release with per-record metadata."""
    raw_path, species = _raw_records()
    records = []
    counts = {"Aqueous": 0, "Solid": 0, "Gas": 0}
    elements = set()
    families = {}
    for name, rec in species.items():
        state = rec.get("AggregateState")
        if state not in counts:
            raise ValueError("SUPCRTBL raw 未知相态 " + str(state))
        counts[state] += 1
        atoms = _parse_elements(rec.get("Elements"))
        elements.update(atoms)
        model = rec.get("StandardThermoModel") or {}
        family = next(iter(model), None)
        families[family] = families.get(family, 0) + 1
        detail = model.get(family) if family else {}
        records.append(dict(
            key="supcrtbl:%s:%s" % (state.lower(), name), name=name,
            phase=state.lower(), state=state, formula=rec.get("Formula"),
            atoms=atoms, charge=float(rec.get("Charge") or 0.0),
            model=family,
            record_limits={k: detail.get(k) for k in ("Tmin", "Tmax", "Pmin", "Pmax")
                           if isinstance(detail, dict) and k in detail},
            standard_state="HKF/WaterHKF (aqueous) or HollandPowell (solid/gas)"
            if family in ("HKF", "WaterHKF", "HollandPowell") else str(family),
        ))
    return dict(
        schema=SCHEMA, id="gems:supcrtbl",
        source_id="gems:supcrtbl", source_kind="embedded",
        title="SUPCRTBL · Reaktoro 2.13.0",
        release="2.13.0", engine="GEMS3K / Reaktoro",
        database=RAW_DATABASE, version=RAW_VERSION, sha256=RAW_SHA256,
        raw_path=str(raw_path), format="Reaktoro embedded JSON (Species 表)",
        record_count=len(records), phase_counts=counts,
        element_count=len(elements), elements=sorted(elements),
        model_families=dict(sorted(families.items())),
        records=sorted(records, key=lambda r: (r["phase"], r["name"])),
        location="Reaktoro 2.13.0 运行时内嵌数据库",
        verification="原始字节 SHA-256 已核验并缓存；不写研究目录",
        license="Reaktoro 分发包内嵌数据库；本地未绑定单独再分发许可，按原包使用",
        license_status="unbound_no_local_license_evidence",
        conflicts=[],
        derived_tables=[
            dict(id="derived:" + name.rsplit(".", 1)[0], name=name,
                 title=title, legacy_scope="19 元素 + Sred/Zz；仅显式继承，不覆盖完整目录")
            for name, title in DERIVED_TABLES],
    )


def _mines_catalog():
    rows = []
    for row in registry.list_mines_sources():
        rows.append(dict(row))
    out = []
    for row in rows:
        out.append(dict(
            schema=SCHEMA, id="gems:mines", source_id="gems:mines",
            title="MINES DB19.1", release="DB19.1",
            branch=row.get("branch"), engine="GEMS3K",
            path=row.get("path"), sha256=row.get("sha256"),
            format="GEMS-Selektor GEMBASE1 二进制目录",
            verified=bool(row.get("exists")),
            record_counts=row.get("record_counts"),
            phase_classes=row.get("phase_classes"),
            element_count=len(row.get("elements") or []),
            elements=row.get("elements") or [],
            location=row.get("path"), license=row.get("license"),
            license_status=row.get("license_status"),
            conflicts=[], gaps=row.get("gaps") or [],
            capabilities=row.get("capabilities"),
            source_kind="mines",
        ))
    return out


def _gembase_catalogs():
    out = []
    root = registry.discover_gems_db_directory()
    if root is None:
        return out
    for row in registry.list_gembase_sources(root):
        elements, extras = split_gemsdb_elements(row)
        out.append(dict(
            schema=SCHEMA, id=row.get("id"), source_id=row.get("id"),
            title=row.get("title") or row.get("name"),
            release=row.get("version"), branch=row.get("branch"),
            engine="GEMS3K", profile=row.get("profile"),
            path=row.get("path"), sha256=row.get("fingerprint") or row.get("sha256"),
            format="GEMS-Selektor GEMBASE1 二进制记录（只读快照）",
            verified=bool(row.get("exists")),
            record_counts=row.get("record_counts"),
            phase_classes=row.get("phase_classes"),
            element_count=len(elements), elements=elements,
            auxiliary_ic=extras,
            location=row.get("path"), license=row.get("license"),
            license_status=row.get("license_status"),
            conflicts=row.get("conflicts") or [],
            conflict_details=row.get("conflict_details") or [],
            gaps=row.get("gaps") or row.get("warnings") or [],
            capabilities=row.get("capabilities"),
            source_kind="gemsdb",
        ))
    return out


def libraries():
    """The four first-class library entries in one shared hierarchical view."""
    raw = supcrtbl_catalog()
    out = [raw]
    out.extend(_gembase_catalogs())
    out.extend(_mines_catalog())
    return out


def library_tree():
    """Hierarchical source -> release -> branch -> phase node tree, deduplicated."""
    seen = set()
    libraries_out = []
    for lib in libraries():
        digest = lib.get("sha256")
        identity = (lib.get("source_kind", "embedded"),
                    lib.get("profile") or lib.get("branch"), digest)
        if digest and identity in seen:
            continue
        if digest:
            seen.add(identity)
        branches = []
        if lib.get("source_kind") == "embedded":
            branches = [
                dict(id="aqueous", label="水相记录", count=lib["phase_counts"]["Aqueous"]),
                dict(id="solid", label="固相记录", count=lib["phase_counts"]["Solid"]),
                dict(id="gas", label="气体记录", count=lib["phase_counts"]["Gas"]),
                dict(id="derived", label="派生温压表",
                     children=lib["derived_tables"]),
            ]
        else:
            branches = [dict(id=lib.get("branch") or "default",
                             label=lib.get("branch") or "default")]
        libraries_out.append(dict(
            id=lib["id"], title=lib["title"], release=lib["release"],
            engine=lib["engine"], branch=lib.get("branch"),
            format=lib["format"], location=lib["location"],
            sha256=lib.get("sha256"), verified=lib.get("verified", True),
            record_count=lib.get("record_count")
            or sum((lib.get("record_counts") or {}).values()),
            element_count=lib.get("element_count"),
            elements=lib.get("elements") or [],
            auxiliary_ic=lib.get("auxiliary_ic") or [],
            license_status=lib.get("license_status"),
            conflicts=lib.get("conflicts") or [],
            conflict_details=lib.get("conflict_details") or [],
            derived_tables=lib.get("derived_tables") or [],
            branches=branches,
        ))
    return dict(schema=SCHEMA, libraries=libraries_out)


def raw_records_for_selection(library_id="supcrtbl", *, phase=None, elements=None,
                              search="", element_mode="all"):
    """Browse records with an explicit exclusion reason for each filter layer.

    ``element_mode="all"`` requires every requested element to be present;
    ``element_mode="allowed"`` treats the requested elements as the allowed
    subset and excludes records containing any unchecked element.
    """
    if library_id not in ("supcrtbl", "gems:supcrtbl"):
        raise ValueError("仅完整 SUPCRTBL raw 支持逐记录筛选")
    cat = supcrtbl_catalog()
    wanted_elements = set(elements or [])
    term = (search or "").strip().lower()
    out = []
    for rec in cat["records"]:
        reasons = []
        if phase and phase not in ("all", rec["phase"]):
            reasons.append("相筛选：%s 与请求相 %s 不符" % (rec["phase"], phase))
        if element_mode == "allowed":
            extra = sorted(set(rec["atoms"]) - wanted_elements) if wanted_elements else []
            if extra:
                reasons.append("含未勾选元素 " + "、".join(extra))
        elif element_mode == "all":
            missing = sorted(wanted_elements - set(rec["atoms"]))
            if missing:
                reasons.append("缺少所选元素 " + "、".join(missing))
        else:
            raise ValueError("未知元素筛选模式 " + str(element_mode))
        if term and term not in rec["name"].lower() and term not in str(
                rec.get("formula") or "").lower():
            reasons.append("检索词不匹配")
        out.append(dict(rec, included=not reasons, exclusion_reasons=reasons))
    return dict(library="gems:supcrtbl", total=len(out), records=out)


def fixed_valence_species(template_rows, valence=None):
    """Return species compatible with the fixed bulk oxidation-state table.

    GEMS single-liquid generation fixes one oxidation state per element.  A
    species whose oxygen/charge balance requires another oxidation state is
    reported as excluded rather than silently rewritten.
    """
    val = dict(BASE_VALENCE if valence is None else valence)
    included, excluded = [], []
    for row in template_rows:
        atoms = row["atoms"]
        charge = row["charge"]
        oxy = sum(val.get(k, 0.0) * n for k, n in atoms.items() if k != "O")
        expected_o = 0.5 * (oxy - charge)
        if abs(expected_o - atoms.get("O", 0.0)) <= 1e-9 and all(
                k in val for k in atoms if k != "O"):
            included.append(row)
        else:
            excluded.append(dict(key=row["key"],
                                 reason="固定价态不相容：所选价态要求 O=%g，记录为 O=%g"
                                        % (expected_o, atoms.get("O", 0.0))))
    return included, excluded


def _template_builder_script():
    return r'''
import json, sys, reaktoro as rt
raw_path, spec_path, out_path = sys.argv[1:4]
raw_text = open(raw_path, encoding="utf-8").read()
spec = json.load(open(spec_path, encoding="utf-8"))
db = rt.Database.fromStringJSON(raw_text)
names = spec["species"]
mass = {k: float(v) for k, v in spec["kg_mol"].items()}
species = []
for name in names:
    sp = db.species(name)
    props = sp.props(298.15, 100000.0)
    mass[name] = float(sp.molarMass())
    species.append(dict(name=name, G_J_mol=float(props.G0),
                        V_m3_mol=float(props.V0), mass_kg_mol=float(sp.molarMass())))
json.dump(dict(species=species), open(out_path, "w", encoding="utf-8"))
'''


def build_subset(
    dest,
    *,
    elements,
    valence=None,
    include_aqueous=None,
    include_solids=None,
    window=None,
    title="SUPCRTBL subset",
    record_order=None,
    overrides=None,
):
    """Compile an explicit SUPCRTBL subset into a new registered source.

    ``include_aqueous`` / ``include_solids`` are exact raw record names.  The
    generated canonical template carries an external raw file whose bytes are
    the subset database; a digest-bound capability sidecar declares only the
    closed-cell path (independent gas remains disabled).  No existing file is
    overwritten.
    """
    dest = Path(dest).expanduser().absolute()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("子集编译目标须为新目录")
    dest.mkdir(parents=True, exist_ok=True)
    raw_path, raw_all = _raw_records()
    want_el = set(elements)
    val = dict(BASE_VALENCE, **(valence or {}))
    if not {"H", "O"} <= want_el:
        raise ValueError("水相子集至少需要 H 与 O")
    aqueous = list(include_aqueous or [])
    solids = list(include_solids or [])
    if not aqueous:
        raise ValueError("请至少选择一个水相物种")
    if not {"H+", "H2O(aq)", "OH-"} <= set(aqueous):
        missing = [n for n in ("H+", "H2O(aq)", "OH-") if n not in aqueous]
        raise ValueError("水相子集必须包含 H+、H2O(aq) 与 OH-（缺少 "
                         + "、".join(missing) + "）")
    selected = []
    raw_selected = {}
    for name in aqueous + solids:
        if name not in raw_all:
            raise ValueError("SUPCRTBL 原始记录不存在 " + name)
        rec = raw_all[name]
        state = rec.get("AggregateState")
        if (name in aqueous and state != "Aqueous") or (
                name in solids and state != "Solid"):
            raise ValueError("所选记录相态不符 " + name)
        atoms = _parse_elements(rec.get("Elements"))
        if not set(atoms) <= want_el:
            raise ValueError("物种 %s 含未选元素 %s" % (
                name, "、".join(sorted(set(atoms) - want_el))))
        selected.append(name)
        raw_rec = deepcopy(rec)
        if overrides and name in overrides:
            patch = overrides[name]
            if not isinstance(patch, dict):
                raise ValueError("用户记录覆盖须为对象 " + name)
            for family, values in patch.items():
                models = raw_rec.get("StandardThermoModel") or {}
                if family not in models or not isinstance(values, dict):
                    raise ValueError("用户记录覆盖的模型族不存在 " + name + ":" + str(family))
                models[family].update(values)
        raw_selected[name] = raw_rec
    if len(set(selected)) != len(selected):
        raise ValueError("物种重复")
    order = {k: i for i, k in enumerate(record_order or [])}
    aq_rows = []
    for name in aqueous:
        rec = raw_selected[name]
        atoms = _parse_elements(rec.get("Elements"))
        row = dict(key=name, atoms=atoms, charge=float(rec.get("Charge") or 0.0),
                   state="Aqueous")
        ok, why = _valence_ok(row, val)
        if not ok:
            raise ValueError("固定价态不相容 %s：%s" % (name, why))
        aq_rows.append(name)
    # build_liquid requires H+ and H2O(aq) as the final two aqueous records.
    if aq_rows[-2:] != ["H+", "H2O(aq)"]:
        rest = [n for n in aq_rows if n not in ("H+", "H2O(aq)")]
        aq_rows = rest + ["H+", "H2O(aq)"]
    ordered = aq_rows + solids
    subset = {"Species": {name: raw_selected[name] for name in ordered}}
    raw_bytes = json.dumps(subset, ensure_ascii=False, separators=(",", ":"),
                           allow_nan=False).encode("utf-8")
    digest = sha256(raw_bytes).hexdigest()
    raw_file = dest / ("subset-%s.json" % digest[:16])
    if raw_file.exists():
        raise ValueError("子集 raw 文件已存在，拒绝覆盖")
    raw_file.write_bytes(raw_bytes)
    kg = {}
    for el in sorted(want_el):
        try:
            kg[el] = _element_mass(el)
        except ValueError:
            kg[el] = 0.0
    # Use event-free helper to query exact molar masses and G/V at 25 C.
    spec = dict(species=ordered, kg_mol=kg)
    spec_file = dest / ".build-spec.json"
    out_file = dest / ".build-out.json"
    helper = dest / ".build-helper.py"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    # Inline helper avoids leaving executable files in the final artifact.
    helper.write_text(_template_builder_script(), encoding="utf-8")
    try:
        _run_rkt([str(helper), str(raw_file), str(spec_file), str(out_file)])
        built = json.loads(out_file.read_text())
    finally:
        for p in (spec_file, helper, out_file):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    masses_built = {row["name"]: row["mass_kg_mol"] for row in built["species"]}
    # Solve exact element masses from the chosen species when Reaktoro reports
    # a different rounding than the static table.
    species_rows = []
    for item in built["species"]:
        name = item["name"]
        raw = raw_selected[name]
        state = raw["AggregateState"]
        model = next(iter(raw.get("StandardThermoModel") or {}))
        species_rows.append(dict(
            G_J_mol=item["G_J_mol"], V_m3_mol=item["V_m3_mol"],
            atoms=_parse_elements(raw.get("Elements")),
            charge=float(raw.get("Charge") or 0.0), key=name, label=name,
            mass_kg_mol=item["mass_kg_mol"], model=model, state=state))
    t = 298.15
    p = 100000.0
    water = _water_props(t, p)
    database = "databases/reaktoro/supcrtbl-subset/%s.json" % digest
    version = RAW_VERSION
    template = dict(
        database=database, version=version, sha256=digest,
        database_file=dict(path=str(raw_file), sha256=digest),
        kg_mol=kg, valence={k: float(v) if False else v for k, v in val.items()
                            if k in want_el or k == "O"},
        species=species_rows, T_K=t, P_Pa=p, denW=water["denW"],
        epsW=water["epsW"], Psat_Pa=water["Psat_Pa"])
    # Ensure only real selected elements in valence and kg.
    template["kg_mol"] = {k: kg[k] for k in sorted(kg) if k in want_el}
    template["valence"] = {k: val[k] for k in sorted(want_el) if k in val}
    template_path = dest / "template.json"
    if template_path.exists():
        raise ValueError("模板已存在，拒绝覆盖")
    template_path.write_bytes(canonical_bytes(template))
    tdigest = _sha_file(template_path)
    # Closed-cell-only registration; CT stays explicitly unsupported unless a
    # caller registers a verified CT window separately.
    sidecar = dict(
        schema=registry.SCHEMA, template_sha256=tdigest,
        source_id="gems:" + Path(database).stem,
        source_name=database, branch="subset-" + digest[:12],
        fingerprint=tdigest, source_role="registered_projection_template",
        limits_scope="compiler_verified_single_liquid",
        capabilities=dict(
            browse_catalog=True, native_readback=True,
            closed_cell=dict(
                supported=True, compiler="frreact.gem_supcrtbl_full",
                aqueous_models=[deepcopy(x) for x in registry.AQUEOUS_NATIVE_MODELS],
                supported_gas_codes=["-"], gas_reason="独立气相未登记",
                background="NaCl", mode="SIA",
                temperature_window_C=list(window[0]) if window else [25.0, 300.0],
                pressure_window_Pa=list(window[1]) if window else [1e5, 20e6]),
            ct_projection=dict(supported=False,
                               reason="该用户子集尚未登记 CT 空间投影编译能力"),
        ))
    (dest / "template.json.capabilities.json").write_bytes(canonical_bytes(sidecar))
    resolved = registry.resolve_ct_source(str(template_path), require_supported=False)
    return dict(path=str(template_path), sha256=tdigest, raw_path=str(raw_file),
                source_id=resolved["source_id"], branch=resolved["branch"],
                title=title, elements=sorted(want_el), species=ordered,
                capabilities=resolved["capabilities"], raw_sha256=digest)


def extend_supcrtbl_template(base, dest, *, append_solids=(), append_aqueous=(), title="SUPCRTBL extension"):
    """Append explicit raw records to a verified canonical SUPCRTBL template.

    Existing records, units, reference T/P and database identity are preserved;
    new records come from the same embedded SUPCRTBL release and are evaluated
    at the template's reference T/P.  Returns provenance for audit.
    """
    base = Path(base).expanduser().absolute()
    dest = Path(dest).expanduser().absolute()
    if dest.exists():
        raise ValueError("新模板路径已存在，拒绝覆盖 " + str(dest))
    table = registry.validate_supcrtbl_table(base)
    raw_path, raw_all = _raw_records()
    t_ref, p_ref = float(table["T_K"]), float(table["P_Pa"])
    val = dict(BASE_VALENCE)
    added = []
    rows = list(table["species"])
    present = {r["key"] for r in rows}
    for name, want_state in [(n, "Solid") for n in append_solids] + [
            (n, "Aqueous") for n in append_aqueous]:
        if name in present:
            raise ValueError("模板已含记录，拒绝重复追加 " + name)
        if name not in raw_all:
            raise ValueError("SUPCRTBL 原始记录不存在 " + name)
        rec = raw_all[name]
        if rec.get("AggregateState") != want_state:
            raise ValueError("追加记录相态不符 " + name)
        atoms = _parse_elements(rec.get("Elements"))
        charge = float(rec.get("Charge") or 0.0)
        missing_el = sorted(set(atoms) - set(table["kg_mol"]))
        if missing_el:
            raise ValueError("模板缺少元素摩尔质量 " + "、".join(missing_el))
        probe = dict(atoms=atoms, charge=charge)
        ok, why = _valence_ok(probe, val)
        if not ok:
            raise ValueError("固定价态不相容 %s：%s" % (name, why))
        model = next(iter(rec.get("StandardThermoModel") or {}), None)
        if model is None:
            raise ValueError("记录缺少标准态模型 " + name)
        added.append(dict(name=name, state=want_state, atoms=atoms, charge=charge,
                          raw_formula=rec.get("Formula"), model=model,
                          limits={k: (rec.get("StandardThermoModel") or {}).get(model, {}).get(k)
                                  for k in ("Tmin", "Tmax", "Pmin", "Pmax")}))
    if not added:
        raise ValueError("请至少追加一个记录")
    spec_file = dest.with_name(dest.name + ".spec.tmp")
    out_file = dest.with_name(dest.name + ".out.tmp")
    script = r'''
import json, sys, reaktoro as rt
raw_text, spec_text, out_path = sys.argv[1:4]
raw_text = open(raw_text, encoding="utf-8").read()
spec = json.load(open(spec_text, encoding="utf-8"))
db = rt.Database.fromStringJSON(raw_text)
T, P = float(spec["T_K"]), float(spec["P_Pa"])
out = []
for name in spec["names"]:
    sp = db.species(name)
    props = sp.props(T, P)
    out.append(dict(name=name, G_J_mol=float(props.G0), V_m3_mol=float(props.V0),
                    mass_kg_mol=float(sp.molarMass())))
json.dump(dict(species=out), open(out_path, "w", encoding="utf-8"))
'''
    spec_file.write_text(json.dumps(
        dict(T_K=t_ref, P_Pa=p_ref, names=[a["name"] for a in added])), encoding="utf-8")
    try:
        _run_rkt(["-c", script, str(raw_path), str(spec_file), str(out_file)])
        built = {row["name"]: row for row in json.loads(out_file.read_text())["species"]}
    finally:
        for p in (spec_file, out_file):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    provenance_rows = []
    for a in added:
        item = built[a["name"]]
        g, v, mass = item["G_J_mol"], item["V_m3_mol"], item["mass_kg_mol"]
        if not (math.isfinite(g) and math.isfinite(v) and math.isfinite(mass) and mass > 0):
            raise ValueError("追加记录 G/V/摩尔质量无效 " + a["name"])
        if a["state"] == "Solid" and v <= 0:
            raise ValueError("固相记录摩尔体积须为正 " + a["name"])
        lims = a["limits"]
        for key, value, bound in (("Tmin", t_ref, lambda a_, b: a_ >= b),
                                  ("Tmax", t_ref, lambda a_, b: a_ <= b),
                                  ("Pmin", p_ref, lambda a_, b: a_ >= b),
                                  ("Pmax", p_ref, lambda a_, b: a_ <= b)):
            if lims.get(key) is not None and not bound(value, float(lims[key])):
                raise ValueError("参考温压超出记录范围 %s %s" % (a["name"], key))
        oxy_charge = sum(val[k] * n for k, n in a["atoms"].items() if k != "O") - a["charge"]
        elem_mass = sum(table["kg_mol"][k] * n for k, n in a["atoms"].items())
        if abs(elem_mass + 5.4857990888e-7 * a["charge"] - mass) > 1e-10 * max(1.0, mass):
            raise ValueError("记录摩尔质量与元素计量不一致 " + a["name"])
        rows.append(dict(
            G_J_mol=g, V_m3_mol=v, atoms=dict(a["atoms"]), charge=a["charge"],
            key=a["name"], label=native_phase_label(a["name"]), mass_kg_mol=mass,
            model=a["model"], state=a["state"]))
        provenance_rows.append(dict(
            key=a["name"], native_label=native_phase_label(a["name"]),
            formula=a["raw_formula"], atoms=a["atoms"], charge=a["charge"],
            standard_state=a["model"], reference_state="raw SUPCRTBL record",
            molar_mass_kg_mol=mass, G_J_mol=g, V_m3_mol=v,
            units=dict(G="J/mol", V="m3/mol", mass="kg/mol", T="K", P="Pa"),
            reference_T_K=t_ref, reference_P_Pa=p_ref,
            valence_used={k: val[k] for k in a["atoms"] if k != "O"},
            oxygen_closure=(oxy_charge == 0.0),
            record_limits={k: v for k, v in lims.items() if v is not None},
            raw_database=registry.SUPCRTBL_DATABASE,
            raw_version=registry.SUPCRTBL_VERSION,
            raw_sha256=registry.SUPCRTBL_EMBEDDED_SHA256))
    new_table = dict(table, species=rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_bytes(new_table)
    dest.write_bytes(data)
    tdigest = _sha_file(dest)
    builtin = registry.supcrtbl_capabilities(new_table)
    sidecar = dict(
        schema=registry.SCHEMA, template_sha256=tdigest,
        source_id=registry.SUPCRTBL_ID, source_name="SUPCRTBL", branch=None,
        fingerprint=tdigest, source_role=builtin["source_role"],
        limits_scope=builtin["limits_scope"],
        capabilities=deepcopy(builtin["capabilities"]))
    cap_path = dest.with_name(dest.name + ".capabilities.json")
    cap_path.write_bytes(canonical_bytes(sidecar))
    resolved = registry.resolve_ct_source(str(dest), require_supported=True)
    return dict(
        path=str(dest), sha256=tdigest, title=title,
        base_path=str(base), base_sha256=table["sha256"],
        template_base_digest_before=hashlib_sha(base),
        capability_path=str(cap_path),
        capability_sha256=_sha_file(cap_path),
        provenance=dict(
            schema="frreact.supcrtbl-template-extension/1",
            title=title, base_template=str(base),
            base_template_sha256=hashlib_sha(base),
            database=table["database"], version=table["version"],
            database_sha256=table["sha256"],
            reference_T_K=t_ref, reference_P_Pa=p_ref,
            preserved_species=len(table["species"]),
            appended=provenance_rows,
            capabilities=resolved["capabilities"], source_id=resolved["source_id"],
            branch=resolved["branch"], output_sha256=tdigest))


def hashlib_sha(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _valence_ok(row, val):
    atoms = row["atoms"]
    missing = [k for k in atoms if k != "O" and k not in val]
    if missing:
        return False, "缺少价态 " + "、".join(missing)
    oxy = sum(val.get(k, 0.0) * n for k, n in atoms.items() if k != "O")
    expected = 0.5 * (oxy - row["charge"])
    if abs(expected - atoms.get("O", 0.0)) > 1e-9:
        return False, "O 应为 %g，记录为 %g" % (expected, atoms.get("O", 0.0))
    return True, ""


def _element_masses_from_species(built, ordered, raw_all):
    """Infer element molar masses from single-element aqueous ions."""
    out = {}
    for item in built:
        name = item["name"]
        atoms = _parse_elements(raw_all[name].get("Elements"))
        if len(atoms) == 1:
            el, n = next(iter(atoms.items()))
            if n > 0:
                out[el] = item["mass_kg_mol"] / n
    return out


_ELEMENT_MASS_CACHE = {}


def _element_mass(symbol):
    if symbol in _ELEMENT_MASS_CACHE:
        return _ELEMENT_MASS_CACHE[symbol]
    script = ("import reaktoro as rt,sys;"
              "print(rt.Element(sys.argv[1]).molarMass())")
    try:
        val = float(_run_rkt(["-c", script, symbol]).decode().strip())
    except (ValueError, TypeError):
        raise ValueError("未知元素 " + symbol)
    _ELEMENT_MASS_CACHE[symbol] = val
    return val


def _water_props(t, p):
    script = r'''
import json, reaktoro as rt
w = rt.waterThermoPropsWagnerPruss(298.15, 100000.0, rt.StateOfMatter.Liquid)
e = rt.waterElectroPropsJohnsonNorton(298.15, 100000.0, w)
def d(obj, name):
    return [float(getattr(obj, name+s))*u for s, u in
            zip(("", "T", "TT", "P", "PP"), (1, 1, 1, 1e5, 1e10))]
print(json.dumps(dict(denW=d(w, "D"), epsW=d(e, "epsilon"),
    Psat_Pa=float(rt.waterSaturationPressureWagnerPruss(298.15)))))
'''
    return json.loads(_run_rkt(["-c", script]))


def discover_derived_tables(roots=None):
    """Locate legacy SUPCRTBL tables as derived children, retaining digests."""
    out = []
    for row in registry.discover_templates(roots=roots):
        if not row.get("supported"):
            continue
        table = row.get("table") or {}
        if table.get("database") != RAW_DATABASE:
            continue
        out.append(dict(
            path=row["path"], sha256=row["sha256"], source_id=row.get("source_id"),
            branch=row.get("branch"), table_version=table.get("version"),
            legacy_elements=len(table.get("valence") or {}),
            species_count=len(table.get("species") or []),
            derived=True,
        ))
    return out
def _scan_gembase_pair(name, index, data):
    """Parse one GEMBASE1 ndx/pdb pair without a built-in record schema.

    Key width is derived from the index length and header record count, so
    non-MINES releases (THEREDA) can be checked independently.  Only index
    bounds, key uniqueness/order, record headers and packed keys are verified;
    object payload fields are deliberately not interpreted.
    """
    from .gem_mines import HEADER, ENTRY, RECORD
    if len(index) < HEADER.size or len(data) < HEADER.size:
        raise ValueError("文件短于 GEMBASE1 头")
    head = HEADER.unpack_from(index)
    if head[0] != b"GEMBASE1" or index[:HEADER.size] != data[:HEADER.size]:
        raise ValueError("GEMBASE1 头不一致")
    nrec = head[5]
    if nrec <= 0:
        raise ValueError("空记录索引")
    if (len(index) - HEADER.size) % nrec:
        raise ValueError("索引长度不能整除记录数")
    width = (len(index) - HEADER.size) // nrec - ENTRY.size
    if width <= 0:
        raise ValueError("推导出的键宽无效")
    tags = {}
    keys = []
    ranges = []
    previous = b""
    for i in range(nrec):
        off = HEADER.size + i * (width + ENTRY.size)
        raw_key = index[off:off + width]
        try:
            decoded = raw_key.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("索引键非 UTF-8 文本") from exc
        if not raw_key or not all(ch.isprintable() for ch in decoded):
            raise ValueError("索引键含非打印字节")
        if previous and raw_key <= previous:
            raise ValueError("索引键未严格升序或重复")
        previous = raw_key
        key = decoded.rstrip(" ")
        if not key:
            raise ValueError("空键")
        keys.append(key)
        pos, size, _file_no = ENTRY.unpack_from(index, off + width)
        end = pos + RECORD.size + size
        if pos < HEADER.size or size <= 0 or end > len(data):
            raise ValueError("记录边界越界 " + key)
        left, tag, _nobj, length, _x, right = RECORD.unpack_from(data, pos)
        if left != right or left[:2] != b"$$" or length != size:
            raise ValueError("记录头不符 " + key)
        tags[int(tag)] = tags.get(int(tag), 0) + 1
        packed, delim, _ = data[pos + RECORD.size:end].partition(b"#")
        # THEREDA/other GEMBASE1 releases store fixed-width padded key fields
        # in the index and colon-separated trimmed fields in the packed key.
        if (not delim or not packed
                or packed.replace(b":", b"").replace(b" ", b"")
                != raw_key.replace(b" ", b"")):
            raise ValueError("索引键与 packed 键不一致 " + key)
        ranges.append((pos, end))
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("记录区间重叠")
    return dict(name=name, records=nrec, key_width_bytes=width,
                record_tags={str(k): v for k, v in sorted(tags.items())},
                key_sha256=sha256("\n".join(keys).encode()).hexdigest(),
                index_sha256=sha256(index).hexdigest(),
                pdb_sha256=sha256(data).hexdigest())


def theroda_audit(resources_dir=None):
    """Audit duplicated THEREDA files and parse pairs independently.

    No file is modified, merged, installed or distributed.  Duplicate copies
    with identical bytes are recorded once; same-name content conflicts are
    listed explicitly and parsing proceeds per directory.
    """
    res = Path(resources_dir).expanduser().resolve() if resources_dir else (
        ROOT / "reference/GEMSGUI/Resources")
    candidates = [res / "DB.default", res / "databases/THEREDA"]
    directories = []
    for directory in candidates:
        if directory.is_dir():
            files = {}
            for path in sorted(directory.iterdir()):
                if (path.is_file() and path.suffix in (".ndx", ".pdb")
                        and "THEREDA" in path.name):
                    files[path.name] = sha256(path.read_bytes()).hexdigest()
            directories.append(dict(
                path=str(directory),
                files=files,
                other_files=[p.name for p in sorted(directory.iterdir())
                             if p.is_file() and p.suffix not in (".ndx", ".pdb")
                             and "THEREDA" in p.name]))
    names = sorted({name for row in directories for name in row["files"]})
    duplicates, conflicts, missing_other = [], [], []
    for name in names:
        rows = [(row["path"], row["files"][name]) for row in directories
                if name in row["files"]]
        if len(rows) > 1:
            if len({sha for _, sha in rows}) == 1:
                duplicates.append(dict(name=name, sha256=rows[0][1],
                                       locations=[p for p, _ in rows]))
            else:
                conflicts.append(dict(
                    name=name, kind="same_name_different_bytes",
                    locations=[dict(path=p, sha256=sha) for p, sha in rows]))
    pairs = {}
    for row in directories:
        files = row["files"]
        stems = sorted({n.rsplit(".", 1)[0] for n in files})
        for stem in stems:
            idx = stem + ".ndx"
            pdb = stem + ".pdb"
            if idx not in files or pdb not in files:
                missing_other.append(dict(directory=row["path"], stem=stem,
                                          has_index=idx in files, has_pdb=pdb in files))
                continue
            try:
                parsed = _scan_gembase_pair(
                    stem, (Path(row["path"]) / idx).read_bytes(),
                    (Path(row["path"]) / pdb).read_bytes())
                parsed["directory"] = row["path"]
                pairs[f"{row['path']}::{stem}"] = parsed
            except (ValueError, OSError) as exc:
                conflicts.append(dict(name=stem, kind="parse_conflict",
                                      directory=row["path"], message=str(exc)))
    # Identical duplicate directories only need one parse result for evidence.
    unique_pairs = {}
    seen = set()
    for key, value in pairs.items():
        identity = (value["index_sha256"], value["pdb_sha256"])
        if identity in seen:
            continue
        seen.add(identity)
        unique_pairs[key] = value
    return dict(
        schema="frreact.theroda-audit/1", resources=str(res),
        scanned_directories=directories,
        identical_duplicate_files=duplicates,
        conflicts=conflicts,
        missing_companions=missing_other,
        parsed_pairs=list(unique_pairs.values()),
        identical_duplicate_allowed="deduplicated_in_catalog_only",
        writes_performed=False,
        merge_or_distribution=False,
        note="只读核对与独立解析；禁止未经验证的拼库或分发")


def finite_redox_template(base, dest):
    """Create a separately fingerprinted finite-redox source, preserving the input."""
    from geochemistry.v250 import standard_state
    table = registry.validate_supcrtbl_table(Path(base))
    args = [str(Path(standard_state.__file__)), str(table['T_K']-273.15),
            str(table['P_Pa']), '--window', '25', '370', '100000', '50000000',
            '--finite-redox']
    result = json.loads(_run_rkt(args, stdin=canonical_bytes(table)))
    result['parent_template_sha256'] = _sha_file(Path(base))
    path = Path(dest).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(canonical_bytes(result))
    return registry.resolve_ct_source(str(path), require_supported=True)

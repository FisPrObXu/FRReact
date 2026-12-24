"""Resolve editable model parameters against the *destination* CT and revision."""
from copy import deepcopy
import json
from math import fsum, isfinite, prod

KINDS = {"": "选择类别", "pore": "孔隙", "rock": "原岩", "fill": "可去充填", "dense": "致密颗粒"}
GROUPS = {
    "physics": ("分区初态与物性", ()),
    "fractions": ("分区组成与沉淀范围", ()),
    "phases": ("矿相与数据库", ("minerals", "database_id")),
    "water": ("初始水与温压", ("fluid", "temperature_C", "pressure_Pa")),
    "schedule": ("边界配方与阶段", ("stages", "solutions")),
    "mesh": ("网格与边界", ("grid", "boundary")),
    "feedback": ("反馈、气相与反应", ("hydraulic_feedback", "gas", "kinetics")),
    "mpi": ("MPI 进程与组分分组", ("mpi",)),
}
ASSIGNMENTS = {
    "physics": ("name", "material_kind", "initial_state", "porosity", "throat_fraction",
                "permeability_m2", "hydraulic_domain", "flow_enabled", "permeability_exponent", "interpretation"),
    "fractions": ("solid_mineral_fractions", "restricted_precipitation_phases", "phase_rules"),
}


def mpi_defaults(catalog, revision_id, spec):
    """Resolve only declared settings. Older full copies recorded the donor but no MPI fields."""
    seen = set()
    while revision_id and revision_id not in seen:
        seen.add(revision_id)
        config = spec.get("mpi") or spec
        if not config.get("mpi_ranks"):
            rows = catalog.query(
                "SELECT params_json FROM runs WHERE model_revision_id=? AND source='imported' "
                "AND json_extract(meta_json,'$.campaign_role')='geohistory'", (revision_id,))
            if len(rows) == 1:
                config = json.loads(rows[0]["params_json"]).get("live") or {}
        ranks = config.get("mpi_ranks")
        groups = config.get("component_groups", 1)
        if type(ranks) is int and ranks > 0 and type(groups) is int and groups > 0 and not ranks % groups:
            return dict(mpi_ranks=ranks, component_groups=groups)
        legacy = next((r for r in reversed(spec.get("parameter_sources") or [])
                       if "copy_mpi" not in r and set(r.get("groups", [])) == set(GROUPS) - {"mpi"}), None)
        if not legacy:
            break
        revision_id = legacy.get("revision_id")
        spec = json.loads(catalog.scalar("SELECT spec_json FROM model_revisions WHERE id=?",
                                         (revision_id,)) or "{}")
    return {}


def with_mpi(catalog, revision_id, spec):
    settings = mpi_defaults(catalog, revision_id, spec)
    return spec | {"mpi": settings} if settings else spec


def kind(row):
    if row.get("material_kind"):
        return row["material_kind"]
    if row.get("initial_state") == "observed_void":
        return "pore"
    if row.get("initial_state") in ("reopened", "partial_removal"):
        return "fill"
    if row.get("initial_state") == "retained":
        return "dense" if "致密" in row.get("name", "") else "rock"
    return ""


def detach(spec):
    """Never attach a reviewed specimen, sealed A0 or accepted clock to a new case."""
    for key in ("pre_equilibrium", "comparison_input", "phase_review", "a0", "a0_parameter_input",
                "frozen_native", "checkpoint", "parent_checkpoint"):
        spec.pop(key, None)


def recipes(spec):
    if "solutions" in spec:
        return deepcopy(spec["solutions"])
    if spec.get("comparison_input"):
        from .geological_model import checked_record
        feeds = checked_record(spec["comparison_input"])["fluids"]
        return {feed["id"]: {"unit": feed["solution_units"],
                             "composition": feed["analytical_component_totals"],
                             "prepared_solution_sha256": feed["raw_sha256"],
                             "source": feed} for feed in feeds.values()}
    return {}


def resolve_stages(spec):
    """Bind provenance by recipe, never by position in a schedule."""
    for stage in spec.get("stages", []):
        solution = spec.get("solutions", {}).get(stage.get("fluid"))
        stage.pop("prepared_solution_sha256", None)
        evidence = (solution or {}).get("source") or {}
        if (solution and solution.get("prepared_solution_sha256")
                and evidence.get("temperature_C", stage.get("temperature_C")) == stage.get("temperature_C")
                and evidence.get("pressure_Pa", spec.get("pressure_Pa"))
                == stage.get("pressure_Pa", spec.get("pressure_Pa"))):
            stage["prepared_solution_sha256"] = solution["prepared_solution_sha256"]


def copy_parameters(target, source, mapping, groups, revision_id):
    from .chemistry import check_transfer
    check_transfer(source, target, groups, ("physics", "mesh", "mpi"))
    result = deepcopy(target)
    detach(result)
    source = deepcopy(source)
    if "schedule" in groups:
        source["solutions"] = recipes(source)
    for key in groups:
        for field in GROUPS[key][1]:
            if field in source:
                result[field] = deepcopy(source[field])
    target_ct = target.get("ct_source") or {}
    donor_ct = source.get("ct_source") or {}
    same_geometry = bool(target_ct.get("archive_sha256")
                         and donor_ct.get("archive_sha256") == target_ct["archive_sha256"]
                         and donor_ct.get("roi_id") == target_ct.get("roi_id")
                         and result.get("grid") == source.get("grid"))
    if "physics" in groups and any(mapping.values()):
        result.pop("apertures", None)
    boundary = result.get("boundary") or {}
    if boundary.get("darcy_m_s") and inlet_area(result):
        boundary["inlet_flow_m3_s"] = inlet_area(result) * boundary["darcy_m_s"]
    donors = {str(m["label"]): m for m in source.get("materials", [])}
    rows = {str(m["label"]): m for m in result.get("materials", [])}
    for label in result.get("ct_source", {}).get("class_voxel_counts", {}):
        row = rows.setdefault(label, {"label": label})
        donor = mapping.get(label)
        if not donor:
            continue
        original = donors[donor]
        for group in groups:
            for field in ASSIGNMENTS.get(group, ()):
                if field in original:
                    row[field] = deepcopy(original[field])
                elif field != "throat_fraction":
                    row.pop(field, None)
        if "physics" in groups:
            row["material_kind"] = kind(original)
            if original.get("initial_state") == "reopened" and (not same_geometry or donor != label):
                row["throat_fraction"] = None
    result["materials"] = list(rows.values())
    result.setdefault("parameter_sources", []).append({
        "revision_id": revision_id, "groups": sorted(groups), "label_mapping": dict(mapping),
        "copy_mpi": "mpi" in groups and bool(source.get("mpi"))})
    resolve_stages(result)
    derive(result)
    return result


def derive(spec):
    """Accumulate bulk stock, including solids outside the accessible domain.

    Do not normalize nonclosing fractions, invent spacing or use donor inventories.
    """
    ct = spec.get("ct_source") or {}
    counts = ct.get("class_voxel_counts") or {}
    if not counts or spec.get("authoring_mode") != "ct-conditioned":
        return {}
    rows = spec.get("materials", [])
    spacing = (ct.get("coordinate_frame") or {}).get("spacing_m_xyz") or []
    volumes = {m["name"]: m.get("molar_volume_m3_mol") for m in spec.get("minerals", [])}
    spec["porosity"] = spec["pore_volume_m3"] = None
    spec.pop("class_inventory_mol", None)
    for mineral in spec.get("minerals", []):
        mineral["inventory_mol"] = None
    if (len(spacing) != 3 or not all(v and v > 0 and isfinite(v) for v in spacing)
            or set(counts) != {str(m["label"]) for m in rows} or len(rows) != len(counts)
            or not all(isinstance(m.get("porosity"), (int, float)) and
                       0 <= m["porosity"] <= 1 for m in rows) or not sum(counts.values())):
        return {}
    voxel = prod(spacing)
    pore = fsum(counts[str(m["label"])] * m["porosity"] for m in rows)
    spec["porosity"] = pore / sum(counts.values())
    spec["pore_volume_m3"] = pore * voxel
    result = {}
    for m in rows:
        label = str(m["label"])
        bulk = counts[label] * voxel * (1 - m["porosity"])
        fractions = m.get("solid_mineral_fractions") or {}
        if (any(not isinstance(v, (float, int)) or not 0 <= v <= 1 or k not in volumes
                for k, v in fractions.items()) or (bulk == 0 and fractions)
                or (bulk > 0 and abs(fsum(fractions.values()) - 1) > 1e-8)):
            return {}
        result[label] = {
            name: bulk * f / volumes[name] if (volumes[name] or 0) > 0 else None
            for name, f in fractions.items()}
    for mineral in spec["minerals"]:
        amounts = [values.get(mineral["name"], 0.) for values in result.values()]
        mineral["inventory_mol"] = None if None in amounts else fsum(amounts)
    spec["class_inventory_mol"] = result
    return result


def phase_names(spec):
    return [m.get("database_phase") or m.get("name") for m in spec.get("minerals", [])]


def registered_parameters(spec, run):
    """Read a registered calculation as an editable parameter donor, never as a restart."""
    from .geological_model import registered_model, checked_record
    from .material_rules import from_native
    params, a0, model = registered_model(spec, run)
    grid, config = model["grid"], model["config"]
    live = params["live"]
    mapping = live["label_mapping"]["source_to_model"]
    classes = config["classes"]
    source_minerals = {row.get("name"): row for row in spec.get("minerals", [])
                       if isinstance(row, dict)}
    permissions = {name: ((source_minerals.get(name) or {}).get("permission")
                          or (model.get("phase_permissions") or {}).get(name)
                          or "equilibrium")
                   for name in spec["phases"]}
    role_names = {"equilibrium": "平衡相", "dissolve_only": "仅溶解相",
                  "precipitate_only": "仅沉淀相", "fixed": "固定相"}
    materials = []
    for label, key in mapping.items():
        c = classes[key]
        m = c["material"]
        phi = c["phi"] + (1 - c["phi"]) * m["removed_fraction"]
        state = {"existing_pore": "observed_void", "complete_removal": "reopened",
                 "partial_removal": "partial_removal", "retained_rock": "retained"}[m["initial_state"]]
        materials.append(dict(label=label, name=m["name"], initial_state=state,
            porosity=phi, permeability_m2=c["K_m2"], interpretation=c["role"],
            hydraulic_domain="可达" if m["accessible"] else "不可达",
            flow_enabled=c["K_m2"] > 0, phase_rules=from_native(config, key, permissions),
            solid_mineral_fractions=c["solid_volume_fractions"] if phi < 1 else {},
            restricted_precipitation_phases=[phase for phase, zones in
                config["class_model"]["precipitation"].items() if key in zones and
                phase in config["class_model"].get("capacity_limited_precipitation", {})],
            permeability_exponent=m.get("permeability_exponent"),
            throat_fraction=None if key == str(spec["initialization"]["interface_class"]) else 0.))
    minerals = [dict(name=name, role=role_names.get(permissions[name], "平衡相"), finite=True,
                      permission=permissions[name],
                      database_phase=model["aliases"].get(name, name),
                      molar_volume_m3_mol=grid["phase_molar_volume_cm3_mol"][name] * 1e-6)
                for name in spec["phases"]]
    feeds = spec["fluids"]
    solutions = {f["id"]: dict(unit=f["solution_units"], composition=f["analytical_component_totals"],
                 prepared_solution_sha256=f["raw_sha256"], source=f) for f in feeds.values()}
    stages = [dict(fluid=feeds[s["fluid"]]["id"], temperature_C=s["temperature_C"],
                   duration_s=s["end_s"] - s["start_s"]) for s in params["physical_plan"]["schedule"]]
    water = checked_record(spec["initialization"]["porewater"])
    axis = live["axis"]
    return dict(materials=materials, minerals=minerals, solutions=solutions, stages=stages,
        mpi=dict(mpi_ranks=live["mpi_ranks"], component_groups=live["component_groups"]),
        fluid=dict(name=water["recipe_id"], unit=water["solution_units"],
                   composition=water["analytical_component_totals"], source=water),
        temperature_C=a0["temperature_C"], pressure_Pa=a0["pressure_Pa"],
        database_id=run["database_id"], hydraulic_feedback="dynamic",
        grid=dict(zip(("nz", "ny", "nx"), grid["shape_zyx"])),
        boundary=dict(inlet=axis+"-", outlet=axis+"+", mode="discharge",
                      darcy_m_s=live["darcy_m_s"], inlet_flow_m3_s=live["flow_m3_s"]))


def inlet_area(spec):
    ct = spec.get("ct_source") or {}
    spacing = (ct.get("coordinate_frame") or {}).get("spacing_m_xyz") or []
    shape = ct.get("native_shape_zyx") or []
    inlet = (spec.get("boundary") or {}).get("inlet", "")
    if (len(spacing) == len(shape) == 3 and all(s and s > 0 for s in spacing)
            and inlet in ("x-", "x+", "y-", "y+", "z-", "z+")):
        return prod(n * h for i, (n, h) in enumerate(zip(shape[::-1], spacing))
                    if i != "xyz".index(inlet[0]))
    return None


def aperture_key(spec):
    ct = spec["ct_source"]
    return dict(archive_sha256=ct.get("archive_sha256"), roi_id=ct.get("roi_id"),
                grid=spec.get("grid"), axis=spec["boundary"]["inlet"][:1],
                open_labels=sorted(int(m["label"]) for m in spec["materials"]
                   if m["initial_state"] in ("observed_void", "reopened")
                   and m.get("flow_enabled", True) and m["porosity"] == 1),
                targets=sorted(int(m["label"]) for m in spec["materials"]
                   if m["initial_state"] == "reopened"))


def ct_grid_issue(native_zyx, grid):
    """Explain the shared-face throat constraint in the editor's XYZ order."""
    from math import gcd, isqrt
    from numbers import Integral
    if (not isinstance(native_zyx, (tuple, list)) or len(native_zyx) != 3
            or not all(isinstance(n, Integral) and not isinstance(n, bool) and n > 0
                       for n in native_zyx)):
        return "CT 原生尺寸缺失或无效，请先绑定 CT 结构包。"
    native = tuple(map(int, reversed(native_zyx)))
    grid = grid if isinstance(grid, dict) else {}
    dims = [grid.get(k) for k in ("nx", "ny", "nz")]
    values = [int(n) if isinstance(n, Integral) and not isinstance(n, bool) and n > 0
              else None for n in dims]
    ratios = [f"{n/k:g}" if k else "—" for n, k in zip(native, values)]
    if not all(values):
        reason = "请在「网格与边界」填写 " + "、".join(
            axis for axis, k in zip("XYZ", values) if not k) + " 网格数"
    elif any(n % k for n, k in zip(native, values)):
        reason = "CT 反应网格无法整除原生尺寸"
    elif len({n // k for n, k in zip(native, values)}) != 1:
        reason = "三个轴的倍率不同"
    elif native[0] // values[0] < 3:
        reason = "孔喉计算要求倍率至少为 3"
    else:
        return ""
    common = gcd(*native)
    divisors = {d for k in range(1, isqrt(common)+1) if common % k == 0
                for d in (k, common//k) if d >= 3 and all(4 <= n//d <= 512 for n in native)}
    hint = ""
    if divisors:
        factor = min(divisors, key=lambda d: (abs(d-12), d))
        hint = "。可整除的网格示例 " + "×".join(str(n//factor) for n in native) + f"（倍率 {factor}）"
    return (reason + "。XYZ 原生 " + "×".join(map(str, native)) +
            "，网格 " + "×".join(str(k or "待填") for k in values) +
            "，倍率 " + " / ".join(ratios) + "。三轴须为相同整数倍且至少为 3" + hint)


def checked_labels(spec, meta):
    """Read the CT volume only after checking its provenance and nesting."""
    import hashlib
    from zipfile import ZipFile
    import numpy as np
    ct = spec["ct_source"]
    issue = ct_grid_issue(ct.get("native_shape_zyx"), spec.get("grid"))
    if issue:
        raise ValueError(issue)
    key = aperture_key(spec)
    shape = tuple(ct["native_shape_zyx"])
    if not key["targets"] or not set(key["targets"]) <= set(key["open_labels"]):
        raise ValueError("请设置可达的完全去充填区")
    if key["axis"] not in ("x", "y", "z"):
        raise ValueError("先在网格与边界选择入口面")
    raw = meta["arrays"]["rock_phase_labels"]
    if tuple(raw["shape_zyx"]) != shape or raw["axis_order"] != "ZYX" or meta["roi_id"] != ct["roi_id"]:
        raise ValueError("原生标签和目标 CT 坐标不符")
    with open(meta["container"], "rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != ct["archive_sha256"]:
            raise ValueError("CT 结构包指纹与版本不符")
        with ZipFile(source) as archive:
            blob = archive.read(raw["member"])
    if hashlib.sha256(blob).hexdigest() != raw["sha256"]:
        raise ValueError("CT 灰度分区指纹与版本不符")
    labels = np.frombuffer(blob, np.dtype(raw["dtype"]).newbyteorder("<")).reshape(shape)
    counts = {str(i): int(n) for i, n in zip(*np.unique(labels, return_counts=True))}
    if counts != ct["class_voxel_counts"]:
        raise ValueError("CT 标签数与绑定记录不符")
    return labels


def calculate_apertures(spec, meta):
    """Use the native CT shared-face accounting with original (not remapped) labels."""
    from frreact_core.geochemistry.v250 import ct_throats
    labels = checked_labels(spec, meta)
    shape = labels.shape
    grid = [spec["grid"][k] for k in ("nz", "ny", "nx")]
    counts = spec["ct_source"]["class_voxel_counts"]
    key = aperture_key(spec)
    result = {}
    for target in key["targets"]:
        ap = ct_throats.Aperture.compile(labels, shape[0] // grid[0], sorted(map(int, counts)),
            key["open_labels"], target, axis="zyx".index(key["axis"]),
            policy=ct_throats.LOCAL_COMPONENT_POLICY)
        result[str(target)] = int(ap.throat_count.sum()) / counts[str(target)]
    return dict(dependencies=key, policy=ct_throats.LOCAL_COMPONENT_POLICY, fractions=result)


def bind_legacy_ct(catalog, revision_id, spec):
    """Look up early editable models by model/sample membership and exact ROI metadata."""
    import json
    ct = spec.get("ct_source") or {}
    if not ct or spec.get("authoring_mode") != "editable" or spec.get("frozen_native"):
        return spec
    if ct.get("coordinate_frame") and ct.get("field_set_id"):
        return dict(spec, authoring_mode="ct-conditioned")
    matches = []
    rows = catalog.query("""SELECT f.id, f.meta_json, r.sample_id FROM model_revisions v
        JOIN models m ON m.id=v.model_id JOIN runs r ON r.sample_id=m.sample_id AND r.project_id=m.project_id
        JOIN field_sets f ON f.run_id=r.id WHERE v.id=? AND f.format='raw'""", (revision_id,))
    for row in rows:
        meta = json.loads(row["meta_json"])
        raw = meta.get("arrays", {}).get("rock_phase_labels", {})
        receipt = meta.get("structure_import", {})
        if (meta.get("roi_id") == ct.get("roi_id") and raw.get("counts") == ct.get("class_voxel_counts")
                and raw.get("shape_zyx") == ct.get("native_shape_zyx") and receipt.get("status") == "verified"
                and receipt.get("coordinate_frame") and receipt.get("archive_sha256")):
            matches.append(dict(ct, field_set_id=row["id"], sample_id=row["sample_id"],
                                archive_sha256=receipt["archive_sha256"], structure_status="verified",
                                coordinate_frame=receipt["coordinate_frame"]))
    if len(matches) != 1:
        return spec
    return dict(spec, ct_source=matches[0], authoring_mode="ct-conditioned")

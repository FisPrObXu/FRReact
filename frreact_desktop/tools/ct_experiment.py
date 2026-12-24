"""Compile a saved CT experiment to the existing two-water native A0 format.

No catalog, specimen registry, project name or study clock is consulted. The
installed solver still requires a single throat owner and nested body support.
"""
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile
import json
import math

from frreact_desktop.core import authoring
from frreact_desktop.core.geo_request import digest, encode, store
from frreact_desktop.core.material_rules import apply_rules
from frreact_desktop.core.model_inputs import review_model_inputs
from frreact_desktop.tools.native_input import require

DAY = 86400


def input_keys(saved):
    """Separate static assignment from subsequent feed history and UI metadata."""
    from frreact_desktop.core.chemistry import engine, PHREEQC
    model = saved["model"]
    require(engine(model) == PHREEQC and saved.get("chemistry_engine", PHREEQC) == PHREEQC,
            "原 PhreeqcRM 模板不可用于其他引擎")
    ct = model["ct_source"]
    zones = [{k: v for k, v in r.items() if k not in ("name", "interpretation")}
             for r in sorted(model["materials"], key=lambda r: int(r["label"]))]
    initial = dict(ct={k: ct[k] for k in ("archive_sha256", "roi_id", "native_shape_zyx",
                   "class_voxel_counts", "coordinate_frame")}, labels=saved["ct_labels"]["array"]["sha256"],
                   zones=zones, database_sha256=saved["database_sha256"],
                   axis=model["boundary"]["inlet"][0], **{k: model[k] for k in
                   ("grid", "minerals", "fluid", "database_id", "temperature_C", "pressure_Pa",
                    "hydraulic_feedback", "kinetics", "gas")})
    initial_sha = digest(encode(initial))
    sequence = model["stages"]
    history = dict(initial=initial_sha, stages=sequence, boundary=model["boundary"],
                   solutions={s["fluid"]: model["solutions"][s["fluid"]] for s in sequence})
    return dict(initial_sha256=initial_sha, history_sha256=digest(encode(history)))


def material_map(model):
    """Allocate solver slots from roles; a vacant slot owns no labels or stock."""
    rows = sorted(model["materials"], key=lambda r: int(r["label"]))
    bodies = [r["label"] for r in rows if r["material_kind"] == "rock"]
    require(1 <= len(bodies) <= 2, "当前共享容量算子需要一至两个原岩区")
    mapping = dict(zip(bodies, ("2", "3")))
    vacant = ["3"] if len(bodies) == 1 else []
    slots = iter(["1", *map(str, range(4, 256)), "0"])
    for row in rows:
        if row["label"] not in mapping:
            mapping[row["label"]] = next(slots, None)
    require(None not in mapping.values(), "材料区超过 uint8 映射范围")
    targets = [r["label"] for r in rows if r["restricted_precipitation_phases"]]
    require(len(targets) == 1, "当前界面算子需要一个限域沉淀区")
    return dict(class_map=mapping, empty_body_slots=vacant, interface_class=mapping[targets[0]])


def material_rules(model, spec, chem):
    rules = dict(precipitation={}, capacity_limited_precipitation={})
    cfg = dict(classes={}, class_model=rules, chemistry=chem)
    states = {("pore", "observed_void"): "existing_pore", ("rock", "retained"): "retained_rock",
              ("dense", "retained"): "retained_rock", ("fill", "reopened"): "complete_removal"}
    for row in model["materials"]:
        label = row["label"]
        state = states.get((row["material_kind"], row["initial_state"]))
        require(state and "phase_rules" in row, f"区 {label} 请核对初态并明确分区反应权限")
        slot = spec["class_map"][label]
        fractions = row["solid_mineral_fractions"]
        if row["porosity"] < 1.:
            require(abs(math.fsum(fractions.values()) - 1.) <= 1.e-12, f"区 {label} 固体分数不闭合")
        mat = dict(initial_state=state, name=row["name"], removed_fraction=float(state == "complete_removal"),
                   permeability_exponent=row.get("permeability_exponent"))
        cfg["classes"][slot] = dict(role=row["name"], material=mat, phi=row["porosity"],
                                    solid_volume_fractions=fractions)
        for name in row["restricted_precipitation_phases"]:
            rules["capacity_limited_precipitation"][name] = "wetted_target"
    apply_rules(cfg, spec["class_map"], model)
    if spec["empty_body_slots"]:
        other = deepcopy(cfg["classes"]["2"])
        other["material"]["name"] = other["role"] = "Unoccupied body slot"
        cfg["classes"]["3"] = other
        for targets in rules["precipitation"].values():
            if "2" in targets:
                targets["3"] = deepcopy(targets["2"])
    cfg["classes"] = dict(sorted(cfg["classes"].items(), key=lambda pair: int(pair[0])))
    return cfg


def native_materials(model, spec, chem):
    from geochemistry.v250 import class_material, charge_policy
    from transport_runtime.mineral_checks import review_classes
    cfg = material_rules(model, spec, chem)
    cfg["class_model"].update(schema=class_material.SCHEMA, chemistry="reactive",
                              hydraulics="evolving", charge_policy=charge_policy.VERSION)
    audit = review_classes(cfg, spec["interface_class"])
    for m in model["minerals"]:
        info = audit["phases"][m["name"]]
        require(m["permission"] == "equilibrium" and m["finite"] is True and
                (m.get("database_phase") or m["name"]) == info["native"] and
                math.isclose(m["molar_volume_m3_mol"], info["molar_volume_cm3_mol"]*1.e-6, rel_tol=1.e-14),
                f"{m['name']} 需核对数据库、摩尔体积与原生有限平衡权限")
    return cfg, audit


def grid_capacity(cfg, spec, labels, factor):
    """Apply the same wet-contact and phase masks as the native owner factory."""
    import numpy as np
    from frreact_core.geochemistry.v250.class_material import contact_volumes
    from frreact_core.geochemistry.v250.multisite import supports
    require(labels.dtype == np.uint8 and labels.ndim == 3, "共享孔容检查需要 ZYX uint8 标签")
    table = np.zeros(256, dtype=np.uint8)
    reverse = {}
    for code, slot in spec["class_map"].items():
        table[int(code)] = int(slot)
        reverse[slot] = code
    classes = cfg["classes"]
    ids = list(classes)
    names = [reverse.get(k, "空位") for k in ids]
    raw = table[labels]
    require(not np.any(raw == 0) or "0" in reverse, "CT 标签与分区映射不一致")
    volumes = contact_volumes(raw, classes, ids, factor, 1.)
    contact = volumes.reshape(len(ids), -1).T
    contact[:, ids.index(spec["interface_class"])] = 0.
    rules = cfg["class_model"]["precipitation"]
    phases = cfg["chemistry"]["mineral_order"]
    configured = np.array([[k in rules.get(p, {}) for p in phases] for k in ids])
    feedback = np.array([[p in classes[k]["material"]["volume_phases"] for p in phases] for k in ids])
    body, wet, multi, _ = supports(ids, phases, configured, contact, feedback,
                                  labels=names, shape=volumes.shape[1:])
    indices = np.flatnonzero(wet[multi].any(axis=0) & ~body)
    return dict(cells=int(multi.size), multi_cells=int(multi.sum()), labels=[names[i] for i in indices],
                interface=reverse[spec["interface_class"]])


def preflight_capacity(model, meta):
    labels = authoring.checked_labels(model, meta)
    spec = material_map(model)
    cfg = material_rules(model, spec, dict(mineral_order=[m["name"] for m in model["minerals"]]))
    summary = grid_capacity(cfg, spec, labels, labels.shape[2] // model["grid"]["nx"])
    regions = "、".join(summary["labels"]) or "无"
    return (f'兼容，多普通沉淀区共存 {summary["multi_cells"]}/{summary["cells"]} 格，'
            f'涉及区 {regions}，独立界面区 {summary["interface"]}')


def bound_feeds(model, registry):
    """Resolve hot solutions by digest, including reordered and repeated stages."""
    feeds, events = {}, []
    def bind(key, liquid, temperature, sha):
        item = registry.get(sha)
        require(item and digest(item["prepared_solution_raw"].encode()) == sha and
                item["solution_units"] == liquid["unit"] and
                item["analytical_component_totals"] == liquid["composition"] and
                item["temperature_C"] == temperature and item["absolute_pressure_Pa"] == model["pressure_Pa"]
                and item["database_id"] == model["database_id"], f"{key} 未找到同条件的已验配水")
        feeds[key] = dict(item, recipe_id=key)
    water = model["fluid"]
    bind("A0", water, model["temperature_C"], water.get("source", {}).get("prepared_solution_sha256"))
    require(model["stages"], "未设置换液阶段")
    for index, stage in enumerate(model["stages"], 1):
        name = stage["fluid"]
        liquid = model["solutions"][name]
        require(name and name != "A0" and stage["duration_s"] >= DAY and not stage.get("transport_steps")
                and stage.get("prepared_solution_sha256") == liquid.get("prepared_solution_sha256"),
                f"第 {index} 阶段需要已验配方、自动输运步和至少一天的历时")
        bind(name, liquid, stage["temperature_C"], stage["prepared_solution_sha256"])
        events.append(dict(name=name, feed=name, duration_s=stage["duration_s"],
                           absolute_pressure_Pa=model["pressure_Pa"], temperature_C=stage["temperature_C"],
                           driving_Pa=1.e4))
    return feeds, events


def compile_input(path, folder):
    """Emit native input files without a simulation, clock, queue or registration."""
    from transport_runtime.contract import validated_inputs, FOLDER
    from geochemistry.rc3.fluids import database
    from geochemistry.v250 import charge_policy, mineral_basis
    from transport_runtime.initial import geometry, native_coordinates
    from transport_runtime.mineral_checks import endmember_volumes
    from transport_runtime.identity import fingerprint
    from transport_runtime.contract import read, checked_contract
    from frreact_desktop.core.governance import DEFAULT_SOLVER

    checked_contract()
    raw = path.read_bytes()
    key = digest(raw)
    require(path.name == key + ".json", "冻结输入摘要不一致")
    saved = json.loads(raw)
    model = saved["model"]
    from frreact_desktop.core.chemistry import engine, PHREEQC
    require(engine(model) == PHREEQC and saved.get("chemistry_engine", PHREEQC) == PHREEQC,
            "原 PhreeqcRM 模板不可用于其他引擎")
    require(saved["schema"] == "frreact.experiment-input/1" and not saved["parent_checkpoint"]
            and saved["solver"] == DEFAULT_SOLVER and model["authoring_mode"] == "ct-conditioned",
            "请提供独立 CT 初态的原生实验输入")
    require(saved["resources"] == dict(mpi_ranks=30, requested_cores=30, component_groups=5),
            "当前原生 A0 工作者需要 30 进程和 5 组")
    errors = review_model_inputs(model)
    require(not errors, "、".join(e.message for e in errors))
    check = deepcopy(model)
    require(authoring.derive(check) and check == model, "目标 CT 库存或孔容与冻结输入不符")
    require(saved["physics"] == {k: model[k] for k in ("hydraulic_feedback", "permeability_m2", "porosity")}
            and model["hydraulic_feedback"] == "dynamic" and not model["gas"]["enabled"]
            and model["kinetics"] == dict(mode="local-equilibrium", rate_law="none"),
            "当前双水域算子需要动态反馈、无气库和局部平衡")
    boundary = model["boundary"]
    axis = boundary["inlet"][:1]
    require(boundary["mode"] == "discharge" and boundary["inlet"] == axis+"-"
            and boundary["outlet"] == axis+"+" and axis in ("x", "y", "z"),
            "原生定流量边界需从负面指向同轴正面")
    flow = boundary["inlet_flow_m3_s"]
    db, db_sha = database(model["database_id"])
    require(db_sha == saved["database_sha256"], "数据库版本与归档不符")
    manifest, _ = validated_inputs()
    require(manifest["database_sha256"] == db_sha, "缺少当前数据库的已验配水")
    registry = {f["prepared_solution_sha256"]: f for f in read(FOLDER/"native-feeds.json").values()}
    feeds, events = bound_feeds(model, registry)
    ct = model["ct_source"]
    labels = saved["ct_labels"]
    array = labels["array"]
    require(ct["sample_id"] == saved["sample_id"] and array["dtype"] == "uint8"
            and array["counts"] == ct["class_voxel_counts"] and saved["grid"] == model["grid"]["nx"],
            "目标样品、网格或 CT 标签不一致")
    ap = authoring.calculate_apertures(model, dict(container=labels["container"], roi_id=ct["roi_id"],
                                      arrays={"rock_phase_labels": array}))
    require(model.get("apertures") == ap and all(m["throat_fraction"] == ap["fractions"].get(m["label"], 0.)
            for m in model["materials"]), "请按本次 CT、网格和流向重算孔喉")
    frame = ct["coordinate_frame"]
    frame = dict(axis_order=frame["axis_order"], length_unit="m", shape_zyx=ct["native_shape_zyx"],
                 spacing=frame["spacing_m_xyz"], origin=frame["origin_m_xyz"], direction=frame["direction"],
                 evidence=frame.get("evidence", {}))
    order = [m["name"] for m in model["minerals"]]
    extra = endmember_volumes()
    chem = dict(database=model["database_id"], equilibrium_phases=order, mineral_order=order,
                phase_profile="declared", database_phase_volumes={p: extra[p] for p in order if p in extra},
                factor=frame["shape_zyx"][2]//model["grid"]["nx"], equilibrium_scaling="diagonal",
                initial_liquid_relaxation_s=.4, initial_fluid="A0", fluids=feeds, events=events,
                dissolve_only_phases=[], shared_face_transport="directed", updates_per_event=2)
    spec = material_map(model)
    cfg, review = native_materials(model, spec, chem)
    cfg.update(schema="frlbm.project_pipeline/1", layer="phase", inventory_source=key,
               classification_version=array["sha256"],
               resources=dict(archive_native_failure=True, chemistry_backend="mpi", workers=1, ranks=30),
               hydraulics=dict(absolute_pressure_Pa=model["pressure_Pa"], axis=axis, backend="petsc",
                               boundary="fixed_head_closed_sides", delta_p_Pa=1.e4, density_kg_m3=1000.,
                               viscosity_Pa_s=.001, rtol=8.e-11),
               feedback=dict(mode="class-material", diffusion_m2_s=1.e-9, dispersivity_m=1.e-6, rq_factor=1.,
                   water_storage=dict(mode="connected_compressible", bulk_modulus_Pa=2.e9, minimum_pressure_Pa=9.e6,
                   native_solution_update="targeted", newton_iteration_limit=20, permeability_exponent=3.,
                   reaction_pressure_order="after_reaction", relative_mass_tolerance=2.e-11)))
    with ZipFile(labels["container"]) as source:
        blob = source.read(array["member"])
    require(digest(blob) == array["sha256"], "CT 分区数据发生变化")
    folder = folder.resolve()
    folder.mkdir(exist_ok=False, parents=True)
    label_path = folder/"labels.uint8.raw"
    store(label_path, blob)
    spec["labels"] = dict(path=str(label_path), sha256=array["sha256"])
    geo = geometry(frame, label_path, cfg, spec)
    import numpy as np
    capacity = grid_capacity(cfg, spec, np.frombuffer(blob, np.uint8).reshape(frame["shape_zyx"]), chem["factor"])
    aliases = {k: r["native"] for k, r in review["phases"].items()}
    recipes = list(feeds.values())
    components, vectors, mw = native_coordinates(recipes, aliases, chem)
    reference = read(FOLDER/"rm-readback.json")
    approved = read(FOLDER/"registration-fluids.json")
    for name, observed in vectors.items():
        source = registry[feeds[name]["prepared_solution_sha256"]]["recipe_id"]
        expected = reference["results"][approved[source]["id"]]["component_mol_L"]
        require(not set(expected)-set(observed) and all(math.isfinite(value) and
                abs(value-expected.get(k, 0.)) <= reference["expected_reload_atol"] +
                reference["expected_reload_rtol"]*abs(expected.get(k, 0.)) for k, value in observed.items()),
                f"{name} 原生配水回读与验收值不同")
    marker = dict(sample=saved["sample_id"], specimen_sha256=fingerprint(saved),
                  darcy_m_s=boundary.get("darcy_m_s", flow/geo["area_m2"]), target_inlet_m3_s=flow,
                  source=spec, phase_review=review, **geo, **input_keys(saved))
    basis = mineral_basis.for_config(cfg)
    grid = dict(geohistory_input=marker, project=saved["project_id"], shape_zyx=geo["shape_zyx"],
                native_coordinates=frame, factor=chem["factor"], mineral_order=order,
                hydraulic=dict(axis=axis, backend="PETSc", flow_run="ct-class-darcy-reference"),
                **mineral_basis.metadata(basis, chem))
    matched = dict(common_shape_zyx=geo["shape_zyx"], component_order=components, feed="A0",
                   temperature_C=model["temperature_C"], target_inlet_m3_s=flow, ct_labels_sha256=array["sha256"])
    charges = dict(policy=charge_policy.POLICY, parent=dict(kind="fresh_a0"),
                   native_knobs=dict(zip(charge_policy.KNOB_NAMES, charge_policy.MODES["regular"], strict=True)))
    payload = dict(schema="frreact.a0-input/1", database_sha256=db_sha,
        parameters=dict(config=cfg, aliases=aliases, components=components, recipes=recipes,
                        grid=grid, matched_grid=matched, target=list(cfg["classes"]).index(spec["interface_class"]),
                        target_inlet_m3_s=flow, database=model["database_id"], charges=charges,
                        vectors={"A0": list(vectors["A0"].values())}),
        model=dict(water_molar_mass_kg=mw, ct_throat=dict(policy=ap["policy"])))
    store(folder/"database.dat", db.read_bytes())
    # Config class order must match the native target index, also for two-digit IDs.
    store(folder/"a0-input.json", json.dumps(payload, ensure_ascii=False, allow_nan=False).encode())
    return dict(input_sha256=key, template_sha256=digest((folder/"a0-input.json").read_bytes()),
                database_sha256=db_sha, class_map=spec["class_map"], stages=events, shared_capacity=capacity,
                components=components, phases=order, **input_keys(saved))


def main():
    import argparse
    import os
    from tempfile import TemporaryDirectory
    from frreact_desktop.tools.submit_geohistory import environment

    parser = argparse.ArgumentParser(description="核对 CT 实验输入并试编译原生模板")
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    path = args.input.resolve(strict=True)
    environment()
    start = Path.cwd()
    with TemporaryDirectory(prefix="frreact-ct-check-") as scratch:
        os.chdir(scratch)
        try:
            result = compile_input(path, Path(scratch)/"input")
        finally:
            os.chdir(start)
    # This digest includes the temporary absolute label path, so omit it from the preflight.
    result.pop("template_sha256")
    print(json.dumps(dict(result, status="input_checked", a0_verified=False), ensure_ascii=False))


if __name__ == "__main__":
    main()

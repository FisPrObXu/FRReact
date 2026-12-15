"""Read the frozen SEM-3 settings and registered scientific publications in place."""
from __future__ import annotations

from hashlib import sha256
import json
from frreact_core.locations import asset_path, coordinator_dir

from pathlib import Path

import numpy as np

from .accepted_fields import inherited_field_source, register_accepted_fields, verified_package
from .object_model import (
    COMPARISON_PROJECT, Artifact, Experiment, FieldSet, ModelRevision, Project, Run, Scenario,
    VariableDescriptor, sha256_file, stable_id,
)

YEAR_S = 31_557_600
FIELDS = {
    "end_porosity": ("末态孔隙率", "m³/m³", "pore"),
    "porosity_change": ("阶段孔隙率变化", "m³/m³", "pore"),
    "end_throat_fill_fraction": ("末态孔喉充填比例", "m³/m³", "pore"),
    "end_mobile_water_m3": ("末态移动水体积", "m³", "aqueous"),
    "end_water_pressure_Pa": ("末态水相绝对压力", "Pa", "hydraulics"),
    "end_axial_cell_face_equivalent_k_m2": ("末态轴向等效渗透率", "m²", "hydraulics"),
    "end_darcy_pressure_Pa": ("按末态物性重解的 Darcy 压力场", "Pa", "hydraulics"),
    "last_applied_coarse_pressure_Pa": ("最后接受步实际输运所用水力压力", "Pa", "hydraulics"),
}


def read_json(path):
    return json.loads(path.read_bytes())


def safe_member(directory, path):
    path = (directory / path).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError(f"原生历史登记的文件不存在或越出目录：{path}")
    return path


def format_fluid(fluid):
    return {key: value for key, value in fluid.items() if key != "prepared_solution_raw"}


def frozen_spec(model, campaign, queue, plans, receipt, package, index):
    config, grid = model["config"], model["grid"]
    chem, hydro = config["chemistry"], config["hydraulics"]
    laws = config["class_model"]
    initial = chem["fluids"][chem["initial_fluid"]]
    classes = []
    for label, row in config["classes"].items():
        mat = row["material"]
        targets = [name for name in laws["capacity_limited_precipitation"]
                   if label in laws["precipitation"][name]]
        classes.append(dict(
            label=label, name=mat["name"],
            initial_state={"existing_pore": "observed_void", "complete_removal": "reopened",
                           "retained_rock": "retained", "partial_removal": "partial_removal"}[mat["initial_state"]],
            porosity=row["phi"] + (1.-row["phi"])*mat["removed_fraction"],
            permeability_m2=row["K_m2"],
            throat_fraction=None,
            hydraulic_domain="可达" if mat["accessible"] else "不可达",
            solid_mineral_fractions=row["solid_volume_fractions"], interpretation=row["role"],
            restricted_precipitation_phases=targets, permeability_exponent=mat.get("permeability_exponent"),
        ))
    minerals = []
    for name, volume in grid["phase_molar_volume_cm3_mol"].items():
        active = name in chem["equilibrium_phases"]
        permission = "dissolve_only" if name in chem["dissolve_only_phases"] else (
            "equilibrium" if active else "fixed")
        minerals.append(dict(name=name, role="平衡相" if active else "有限保留库存",
                             inventory_mol=grid["phase_moles"][name], finite=True,
                             molar_volume_m3_mol=volume*1e-6, permission=permission))
    default_branch = next((branch for branch in plans if queue["cases"][branch]["state"] == "PAUSED"),
                          queue["active"] or next(iter(plans)))
    schedule = plans[default_branch]["schedule"]
    return dict(
        name="A0 冻结模型",
        authoring_mode="native-read-only",
        notes="矿物表为 CT 构模赋值库存。分支物理时间和边界见「原生执行设置」。",
        ct_source=dict(roi_id=receipt["identifiers"]["roi_id"],
                       native_shape_zyx=receipt["shape_zyx"],
                       class_voxel_counts=receipt["structure"]["class_counts"]),
        materials=classes, minerals=minerals, grid=dict(zip(("nx","ny","nz"), grid["shape_zyx"][::-1])),
        temperature_C=initial["temperature_C"], pressure_Pa=initial["absolute_pressure_Pa"],
        database_id=chem["database"], hydraulic_feedback="dynamic",
        boundary=dict(inlet="x-", outlet="x+", mode="pressure", pressure_drop_Pa=hydro["delta_p_Pa"]),
        fluid=dict(name=initial["recipe_id"], unit=initial["solution_units"],
                   composition=initial["analytical_component_totals"]),
        stages=[dict(fluid=row["fluid"], temperature_C=row["temperature_C"],
                     duration_s=row["end_s"]-row["start_s"]) for row in schedule],
        frozen_native=dict(
            model_file=str(package/"model.json"), model_sha256=index["files"]["model.json"],
            stage_table_branch=default_branch,
            reference_hydraulics=hydro, material_rules=laws,
            throat_model=index["model"]["ct_throat"],
            interface=index["model"]["interface_settings"],
            initial_water_mass_basis=grid["initial_water_mass_basis"],
            feedback=config["feedback"], resources=config["resources"],
            A0={key: campaign["a0"][key] for key in ("checkpoint","native_clock_s","external_supply")},
            fluid_recipes={name:format_fluid(fluid) for name,fluid in chem["fluids"].items()},
            branches={branch: {"state":queue["cases"][branch]["state"],
                               "accepted_years":queue["cases"][branch].get("accepted_elapsed_year"),
                               "settings":plan} for branch,plan in plans.items()},
        ),
    )


def stage_backend(stage, branch, mode):
    """Tie a published endpoint to the pinned native state and its runtime evidence."""
    marker = read_json(branch/"milestones"/f"stage-{stage['stage_number']}.json")
    manifest_path = branch/"milestones/states"/marker["checkpoint"]/"manifest.json"
    manifest = read_json(manifest_path)
    if (sha256_file(manifest_path) != marker["checkpoint_sha256"] or manifest["id"] != marker["checkpoint"]
            or manifest["clock_s"] != marker["native_clock_s"]):
        raise ValueError(f"阶段检查点身份不匹配 {manifest_path}")
    source = dict(backend=mode, checkpoint_manifest=str(manifest_path), checkpoint_sha256=marker["checkpoint_sha256"])
    if mode == "SciPy":
        freeze = branch.parents[1]/"reference-freeze"
        environment = freeze/"environment.txt"
        if environment.is_file():
            freeze_info = read_json(freeze/"freeze.json")
            if freeze_info["physical_backends"]["transport"] != mode:
                raise ValueError(f"冻结输运后端身份不一致 {freeze}")
            version, = (line.partition("==")[2] for line in environment.read_text().splitlines()
                        if line.startswith("scipy=="))
            source.update(version=f"SciPy {version}（冻结环境）", version_source=str(environment),
                          version_sha256=sha256_file(environment))
    else:
        adaptive = manifest["metadata"]["checks"]["adaptive"]
        if adaptive["effective_backend"] != mode:
            raise ValueError(f"阶段接受态没有使用 {mode} {manifest_path}")
        source.update(implementation_source_sha256=adaptive["implementation_source_sha256"],
                      transport_sha256=adaptive.get("transport_deployment_sha256"))
        source["version"] = f"PETSc · 接受配置 {(source['transport_sha256'] or '未登记')[:12]}"
        source["version_source"] = str(manifest_path)
    return source


def register_stage_link(catalog, parent_run, stage_field, checkpoint):
    """Make an existing signed stage dataset directly selectable on its parent history."""
    if not parent_run:
        return
    link = stable_id("fld", parent_run, stage_field)
    original = catalog.get_field_set(stage_field)
    meta = json.loads(original["meta_json"])
    current = catalog.get_field_set(link)
    if current and current["title"] == original["title"] and json.loads(current["meta_json"]).get("sha256") == meta["sha256"]:
        return
    meta.update(stage_source_run=original["run_id"], endpoint_checkpoint=checkpoint)
    label = original["title"]
    shape = tuple(json.loads(original["shape_json"]))
    with catalog.transaction():
        catalog.upsert_field_set(FieldSet(id=link, run_id=parent_run, name=original["name"],
            title=label, stage=label, time_s=original["time_s"], path=original["path"],
            format=original["format"], shape=shape, origin=json.loads(original["origin_json"]),
            spacing=json.loads(original["spacing_json"]), meta=meta))
        for v in catalog.variables(stage_field):
            catalog.upsert_variable(VariableDescriptor(key=v["key"], label=v["title"], unit=v["unit"],
                domain=v["domain"], dtype=v["dtype"], native=bool(v["native"]), shape=shape,
                field_set_id=link, source=v["source"]), run_id=parent_run)


def register_publication(catalog, identity, row, branch_dir, database_id, database_sha, parent_run=None):
    project_id, revision_id, sample_id, experiment_id, scenario_id, branch = identity
    note = safe_member(branch_dir, Path(row["verification"]))
    receipt = read_json(note)
    if receipt.get("schema") != "frreact.sem3-analysis/2":
        raise ValueError(f"未识别的已发布空间记录：{note}")
    if (receipt["elapsed_interval_s"] != row["elapsed_interval_s"]
            or receipt["checkpoints"] != row["native_checkpoints"]):
        raise ValueError(f"空间场与已接受时钟或检查点不匹配：{note}")
    if "original_archive" in row:
        source = receipt["observation_coordinates"]["export_manifest"].split("::", 1)[0]
        if (Path(source).resolve() != row["original_archive"]
                or receipt["plan_sha256"] != row["plan_sha256"]):
            raise ValueError(f"空间场的观测包或冻结计划不匹配：{note}")
    location = safe_member(branch_dir, note.with_name("fields.npz"))
    expected = receipt["fields_sha256"]
    elapsed = receipt["elapsed_interval_s"][-1]
    end_checkpoint = receipt["checkpoints"][-1]
    fluid = row["fluid"]
    stage_native = {}
    if feedback := receipt.get("all_phase_feedback"):
        if feedback["native_checkpoint"] != end_checkpoint:
            raise ValueError(f"阶段原生矿相与空间场的检查点不一致：{note}")
        stage_native = {name: phase["native"] for name, phase in feedback["phases"].items()}
    title = f'{branch} · {elapsed/YEAR_S:g} 年 · {fluid}'
    backend = row.get("stage_backend", {})
    if backend:
        label = "SciPy 冻结阶段" if backend["backend"] == "SciPy" else "PETSc 正式阶段"
        title = f"{label} · {title}"
    if label := row.get("history_label"):
        title += f" · {label}"
    run_id = stable_id("native", branch, end_checkpoint, expected)
    field_id = stable_id("fld", run_id, expected)
    trajectory = note.with_name("streamlines.json")
    source_files = (note, location, trajectory) if trajectory.is_file() else (note, location)
    stage_artifacts = row.get("stage_artifacts", {})
    source_files += tuple(stage_artifacts)
    signature = ":".join(f"{stat.st_size}/{stat.st_mtime_ns}/{stat.st_ctime_ns}"
                         for stat in (path.stat() for path in source_files))
    publication_cache = {"publication": 3 if stage_native else 2, "run_id": run_id}
    if backend:
        publication_cache["stage_backend"] = backend
    cache = catalog.cached_import(str(note), signature)
    if cache == publication_cache and catalog.get_field_set(field_id):
        register_stage_link(catalog, parent_run, field_id, end_checkpoint)
        return 0
    if sha256_file(location) != expected:
        raise ValueError(f"已发布空间场的指纹不符：{location}")
    if trajectory.is_file() and sha256_file(trajectory) != receipt.get("streamlines_sha256"):
        raise ValueError(f"已发布流线的指纹不符：{trajectory}")
    with np.load(location, allow_pickle=False) as fields:
        if str(fields["axis_order"]) != "ZYX":
            raise ValueError(f"未识别的空间场轴序：{location}")
        shape = tuple(int(value) for value in fields["shape_zyx"])[::-1]
        spacing = fields["spacing_xyz_m"]
        direction = fields["direction_xyz"]
        center = (fields["low_corner_xyz_m"] + direction @ (spacing*.5)).tolist()
        available = set(fields.files)
        native_views = {key: dict(member=key, unit=unit, label=label, domain=domain)
                        for key,(label,unit,domain) in FIELDS.items() if key in available}
        if "end_darcy_velocity_m_s" in available:
            native_views["end_darcy_speed_m_s"] = dict(
                member="end_darcy_velocity_m_s", magnitude=True, unit="m/s",
                label="按末态物性重解的 Darcy 速度大小", domain="hydraulics",
            )
        minerals = fields["mineral_names"].tolist()
        if stage_native and set(stage_native) != set(minerals):
            raise ValueError(f"阶段原生矿相与空间场的矿相列表不一致：{note}")
        for index, name in enumerate(minerals):
            for member, suffix, quantity in (("end_class_stock_mol","stock","末态库存"),
                                             ("class_stock_change_mol","delta","阶段变化")):
                if member in available:
                    native_views[f"mineral_{name}_{suffix}_mol"] = dict(
                        member=member, component=index, aggregate_classes=True,
                        label=f"{name} · {quantity}", unit="mol", domain="mineral")
    catalog.upsert_run(Run(
        id=run_id, name=title, title=title, project_id=project_id,
        sample_id=sample_id, model_revision_id=revision_id, scenario_id=scenario_id,
        experiment_id=experiment_id, source="imported", kind="production", status="COMPLETED",
        purpose="已接受阶段的空间发布", solver=(backend["backend"]+" · " if backend else "")+"PhreeqcRM MPI · 四场 SNIA",
        grid=str(shape[0]), database_id=database_id, database_sha256=database_sha,
        output_dir=str(note.parent), manifest_path=str(note),
        accepted_s=elapsed, parent_checkpoint=receipt["checkpoints"][0],
        meta={"publication": True, "endpoint_checkpoint": end_checkpoint, "stage_backend":backend},
        params={"verification": str(note), "fluid": fluid, "stage": row["feed"],
                "accepted_interval_s": receipt["elapsed_interval_s"], "pressure_boundary": "见原生分支计划",
                "stage_native_phases": stage_native},
    ))
    catalog.upsert_run_stage(run_id, 0, dict(
        name=fluid, fluid=fluid, temperature_C=row["feed"]["temperature_C"],
        duration_s=elapsed-receipt["elapsed_interval_s"][0], accepted_s=elapsed, checkpoint=end_checkpoint))
    catalog.upsert_field_set(FieldSet(
        id=field_id, run_id=run_id, name=location.name, title=title, path=str(location),
        format="npz", stage=fluid, time_s=elapsed, shape=shape,
        origin=center, spacing=spacing.tolist(),
        meta={"axis_order":"ZYX", "direction":direction.tolist(), "npz_views":native_views, "sha256":expected},
    ))
    for key, var in native_views.items():
        catalog.upsert_variable(VariableDescriptor(
            key=key, label=var["label"], unit=var["unit"], domain=var["domain"], dtype="float64",
            shape=shape, field_set_id=field_id, native=not ("component" in var or "magnitude" in var),
            source=f'{location}::{var["member"]}',
        ), run_id=run_id)
    from .. import paths

    artifacts = {file: file.name for file in (note, note.with_name("streamlines.png"), trajectory,
                                               note.with_name("low-x-comparison.png"))}
    for file, title in (artifacts | stage_artifacts).items():
        if file.is_file():
            catalog.upsert_artifact(Artifact(
                id=stable_id("art", run_id, file.name), run_id=run_id, name=file.name,
                title=title, path=str(file), role="publication", size_bytes=file.stat().st_size,
            ))
    if trajectory.is_file():
        try:
            vtp = write_streamlines_vtp(trajectory,
                    paths.VAR_DIR / "cache" / "streamlines" / run_id)
        except (OSError, ValueError):
            vtp = None
        if vtp is not None:
            catalog.upsert_artifact(Artifact(
                id=stable_id("art", run_id, "streamlines.vtp"), run_id=run_id,
                name="streamlines.vtp", title="末态同种子瞬时流线（由发布 JSON 派生）",
                path=str(vtp), role="derived", size_bytes=vtp.stat().st_size))
    register_stage_link(catalog, parent_run, field_id, end_checkpoint)
    catalog.store_import(str(note), signature, "native-publication", publication_cache)
    return 1


def all_phase_stage_artifacts(root, sample, branch, stage):
    """Expose paired, hydraulic and phase-constraint results for the native stage."""
    note = stage["verification"]
    native_ids = stage["native_checkpoints"]
    artifacts = {}
    hydraulic = note.with_name("hydraulic-attribution.json")
    if hydraulic.is_file():
        package = read_json(hydraulic)
        source = package["source"]
        if (package["schema"] != "frreact.all-phase-stage-hydraulics/1"
                or package["interval_s"] != stage["elapsed_interval_s"]
                or source["checkpoints"] != native_ids or asset_path(source["receipt"]) != note
                or sha256_file(note) != source["receipt_sha256"]):
            raise ValueError(f"水力分析与原生阶段不匹配：{hydraulic}")
        artifacts[hydraulic] = "固定流量孔体与孔喉压差归因"
    constraints = note.with_name("phase-constraints.json")
    if constraints.is_file():
        package = read_json(constraints)
        source = package["source"]
        receipt = read_json(note)
        if (package["schema"] != "frreact.verified-stage-phase-constraints/1"
                or package["elapsed_interval_s"] != stage["elapsed_interval_s"]
                or source["sample"] != sample or source["branch"] != branch
                or source["stage"] != stage["stage_number"] or source["checkpoints"] != native_ids
                or asset_path(source["receipt"]) != note or sha256_file(note) != source["receipt_sha256"]
                or sha256_file(safe_member(root, asset_path(source["cold_readback"]))) != source["cold_readback_sha256"]
                or package["fields_sha256"] != receipt["fields_sha256"]
                or set(package["phases"]) != set(receipt["mineral_names"])):
            raise ValueError(f"矿相约束分析与原生阶段不匹配：{constraints}")
        artifacts[constraints] = "全矿相饱和、空间权限与容量约束"
    flow = branch.split("-")[0]
    comparisons = root/"comparisons"
    year = note.parent.name
    for kind, directory, members, title in (
            ("order", comparisons/sample/flow/year, "source_by_first_feed", "同样品两种流体顺序对照"),
            ("sample", comparisons/branch/year, "samples", "双样品同顺序对照")):
        path = directory/f"paired-{kind}s.json"
        if not path.is_file():
            continue
        comparison = read_json(path)
        sources = list(comparison[members].values())
        if (comparison["schema"] != f"frreact.all-phase-{kind}-pair/2" or len(sources) != 2
                or comparison["time_interval_s"] != stage["elapsed_interval_s"]
                or not any(asset_path(s["receipt"]) == note and s["checkpoints"] == native_ids for s in sources)):
            raise ValueError(f"配对结果与原生阶段不匹配：{path}")
        for source in sources:
            for key in ("receipt", "cold_readback"):
                if sha256_file(safe_member(root, asset_path(source[key]))) != source[f"{key}_sha256"]:
                    raise ValueError(f"配对源凭证指纹不匹配：{path}")
        artifacts[path] = f"{title}数据"
        if figure := comparison.get("inventory_figure"):
            pdf = path.with_suffix(".pdf")
            if asset_path(figure["path"]) != pdf or sha256_file(pdf) != figure["sha256"]:
                raise ValueError(f"配对图件指纹不匹配：{pdf}")
            artifacts[pdf] = f"{title}矿相库存图"
    return artifacts


def write_streamlines_vtp(source, cache_dir):
    """Convert the published streamline JSON into a VTK PolyData file.

    SEM-3 stores seeded trajectories as one flat ``points_roi_xyz_m`` array plus
    offsets; VTK needs connectivity/offsets.  The derived file is cached by the
    source content hash and the production publication is left untouched.
    """
    import hashlib

    data = read_json(source)
    end = data.get("end") or data.get("start")
    if not end:
        return None
    points = end.get("points_roi_xyz_m") or []
    offsets = end.get("offsets") or []
    if not points or len(offsets) < 2:
        return None
    nested = isinstance(points[0], (list, tuple))
    point_count = len(points) if nested else len(points) // 3
    if (nested and len(points[0]) != 3) or (not nested and len(points) % 3):
        return None
    if int(offsets[-1]) != point_count:
        return None
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    source_digest = "polydata/2:" + hashlib.sha256(source.read_bytes()).hexdigest()
    target = cache_dir / "streamlines.vtp"
    stamp = cache_dir / "source.sha256"
    if target.is_file() and stamp.is_file() and stamp.read_text().strip() == source_digest:
        return target
    connectivity = " ".join(str(i) for i in range(point_count))
    offset_text = " ".join(str(int(value)) for value in offsets[1:])
    if nested:
        coords = "\n".join(f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g}" for p in points)
    else:
        coords = "\n".join(
            f"{points[i]:.17g} {points[i+1]:.17g} {points[i+2]:.17g}"
            for i in range(0, len(points), 3))
    target.write_text(
        '<?xml version="1.0"?>\n'
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n<PolyData>\n'
        f'<Piece NumberOfPoints="{point_count}" NumberOfVerts="0"'
        f' NumberOfLines="{len(offsets)-1}" NumberOfStrips="0" NumberOfPolys="0">\n'
        '<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">\n'
        + coords + '\n</DataArray></Points>\n'
        '<Lines><DataArray type="Int32" Name="connectivity" format="ascii">\n'
        + connectivity + '\n</DataArray>\n'
        '<DataArray type="Int32" Name="offsets" format="ascii">\n'
        + offset_text + '\n</DataArray></Lines>\n</Piece>\n</PolyData>\n</VTKFile>\n',
        encoding="utf-8")
    stamp.write_text(source_digest + "\n", encoding="utf-8")
    return target


def committed_stage_rows(runtime, campaign, case, plan):
    """Use the frozen plan, accepted native markers and committed spatial receipts."""
    branch = (runtime / case["id"]).resolve()
    if not branch.is_relative_to(runtime.resolve()):
        raise ValueError(f"分支路径越出运行目录：{branch}")
    root_clock = campaign["a0"]["native_clock_s"]
    previous = campaign["a0"]["checkpoint"]
    for stage, (window, feed) in enumerate(zip(plan["schedule"], case["fluids"], strict=True), 1):
        marker_file = branch / "milestones" / f"stage-{stage}.json"
        if not marker_file.is_file():
            break
        marker = read_json(marker_file)
        end = window["end_s"]
        if (marker["stage"] != stage or marker["fluid"] != window["fluid"]
                or marker["native_clock_s"] != end or marker["elapsed_s"] != end - root_clock):
            raise ValueError(f"阶段标记与已冻结计划不一致：{marker_file}")
        note = branch / "spatial" / f"year-{(end-root_clock)/YEAR_S:g}" / "verification.json"
        if note.is_file():
            yield dict(fluid=window["fluid"], feed=feed, verification=note,
                       stage_number=stage,
                       elapsed_interval_s=[window["start_s"]-root_clock, end-root_clock],
                       native_checkpoints=[previous, marker["checkpoint"]])
        previous = marker["checkpoint"]


def branch_progress(branch, campaign, running):
    progress_path = branch/"progress.json"
    progress = read_json(progress_path) if progress_path.is_file() else {}
    head = branch/"checkpoints/HEAD.json"
    if head.is_file():
        # HEAD is atomically replaced before the progress file is updated.
        entries = read_json(head)
        ref = entries[0]
        payload = safe_member(head.parent, Path(ref["id"])/"manifest.json").read_bytes()
        manifest = json.loads(payload)
        if manifest["id"]!=ref["id"] or sha256(payload).hexdigest()!=ref["sha256"]:
            raise ValueError(f"恢复点与 HEAD 指纹不符：{head}")
        clock = manifest["clock_s"]
    elif campaign:
        a0 = campaign["a0"]
        head = asset_path(a0["package"]).parent/"checkpoints/HEAD.json"
        ref, = (item for item in read_json(head) if item["id"]==a0["checkpoint"])
        if ref["sha256"]!=a0["checkpoint_sha256"]:
            raise ValueError(f"A0 恢复点与登记指纹不符：{head}")
        clock = a0["clock_s"]
    else:
        return progress
    if not (running and progress.get("state")=="attempting" and progress.get("accepted_clock_s")==clock):
        progress.pop("attempted_end_s",None)
    return dict(progress,accepted_clock_s=clock,recovery_head=ref,recovery_file=str(head))


def register_petsc_validations(catalog, registration, revision, sample_id):
    from frreact_core.petsc_study import STUDY, validation_cases
    project_id = registration['id']
    experiment = stable_id('exp',project_id,revision,'petsc-migration')
    rows = [r for r in validation_cases() if r['sample'] == registration['name']]
    if rows:
        catalog.upsert_project(Project(id=COMPARISON_PROJECT, name='solver-comparisons', title='求解器对比项目',
            kind='comparison', store_path=str(STUDY/'qualification'),
            description='PETSc 迁移验证与 SciPy 同条件对照。各计算保留其原始样品、模型版本和独立接受态。'))
    for row in rows:
        folder = Path(row['folder'])
        plan = read_json(folder/'adaptive-plan.json')
        package = verified_package(plan)
        name = row['case']
        try:
            inherited=inherited_field_source(STUDY,row)
        except (OSError,ValueError,KeyError) as error:
            inherited=None
            row['inherited_field_issue']=str(error)
        if inherited:
            row['inherited_field_source']=inherited
        scenario = stable_id('scn',experiment,name)
        identity = stable_id('run',experiment,name)
        label = 'SciPy 对照' if row['requested_backend']=='SciPy' else 'PETSc 迁移验证'
        catalog.upsert_experiment(Experiment(id=experiment,project_id=COMPARISON_PROJECT,name='petsc-migration',
            title='PETSc 后端迁移验证',campaign_path=str(STUDY/'qualification')))
        catalog.upsert_scenario(Scenario(id=scenario,experiment_id=experiment,branch=name,name=name,title=name))
        catalog.upsert_run(Run(id=identity,name=name,title=f'{label} · {name}',project_id=COMPARISON_PROJECT,
            purpose=f"{registration['name']} · {label}", database_id=package['database_id'],database_sha256=package['database_sha256'],
            sample_id=sample_id,model_revision_id=revision,scenario_id=scenario,experiment_id=experiment,
            kind='diagnostic',status=row['status'],solver=f"{label} · PhreeqcRM · {row['mpi_ranks']} ranks",
            grid='25',output_dir=row['folder'],manifest_path=row['source'],parent_checkpoint=row['a0'],
            accepted_s=row['accepted_clock_s'],error=row['error'],source='imported',
            params={'live':row,'a0':row['a0'],'mpi_ranks':row['mpi_ranks']},
            meta={'campaign_role':row['campaign_role'],'effective_backend':row['effective_backend'],
                  'source_sample':registration['name'],'database_package':str(package['path'])}))
        register_accepted_fields(catalog, identity, plan, package, folder/'checkpoints',
            row['recovery_head'], row['accepted_clock_s'], inherited=inherited)


def register_petsc_production(catalog,registration,revision,sample_id):
    from frreact_core.petsc_study import STUDY, accepted_interval_source, production_snapshot
    snapshot=production_snapshot()
    if snapshot is None:return
    sample,project=registration['name'],registration['id']
    experiment=stable_id('exp',project,revision,'petsc-all-phase-150y')
    catalog.upsert_experiment(Experiment(id=experiment,project_id=project,name='petsc-all-phase-150y',
        title='PETSc 正式生产 · 全矿相 150 年',campaign_path=str(STUDY/sample)))
    for row in snapshot['jobs']:
        owner,branch=row['id'].split('/')
        if owner!=sample:continue
        scenario=stable_id('scn',experiment,branch)
        run=stable_id('run',experiment,branch)
        plan=read_json(Path(row['plan']))
        package=verified_package(plan)
        catalog.upsert_scenario(Scenario(id=scenario,experiment_id=experiment,branch=branch,name=branch,
            title=' → '.join(s['fluid'] for s in plan['schedule']),spec=plan))
        catalog.upsert_run(Run(id=run,name=branch,title=f'PETSc 正式 · {branch}',project_id=project,sample_id=sample_id,
            model_revision_id=revision,experiment_id=experiment,scenario_id=scenario,kind='production',
            purpose=f'{sample} · PETSc 正式生产', database_id=package['database_id'],database_sha256=package['database_sha256'],
            source='imported',status=row['state'],solver='PETSc · PhreeqcRM MPI · 30 ranks',grid='25',
            output_dir=str(STUDY/row['id']),manifest_path=row['plan'],parent_checkpoint=row['a0'],
            accepted_s=row['accepted_clock_s'],error=row['error'],params={'live':row,'physical_plan':plan},
            meta={'campaign_role':'petsc_production','effective_backend':row['effective_backend'],
                  'source_sample':sample,'database_package':str(package['path'])}))
        register_accepted_fields(catalog, run, plan, package, STUDY/row['id']/'checkpoints',
                                 row['recovery_head'], row['accepted_clock_s'])
        archive_issues = []
        for source in sorted((STUDY/'comparisons'/'sources').glob(f"*/{row['id']}/source.json")):
            try:
                window, registered_plan = accepted_interval_source(source)
                elapsed = window['interval_s'][1]
                if registered_plan!=Path(row['plan']) or float(source.parents[2].name)!=elapsed:
                    raise ValueError('归档时钟或分支与本运行不匹配')
                if elapsed <= row['accepted_clock_s']:
                    ref = dict(id=window['endpoint'],sha256=window['endpoint_manifest_sha256'])
                    register_accepted_fields(catalog,run,plan,package,source.parent/'states',ref,elapsed,
                        archive_source=dict(receipt=str(source),sha256=sha256_file(source)))
            except (OSError, ValueError, KeyError, TypeError) as error:
                archive_issues.append(dict(source=str(source),error=str(error)))
        if archive_issues:
            row['archive_issues']=archive_issues
            catalog.execute('UPDATE runs SET params_json=? WHERE id=?',
                            (json.dumps(dict(live=row,physical_plan=plan)),run))
        for i,stage in enumerate(plan['schedule'],1):
            marker=next((e for e in row['endpoints'] if e['stage']==i),{})
            catalog.upsert_run_stage(run,i-1,stage|dict(checkpoint=marker.get('checkpoint',''),accepted_s=marker.get('elapsed_s')))
        campaign=read_json(STUDY/sample/'campaign.json')
        case=next(c for c in campaign['cases'] if c['id']==branch)
        cold={e['stage'] for e in row['endpoints']}
        for result in committed_stage_rows(STUDY/sample,campaign,case,plan):
            i=result['stage_number']
            if i in cold and str(result['verification']) in row['publications']:
                result['stage_backend']=stage_backend(result,STUDY/row['id'],'PETSc')
                result['stage_artifacts']=all_phase_stage_artifacts(STUDY,sample,branch,result)
                identity=project,revision,sample_id,experiment,scenario,branch
                register_publication(catalog,identity,result,STUDY/row['id'],package['database_id'],package['database_sha256'],run)


def register_petsc_transport_replays(catalog, registration, revision, sample_id):
    """Register spatial transport-only reports without advancing a coupled clock."""
    from frreact_core.petsc_study import STUDY
    from .fields import inspect_field_set

    sample = registration['name']
    experiment = stable_id('exp', revision, 'petsc-transport-replay')
    for path in sorted((STUDY/'implementation').glob('*/comparison.json')):
        report = read_json(path)
        source = report.get('spatial') or {}
        if source.get('role') != 'transport_only' or source['sample'] != sample:
            continue
        receipt_sha = sha256_file(path)
        label = 'PETSc 输运重放'
        catalog.upsert_experiment(Experiment(id=experiment,project_id=COMPARISON_PROJECT,
            name='petsc-transport-replay',title=label,campaign_path=str(path.parent)))
        for record in source['fields']:
            ranks = record['mpi_ranks']
            bounds = report['interval_s']
            field = safe_member(path.parent,path.parent/record['path'])
            if sha256_file(field)!=record['sha256'] or record['time_s']!=bounds[1]:
                raise ValueError('输运重放空间场与收据不符')
            title = f"{label} · {sample} · {ranks} ranks · 第 {bounds[1]/86400:g} 天"
            info = inspect_field_set(field,time_s=bounds[1])
            if set(info.keys)!=set(record['variables']) or tuple(info.shape)!=tuple(record['shape_xyz']):
                raise ValueError('输运重放空间场的变量或网格不符')
            identity = stable_id('run',experiment,path.parent.name,str(ranks))
            field_id = stable_id('fld',identity,record['sha256'])
            with catalog.transaction():
                catalog.upsert_run(Run(id=identity,project_id=COMPARISON_PROJECT,sample_id=sample_id,
                    model_revision_id=revision,experiment_id=experiment,name=f'{path.parent.name}-{ranks}',
                    title=title,kind='diagnostic',status='COMPLETED',purpose=f"{sample} · 仅输运",
                    solver=f"PETSc / SuperLU_DIST · 5×{ranks//5} ranks",grid='25',source='imported',
                    database_id=source['database_id'],database_sha256=source['database_sha256'],
                    output_dir=str(path.parent),manifest_path=str(path),parent_checkpoint=source['parent'],
                    params={'interval_s':bounds},meta={'campaign_role':'transport_only_replay',
                        'source_sample':sample,'effective_backend':'PETSc','database_provenance':'archived_parent'}))
                catalog.upsert_field_set(FieldSet(id=field_id,run_id=identity,name='mobile-water',title=title,
                    path=str(field),format='npz',time_s=bounds[1],shape=info.shape,spacing=info.spacing,origin=info.origin,
                    stage='输运末态',meta={'sha256':record['sha256'],'package_sha256':source['package_sha256'],
                        'transport_parent':source['parent'],'receipt_sha256':receipt_sha,
                        'database_sha256':source['database_sha256']}))
                for key in record['variables']:
                    catalog.upsert_variable(VariableDescriptor(key=key,label=key,unit='mol/L',domain='aqueous',
                        shape=info.shape,field_set_id=field_id,source=f'{field}::{key}'),run_id=identity)


def register_all_phase_study(catalog, registration):
    """Sync authoritative plan and progress records without restarting any job."""
    root = asset_path(registration["storage"]["all_phase_study"]).resolve()
    if not (root/"study.json").is_file():
        return 0
    study = read_json(root/"study.json")
    if study["schema"] != "frreact.full-equilibrium-study/1":
        raise ValueError("无法识别全矿相实验矩阵")
    sample, project_id = registration["name"], registration["id"]
    revision = study["samples"][sample]["revision"]
    sample_id = catalog.scalar(
        "SELECT m.sample_id FROM model_revisions r JOIN models m ON m.id=r.model_id"
        " WHERE r.id=? AND m.project_id=?", (revision, project_id))
    if not sample_id:
        raise ValueError("全矿相实验矩阵与当前样品模型不匹配")
    register_petsc_validations(catalog,registration,revision,sample_id)
    register_petsc_transport_replays(catalog,registration,revision,sample_id)
    register_petsc_production(catalog,registration,revision,sample_id)
    from .completion_runs import register_windows
    register_windows(catalog,sample,revision,sample_id)
    workspace = root/sample
    queue = read_json(coordinator_dir(root)/"queue.json")
    plan_ready = (workspace/"campaign.json").is_file()
    campaign = read_json(workspace/"campaign.json") if plan_ready else None
    experiment_id = stable_id("exp", project_id, revision, "all-phase-150y")
    catalog.upsert_experiment(Experiment(
        id=experiment_id, project_id=project_id, name="all-phase-150y",
        title="全矿相 · 150 年连续供液", campaign_path=str(workspace),
        spec={"phases": study["phases"], "minimum_s": study["minimum_s"], "maximum_s": study["maximum_s"]},
    ))
    registered = 0
    states = {"WAIT_A0":"QUEUED", "CHECKING_SWITCHES":"QUEUED", "QUEUED":"QUEUED", "RUNNING":"RUNNING",
              "DIAGNOSTIC_FAILED":"FAILED", "FAILED":"FAILED", "COMPLETED":"COMPLETED", "FROZEN":"PAUSED"}
    attempts = sorted(workspace.glob("A0-attempt-*/progress.json"))
    initialization = read_json(attempts[-1]) if attempts else {"state":"input-ready"}
    native_phases = {}
    if campaign:
        proof = read_json(asset_path(campaign["a0"]["package"]).parent/"native-phase-audit.json")
        if proof["checkpoint"] != campaign["a0"]["checkpoint"] or set(proof["phases"]) != set(study["phases"]):
            raise ValueError("实际原生相权限与当前 A0 或实验矿相不匹配")
        native_phases = proof["phases"]
    for row in study["cases"]:
        if row["sample"] != sample:
            continue
        key, branch = row["id"], row["branch"]
        branch_dir = workspace/branch
        state = queue["cases"][key]
        status = states[state["state"]]
        if state["state"] == "WAIT_A0" and initialization["state"] == "failed":
            status = "FAILED"
        live = branch_progress(branch_dir,campaign,queue["active"]==key and status=="RUNNING")
        scenario_id = stable_id("scn", experiment_id, branch)
        title = " → ".join(s["fluid"] for s in row["stages"])
        catalog.upsert_scenario(Scenario(id=scenario_id, experiment_id=experiment_id,
            branch=branch, name=branch, title=title, spec=row))
        run_id = stable_id("run", experiment_id, branch)
        package = None
        if campaign:
            case = next(case for case in campaign["cases"] if case["id"] == branch)
            plan = read_json(safe_member(branch_dir, asset_path(case["plan"])))
            package = verified_package(plan)
        reference = queue.get("role") == "scipy_reference"
        label = f"SciPy 冻结参考 · {branch}" if reference else branch
        catalog.upsert_run(Run(id=run_id, name=branch, title=f"{label} · {title}",
            purpose=f"{sample} · 冻结科研参考" if reference else f"{sample} · 全矿相历史",
            database_id=package["database_id"] if package else "",
            database_sha256=package["database_sha256"] if package else "",
            project_id=project_id, sample_id=sample_id, model_revision_id=revision,
            scenario_id=scenario_id, experiment_id=experiment_id,
            kind="production", status=status, solver=("SciPy 参考 · PhreeqcRM MPI" if queue.get("role")=="scipy_reference"
                                                     else "PhreeqcRM MPI · 四场 SNIA"),
            grid="25", output_dir=str(branch_dir), manifest_path=str(root/"study.json"),
            parent_checkpoint=state.get("a0", ""), accepted_s=live.get("accepted_clock_s",0.),
            error=state.get("error", initialization.get("error","") if state["state"]=="WAIT_A0" else ""),
            params={"queue_state":state["state"], "a0": initialization, "live":live,
                    "physical_plan":row,"phases":study["phases"], "native_phases":native_phases},
            meta={"all_phase_study":True, "campaign_role":queue.get("role","production"),
                  "source_sample":sample, "database_package":str(package["path"]) if package else ""},
        ))
        for seq, stage in enumerate(row["stages"]):
            registered_stage = dict(stage, name=stage["fluid"])
            endpoint = branch_dir/"milestones"/f"stage-{seq+1}.json"
            if endpoint.is_file():
                marker = read_json(endpoint)
                if (marker["stage"] != seq+1 or marker["fluid"] != stage["fluid"]
                        or marker["elapsed_s"] != stage["end_s"] or marker["native_clock_s"] != stage["end_s"]):
                    raise ValueError(f"阶段端点与正式计划不匹配：{endpoint}")
                registered_stage.update(accepted_s=marker["elapsed_s"], checkpoint=marker["checkpoint"])
            catalog.upsert_run_stage(run_id, seq, registered_stage)
        if campaign:
            register_accepted_fields(catalog, run_id, plan, package, Path(live["recovery_file"]).parent,
                                     live["recovery_head"], live["accepted_clock_s"])
            for stage in committed_stage_rows(workspace, campaign, case, plan):
                cold = branch_dir/"milestones"/f"stage-{stage['stage_number']}-reopened-native.json"
                if not cold.is_file():
                    continue
                proof = read_json(cold)
                if (proof["checkpoint"] != stage["native_checkpoints"][-1]
                        or proof["clock_s"] != stage["elapsed_interval_s"][-1]
                        or proof["communicator_size"] != study["MPI_ranks"]
                        or proof["identical_rank_files"] != 2*study["MPI_ranks"]):
                    raise ValueError(f"原生阶段冷读回与正式端点不匹配：{cold}")
                if reference:
                    stage["stage_backend"] = stage_backend(stage,branch_dir,"SciPy")
                stage["stage_artifacts"] = all_phase_stage_artifacts(root, sample, branch, stage)
                identity = project_id, revision, sample_id, experiment_id, scenario_id, branch
                registered += register_publication(catalog, identity, stage, branch_dir, package["database_id"],
                    package["database_sha256"],run_id)
    return registered


def register_desktop_history(catalog, registration):
    """Attach published native results to an explicitly registered desktop model.

    The editable current model may use a later CT segmentation. Follow the
    campaign's registered revision and its original observation instead.
    """
    storage = registration["storage"]
    revision_id = storage["history_revision"]
    project_id = registration["id"]
    label = storage.get("history_label", "原 CT 分组")
    if catalog.get_project(project_id) is None:
        return 0
    revisions = catalog.query(
        "SELECT r.spec_json, m.sample_id FROM model_revisions r JOIN models m ON m.id=r.model_id"
        " WHERE r.id=? AND m.project_id=?", (revision_id, project_id))
    if len(revisions) != 1:
        raise ValueError(f"无法读回历史模型版本 {revision_id}")
    revision = revisions[0]
    spec = json.loads(revision["spec_json"])
    ct = spec["ct_source"]
    original = Path(storage["a_original"]).resolve()
    samples = catalog.query("SELECT source_path FROM samples WHERE id=? AND project_id=?",
                            (ct["sample_id"], project_id))
    if (revision["sample_id"] != ct["sample_id"] or len(samples) != 1
            or Path(samples[0]["source_path"]).resolve() != original):
        raise ValueError(f"历史模型 {revision_id} 与原始 CT 观测不匹配")

    runtime = Path(storage["runtime"]).resolve()
    campaign_path = safe_member(runtime, Path(storage["campaign"]))
    campaign = read_json(campaign_path)
    index_path = safe_member(runtime, Path("A0/package/package.json"))
    index = read_json(index_path)
    a0 = campaign["a0"]
    if (sha256_file(index_path) != a0["package_sha256"]
            or index["model"]["ct_mask_sha256"] != ct["label_file_sha256"]):
        raise ValueError(f"冻结 A0 与历史模型 {revision_id} 的分类身份不一致")
    experiment_id = stable_id("exp", project_id, a0["checkpoint"])
    count = 0
    with catalog.transaction():
        if not catalog.scalar("SELECT 1 FROM experiments WHERE id=?", (experiment_id,)):
            catalog.upsert_experiment(Experiment(
                id=experiment_id, project_id=project_id, name="150 年连续供液",
                title=f"{label} · 150 年流体历史", campaign_path=str(runtime),
                spec=campaign["time_limits"],
            ))
        for case in campaign["cases"]:
            branch = case["id"]
            branch_dir = (runtime/branch).resolve()
            if not branch_dir.is_relative_to(runtime):
                raise ValueError(f"分支路径越出运行目录：{branch_dir}")
            if not (branch_dir/"milestones/stage-1.json").is_file():
                continue
            plan_path = safe_member(branch_dir, Path("adaptive-plan.json"))
            plan = read_json(plan_path)
            if (plan["parent"] != dict(checkpoint=a0["checkpoint"], checkpoint_sha256=a0["checkpoint_sha256"],
                                       clock_s=a0["native_clock_s"])
                    or asset_path(plan["package"]).resolve() != index_path.parent):
                raise ValueError(f"分支 {branch} 与冻结 A0 不匹配")
            scenario_id = stable_id("scn", experiment_id, branch)
            if not catalog.scalar("SELECT 1 FROM scenarios WHERE id=?", (scenario_id,)):
                catalog.upsert_scenario(Scenario(
                    id=scenario_id, experiment_id=experiment_id, branch=branch, name=branch,
                    title=" → ".join(row["fluid"] for row in plan["schedule"]), spec=plan,
                ))
            identity = project_id, revision_id, ct["sample_id"], experiment_id, scenario_id, branch
            plan_sha = sha256_file(plan_path)
            for row in committed_stage_rows(runtime, campaign, case, plan):
                if row["feed"]["recipe_id"] != row["fluid"]:
                    raise ValueError(f"分支 {branch} 的阶段流体与冻结配方不匹配")
                stage = row | dict(original_archive=original, plan_sha256=plan_sha, history_label=label)
                count += register_publication(catalog, identity, stage, branch_dir,
                                              spec["database_id"], index["model"]["database_sha256"])
    return count


def register_sem3(catalog, project_dir, sample, revision, receipt, registration=None):
    # The host-only importer for one archived specimen is outside portable QA.
    return False

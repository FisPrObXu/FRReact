"""Structure-package (CT export) inspection and import.

The upstream CT workbench exports a documented ``structure_data_package`` zip:
raw voxel arrays in ZYX order, a (very large) geometry.vti, plus metadata that
declares shape, dtype, spacing, origin, per-array unit/evidence and SHA-256.

The desktop imports that package **without copying the 510 MB bundle**: the
catalog records the package, a diagnostic run and a raw-array field set; arrays
are extracted to the desktop cache only when a view/analysis first reads them.
Physical coordinates come from the package metadata; 300^3 CT and 25^3 chemistry
remain separate native grids linked by coordinates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .catalog import Catalog
from .ct_archive import read_ct_archive
from .object_model import (
    Artifact, FieldSet, Model, Run, RunStatus, Sample, VariableDescriptor,
    stable_id, utc_now,
)
from .project_service import ProjectService, research_model_spec

ARRAY_LABELS: dict[str, tuple[str, str, str]] = {
    "roi_gray": ("CT 灰度（ROI 原生）", "CT 强度单位", "pore"),
    "envelope": ("ROI 包络", "-", "pore"),
    "roi_mask": ("ROI 掩膜", "-", "pore"),
    "rock_phase_labels": ("岩石相标签（候选）", "-", "pore"),
    "pore_candidate": ("孔隙候选（算法）", "-", "pore"),
    "hydraulic_domain_labels": ("水力结构域标签", "-", "hydraulics"),
    "hydraulic_domain_provenance": ("水力标签来源", "-", "hydraulics"),
}


def import_ct_package(catalog: Catalog, project_id: str, package_path: str | Path,
                      title: str = "", *, progress=None, cancelled=None,
                      registered_revision_id: str = "", expected_sha256: str = "") -> tuple[str, str]:
    """Validate and register a structural observation, leaving the source untouched."""
    project = catalog.get_project(project_id)
    if not project:
        raise KeyError(f"项目不存在：{project_id}")
    project_service = ProjectService(catalog)
    synthetic = project["kind"] in ("synthetic", "sandbox")
    root = Path(project["store_path"]).resolve()
    if not synthetic and (project["kind"] != "research"
                          or not root.is_relative_to(project_service.projects_dir.resolve())):
        raise ValueError("请先创建独立桌面科研项目，再导入 A 端包")
    registered_sample = None
    if registered_revision_id:
        rows = catalog.query(
            "SELECT s.* FROM model_revisions r JOIN models m ON m.id=r.model_id"
            " JOIN samples s ON s.id=m.sample_id WHERE r.id=? AND s.project_id=?",
            (registered_revision_id, project_id))
        if not rows or not expected_sha256:
            raise ValueError("登记样品、模型版本或原始 CT 指纹缺失")
        registered_sample = rows[0]
    info = read_ct_archive(Path(package_path), progress=progress, cancelled=cancelled)
    if expected_sha256 and info.digest != expected_sha256:
        raise ValueError("CT 结构包与项目登记的原始指纹不一致")
    package = info.path
    receipt = info.receipt()
    identity = info.manifest.get("identity", {}) | info.metadata.get("identity", {})
    sample_name = identity.get("project_name") or identity.get("sample_id") or package.stem
    roi_id = identity.get("roi_id", "")
    roi_name = info.roi.get("name") or roi_id
    shape_xyz = info.shape_zyx[::-1]
    run_id = stable_id("run", project_id, info.digest, roi_id)
    field_set_id = stable_id("fld", run_id, "ct")
    sample = Sample(
        id=stable_id("smp", project_id, info.digest, roi_id), project_id=project_id,
        name=sample_name, title=f"{sample_name} · {roi_name or 'CT'}",
        source_path=str(package), shape_xyz=shape_xyz, spacing_m=info.spacing,
        origin_m=info.origin,
        meta={"package": str(package), "package_kind": "structure_data_package",
              "roi_id": roi_id, "roi_name": roi_name,
              "a_side_identity": identity, "structure_import": receipt},
    )
    if registered_sample is not None:
        sample.id = registered_sample["id"]
        sample.name = registered_sample["name"]
        sample.title = registered_sample["title"]
    model_id = stable_id("mdl", sample.id)
    with catalog.transaction():
        existing = catalog.get_run(run_id)
        if (existing and catalog.get_field_set(field_set_id)
                and (not registered_revision_id or existing["model_revision_id"] == registered_revision_id)):
            return run_id, field_set_id
        if registered_sample is None:
            catalog.upsert_sample(sample)
        if registered_revision_id:
            revision_id = registered_revision_id
        elif synthetic:
            revision = project_service.latest_revision(project_id)
            revision_id = revision["id"] if revision else ""
        else:
            catalog.upsert_model(Model(id=model_id, project_id=project_id, sample_id=sample.id,
                                       name=sample_name, title=f"{sample_name} · 岩石模型",
                                       kind="reactive-transport"))
            spec = research_model_spec(f"{project['title'] or project['name']} · 结构基线")
            spec["ct_source"] = {
                "sample_id": sample.id, "field_set_id": field_set_id,
                "archive_sha256": info.digest, "roi_id": roi_id,
                "native_shape_zyx": list(info.shape_zyx), "coordinate_frame": receipt["coordinate_frame"],
                "class_voxel_counts": info.arrays.get("rock_phase_labels", {}).get("counts", {}),
                "structure_status": receipt["status"],
            }
            revision_id = project_service.create_revision(
                project_id, model_id, spec, note="A 端结构基线 · 物性待赋值").id

        run = Run(id=run_id, project_id=project_id, sample_id=sample.id,
                  model_revision_id=revision_id, name=roi_name or package.stem,
                  title=title or f"CT 结构包 · {sample_name}", kind="diagnostic",
                  status=RunStatus.COMPLETED.value, purpose="A 端结构观测导入",
                  solver="CT structure package", software_version="FRReact Desktop",
                  grid="×".join(map(str,shape_xyz)), output_dir=str(package.parent),
                  source="imported" if registered_revision_id else "desktop",
                  params={"package":str(package), "structure_import":receipt},
                  meta={"imported_ct_package":True, "test_only":synthetic})
        catalog.upsert_run(run)
        arrays_meta = {key:{f:spec[f] for f in ("member", "dtype", "shape_zyx", "axis_order",
                                               "sha256", "bytes") if f in spec}
                       | {"unit":spec.get("unit",""), "counts":spec.get("counts",{})}
                       for key,spec in info.arrays.items()}
        field_set = FieldSet(
            id=field_set_id, run_id=run_id, name=package.stem,
            title=f"{sample_name} · CT 原始数组", path=f"{package}::CT结构包", format="raw", stage="CT",
            shape=shape_xyz, origin=info.origin, spacing=info.spacing,
            meta={"container":str(package), "arrays":arrays_meta, "structure_import":receipt,
                  "axis_order":"ZYX", "direction":info.direction, "roi":roi_name, "roi_id":roi_id,
                  "spacing_evidence":info.coordinate_evidence["spacing_evidence"],
                  "origin_evidence":info.coordinate_evidence["origin_evidence"]})
        catalog.upsert_field_set(field_set)
        for key, spec in info.arrays.items():
            label, unit, domain = ARRAY_LABELS.get(key, (key, spec.get("unit") or "", "other"))
            observation = info.evidence.get("layers", {}).get(key, {})
            descriptor = VariableDescriptor(
                key=key, label=label, unit=str(spec.get("unit") or unit), domain=domain,
                dtype=spec["dtype"], shape=shape_xyz, ncomp=1, native=True, comparable=False,
                field_set_id=field_set_id, source=f"{package}::{spec['member']}",
                description=observation.get("note","CT 结构数组，需核对适用物理属性"))
            catalog.upsert_variable(descriptor, run_id=run_id)
        catalog.upsert_artifact(Artifact(id=stable_id("art", run_id, info.digest), run_id=run_id,
            name=package.name, title="A 端 CT 结构包", path=str(package), kind="structure-package",
            sha256=info.digest, size_bytes=info.size_bytes, role="source", meta=receipt))
        catalog.audit("import_ct_package", "run", run_id, receipt)
    return run_id, field_set_id

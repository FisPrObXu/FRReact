"""Cross-project model-parameter copying with explicit safety classes.

Three classes are kept strictly apart (see the round instruction):

* ``direct``    – strategy/thermodynamic/numerical parameters that may be copied
  once the target project passes compatibility checks;
* ``mapping``   – class-bound parameters (names, porosity/permeability, mineral
  recipes, hydraulic domains, precipitation targets).  They are never copied by
  class number: the caller must supply an explicit source→target mapping, and
  unconfirmed labels are reported, not assigned;
* ``recompute`` – quantities tied to the target sample geometry/inventory
  (per-voxel mineral stock, pore volume, throat capacity, interface area, native
  identity).  Only rules may be copied; values are kept from the target or left
  for the target's own build step;
* ``blocked``   – sample identity/geometry (CT ROI, grid, frozen native package)
  that must never cross projects.

The module never mutates the source revision, never touches native solver data,
and creates the target copy as a *new draft revision* through
``ProjectService.create_revision`` (which also writes the on-disk revision file).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

from .catalog import Catalog
from .authoring import with_mpi
from .chemistry import check_transfer
from .object_model import Model, scientific_hash, utc_now
from .project_service import ProjectService, stable_id

TAB_LABELS = {
    "materials": "CT 与材料类别",
    "minerals": "岩石与矿物",
    "fluids": "流体与温度历史",
    "grid": "网格与边界",
    "reservoir": "储层、热力学与反馈",
    "native": "原生执行设置",
    "mpi": "MPI 进程与组分分组",
}

DIRECT = "direct"
MAPPING = "mapping"
RECOMPUTE = "recompute"
BLOCKED = "blocked"

CLASS_LABELS = {
    DIRECT: "可直接复制",
    MAPPING: "需要类别映射/用户确认",
    RECOMPUTE: "必须按目标样品重新计算",
    BLOCKED: "不兼容且禁止复制",
}

# Material-row fields and their safety class.  All require class mapping.
MATERIAL_FIELDS = (
    ("name", MAPPING),
    ("initial_state", MAPPING),
    ("porosity", MAPPING),
    ("permeability_m2", MAPPING),
    ("throat_fraction", MAPPING),
    ("hydraulic_domain", MAPPING),
    ("flow_enabled", MAPPING),
    ("phase_rules", MAPPING),
    ("solid_mineral_fractions", MAPPING),
    ("restricted_precipitation_phases", MAPPING),
    ("permeability_exponent", MAPPING),
)

# Direct strategy fields for the editable part of a spec.
DIRECT_FIELDS = (
    ("mpi", "mpi"),
    ("fluid", "fluids"),
    ("stages", "fluids"),
    ("temperature_C", "fluids"),
    ("pressure_Pa", "fluids"),
    ("database_id", "reservoir"),
    ("hydraulic_feedback", "reservoir"),
    ("boundary", "grid"),
)

BLOCKED_FIELDS = {
    "ct_source": ("materials", "样品 ROI/原生形状/类别体素计数必须来自目标样品"),
    "grid": ("grid", "网格尺寸与样品几何绑定，必须使用目标样品网格"),
    "frozen_native": ("native", "冻结原生包是样品身份的一部分，禁止跨项目复制"),
}

MINERAL_FIELDS = ("role", "finite", "molar_volume_m3_mol", "permission")
RECOMPUTE_MINERAL_FIELDS = ("inventory_mol",)


@dataclass
class FieldItem:
    tab: str
    path: str
    label: str
    classification: str
    source: Any = None
    target: Any = None
    note: str = ""


@dataclass
class CompatibilityReport:
    source_project: str
    source_revision: str
    target_project: str
    items: list[FieldItem] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    target_spec_present: bool = False

    def add(self, item: FieldItem) -> None:
        self.items.append(item)

    def finish(self) -> "CompatibilityReport":
        counts = {key: 0 for key in (DIRECT, MAPPING, RECOMPUTE, BLOCKED)}
        for item in self.items:
            counts[item.classification] = counts.get(item.classification, 0) + 1
        self.class_counts = counts
        return self

    @property
    def blocking(self) -> list[FieldItem]:
        return [item for item in self.items if item.classification == BLOCKED]

    @property
    def needs_mapping(self) -> list[FieldItem]:
        return [item for item in self.items if item.classification == MAPPING]


def _spec_title(revision: dict[str, Any]) -> str:
    return f"{revision.get('name', '')} · {revision.get('title', '')}".strip(" ·")


def classify(source_spec: dict[str, Any], target_spec: dict[str, Any], *,
             source_project: str = "", source_revision: str = "",
             target_project: str = "") -> CompatibilityReport:
    report = CompatibilityReport(source_project, source_revision, target_project,
                                 target_spec_present=bool(target_spec))
    for key, (tab, reason) in BLOCKED_FIELDS.items():
        report.add(FieldItem(tab, key, key, BLOCKED,
                             json.dumps(source_spec.get(key), ensure_ascii=False)
                             [:400] if source_spec.get(key) is not None else None,
                             None, reason))
    for path, tab in DIRECT_FIELDS:
        if path not in source_spec:
            continue
        report.add(FieldItem(tab, path, path, DIRECT,
                             copy.deepcopy(source_spec.get(path)),
                             copy.deepcopy(target_spec.get(path))))
    source_materials = {str(row.get("label")): row for row in source_spec.get("materials") or []}
    target_materials = {str(row.get("label")): row for row in target_spec.get("materials") or []}
    for label, row in source_materials.items():
        for field_name, _ in MATERIAL_FIELDS:
            source_value = row.get(field_name)
            note = "类别含义与目标样品绑定，需显式映射到目标类别后再复制"
            if source_value is None:
                note = ("源模型该值为空（冻结原生模型使用 CT 派生孔喉/空间模型），"
                        "不会覆盖目标值，需在目标项目中确认或重新计算")
            report.add(FieldItem(
                "materials", f"materials[{label}].{field_name}",
                f"类别 {label} · {field_name}", MAPPING,
                copy.deepcopy(source_value),
                copy.deepcopy((target_materials.get(label) or {}).get(field_name)),
                note))
    target_minerals = {str(row.get("name")): row
                       for row in target_spec.get("minerals") or []}
    for row in source_spec.get("minerals") or []:
        name = str(row.get("name"))
        for field_name in MINERAL_FIELDS:
            if field_name in row:
                report.add(FieldItem(
                    "minerals", f"minerals[{name}].{field_name}", f"{name} · {field_name}",
                    DIRECT, copy.deepcopy(row.get(field_name)),
                    copy.deepcopy((target_minerals.get(name) or {}).get(field_name))))
        for field_name in RECOMPUTE_MINERAL_FIELDS:
            report.add(FieldItem(
                "minerals", f"minerals[{name}].{field_name}", f"{name} · 初始库存",
                RECOMPUTE, None,
                copy.deepcopy((target_minerals.get(name) or {}).get(field_name)),
                "逐格/总量库存必须按目标样品的几何、孔隙率与矿物组合重新计算，不复制源数值"))
    # Native execution settings only copy when the spec exposes an explicit,
    # non-identity block; frozen native identity is already blocked above.
    if isinstance(source_spec.get("execution"), dict):
        report.add(FieldItem("native", "execution", "原生执行设置", DIRECT,
                             copy.deepcopy(source_spec["execution"]),
                             copy.deepcopy(target_spec.get("execution"))))
    else:
        report.add(FieldItem("native", "frozen_native.execution", "原生执行设置", BLOCKED,
                             None, None,
                             "该模型的原生执行设置由冻结原生包定义，不能跨项目复制；"
                             "请在目标项目生成自己的 A0/执行设置"))
    return report.finish()


@dataclass
class CopyPlan:
    tabs: list[str]
    direct: dict[str, Any] = field(default_factory=dict)
    material_updates: dict[str, dict[str, Any]] = field(default_factory=dict)
    mineral_updates: dict[str, dict[str, Any]] = field(default_factory=dict)
    mapping: dict[str, str] = field(default_factory=dict)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    recompute: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)

    def isEmpty(self) -> bool:
        return not (self.direct or self.material_updates or self.mineral_updates)


def build_plan(source_spec: dict[str, Any], target_spec: dict[str, Any], tabs: list[str],
               *, material_mapping: dict[str, str] | None = None,
               include_mineral_inventory_rules: bool = True) -> CopyPlan:
    """Build a copy plan; raise ValueError when a selected tab needs mapping."""
    selected = [tab for tab in tabs if tab in TAB_LABELS]
    check_transfer(source_spec, target_spec, selected, ("grid", "mpi"))
    if not selected:
        raise ValueError("至少选择一个模型标签页")
    plan = CopyPlan(tabs=selected)
    report = classify(source_spec, target_spec)
    mapping = {str(src): str(dst) for src, dst in (material_mapping or {}).items() if str(dst)}
    target_materials = {str(row.get("label")) for row in target_spec.get("materials") or []}
    for src, dst in mapping.items():
        if dst not in target_materials:
            raise ValueError(f"类别映射目标 {dst} 在目标模型中不存在")
    source_materials = {str(row.get("label")): row for row in source_spec.get("materials") or []}
    for item in report.items:
        if item.tab not in selected or item.classification == BLOCKED:
            if item.classification == BLOCKED:
                plan.blocked.append(item.path)
            continue
        if item.classification == DIRECT:
            plan.direct[item.path] = copy.deepcopy(item.source)
        elif item.classification == RECOMPUTE:
            plan.recompute.append(item.path)
        elif item.classification == MAPPING:
            if not item.path.startswith("materials["):
                continue
            label = item.path.split("[", 1)[1].split("]", 1)[0]
            if label not in mapping:
                continue  # unconfirmed class: reported through plan.skipped/mapping UI
            dst = mapping[label]
            field_name = item.path.rsplit(".", 1)[-1]
            source_row = source_materials.get(label) or {}
            source_value = source_row.get(field_name)
            if source_value is None:
                plan.skipped.append({"tab": "materials", "label": label,
                                     "field": field_name,
                                     "reason": "源值为空，保留目标值（需目标项目填写）"})
                continue
            plan.material_updates.setdefault(dst, {})[field_name] = copy.deepcopy(source_value)
    for label in source_materials:
        if label not in mapping:
            plan.skipped.append({"tab": "materials", "label": label,
                                 "reason": "类别未映射（未静默按编号复制）"})
    if "materials" in selected and not plan.material_updates and source_materials:
        raise ValueError("所选「CT 与材料类别」需要显式类别映射；请先在图例中确认源类别→目标类别")
    source_minerals = {str(row.get("name")): row for row in source_spec.get("minerals") or []}
    target_minerals = {str(row.get("name")) for row in target_spec.get("minerals") or []}
    if "minerals" in selected:
        for name, row in source_minerals.items():
            if name not in target_minerals:
                plan.skipped.append({"tab": "minerals", "mineral": name,
                                     "reason": "目标模型无此矿物相；未自动新增，请先确认矿物组合"})
                continue
            updates = {field: copy.deepcopy(row.get(field))
                       for field in MINERAL_FIELDS if field in row}
            if updates:
                plan.mineral_updates[name] = updates
    if plan.isEmpty():
        raise ValueError("所选标签页没有可直接复制的内容（可能全部被禁止、需要重新计算或目标缺少对应对象）")
    return plan


def apply_plan(source_spec: dict[str, Any], target_spec: dict[str, Any],
               plan: CopyPlan) -> dict[str, Any]:
    """Return a new target spec with the plan applied (target spec untouched)."""
    check_transfer(source_spec, target_spec, plan.tabs, ("grid", "mpi"))
    result = copy.deepcopy(target_spec)
    for path, value in plan.direct.items():
        result[path] = copy.deepcopy(value)
    by_label = {str(row.get("label")): row for row in result.get("materials") or []}
    for dst_label, updates in plan.material_updates.items():
        row = by_label.get(dst_label)
        if row is None:
            raise ValueError(f"目标类别 {dst_label} 不存在，无法应用映射")
        row.update(copy.deepcopy(updates))
        row.setdefault("label", dst_label)
    for name, updates in plan.mineral_updates.items():
        row = next((r for r in result.get("minerals") or []
                    if str(r.get("name")) == name), None)
        if row is None:
            continue
        row.update(copy.deepcopy(updates))
    return result


def diff_specs(before: dict[str, Any], after: dict[str, Any], *,
               limit: int = 400) -> list[dict[str, Any]]:
    """Flat, human-readable difference rows for preview."""
    rows: list[dict[str, Any]] = []
    keys = sorted(set(before) | set(after))
    for key in keys:
        old, new = before.get(key), after.get(key)
        if old == new:
            continue
        rows.append({"path": key, "before": _short(old), "after": _short(new)})
        if len(rows) >= limit:
            break
    for old_row, new_row in zip(before.get("materials") or [], after.get("materials") or []):
        if old_row == new_row or not isinstance(old_row, dict) or not isinstance(new_row, dict):
            continue
        for field_name in sorted(set(old_row) | set(new_row)):
            if old_row.get(field_name) != new_row.get(field_name):
                rows.append({
                    "path": f"materials[{new_row.get('label')}].{field_name}",
                    "before": _short(old_row.get(field_name)),
                    "after": _short(new_row.get(field_name)),
                })
    for old_row, new_row in zip(before.get("minerals") or [], after.get("minerals") or []):
        if old_row == new_row or not isinstance(old_row, dict) or not isinstance(new_row, dict):
            continue
        for field_name in sorted(set(old_row) | set(new_row)):
            if old_row.get(field_name) != new_row.get(field_name):
                rows.append({
                    "path": f"minerals[{new_row.get('name')}].{field_name}",
                    "before": _short(old_row.get(field_name)),
                    "after": _short(new_row.get(field_name)),
                })
    return rows


def evaluate(source_spec: dict[str, Any], target_spec: dict[str, Any], tabs: list[str],
             *, material_mapping: dict[str, str] | None = None
             ) -> dict[str, Any]:
    """Classification + plan + preview in one call (used by the wizard)."""
    report = classify(source_spec, target_spec)
    plan = build_plan(source_spec, target_spec, tabs, material_mapping=material_mapping)
    new_spec = apply_plan(source_spec, target_spec, plan)
    return {
        "report": report,
        "plan": plan,
        "new_spec": new_spec,
        "diff": diff_specs(target_spec, new_spec),
    }


def copy_revision(catalog: Catalog, source_revision_id: str, target_project_id: str,
                  tabs: list[str], *, material_mapping: dict[str, str] | None = None,
                  note: str = "", user_confirm: str = "") -> dict[str, Any]:
    """Create a new draft revision in the target project from a source revision.

    Returns provenance (also stored in the revision's ``meta_json``) and the new
    revision id.  Raises ValueError for missing projects/models or when the
    selected tabs require an explicit class mapping.
    """
    service = ProjectService(catalog)
    source_revision = next((row for row in _all_revisions(catalog)
                            if row["id"] == source_revision_id), None)
    if not source_revision:
        raise KeyError(f"来源模型版本不存在：{source_revision_id}")
    project = catalog.get_project(target_project_id)
    if not project:
        raise KeyError(f"目标项目不存在：{target_project_id}")
    source_spec = with_mpi(catalog, source_revision_id, json.loads(source_revision.get("spec_json") or "{}"))
    target_model_id = _target_model_id(catalog, target_project_id)
    target_spec: dict[str, Any] = {}
    latest = catalog.query(
        "SELECT spec_json FROM model_revisions WHERE model_id=?"
        " ORDER BY revision DESC LIMIT 1", (target_model_id,))
    if latest:
        target_spec = json.loads(latest[0]["spec_json"] or "{}")
    report = classify(source_spec, target_spec)
    plan = build_plan(source_spec, target_spec, tabs, material_mapping=material_mapping)
    new_spec = apply_plan(source_spec, target_spec, plan)
    title = note or (f"跨项目复制自 {source_revision.get('name', '')}"
                     f"（{source_revision.get('title', '')[:60]}）")
    revision = service.create_revision(target_project_id, target_model_id, new_spec,
                                      note=title)
    provenance = {
        "schema": "frreact.model-copy-provenance/1",
        "source_project": source_revision.get("project_id") or _project_of_model(
            catalog, source_revision.get("model_id", "")),
        "source_model": source_revision.get("model_id", ""),
        "source_revision": source_revision_id,
        "source_revision_name": source_revision.get("name", ""),
        "target_project": target_project_id,
        "target_model": target_model_id,
        "target_revision": revision.id,
        "tabs": plan.tabs,
        "copied_fields": sorted(plan.direct),
        "material_mapping": plan.mapping or material_mapping or {},
        "recomputed": plan.recompute,
        "blocked": plan.blocked,
        "skipped": plan.skipped,
        "user_confirm": user_confirm,
        "created": utc_now(),
    }
    _merge_revision_meta(catalog, revision.id, {"model_copy": provenance})
    plan.mapping = dict(material_mapping or {})
    provenance["material_mapping"] = plan.mapping
    _merge_revision_meta(catalog, revision.id, {"model_copy": provenance})
    return {"revision": revision, "provenance": provenance, "new_spec": new_spec,
            "report": report, "plan": plan,
            "diff": diff_specs(target_spec, new_spec)}


def list_copy_sources(catalog: Catalog) -> list[dict[str, Any]]:
    """All revisions of all projects, newest first, with project identity."""
    rows = catalog.query(
        "SELECT rv.id, rv.model_id, rv.name, rv.title, rv.revision, rv.spec_json,"
        " rv.created, m.project_id, p.name AS project_name, p.title AS project_title"
        " FROM model_revisions rv JOIN models m ON m.id=rv.model_id"
        " JOIN projects p ON p.id=m.project_id ORDER BY rv.revision DESC, rv.created DESC")
    result = []
    for row in rows:
        item = dict(row)
        item["spec"] = with_mpi(catalog, item["id"], json.loads(item.pop("spec_json") or "{}"))
        result.append(item)
    return result


def target_snapshot(catalog: Catalog, project_id: str) -> dict[str, Any]:
    """Latest target spec + model id for a project (blank editable spec if none)."""
    from .project_service import research_model_spec

    model_id = _target_model_id(catalog, project_id)
    rows = catalog.query(
        "SELECT id, name, spec_json FROM model_revisions WHERE model_id=?"
        " ORDER BY revision DESC LIMIT 1", (model_id,))
    if rows:
        return {"model_id": model_id, "revision_id": rows[0]["id"],
                "revision_name": rows[0]["name"],
                "spec": json.loads(rows[0]["spec_json"] or "{}")}
    return {"model_id": model_id, "revision_id": "", "revision_name": "",
            "spec": research_model_spec()}


def revision_references(catalog: Catalog, revision_id: str) -> dict[str, int]:
    """Count objects that reference a model revision (delete safety)."""
    runs = catalog.query("SELECT COUNT(*) c FROM runs WHERE model_revision_id=?", (revision_id,))
    experiments = 0
    for row in catalog.query("SELECT spec_json FROM experiments"):
        try:
            spec = json.loads(row["spec_json"] or "{}")
        except (TypeError, ValueError):
            continue
        if revision_id in json.dumps(spec, ensure_ascii=False):
            experiments += 1
    revisions = catalog.query(
        "SELECT COUNT(*) c FROM model_revisions WHERE id=?", (revision_id,))
    return {"runs": int(runs[0]["c"]), "experiments": experiments,
            "exists": int(revisions[0]["c"])}


def delete_unreferenced_revision(catalog: Catalog, revision_id: str) -> dict[str, Any]:
    """Delete a draft revision only when nothing references it.

    Returns ``{"deleted": bool, "references": {...}, "reason": str}``.  Frozen or
    referenced revisions are never removed; callers should offer archiving
    instead.
    """
    references = revision_references(catalog, revision_id)
    if not references["exists"]:
        return {"deleted": False, "references": references, "reason": "版本不存在"}
    blocking = {key: value for key, value in references.items()
                if key != "exists" and value}
    if blocking:
        return {"deleted": False, "references": references,
                "reason": "该模型版本仍被引用：" + "、".join(
                    f"{key} {value}" for key, value in blocking.items())}
    row = catalog.query(
        "SELECT rv.name, rv.model_id, m.project_id FROM model_revisions rv"
        " JOIN models m ON m.id=rv.model_id WHERE rv.id=?", (revision_id,))
    if not row:
        return {"deleted": False, "references": references, "reason": "版本不存在"}
    name = row[0]["name"]
    model_id = row[0]["model_id"]
    project_id = row[0]["project_id"]
    project = catalog.get_project(project_id)
    disk_removed = None
    if project:
        candidate = Path(project["store_path"]) / "revisions" / model_id / f"{name}.json"
        if candidate.is_file():
            try:
                candidate.unlink()
                disk_removed = str(candidate)
            except OSError:
                pass
    catalog.execute("DELETE FROM model_revisions WHERE id=?", (revision_id,))
    catalog.audit("delete_model_revision", "model_revision", revision_id,
                  {"name": name, "references": references})
    return {"deleted": True, "references": references, "reason": "未引用草案已删除",
            "disk_removed": disk_removed}


def _all_revisions(catalog: Catalog) -> list[dict[str, Any]]:
    return [dict(row) for row in catalog.query(
        "SELECT rv.*, m.project_id AS project_id FROM model_revisions rv"
        " JOIN models m ON m.id=rv.model_id ORDER BY rv.revision DESC")]


def _project_of_model(catalog: Catalog, model_id: str) -> str:
    rows = catalog.query("SELECT project_id FROM models WHERE id=?", (model_id,))
    return str(rows[0]["project_id"]) if rows else ""


def _target_model_id(catalog: Catalog, project_id: str) -> str:
    rows = catalog.query("SELECT id FROM models WHERE project_id=? ORDER BY rowid LIMIT 1",
                         (project_id,))
    if rows:
        return str(rows[0]["id"])
    model_id = stable_id("mdl", project_id)
    catalog.upsert_model(Model(id=model_id, project_id=project_id, name="model",
                               title="反应输运模型", kind="reactive-transport"))
    return model_id


def _merge_revision_meta(catalog: Catalog, revision_id: str, payload: dict[str, Any]) -> None:
    rows = catalog.query("SELECT meta_json FROM model_revisions WHERE id=?", (revision_id,))
    current = {}
    if rows:
        try:
            current = json.loads(rows[0]["meta_json"] or "{}")
        except (TypeError, ValueError):
            current = {}
    current.update(payload)
    catalog.execute("UPDATE model_revisions SET meta_json=? WHERE id=?",
                    (json.dumps(current, ensure_ascii=False), revision_id))


def _short(value: Any, limit: int = 200) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"


# --------------------------------------------------------------- templates
TEMPLATE_KINDS: dict[str, dict[str, Any]] = {
    "model": {"label": "完整模型模板", "keys": None},
    "model-minerals": {"label": "矿物配置模板", "keys": ("minerals",)},
    "model-fluids": {"label": "流体配方模板", "keys": ("fluid",)},
    "model-thermo": {"label": "温压历史模板", "keys": ("temperature_C", "pressure_Pa", "stages")},
    "model-grid": {"label": "网格及边界模板", "keys": ("boundary",)},
    "model-reservoir": {"label": "双水域及孔渗反馈模板",
                        "keys": ("database_id", "hydraulic_feedback")},
    "model-execution": {"label": "原生执行模板",
                        "keys": ("execution", "authoring_mode")},
}


def template_payload(spec: dict[str, Any], kind: str) -> dict[str, Any]:
    """Filter a model spec down to the selected template category."""
    if kind not in TEMPLATE_KINDS:
        raise ValueError(f"未知模板类型：{kind}")
    keys = TEMPLATE_KINDS[kind]["keys"]
    if keys is None:
        return copy.deepcopy(spec)
    payload = {key: copy.deepcopy(spec[key]) for key in keys if key in spec}
    if spec.get("gem_system"):
        payload["_gem_system_sha256"] = spec["gem_system"]["sha256"]
    if "chemistry_engine" in spec:
        payload["_chemistry_engine"] = spec["chemistry_engine"]
    payload["_template_kind"] = kind
    payload["_sample_dependent"] = ["ct_source", "grid", "frozen_native",
                                    "minerals[].inventory_mol", "materials 类别参数"]
    return payload


def apply_template_payload(spec: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Apply a template payload; sample identity keys are never taken from it."""
    payload = copy.deepcopy(payload)
    marker = dict(payload)
    if "_chemistry_engine" in payload:
        marker["chemistry_engine"] = payload["_chemistry_engine"]
    if "_gem_system_sha256" in payload:
        marker["gem_system"] = {"sha256": payload["_gem_system_sha256"]}
    check_transfer(marker, spec, [k for k in payload if not k.startswith("_")], ("boundary",))
    from .authoring import detach
    detach(payload)
    result = copy.deepcopy(spec)
    for key in ("ct_source", "grid", "frozen_native", "materials"):
        payload.pop(key, None)
    for key, value in payload.items():
        if key.startswith("_"):
            continue
        result[key] = copy.deepcopy(value)
    if isinstance(payload.get("minerals"), list):
        # keep the target's recomputed inventory for matching minerals; a template
        # only supplies phase definitions/permissions, never another sample's stock
        target_inventory = {str(row.get("name")): row.get("inventory_mol")
                            for row in spec.get("minerals") or []}
        merged = []
        for row in result.get("minerals") or []:
            name = str(row.get("name"))
            if name in target_inventory:
                row["inventory_mol"] = target_inventory[name]
            merged.append(row)
        result["minerals"] = merged
    result["_template_notes"] = payload.get("_template_notes", "")
    return result


def duplicate_revision_as_model(catalog: Catalog, revision_id: str,
                                name: str = "", target_project_id: str = ""
                                ) -> dict[str, Any]:
    """Copy one revision's spec into a NEW model object (same or target project)."""
    rows = catalog.query(
        "SELECT rv.*, m.project_id AS project_id, m.name AS model_name,"
        " m.title AS model_title FROM model_revisions rv"
        " JOIN models m ON m.id=rv.model_id WHERE rv.id=?", (revision_id,))
    if not rows:
        raise KeyError(f"模型版本不存在：{revision_id}")
    row = dict(rows[0])
    project_id = str(target_project_id or row["project_id"])
    if not catalog.get_project(project_id):
        raise KeyError(f"目标项目不存在：{project_id}")
    model_id = stable_id("mdl", project_id, name or row["name"], utc_now())
    model_name = name.strip() or f"{row['model_name']}-副本"
    catalog.upsert_model(Model(id=model_id, project_id=project_id, name=model_name,
                               title=f"{row['model_title'] or '模型'} · 副本",
                               kind="reactive-transport"))
    spec = with_mpi(catalog, revision_id, json.loads(row.get("spec_json") or "{}"))
    spec["name"] = f"{spec.get('name') or model_name}（副本）"
    service = ProjectService(catalog)
    revision = service.create_revision(project_id, model_id, spec,
                                      note=f"复制自 {row['name']}（{row['title'][:60]}）")
    provenance = {
        "schema": "frreact.model-copy-provenance/1",
        "kind": "duplicate-model",
        "source_project": str(row["project_id"]),
        "source_model": row["model_id"],
        "source_revision": revision_id,
        "source_revision_name": row["name"],
        "target_project": project_id,
        "target_model": model_id,
        "target_revision": revision.id,
        "tabs": [key for key in TAB_LABELS],
        "created": utc_now(),
    }
    merge_revision_meta(catalog, revision.id, {"model_copy": provenance})
    return {"model_id": model_id, "revision": revision, "provenance": provenance}


def merge_revision_meta(catalog: Catalog, revision_id: str,
                        payload: dict[str, Any]) -> None:
    _merge_revision_meta(catalog, revision_id, payload)


def revision_conflict(catalog: Catalog, revision_id: str,
                      loaded_content_hash: str) -> dict[str, Any]:
    """Detect whether a newer version was saved after the editor loaded one."""
    rows = catalog.query(
        "SELECT latest.id AS latest_id, latest.name AS latest_name,"
        " latest.content_hash AS latest_hash FROM model_revisions latest"
        " WHERE latest.model_id=(SELECT model_id FROM model_revisions WHERE id=?)"
        " ORDER BY latest.revision DESC LIMIT 1", (revision_id,))
    if not rows:
        return {"conflict": False, "reason": "版本不存在"}
    latest = dict(rows[0])
    conflict = (str(latest["latest_id"]) != str(revision_id)
                and str(latest["latest_hash"] or "") != str(loaded_content_hash or ""))
    return {"conflict": conflict, "latest_id": latest["latest_id"],
            "latest_name": latest["latest_name"], "latest_hash": latest["latest_hash"]}


def overwrite_revision(catalog: Catalog, revision_id: str, spec: dict[str, Any],
                       note: str = "") -> dict[str, Any]:
    """Overwrite an unreferenced draft revision in place.

    Frozen or referenced revisions are never overwritten: the caller must use
    "save as new version" instead.  Both the catalog row and the on-disk revision
    file / model.json are updated consistently.
    """
    references = revision_references(catalog, revision_id)
    if not references["exists"]:
        raise KeyError(f"模型版本不存在：{revision_id}")
    blocking = {key: value for key, value in references.items()
                if key != "exists" and value}
    if blocking:
        raise ValueError(
            "该模型版本已被引用，不能覆盖（" + "、".join(
                f"{key} {value}" for key, value in blocking.items())
            + "）；请使用“另存为新版本”")
    row = catalog.query(
        "SELECT rv.name, rv.revision, rv.model_id, m.project_id, rv.title"
        " FROM model_revisions rv JOIN models m ON m.id=rv.model_id"
        " WHERE rv.id=?", (revision_id,))
    if not row:
        raise KeyError(f"模型版本不存在：{revision_id}")
    row = dict(row[0])
    content_hash = scientific_hash(spec)
    title = note or row.get("title") or "模型编辑保存"
    catalog.execute(
        "UPDATE model_revisions SET spec_json=?, content_hash=?, note=?, title=?, updated=?"
        " WHERE id=?", (json.dumps(spec, ensure_ascii=False), content_hash, note, title,
                        utc_now(), revision_id))
    project = catalog.get_project(str(row["project_id"]))
    disk_path = ""
    if project:
        root = Path(project["store_path"])
        directory = root / "revisions" / str(row["model_id"])
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{row['name']}.json"
        payload = {"id": revision_id, "model_id": row["model_id"],
                   "revision": row["revision"], "content_hash": content_hash,
                   "note": note, "created": utc_now(), "spec": spec}
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        disk_path = str(target)
        latest = catalog.query(
            "SELECT id FROM model_revisions WHERE model_id=?"
            " ORDER BY revision DESC LIMIT 1", (row["model_id"],))
        if latest and latest[0]["id"] == revision_id:
            (root / "model.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    catalog.audit("overwrite_model_revision", "model_revision", revision_id,
                  {"name": row["name"], "content_hash": content_hash, "note": note})
    return {"revision_id": revision_id, "content_hash": content_hash,
            "disk_path": disk_path, "note": note}

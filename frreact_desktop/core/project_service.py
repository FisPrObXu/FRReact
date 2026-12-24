"""Desktop project lifecycle: create, revise, export, import.

A desktop project is a directory owned by the desktop application::

    projects/<slug>/
        project.json           # human-readable project manifest
        model.json             # latest model specification (mirror of revision)
        revisions/r0001.json   # immutable model revisions
        runs/<run_id>/         # desktop runs (synthetic or submitted)
        exports/               # exported project bundles

Scientific results remain in their native run directories; the catalog only
indexes them.  This keeps projects portable and auditable.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from .catalog import Catalog
from .object_model import (
    FieldSet, Model, ModelRevision, Project, Run, RunStatus, Sample,
    scientific_hash, slugify, stable_id, utc_now,
)
from .variables import ATOMIC_WEIGHT

DEFAULT_MINERALS = [
    {"name": "Quartz", "role": "reactive", "inventory_mol": 120.0, "finite": True},
    {"name": "Calcite", "role": "reactive", "inventory_mol": 45.0, "finite": True},
    {"name": "Muscovite", "role": "reactive", "inventory_mol": 30.0, "finite": True},
    {"name": "Albite", "role": "reactive", "inventory_mol": 80.0, "finite": True},
    {"name": "Pyrite", "role": "reactive", "inventory_mol": 12.0, "finite": True},
]

DEFAULT_STAGES = [
    {"fluid": "A", "temperature_C": 280.0, "duration_s": 3.15576e9,
     "duration_label": "0–100 yr", "transport_steps": 17},
    {"fluid": "MIX2", "temperature_C": 265.0, "duration_s": 3.15576e9,
     "duration_label": "100–200 yr", "transport_steps": 17},
    {"fluid": "B", "temperature_C": 300.0, "duration_s": 3.15576e9,
     "duration_label": "200–300 yr", "transport_steps": 17},
]


def empty_model_spec(name: str = "未命名模型") -> dict[str, Any]:
    """Preserved demonstration inputs for the synthetic sandbox."""
    return {
        "schema": "frreact.model-spec/1",
        "name": name,
        "kind": "reactive-transport",
        "rock": {
            "primary_minerals": ["Quartz", "Calcite", "Muscovite", "Albite"],
            "secondary_minerals": ["Kaolinite", "Dolomite"],
            "inert_minerals": ["Quartz"],
            "reactive_minerals": ["Calcite", "Muscovite", "Albite", "Pyrite"],
        },
        "minerals": [dict(item) for item in DEFAULT_MINERALS],
        "porosity": 0.12,
        "permeability_m2": 1.0e-16,
        "pore_volume_m3": 7.78e-9,
        "fluid": {
            "name": "A",
            "composition": {"Na": 0.42, "K": 0.07, "Ca": 0.01, "Mg": 0.002,
                            "Cl": 0.55, "Si": 0.004, "Sr": 1.2e-4, "C": 0.02},
            "unit": "mol/kgw",
        },
        "temperature_C": 280.0,
        "pressure_Pa": 19.0e6,
        "gas": {"enabled": True, "components": ["CO2", "H2O"],
                "partial_pressure_Pa": {"CO2": 1.0e5}},
        "kinetics": {"mode": "local-equilibrium", "rate_law": "none"},
        "hydraulic_feedback": "dynamic",
        "grid": {"nx": 25, "ny": 25, "nz": 25},
        "boundary": {"inlet": "x-", "outlet": "x+", "mode": "discharge",
                     "inlet_flow_m3_s": 2.8e-16},
        "stages": [dict(stage) for stage in DEFAULT_STAGES],
        "database_id": "",
        "notes": "",
    }


def research_model_spec(name: str = "未命名模型") -> dict[str, Any]:
    """Leave the scientific inputs unassigned for a new research model."""
    return {
        "schema": "frreact.model-spec/1",
        "name": name,
        "kind": "reactive-transport",
        "rock": {},
        "authoring_mode": "ct-conditioned",
        "materials": [],
        "minerals": [],
        "porosity": None,
        "permeability_m2": None,
        "pore_volume_m3": None,
        "fluid": {"composition": {}, "unit": "mol/kgw"},
        "temperature_C": None,
        "pressure_Pa": None,
        "gas": {},
        "kinetics": {},
        "hydraulic_feedback": "",
        "grid": {},
        "boundary": {},
        "stages": [],
        "database_id": "",
        "notes": "",
    }


class ProjectService:
    def __init__(self, catalog: Catalog):
        from .. import paths

        self.catalog = catalog
        self.projects_dir = paths.PROJECTS_DIR
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ create
    def create_project(self, name: str, title: str = "", kind: str = "research",
                       description: str = "", sample: Sample | None = None) -> Project:
        slug = slugify(name)
        root = self.projects_dir / slug
        if root.exists():
            raise FileExistsError(f"项目目录已存在：{root}")
        (root / "revisions").mkdir(parents=True)
        (root / "runs").mkdir()
        (root / "exports").mkdir()
        project = Project(id=stable_id("prj", slug), name=slug, title=title or name,
                          kind=kind, store_path=str(root), description=description,
                          meta={"schema": "frreact.desktop-project/1"})
        (root / "project.json").write_text(
            json.dumps(project.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self.catalog.upsert_project(project)
        if sample:
            sample.project_id = project.id
            self.catalog.upsert_sample(sample)
        self.catalog.audit("create_project", "project", project.id, {"name": slug, "kind": kind})
        return project

    def create_synthetic_project(self, name: str = "合成演示项目") -> tuple[Project, Sample]:
        sample = Sample(
            id=stable_id("smp", name, utc_now()), project_id="", name="synthetic-ct",
            title="合成样品 · 32³ 演示体", shape_xyz=(32, 32, 32),
            spacing_m=(1e-4, 1e-4, 1e-4), origin_m=(-1.6e-3, -1.6e-3, -1.6e-3),
            meta={"synthetic": True, "note": "演示样品，不是 CT 测量数据"},
        )
        project = self.create_project(
            name, title=name, kind="synthetic",
            description="端到端工作流演示项目；所有结果均为合成数据，不得用于科研结论。",
            sample=sample)
        model = Model(id=stable_id("mdl", project.id), project_id=project.id,
                      sample_id=sample.id, name="demo-model", title="通用反应输运模型",
                      kind="reactive-transport")
        self.catalog.upsert_model(model)
        self.create_revision(project.id, model.id, empty_model_spec("演示模型"),
                             note="初始演示模型")
        return project, sample

    # ---------------------------------------------------------------- revisions
    def create_revision(self, project_id: str, model_id: str, spec: dict[str, Any],
                        note: str = "") -> ModelRevision:
        spec = json.loads(json.dumps(spec))  # defensive copy
        content_hash = scientific_hash(spec)
        existing = self.catalog.query(
            "SELECT * FROM model_revisions WHERE model_id=? ORDER BY revision DESC LIMIT 1",
            (model_id,))
        revision_number = int(existing[0]["revision"]) + 1 if existing else 1
        revision = ModelRevision(
            id=stable_id("rev", project_id, model_id, content_hash, str(revision_number)),
            model_id=model_id, name=f"r{revision_number:04d}", title=note or f"模型版本 {revision_number}",
            revision=revision_number, content_hash=content_hash, spec=spec, note=note,
        )
        project = self.catalog.get_project(project_id)
        if project:
            root = Path(project["store_path"])
            # A chemistry revision must never update an archived run's model.json.
            independent = bool(spec.get("gem_ct") or model_id.startswith("mdl_gem_"))
            if independent:
                from ..paths import VAR_DIR
                root = VAR_DIR / "requests" / "gem-ct"
            payload = {
                "id": revision.id, "model_id": model_id, "revision": revision_number,
                "content_hash": content_hash, "note": note, "created": revision.created,
                "spec": spec,
            }
            directory = root / "revisions" / model_id
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"r{revision_number:04d}.json"
            data = json.dumps(payload, ensure_ascii=False, indent=2)
            if independent:
                target = directory / (revision.id+".json")
                with target.open("x",encoding="utf-8") as stream:
                    stream.write(data)
            else:
                target.write_text(data,encoding="utf-8")
                (root / "model.json").write_text(data,encoding="utf-8")
        self.catalog.upsert_revision(revision)
        self.catalog.audit("create_revision", "model_revision", revision.id,
                           {"revision": revision_number, "hash": content_hash})
        return revision

    def list_revisions(self, project_id: str) -> list[dict[str, Any]]:
        rows = self.catalog.query(
            "SELECT rv.* FROM model_revisions rv JOIN models m ON m.id=rv.model_id"
            " WHERE m.project_id=? ORDER BY rv.created DESC, rv.revision DESC", (project_id,))
        result = []
        for row in rows:
            item = dict(row)
            item["spec"] = json.loads(item.get("spec_json") or "{}")
            result.append(item)
        return result

    def latest_revision(self, project_id: str) -> dict[str, Any] | None:
        revisions = self.list_revisions(project_id)
        return revisions[0] if revisions else None

    # ------------------------------------------------------------------ export
    def export_project(self, project_id: str) -> Path:
        project = self.catalog.get_project(project_id)
        if not project:
            raise KeyError(project_id)
        root = Path(project["store_path"])
        export_dir = root / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        target = export_dir / f"{project['name']}-{utc_now().replace(':', '')}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(root.rglob("*")):
                if path.is_dir() or "exports" in path.parts:
                    continue
                bundle.write(path, arcname=str(path.relative_to(root)))
            bundle.writestr("catalog_manifest.json", json.dumps({
                "project": dict(project),
                "runs": [dict(r) for r in self.catalog.list_runs(project_id=project_id)],
                "revisions": self.list_revisions(project_id),
                "exported": utc_now(),
            }, ensure_ascii=False, indent=2, default=str))
        self.catalog.audit("export_project", "project", project_id, {"zip": str(target)})
        return target

    def import_project_bundle(self, bundle_path: str | Path,
                              name: str = "") -> Project:
        """Import a previously exported project bundle as a new desktop project.

        The bundle is untrusted input: archive paths are validated, a new project
        id/slug is allocated, run/revision ids are remapped so the imported copy
        can coexist with the source, and scientific field files stay inside the
        new project directory.  Identity hashes are preserved for provenance.
        """
        import hashlib

        from .fields import inspect_field_set
        from .object_model import Artifact, Checkpoint, sha256_file

        bundle = Path(bundle_path)
        if not bundle.is_file():
            raise FileNotFoundError(bundle)
        with zipfile.ZipFile(bundle) as archive:
            names = archive.namelist()
            for member in names:
                target = Path(member)
                if target.is_absolute() or ".." in target.parts:
                    raise ValueError(f"压缩包含不安全路径：{member}")
            project_member = next((n for n in names if n.endswith("project.json")), "")
            if not project_member:
                raise ValueError("项目包缺少 project.json")
            source_project = json.loads(archive.read(project_member).decode("utf-8"))
            manifest_member = next(
                (n for n in names if n.endswith("catalog_manifest.json")), "")
            manifest = (json.loads(archive.read(manifest_member).decode("utf-8"))
                        if manifest_member else {})

        base_name = name or str(source_project.get("title") or source_project.get("name")
                               or "导入项目")
        slug = slugify(base_name)
        candidate = self.projects_dir / slug
        counter = 1
        while candidate.exists():
            counter += 1
            candidate = self.projects_dir / f"{slug}-{counter}"
        temp_root = self.projects_dir / f".import-{stable_id('tmp', str(bundle), utc_now())}"
        try:
            with zipfile.ZipFile(bundle) as archive:
                archive.extractall(temp_root)
            temp_root.rename(candidate)
        except Exception:
            shutil.rmtree(temp_root, ignore_errors=True)
            raise
        root = candidate

        project_id = stable_id("prj", str(root), utc_now())
        project = Project(
            id=project_id, name=root.name, title=base_name,
            kind=str(source_project.get("kind") or "research"),
            store_path=str(root),
            description=str(source_project.get("description") or "") + "（项目包导入）",
            meta={"schema": "frreact.desktop-project/1",
                  "imported_bundle": bundle.name,
                  "source_project": str(source_project.get("id") or "")})
        (root / "project.json").write_text(
            json.dumps(project.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self.catalog.upsert_project(project)

        revisions_manifest = manifest.get("revisions") or []
        revision_map: dict[str, str] = {}
        model_id = stable_id("mdl", project_id)
        self.catalog.upsert_model(Model(
            id=model_id, project_id=project_id, name="imported-model",
            title=f"{base_name} · 导入模型", kind="reactive-transport"))
        for old in sorted(revisions_manifest, key=lambda row: int(row.get("revision") or 0)):
            spec = json.loads(old.get("spec_json") or "{}")
            new_id = stable_id("rev", project_id, str(old.get("id")), spec.get("name", ""))
            revision_map[str(old.get("id"))] = new_id
            self.catalog.upsert_revision(ModelRevision(
                id=new_id, model_id=model_id,
                name=str(old.get("name") or f"r{int(old.get('revision') or 1):04d}"),
                title=str(old.get("title") or "导入版本"),
                revision=int(old.get("revision") or 1),
                content_hash=str(old.get("content_hash") or scientific_hash(spec)),
                spec=spec, note=str(old.get("note") or "由项目包导入")))

        runs_manifest = manifest.get("runs") or []
        sample_id = ""
        first_shape = None
        runs_imported = 0
        for old in runs_manifest:
            old_id = str(old.get("id") or "")
            run_dir = root / "runs" / old_id
            if not old_id or not run_dir.is_dir():
                continue
            new_run_id = stable_id("run", project_id, old_id)
            field_dir = run_dir / "fields"
            field_ids: list[str] = []
            if field_dir.is_dir():
                for path in sorted(field_dir.iterdir()):
                    if not path.is_file() or path.suffix.lower() not in (
                            ".vti", ".npz", ".vtp", ".vtk"):
                        continue
                    try:
                        info = inspect_field_set(path, stage=path.stem, deep=False)
                    except Exception:  # noqa: BLE001
                        continue
                    if not info.keys:
                        continue
                    if first_shape is None and info.shape:
                        first_shape = info
                    fs_id = stable_id("fld", new_run_id, str(path.relative_to(root)))
                    self.catalog.upsert_field_set(FieldSet(
                        id=fs_id, run_id=new_run_id, name=path.name,
                        title=f"{path.stem} · 项目包导入", path=str(path),
                        format=info.format, stage=path.stem,
                        shape=info.shape or (), origin=info.origin or (),
                        spacing=info.spacing or (),
                        meta={"imported_project": str(bundle.name)}))
                    for descriptor in info.descriptors()[:400]:
                        descriptor.field_set_id = fs_id
                        self.catalog.upsert_variable(descriptor, run_id=new_run_id)
                    field_ids.append(fs_id)
                    self.catalog.upsert_artifact(Artifact(
                        id=stable_id("art", new_run_id, str(path)),
                        run_id=new_run_id, name=path.name,
                        title=path.name, path=str(path), kind="field",
                        sha256=sha256_file(path), size_bytes=path.stat().st_size,
                        role="field"))
            if not sample_id:
                sample_id = stable_id("smp", project_id)
                self.catalog.upsert_sample(Sample(
                    id=sample_id, project_id=project_id, name=f"{root.name}-sample",
                    title=f"{base_name} · 导入样品",
                    source_path=str(run_dir),
                    shape_xyz=(first_shape.shape if first_shape and first_shape.shape
                               else (25, 25, 25)),
                    spacing_m=(first_shape.spacing if first_shape and first_shape.spacing
                               else (1e-4, 1e-4, 1e-4)),
                    origin_m=(first_shape.origin if first_shape and first_shape.origin
                              else (0.0, 0.0, 0.0)),
                    meta={"imported_project": str(bundle.name)}))
            params = json.loads(old.get("params_json") or "{}")
            meta = json.loads(old.get("meta_json") or "{}")
            meta["imported_project"] = bundle.name
            meta["source_run_id"] = old_id
            self.catalog.upsert_run(Run(
                id=new_run_id, project_id=project_id, sample_id=sample_id,
                model_revision_id=revision_map.get(str(old.get("model_revision_id") or ""), ""),
                name=str(old.get("name") or old_id),
                title=str(old.get("title") or old_id),
                kind=str(old.get("kind") or "diagnostic"),
                status=str(old.get("status") or "COMPLETED"),
                purpose=str(old.get("purpose") or ""),
                solver=str(old.get("solver") or ""),
                software_version=str(old.get("software_version") or ""),
                database_id=str(old.get("database_id") or ""),
                database_sha256=str(old.get("database_sha256") or ""),
                grid=str(old.get("grid") or ""),
                output_dir=str(run_dir), source="imported-bundle",
                identity_hash=str(old.get("identity_hash") or ""),
                parent_checkpoint=str(old.get("parent_checkpoint") or ""),
                accepted_s=old.get("accepted_s"),
                error=str(old.get("error") or ""),
                started_at=str(old.get("started_at") or ""),
                finished_at=str(old.get("finished_at") or ""),
                manifest_path=str(run_dir / "run_manifest.json"),
                params=params, meta=meta))
            (run_dir / "run_manifest.json").write_text(json.dumps({
                "run_id": new_run_id, "project_id": project_id,
                "title": str(old.get("title") or old_id),
                "status": str(old.get("status") or "COMPLETED"),
                "parameters": params, "imported_from": old_id,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            for index, stage in enumerate(params.get("stages") or []):
                self.catalog.upsert_run_stage(new_run_id, index, stage)
            checkpoint_path = run_dir / "checkpoint.json"
            if checkpoint_path.is_file():
                self.catalog.upsert_checkpoint(Checkpoint(
                    id=stable_id("ckpt", new_run_id, str(checkpoint_path)),
                    name=checkpoint_path.name, title="导入检查点",
                    run_id=new_run_id, path=str(checkpoint_path),
                    time_s=None, kind="native", sha256=sha256_file(checkpoint_path)))
            runs_imported += 1

        self.catalog.audit("import_project_bundle", "project", project_id,
                           {"bundle": bundle.name, "runs": runs_imported,
                            "revisions": len(revision_map)})
        return project

    def model_spec(self, revision_id: str) -> dict[str, Any]:
        row = self.catalog.query("SELECT spec_json FROM model_revisions WHERE id=?",
                                 (revision_id,))
        if not row:
            return {}
        from .ct_archive import current_ct_spec
        return current_ct_spec(self.catalog, json.loads(row[0]["spec_json"] or "{}"))

    # ------------------------------------------------------------- data import
    def import_spatial_data(self, project_id: str, path: str | Path, *,
                            spacing_m: tuple[float, float, float] | None = None,
                            origin_m: tuple[float, float, float] | None = None,
                            title: str = "") -> tuple[str, str]:
        """Import a user CT/spatial field file as a traceable diagnostic run.

        The file stays where the researcher put it; the catalog gets a Sample
        geometry, a COMPLETED diagnostic Run and a FieldSet whose variables are
        discovered from the actual arrays.  This is deliberately not a scientific
        result and is never mixed with production runs.
        """
        from .fields import inspect_field_set

        project_row = self.catalog.get_project(project_id)
        if not project_row:
            raise KeyError(f"项目不存在：{project_id}")
        path = Path(path)
        info = inspect_field_set(path, stage="导入", deep=True)
        if not info.keys or not info.shape:
            raise ValueError(f"无法从 {path.name} 识别空间数组或网格")
        shape = tuple(int(v) for v in info.shape)
        spacing = tuple(float(v) for v in (spacing_m or info.spacing or (1.0, 1.0, 1.0)))
        origin = tuple(float(v) for v in (origin_m or info.origin or (0.0, 0.0, 0.0)))

        sample_rows = self.catalog.query(
            "SELECT * FROM samples WHERE project_id=? ORDER BY created LIMIT 1", (project_id,))
        if sample_rows:
            sample = Sample(
                id=sample_rows[0]["id"], project_id=project_id,
                name=sample_rows[0]["name"], title=sample_rows[0]["title"],
                source_path=str(path), shape_xyz=shape, spacing_m=spacing,
                origin_m=origin, meta={"imported_field": str(path)})
        else:
            sample = Sample(
                id=stable_id("smp", project_id, str(path)), project_id=project_id,
                name=path.stem, title=f"{project_row['title'] or project_row['name']} · CT/空间数据",
                source_path=str(path), shape_xyz=shape, spacing_m=spacing,
                origin_m=origin, meta={"imported_field": str(path), "source": "user-import"})
        self.catalog.upsert_sample(sample)

        model_rows = self.catalog.query(
            "SELECT id FROM models WHERE project_id=? LIMIT 1", (project_id,))
        if model_rows:
            model_id = model_rows[0]["id"]
        else:
            model_id = stable_id("mdl", project_id)
            self.catalog.upsert_model(Model(
                id=model_id, project_id=project_id, sample_id=sample.id,
                name="model", title="反应输运模型", kind="reactive-transport"))
        revision = self.latest_revision(project_id)
        if revision is None:
            revision = self.create_revision(
                project_id, model_id, empty_model_spec("导入数据基线"),
                note="空间数据导入时建立的基线").to_dict()

        run_id = stable_id("run", project_id, str(path), utc_now())
        run = Run(
            id=run_id, project_id=project_id, sample_id=sample.id,
            model_revision_id=revision["id"], name=path.stem,
            title=title or f"CT/空间数据导入 · {path.name}",
            kind="diagnostic", status=RunStatus.COMPLETED.value,
            purpose="用户导入的空间数据（非科研计算）",
            solver="user import", software_version="FRReact Desktop",
            grid=str(shape[0]), output_dir=str(path.parent), source="desktop",
            params={"import_path": str(path), "spacing_m": list(spacing),
                    "origin_m": list(origin)},
            meta={"imported": True})
        self.catalog.upsert_run(run)

        field_set = FieldSet(
            id=stable_id("fld", run_id, str(path)), run_id=run_id,
            name=path.name, title=f"{path.stem} · 导入",
            path=str(path), format=info.format, stage="导入",
            shape=shape, origin=origin, spacing=spacing,
            meta={"spacing_evidence": "用户导入参数" if spacing_m else info.spacing_evidence,
                  "origin_evidence": "用户导入参数" if origin_m else info.origin_evidence,
                  "imported": True})
        self.catalog.upsert_field_set(field_set)
        for descriptor in info.descriptors()[:800]:
            descriptor.field_set_id = field_set.id
            self.catalog.upsert_variable(descriptor, run_id=run_id)
        self.catalog.audit("import_spatial_data", "run", run_id,
                           {"path": str(path), "shape": list(shape)})
        return run_id, field_set.id

    # ----------------------------------------------------------- revision diff
    @staticmethod
    def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
        flat: dict[str, Any] = {}
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("name", "notes"):
                    continue
                flat.update(ProjectService._flatten(item, f"{prefix}.{key}".strip(".")))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                identity = str(index)
                if isinstance(item, dict):
                    identity = str(item.get("name") or item.get("fluid") or index)
                flat.update(ProjectService._flatten(item, f"{prefix}[{identity}]"))
        else:
            flat[prefix] = value
        return flat

    def diff_revisions(self, revision_a: str, revision_b: str) -> dict[str, Any]:
        """Human-readable parameter change report between two model revisions."""
        spec_a = self.model_spec(revision_a)
        spec_b = self.model_spec(revision_b)
        flat_a = self._flatten(spec_a)
        flat_b = self._flatten(spec_b)
        changes: list[dict[str, Any]] = []
        for path in sorted(set(flat_a) | set(flat_b)):
            before = flat_a.get(path)
            after = flat_b.get(path)
            if before != after:
                changes.append({"path": path, "from": before, "to": after})
        rows_a = self.catalog.query("SELECT * FROM model_revisions WHERE id=?", (revision_a,))
        rows_b = self.catalog.query("SELECT * FROM model_revisions WHERE id=?", (revision_b,))
        return {
            "a": {"id": revision_a,
                  "name": rows_a[0]["name"] if rows_a else "",
                  "revision": rows_a[0]["revision"] if rows_a else None,
                  "content_hash": rows_a[0]["content_hash"] if rows_a else ""},
            "b": {"id": revision_b,
                  "name": rows_b[0]["name"] if rows_b else "",
                  "revision": rows_b[0]["revision"] if rows_b else None,
                  "content_hash": rows_b[0]["content_hash"] if rows_b else ""},
            "changes": changes,
            "change_count": len(changes),
            "identity_changed": bool(
                (rows_a[0]["content_hash"] if rows_a else "")
                != (rows_b[0]["content_hash"] if rows_b else "")),
        }

    # ---------------------------------------------------------------- analysis
    def mineral_budget(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for mineral in spec.get("minerals", []):
            name = str(mineral.get("name") or "")
            inventory = float(mineral.get("inventory_mol") or 0.0)
            rows.append({"mineral": name, "inventory_mol": inventory,
                         "role": mineral.get("role", ""),
                         "finite": bool(mineral.get("finite", True))})
        return rows

    def fluid_elements(self, spec: dict[str, Any]) -> dict[str, float]:
        composition = (spec.get("fluid") or {}).get("composition") or {}
        return {str(k): float(v) for k, v in composition.items()
                if str(k) in ATOMIC_WEIGHT}

    def delete_project(self, project_id: str) -> None:
        """Programmatic callers may only delete a verified desktop-owned tree."""
        from .removal import apply, plan
        if not self.catalog.get_project(project_id):
            return
        item = plan(self,"project",project_id)
        if not item.owned:
            raise ValueError("此项目包含外部数据或受保护的研究资料。")
        apply(self,[item])

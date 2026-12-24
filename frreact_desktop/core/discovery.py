"""Import existing FRReact research stores into the desktop catalog.

The desktop application must open the *real* scientific history produced by the
browser workbench and the campaign supervisors -- 55R/57R/49R projects, campaign
queues, native checkpoints and VTI fields -- without rewriting any of it.

Import rules
------------
* stores are read-only; nothing under ``/mnt/e/FRReact-Research`` or
  ``ctpro_projects`` is modified;
* manifests are parsed into catalog rows, field files are inspected (headers
  only) and their variables registered;
* re-scanning is incremental: manifest mtime+size signatures are cached;
* a run id already claimed by another store is not overwritten (first wins);
* failures are recorded per source and never abort the whole scan.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .catalog import Catalog
from .fields import inspect_field_set, inspect_zip_member
from .object_model import (
    COMPARISON_PROJECT, TEMPORARY_PROJECT, Artifact, Checkpoint, DatabaseRef, Experiment, FieldSet, Model, ModelRevision,
    Project, Run, RunKind, RunStatus, Sample, Scenario, sha256_file, scientific_hash,
    stable_id, slugify, utc_now,
)

ProgressFn = Callable[[str, float], None]
CancelFn = Callable[[], bool]

STATUS_ALIASES = {
    "COMPLETED": RunStatus.COMPLETED,
    "COMPLETE": RunStatus.COMPLETED,
    "DONE": RunStatus.COMPLETED,
    "RUNNING": RunStatus.RUNNING,
    "QUEUED": RunStatus.QUEUED,
    "PENDING": RunStatus.QUEUED,
    "PAUSED": RunStatus.PAUSED,
    "FAILED": RunStatus.FAILED,
    "ERROR": RunStatus.FAILED,
    "REJECTED": RunStatus.REJECTED,
    "ARCHIVED": RunStatus.ARCHIVED,
    "SUPERSEDED": RunStatus.SUPERSEDED,
    "DRAFT": RunStatus.DRAFT,
}

FIELD_SUFFIXES = {".vti", ".npz", ".vtp", ".vtu"}


@dataclass
class ScanReport:
    projects: int = 0
    samples: int = 0
    models: int = 0
    revisions: int = 0
    databases: int = 0
    experiments: int = 0
    scenarios: int = 0
    runs: int = 0
    runs_skipped: int = 0
    field_sets: int = 0
    variables: int = 0
    checkpoints: int = 0
    artifacts: int = 0
    errors: list[str] = field(default_factory=list)
    seconds: float = 0.0
    finished: bool = True

    def as_text(self) -> str:
        return (
            f"扫描完成：项目 {self.projects}，样品 {self.samples}，运行 {self.runs}，"
            f"场文件 {self.field_sets}，变量 {self.variables}，"
            f"检查点 {self.checkpoints}，用时 {self.seconds:.1f}s"
        )


class DiscoveryService:
    def __init__(self, catalog: Catalog, progress: ProgressFn | None = None,
                 cancelled: CancelFn | None = None, *, with_fields: bool = True,
                 max_runs: int | None = None, budget_s: float | None = None):
        self.catalog = catalog
        self._progress = progress or (lambda message, fraction: None)
        self._cancelled = cancelled or (lambda: False)
        self.with_fields = with_fields
        self.max_runs = max_runs
        self.budget_s = budget_s
        self._started = 0.0
        self.report = ScanReport()
        self._registered_runs: set[str] = set()
        self._databases: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    def _emit(self, message: str, fraction: float) -> None:
        try:
            self._progress(message, max(0.0, min(1.0, fraction)))
        except Exception:  # noqa: BLE001 - progress must never break a scan
            pass

    def _over_budget(self) -> bool:
        return bool(self.budget_s) and (time.monotonic() - self._started) > self.budget_s

    def _stop(self) -> bool:
        return self._cancelled() or self._over_budget()

    # -------------------------------------------------------------------- scan
    @staticmethod
    def has_unindexed_project(catalog: Catalog) -> bool:
        """Check only local project registrations before scheduling a startup scan."""
        from .. import paths

        for directory in paths.RESEARCH_ROOT.glob("*/"):
            if directory.name.startswith((".", "_")):
                continue
            try:
                record = json.loads((directory / "project.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            desktop_history = (record.get("storage") or {}).get("history_revision")
            all_phase = (record.get("storage") or {}).get("all_phase_study")
            if record.get("schema") != "frreact.research-project/1" and not (desktop_history or all_phase):
                continue
            project = catalog.get_project(record.get("id") or directory.name)
            if project is not None and project["kind"] == "archive":
                continue
            if desktop_history and project is None:
                continue
            if project is None or Path(project["store_path"] or "") != directory:
                return True
            if all_phase and (Path(all_phase)/"study.json").is_file():
                return True
            evidence_path = (record.get("results") or {}).get("evidence")
            if desktop_history or (evidence_path and (directory / evidence_path).is_file()):
                runtime = Path(record["storage"]["runtime"])
                indexed = {row["manifest_path"] for row in catalog.query(
                    "SELECT manifest_path FROM runs WHERE project_id=?"
                    " AND json_extract(meta_json,'$.publication')=1", (project["id"],))}
                if any(str(path) not in indexed for path in runtime.glob("*/spatial/year-*/verification.json")):
                    return True
                if not desktop_history and not catalog.scalar(
                    "SELECT 1 FROM runs WHERE project_id=?"
                    " AND json_extract(meta_json,'$.imported_ct_package')=1 LIMIT 1", (project["id"],)
                ):
                    return True
        return False

    def refresh_registered_projects(self, project_id: str = "") -> ScanReport:
        """Read only explicitly registered projects. The results button never scans archives."""
        from .. import paths

        for directory in sorted(paths.RESEARCH_ROOT.iterdir()):
            if self._cancelled():
                self.report.finished = False
                break
            registration = self._read_json(directory / "project.json")
            if not registration:
                continue
            comparison_source = (project_id == COMPARISON_PROJECT and
                                 (registration.get("storage") or {}).get("all_phase_study"))
            if project_id and not comparison_source and (registration.get("id") or directory.name) != project_id:
                continue
            desktop_history = (registration.get("storage") or {}).get("history_revision")
            all_phase = (registration.get("storage") or {}).get("all_phase_study")
            if registration.get("schema") != "frreact.research-project/1" and not (desktop_history or all_phase):
                continue
            self._emit(f"读取 {directory.name} 已发布结果…", 0.2)
            try:
                self.import_project(directory, "local")
            except (OSError, ValueError, KeyError) as exc:
                self.report.errors.append(f"{directory.name}: {exc}")
        self._emit("结果索引已刷新", 1.0)
        return self.report

    def scan(self) -> ScanReport:
        from .. import paths

        self._started = time.monotonic()
        self._emit("读取热力学数据库登记…", 0.02)
        self.import_databases()

        project_roots: list[tuple[Path, str]] = []
        for root in paths.local_project_roots():
            project_roots.append((root, "local"))
        for root in paths.external_project_roots():
            project_roots.append((root, "external"))

        # cheap enumeration first, so progress reflects run counts
        candidates: list[tuple[Path, str]] = []
        for root, origin in project_roots:
            if not root.is_dir():
                continue
            try:
                entries = sorted(root.iterdir())
            except OSError as exc:
                self.report.errors.append(f"{root}: {exc}")
                continue
            for project_dir in entries:
                if (not project_dir.is_dir() or project_dir.name.startswith(".")
                        or project_dir.name.startswith("_")):
                    continue
                candidates.append((project_dir, origin))
        self._emit(f"发现 {len(candidates)} 个项目目录，开始登记…", 0.08)

        for index, (project_dir, origin) in enumerate(candidates):
            if self._stop():
                self.report.finished = False
                break
            fraction = 0.08 + 0.62 * (index / max(1, len(candidates)))
            self._emit(f"读取项目 {project_dir.name}（{origin}）…", fraction)
            try:
                self.import_project(project_dir, origin)
            except Exception as exc:  # noqa: BLE001
                self.report.errors.append(f"project {project_dir}: {exc}")

        if not self._stop():
            self._emit("读取实验计划与里程碑…", 0.74)
            for campaign_root in paths.campaign_roots():
                if not campaign_root.is_dir():
                    continue
                try:
                    for campaign_dir in sorted(campaign_root.iterdir()):
                        if campaign_dir.is_dir() and (campaign_dir / "campaign.json").is_file():
                            self.import_campaign(campaign_dir)
                except OSError as exc:
                    self.report.errors.append(f"campaigns {campaign_root}: {exc}")

        self.report.seconds = time.monotonic() - self._started
        self._emit("索引整理完成", 1.0)
        return self.report

    # --------------------------------------------------------------- databases
    def import_databases(self) -> int:
        from .. import paths

        registry = paths.database_registry_path()
        if not registry.is_file():
            return 0
        try:
            payload = json.loads(registry.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.report.errors.append(f"database registry: {exc}")
            return 0
        entries = payload.get("databases", [])
        self._databases = entries
        for entry in entries:
            filename = str(entry.get("filename") or "")
            digest = str(entry.get("sha256") or entry.get("source_sha256") or "")
            source = str(entry.get("asset_path") or entry.get("source_path") or "")
            # Registered paths can point to the installation that created the index.
            if not Path(source).is_file() and filename and digest:
                local = paths.database_assets_dir() / str(entry.get("database_id", "")) / digest / filename
                if local.is_file() and sha256_file(local) == digest:
                    source = str(local)
            elements = [str(v) for v in entry.get("supported_elements", [])]
            minerals = [str(v) for v in entry.get("supported_mineral_phases", [])]
            species = [str(v) for v in entry.get("supported_aqueous_species", [])]
            database = DatabaseRef(
                id=str(entry.get("database_id") or slugify(entry.get("display_name", "db"))),
                name=str(entry.get("display_name") or entry.get("database_id")),
                title=str(entry.get("display_name") or entry.get("database_id")),
                filename=filename,
                sha256=digest,
                version=str(entry.get("version") or (entry.get("file_version", {}) or {})
                            .get("detected", {}).get("created", "")),
                engine="phreeqc",
                source_path=source,
                elements=elements, minerals=minerals, species=species[:5000],
                registered=True,
                meta={"purpose_zh": entry.get("purpose_zh", ""),
                      "aqueous_activity_model": entry.get("aqueous_activity_model", ""),
                      "temperature_range": entry.get("temperature_range", {}),
                      "registry_schema": entry.get("schema", "")},
            )
            self.catalog.upsert_database(database)
            self.report.databases += 1
        from .databases import register_continuous
        try:
            continuous = register_continuous(self.catalog)
        except (OSError, ValueError, KeyError) as exc:
            self.report.errors.append(f"continuous HT: {exc}")
            continuous = 0
        self.report.databases += continuous
        return len(entries) + continuous

    # ----------------------------------------------------------------- projects
    def import_project(self, project_dir: Path, origin: str) -> None:
        project_id = project_dir.name
        registration = self._read_json(project_dir / "project.json")
        if (registration or {}).get("storage", {}).get("all_phase_study"):
            from .native_history import register_all_phase_study

            self.report.runs += register_all_phase_study(self.catalog, registration)
            self.catalog.record_scan(str(project_dir), "project", "ok", "registered all-phase native study")
            return
        desktop_schema = ((registration or {}).get("schema")
                          or ((registration or {}).get("meta") or {}).get("schema"))
        if isinstance(registration, dict) and desktop_schema == "frreact.desktop-project/1":
            # Desktop-managed project: ProjectService owns its catalog rows.
            if (registration.get("storage") or {}).get("history_revision"):
                from .native_history import register_desktop_history

                self.report.runs += register_desktop_history(self.catalog, registration)
            self.catalog.record_scan(str(project_dir), "project", "ok",
                                     "desktop project (managed by ProjectService)")
            return
        registered = (isinstance(registration, dict)
                      and registration.get("schema") == "frreact.research-project/1")
        storage = (registration.get("storage") or {}) if registered else {}
        existing = self.catalog.get_project(project_id)
        if existing and existing["meta_json"]:
            existing_meta = json.loads(existing["meta_json"])
            if existing_meta.get("registered") and not registered:
                return
        data_dir = Path(storage.get("project_path") or project_dir) if registered else project_dir
        project = Project(
            id=project_id, name=project_id,
            title=project_id,
            kind=existing["kind"] if existing and existing["kind"] == "archive" else "research",
            store_path=str(project_dir),
            description=(str(registration.get("description") or "") if registered
                         else ("已导入的科研项目" if origin == "external" else "本机项目存储")),
            meta={"origin": origin, "registered": registered,
                  **({"storage": storage} if registered else {})},
        )
        receipt = self._read_json(data_dir / "input" / "import_receipt.json")
        sample = self._sample_from_receipt(project_id, data_dir, receipt)
        self.catalog.upsert_project(project)
        self.report.projects += 1
        if sample:
            self.catalog.upsert_sample(sample)
            self.report.samples += 1

        model = Model(id=stable_id("mdl", project_id), project_id=project_id,
                      sample_id=sample.id if sample else "",
                      name=f"{project_id}-model", title="反应输运模型",
                      kind="reactive-transport")
        self.catalog.upsert_model(model)
        self.report.models += 1
        revision = ModelRevision(
            id=stable_id("rev", project_id, "imported"), model_id=model.id,
            name=f"{project_id}-r1", title="导入的模型基线", revision=1,
            content_hash=scientific_hash({"project": project_id, "kind": "imported"}),
            spec={"source": "imported", "project_dir": str(project_dir)},
            note="由既有科研项目导入，只读",
        )
        from .native_history import register_sem3

        native = register_sem3(self.catalog, project_dir, sample, revision, receipt,
                               registration=registration if registered else None)
        if not native:
            self.catalog.upsert_revision(revision)
        self.report.revisions += 1
        if native and registered:
            # The project receipt owns the sample ID. Attach CT fields to it
            # instead of making an editable observation baseline alongside A0.
            self._register_native_ct(sample, revision, receipt)
            self.catalog.record_scan(str(project_dir), "project", "ok", "registered native project")
            return

        results_dir = project_dir / "results"
        if not results_dir.is_dir():
            self.catalog.record_scan(str(project_dir), "project", "empty", "no results dir")
            return
        processed = 0
        try:
            entries = sorted(os.scandir(results_dir), key=lambda e: e.name)
        except OSError as exc:
            self.report.errors.append(f"{results_dir}: {exc}")
            return
        cursor_key = f"scan_cursor:{project_dir}"
        cursor = self.catalog.scalar("SELECT value FROM settings WHERE key=?",
                                     (cursor_key,), "")
        last_processed = ""
        if cursor:
            names = [entry.name for entry in entries]
            if cursor in names:
                start = names.index(cursor) + 1
                entries = entries[start:]
                last_processed = cursor
        completed = True
        try:
            for entry in entries:
                if self._stop():
                    self.report.finished = False
                    completed = False
                    return
                if not entry.is_dir():
                    last_processed = entry.name
                    continue
                manifest = Path(entry.path) / "run_manifest.json"
                if not manifest.is_file():
                    last_processed = entry.name
                    continue
                if self.max_runs is not None and processed >= self.max_runs:
                    self.report.finished = False
                    completed = False
                    return
                processed += 1
                try:
                    self.import_run_dir(Path(entry.path), project_id, sample, revision)
                except Exception as exc:  # noqa: BLE001
                    self.report.errors.append(f"run {entry.name}: {exc}")
                last_processed = entry.name
        finally:
            if completed and last_processed:
                # Project finished: drop the cursor so future scans also pick up
                # newly added runs from the beginning.
                self.catalog.execute("DELETE FROM settings WHERE key=?", (cursor_key,))
            elif last_processed:
                self.catalog.execute(
                    "INSERT INTO settings(key,value) VALUES(?,?)"
                    " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (cursor_key, last_processed))
        self.catalog.record_scan(str(project_dir), "project", "ok",
                                 f"{processed} runs")

    def _sample_from_receipt(self, project_id: str, project_dir: Path,
                             receipt: dict[str, Any] | None) -> Sample | None:
        if not receipt:
            return None
        shape = receipt.get("shape_xyz")
        spacing = receipt.get("spacing_m_xyz")
        origin = receipt.get("origin_m_xyz")
        identifiers = receipt.get("identifiers") or {}
        roi = identifiers.get("roi_name") or identifiers.get("roi_id") or project_id
        try:
            shape_tuple = tuple(int(v) for v in shape) if shape else None
            spacing_tuple = tuple(float(v) for v in spacing) if spacing else None
            origin_tuple = tuple(float(v) for v in origin) if origin else None
        except (TypeError, ValueError):
            shape_tuple = spacing_tuple = origin_tuple = None
        source_path = str(receipt.get("source_package", ""))
        local_archive = receipt.get("source_archive_local_path")
        if isinstance(local_archive, str) and local_archive:
            project_root = project_dir.resolve()
            archived_source = (project_root / local_archive).resolve()
            if archived_source.is_relative_to(project_root) and archived_source.is_file():
                source_path = str(archived_source)
        return Sample(
            id=stable_id("smp", project_id), project_id=project_id,
            name=roi, title=f"{project_id} · {roi}",
            source_path=source_path,
            shape_xyz=shape_tuple,  # type: ignore[arg-type]
            spacing_m=spacing_tuple,  # type: ignore[arg-type]
            origin_m=origin_tuple,  # type: ignore[arg-type]
            meta={"receipt": {k: receipt.get(k) for k in (
                "schema_version", "source_package_sha256", "shape_xyz",
                "spacing_evidence", "origin_evidence", "axis_order")}},
        )

    def _register_native_ct(self, sample, revision, receipt):
        from .ct_package import import_ct_package

        expected = receipt.get("source_package_sha256")
        archive = Path(sample.source_path)
        try:
            stat = archive.stat()
            signature = f"native-ct/1:{expected}:{stat.st_size}:{stat.st_ctime_ns}:{stat.st_mtime_ns}"
            cache = self.catalog.cached_import(str(archive), signature)
            if cache and self.catalog.get_field_set(cache["field_set_id"]):
                return
            _, field_id = import_ct_package(
                self.catalog, sample.project_id, archive, f"{sample.project_id} · 原生 CT",
                expected_sha256=expected, registered_revision_id=revision.id,
                progress=self._progress, cancelled=self._cancelled,
            )
            self.catalog.store_import(str(archive), signature, "native-ct", {"field_set_id": field_id})
        except (OSError, ValueError) as exc:
            self.report.errors.append(f"原生 CT {archive}: {exc}")

    # --------------------------------------------------------------------- runs
    def import_run_dir(self, run_dir: Path, project_id: str, sample: Sample | None,
                       revision: ModelRevision | None) -> str | None:
        if self.catalog.scalar(
            "SELECT 1 FROM settings, json_each(settings.value)"
            " WHERE settings.key='retired_reaction_runs' AND json_each.value=? LIMIT 1",
            (run_dir.name,),
        ):
            self.report.runs_skipped += 1
            return None
        manifest_path = run_dir / "run_manifest.json"
        stat = manifest_path.stat()
        signature = f"provenance-v3:{stat.st_mtime_ns}:{stat.st_size}"
        cached = self.catalog.cached_import(str(manifest_path), signature)
        cached_run = self.catalog.get_run(cached.get("run_id", "")) if cached is not None else None
        owner = project_id or (sample.project_id if sample else "")
        if (cached_run and cached_run["project_id"]
                and not (cached_run["project_id"] == TEMPORARY_PROJECT and owner
                         and self.catalog.get_project(owner))
                and not (sample and not cached_run["sample_id"])):
            self.report.runs_skipped += 1
            self._maybe_import_fields(run_dir, cached.get("run_id", ""), cached.get("params", {}))
            return cached.get("run_id")

        try:
            with manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, ValueError) as exc:
            self.report.errors.append(f"{manifest_path}: {exc}")
            return None
        if not isinstance(manifest, dict):
            return None

        run_id = str(manifest.get("run_id") or run_dir.name)
        project_id = project_id or (sample.project_id if sample else "") or str(manifest.get("project_id") or "")
        if not project_id or not self.catalog.get_project(project_id):
            project_id = self.catalog.temporary_project()
        params = manifest.get("parameters") or {}
        status = self._normalise_status(manifest.get("status"))
        declared_id = str(manifest.get("database_id") or params.get("database_id") or "")
        declared_sha = str(manifest.get("database_sha256") or params.get("database_sha256") or "")
        if declared_id or declared_sha:
            matches = [r for r in self.catalog.list_databases()
                       if (not declared_id or r["id"] == declared_id) and
                          (not declared_sha or r["sha256"] == declared_sha)]
            database = dict(database_id=declared_id or (matches[0]["id"] if len(matches)==1 else ""),
                            sha256=declared_sha)
        else:
            database = self._database_for(str(manifest.get("solver_version", "")))
        if existing := self.catalog.get_run(run_id):
            owner = project_id if existing["project_id"] in ("", None, TEMPORARY_PROJECT) else existing["project_id"]
            same_manifest = (existing["source"] == "imported" and existing["manifest_path"]
                             and Path(existing["manifest_path"]).resolve() == manifest_path.resolve())
            if same_manifest:
                # A revised manifest can identify a previously unknown database or accepted time.
                # Store the declared ID and fingerprint together when either value changes.
                declared = bool(declared_id or declared_sha)
                clock = _float(manifest.get("accepted_s"))
                self.catalog.execute(
                    "UPDATE runs SET project_id=?,sample_id=?,database_id=?,database_sha256=?,accepted_s=? WHERE id=?",
                    (owner, sample.id if sample else existing["sample_id"],
                     database["database_id"] if declared else existing["database_id"],
                     database["sha256"] if declared else existing["database_sha256"],
                     clock if clock is not None else existing["accepted_s"], run_id))
            elif owner != existing["project_id"]:
                self.catalog.execute("UPDATE runs SET project_id=? WHERE id=?", (owner, run_id))
            if self.with_fields:
                self._maybe_import_fields(run_dir, run_id, manifest.get("parameters") or {}, manifest, sample)
            self.report.runs_skipped += 1
            self.catalog.store_import(str(manifest_path), signature, "run",
                                      {"run_id": run_id, "params": manifest.get("parameters", {})})
            return run_id

        identity = (params.get("identity") or params.get("event_identity")
                    or scientific_hash(params))
        run = Run(
            id=run_id, project_id=project_id,
            sample_id=sample.id if sample else "",
            model_revision_id=revision.id if revision else "",
            scenario_id=self._scenario_id(project_id, manifest.get("scenario_id")),
            experiment_id="",
            name=run_id, title=str(manifest.get("title") or manifest.get("scenario_id") or run_id),
            kind=self._run_kind(manifest),
            status=status.value,
            purpose=str(manifest.get("title") or ""),
            solver=str(manifest.get("solver_version") or ""),
            software_version=str(manifest.get("software_version") or ""),
            database_id=database.get("database_id", "") if database else "",
            database_sha256=database.get("sha256", "") if database else "",
            grid=self._grid_of(params),
            output_dir=str(
                manifest.get("output_directory")
                if manifest.get("output_directory") and Path(str(manifest["output_directory"])).exists()
                else run_dir),
            source="imported", identity_hash=identity,
            parent_checkpoint=str(manifest.get("last_checkpoint") or ""),
            accepted_s=_float(manifest.get("accepted_s")),
            error=str(manifest.get("error") or ""),
            started_at=str(manifest.get("creation_time") or ""),
            manifest_path=str(manifest_path), params=params,
            meta={"declared_project": manifest.get("project_id"), "run_type": manifest.get("run_type"),
                  "source_package": manifest.get("source_package"),
                  "checkpoint_mode": manifest.get("checkpoint_mode"),
                  "stage_index": manifest.get("stage_index"),
                  "active_child": manifest.get("active_child"),
                  "completed_budget": manifest.get("completed_budget")},
        )
        with self.catalog.batch():
            self.catalog.upsert_run(run)
            self.report.runs += 1
            self._registered_runs.add(run_id)

            self._import_stages(run_id, params, manifest)
            self._import_checkpoints(run_id, manifest)
            self._import_artifacts(run_id, manifest)
            if self.with_fields:
                self._maybe_import_fields(run_dir, run_id, params, manifest, sample)
        self.catalog.store_import(str(manifest_path), signature, "run",
                                  {"run_id": run_id, "params": params})
        return run_id

    def _import_stages(self, run_id: str, params: dict[str, Any],
                       manifest: dict[str, Any]) -> None:
        schedule = params.get("schedule") or {}
        stages = schedule.get("stages")
        if isinstance(stages, list) and stages:
            for index, stage in enumerate(stages):
                if isinstance(stage, dict):
                    self.catalog.upsert_run_stage(run_id, index, stage)
            return
        event = params.get("event_settings")
        if isinstance(event, dict):
            self.catalog.upsert_run_stage(run_id, 0, {
                "name": event.get("event") or "event",
                "fluid": event.get("event"),
                "duration_s": event.get("duration_s"),
                "transport_steps": event.get("transport_steps"),
                "accepted_s": manifest.get("accepted_s"),
                "checkpoint": manifest.get("last_checkpoint"),
            })

    def _import_checkpoints(self, run_id: str, manifest: dict[str, Any]) -> None:
        last = manifest.get("last_checkpoint")
        if last:
            checkpoint = Checkpoint(
                id=stable_id("ckp", run_id, str(last)), run_id=run_id,
                name=str(last), title=f"最近检查点 · {last}",
                path="", kind="native",
                time_s=_float(manifest.get("accepted_s")),
                meta={"referenced_run": last},
            )
            self.catalog.upsert_checkpoint(checkpoint)
            self.report.checkpoints += 1
        budget = manifest.get("completed_budget")
        if isinstance(budget, dict) and budget.get("checkpoint"):
            checkpoint = Checkpoint(
                id=stable_id("ckp", run_id, str(budget.get("checkpoint"))), run_id=run_id,
                name=str(budget.get("checkpoint")), title="完成预算检查点",
                path="", kind="native", time_s=None,
                meta={"windows": budget.get("windows")},
            )
            self.catalog.upsert_checkpoint(checkpoint)
            self.report.checkpoints += 1

    def _import_artifacts(self, run_id: str, manifest: dict[str, Any]) -> None:
        artifacts = manifest.get("artifacts") or []
        if not isinstance(artifacts, list):
            return
        for entry in artifacts[:400]:
            if not isinstance(entry, dict) or not entry.get("path"):
                continue
            rel = str(entry["path"])
            artifact = Artifact(
                id=stable_id("art", run_id, rel), run_id=run_id,
                name=Path(rel).name, title=Path(rel).name, path=rel,
                kind=str(entry.get("kind") or "file"),
                sha256=str(entry.get("sha256") or ""),
                size_bytes=int(entry.get("size_bytes") or 0),
                role=Path(rel).parent.name,
            )
            self.catalog.upsert_artifact(artifact)
            self.report.artifacts += 1

    # ------------------------------------------------------------- field import
    def _maybe_import_fields(self, run_dir: Path, run_id: str,
                             params: dict[str, Any],
                             manifest: dict[str, Any] | None = None,
                             sample: Sample | None = None) -> None:
        """Register field files using manifest artifacts first.

        Deep ``rglob`` over network filesystems (9p /mnt/e) is prohibitively
        slow, so the manifest artifact list is authoritative and the fallback is
        a shallow, bounded directory listing.
        """
        if not run_id:
            return
        if manifest and manifest.get("scenario_id")=="v250_petsc_project_flow":
            from .registered_assets import register_pressure
            register_pressure(self.catalog,run_id,run_dir,manifest)
        candidates: list[Path] = []
        seen: set[str] = set()
        for entry in (manifest or {}).get("artifacts") or []:
            if not isinstance(entry, dict):
                continue
            rel = str(entry.get("path") or "")
            suffix = Path(rel).suffix.lower()
            if suffix not in (".vti", ".npz"):
                continue
            if rel in seen:
                continue
            seen.add(rel)
            candidate = run_dir / rel
            try:
                if candidate.is_file():
                    candidates.append(candidate)
            except OSError:
                continue
        if not candidates:
            fields_dir = run_dir / "fields"
            try:
                subs = list(os.scandir(fields_dir)) if fields_dir.is_dir() else []
            except OSError:
                subs = []
            for sub in subs:
                if not sub.is_dir():
                    continue
                try:
                    files = list(os.scandir(sub.path))
                except OSError:
                    continue
                for item in files:
                    if item.is_file() and Path(item.name).suffix.lower() in (".vti", ".npz"):
                        candidates.append(Path(item.path))
        if not candidates:
            return
        vti_stems = {
            path.stem: path for path in candidates
            if path.suffix.lower() == ".vti"
        }
        count = 0
        for path in candidates:
            if self._stop() or count >= 60:
                return
            if self.catalog.scalar("SELECT 1 FROM field_sets WHERE run_id=? AND path=?"
                                   " AND json_extract(meta_json,'$.previous_path') IS NOT NULL"
                                   " AND NOT coalesce(json_extract(meta_json,'$.source_unavailable'),0)",(run_id,str(path))):
                continue
            suffix = path.suffix.lower()
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            # A 300^3 VTI export can be hundreds of MB; parsing its XML during a
            # background scan would stall discovery.  Register the field set and
            # defer variable discovery until the user opens it.
            if suffix == ".vti" and size > 32 * 1024 * 1024:
                self._register_deferred_field_set(
                    run_id, path, self._stage_from_filename(path, params), size)
                count += 1
                continue
            stem = path.stem
            if suffix == ".npz" and not stem.endswith("-faces") and stem in vti_stems:
                continue  # prefer the VTI export of the same stage
            try:
                stage = self._stage_from_filename(path, params)
                info = inspect_field_set(path, stage=stage, deep=False)
            except Exception as exc:  # noqa: BLE001
                self.report.errors.append(f"field {path}: {exc}")
                continue
            if not info.keys:
                continue
            self._adopt_sample_geometry(info, sample)
            self._register_field_set(run_id, info, path)
            count += 1

    def _register_deferred_field_set(self, run_id: str, path: Path, stage: str,
                                     size: int) -> None:
        field_set = FieldSet(
            id=stable_id("fld", run_id, str(path)), run_id=run_id,
            name=path.name, title=f"{stage or path.stem} · VTI（大文件）",
            path=str(path), format="vti", stage=stage, time_s=None,
            meta={"deferred": True, "size_bytes": size,
                  "reason": "large VTI deferred to on-demand inspection"},
        )
        self.catalog.upsert_field_set(field_set)
        self.report.field_sets += 1

    @staticmethod
    def _adopt_sample_geometry(info: Any, sample: Sample | None) -> None:
        """Preserve physical coordinates: CT arrays inherit the import receipt."""
        if not sample or not sample.shape_xyz or not sample.spacing_m:
            return
        if not info.shape or tuple(info.shape) != tuple(sample.shape_xyz):
            return
        unit_spacing = info.spacing is None or all(abs(float(v) - 1.0) < 1e-9
                                                   for v in info.spacing)
        if unit_spacing:
            info.spacing = tuple(float(v) for v in sample.spacing_m)
            info.origin = tuple(float(v) for v in (sample.origin_m or (0.0, 0.0, 0.0)))
            info.spacing_evidence = "样品导入收据（measured）"
            info.origin_evidence = "样品导入收据（measured）"

    def _register_field_set(self, run_id: str, info: Any, path: Path) -> None:
        if not info.keys:
            return
        field_set = FieldSet(
            id=stable_id("fld", run_id, info.location or str(path)),
            run_id=run_id, name=Path(str(path)).name,
            title=f"{info.stage or Path(str(path)).stem} · {info.format.upper()}",
            path=info.location or str(path), format=info.format,
            stage=info.stage, time_s=info.time_s, shape=info.shape,
            origin=info.origin, spacing=info.spacing,
            meta={"spacing_evidence": info.spacing_evidence,
                  "origin_evidence": info.origin_evidence,
                  "container": info.container, "member": info.member,
                  "error": info.error},
        )
        self.catalog.upsert_field_set(field_set)
        self.report.field_sets += 1
        for descriptor in info.descriptors()[:600]:
            descriptor.field_set_id = field_set.id
            self.catalog.upsert_variable(descriptor, run_id=run_id)
            self.report.variables += 1

    def _register_milestone_fields(self, run_dir: Path, run_id: str) -> None:
        """Published milestone snapshots stored as zip archives next to the run."""
        # handled globally by import_campaign; nothing to do per run directory
        _ = run_dir, run_id

    def _stage_from_filename(self, path: Path, params: dict[str, Any]) -> str:
        stem = path.stem.replace("-faces", "")
        schedule = params.get("schedule") or {}
        fluids = [str(s.get("fluid")) for s in schedule.get("stages", []) if s.get("fluid")]
        for fluid in fluids:
            if stem.startswith(fluid):
                return stem
        match = re.match(r"([A-Za-z][A-Za-z0-9_.]*)", stem)
        return match.group(1) if match else stem

    # ---------------------------------------------------------------- campaigns
    def import_campaign(self, campaign_dir: Path) -> None:
        payload = self._read_json(campaign_dir / "campaign.json")
        if not payload:
            return
        name = str(payload.get("name") or campaign_dir.name)
        project_id = str(payload.get("project") or "")
        if not project_id and (payload.get("plans") or (campaign_dir / "milestones/index.json").is_file()):
            project_id = self.catalog.temporary_project()
        experiment = Experiment(
            id=stable_id("exp", name), project_id=project_id, name=name,
            title=f"{name} · {payload.get('model', '')}",
            campaign_path=str(campaign_dir),
            spec={k: payload.get(k) for k in (
                "model", "release", "release_sha256", "install", "store",
                "time_policy", "checkpoint_transitions")},
            meta={"schema": payload.get("schema"), "plans": list(
                (payload.get("plans") or {}).keys())},
        )
        self.catalog.upsert_experiment(experiment)
        self.report.experiments += 1

        queue = self._read_json(campaign_dir / "queue.json") or {}
        plans = payload.get("plans") or {}
        branch_to_run = queue.get("runs") or {}
        for branch, plan in plans.items():
            scenario = Scenario(
                id=self._scenario_id(project_id, f"{name}:{branch}"),
                experiment_id=experiment.id, name=f"branch-{branch}",
                title=self._branch_title(str(branch), plan),
                branch=str(branch),
                spec={"plan": plan, "accepted_s": (queue.get("accepted_s") or {}).get(branch)},
                meta={"queue_state": queue.get("state"), "model": payload.get("model")},
            )
            self.catalog.upsert_scenario(scenario)
            self.report.scenarios += 1
            run_id = branch_to_run.get(str(branch))
            if run_id and self.catalog.get_run(run_id):
                self.catalog.execute(
                    "UPDATE runs SET scenario_id=?, experiment_id=? WHERE id=?",
                    (scenario.id, experiment.id, run_id))

        milestones = campaign_dir / "milestones"
        index = self._read_json(milestones / "index.json")
        if not index:
            return
        for history, data in (index.get("histories") or {}).items():
            snapshots = (data or {}).get("snapshots") or []
            run_id = branch_to_run.get(str(history), "")
            for snapshot in snapshots:
                self._register_snapshot(milestones, experiment, run_id, history, snapshot)
        self._link_campaign_database(experiment)

    def _campaign_database(self, project_id: str) -> tuple[str, str]:
        if project_id == TEMPORARY_PROJECT or not project_id:
            return "", ""
        evidence = self.catalog.query(
            "SELECT database_id, database_sha256 FROM runs WHERE project_id=?"
            " AND database_id<>'' AND (solver LIKE '%Thermoddem%' OR solver LIKE '%LLNL%')"
            " ORDER BY created DESC LIMIT 1", (project_id,))
        if not evidence:
            return "", ""
        return str(evidence[0]["database_id"]), str(evidence[0]["database_sha256"])

    def _link_campaign_database(self, experiment: Experiment) -> None:
        database_id, sha = self._campaign_database(experiment.project_id)
        if not database_id:
            return
        self.catalog.execute(
            "UPDATE runs SET database_id=?, database_sha256=?"
            " WHERE experiment_id=? AND database_id=''",
            (database_id, sha, experiment.id))

    def _register_snapshot(self, milestones: Path, experiment: Experiment, run_id: str,
                           history: str, snapshot: dict[str, Any]) -> None:
        archive = snapshot.get("archive")
        if not archive:
            return
        archive_path = milestones / str(archive)
        if not archive_path.is_file():
            return
        time_s = _float(snapshot.get("time_s"))
        source = snapshot.get("source") or {}
        stage = str(source.get("field_stage") or f"{history}@{time_s}")
        checkpoint_id = str(source.get("checkpoint") or "")
        try:
            info = inspect_zip_member(archive_path, "cells.vti", stage=stage,
                                      time_s=time_s, deep=False)
        except Exception as exc:  # noqa: BLE001
            self.report.errors.append(f"snapshot {archive_path}: {exc}")
            return
        owner = run_id or checkpoint_id or stable_id("run", str(archive_path))
        if not self.catalog.get_run(owner):
            owner = self._ensure_snapshot_run(experiment, history, checkpoint_id, time_s, info)
        scenario_id = self._scenario_id(experiment.project_id, f"{experiment.name}:{history}")
        self.catalog.execute(
            "UPDATE runs SET experiment_id=?, scenario_id=?, accepted_s=?,"
            " grid=? WHERE id=?",
            (experiment.id, scenario_id, time_s,
             str(info.shape[0]) if info.shape else "", owner))
        self._register_field_set(owner, info, archive_path)
        # the companion face fluxes and streamlines are first-class artifacts
        for member in ("applied_faces.npz", "streamlines.vtp", "fields.json"):
            if self._zip_has(archive_path, member):
                artifact = Artifact(
                    id=stable_id("art", owner, str(archive_path), member), run_id=owner,
                    name=Path(member).name, title=f"{stage} · {member}",
                    path=f"{archive_path}::{member}",
                    kind="field" if member.endswith(".npz") else "vector",
                    sha256="", size_bytes=0, role="milestone",
                )
                self.catalog.upsert_artifact(artifact)
                self.report.artifacts += 1
        checkpoint = Checkpoint(
            id=stable_id("ckp", owner, str(archive_path)), run_id=owner,
            name=f"{history}@{int(time_s or 0)}", title=f"{stage}",
            path=str(archive_path), time_s=time_s, kind="milestone",
            sha256=str(snapshot.get("archive_sha256") or ""),
            meta={"history": history, "field_stage": stage,
                  "state_field_sha256": source.get("state_field_sha256"),
                  "applied_faces_sha256": source.get("applied_faces_sha256")},
        )
        self.catalog.upsert_checkpoint(checkpoint)
        self.report.checkpoints += 1

    def _ensure_snapshot_run(self, experiment: Experiment, history: str,
                             checkpoint_id: str, time_s: float | None,
                             info: Any) -> str:
        run_id = stable_id("mst", experiment.id, history, checkpoint_id or str(time_s))
        database_id, database_sha = self._campaign_database(experiment.project_id)
        run = Run(
            id=run_id, project_id=experiment.project_id,
            experiment_id=experiment.id,
            database_id=database_id, database_sha256=database_sha,
            scenario_id=self._scenario_id(experiment.project_id,
                                          f"{experiment.name}:{history}"),
            accepted_s=time_s,
            sample_id=self.catalog.scalar("SELECT id FROM samples WHERE project_id=? ORDER BY created LIMIT 1",
                                          (experiment.project_id,), ""),
            name=f"{history}@{int(time_s or 0)}",
            title=f"里程碑快照 {history} @ {int(time_s or 0)} s",
            kind=RunKind.PRODUCTION.value, status=RunStatus.COMPLETED.value,
            purpose="已发布里程碑快照（只读）", solver="FRReact native G1",
            software_version=str((experiment.spec or {}).get("release", "")),
            grid=str(info.shape[0] if info.shape else ""),
            output_dir=str(experiment.campaign_path), source="imported",
            params={"snapshot": True, "history": history, "time_s": time_s},
        )
        self.catalog.upsert_run(run)
        self.report.runs += 1
        return run_id

    @staticmethod
    def _zip_has(archive: Path, member: str) -> bool:
        import zipfile

        try:
            with zipfile.ZipFile(archive) as bundle:
                return member in bundle.namelist()
        except Exception:  # noqa: BLE001
            return False

    # -------------------------------------------------------------------- utils
    def _scenario_id(self, project_id: str, scenario: Any) -> str:
        name = str(scenario or "unassigned")
        return stable_id("scn", project_id, name)

    def _branch_title(self, branch: str, plan: Any) -> str:
        orders = {"1234": "B→MIX1→A→MIX2", "2341": "MIX1→A→MIX2→B",
                  "3412": "A→MIX2→B→MIX1", "4123": "MIX2→B→MIX1→A"}
        label = orders.get(branch, f"流体顺序 {branch}")
        stages = (plan or {}).get("stages") or []
        temperatures = [s.get("temperature_C") for s in stages if s.get("temperature_C") is not None]
        suffix = f" · {int(min(temperatures))}–{int(max(temperatures))} °C" if temperatures else ""
        return f"{label}{suffix}"

    def _database_for(self, solver_version: str) -> dict[str, Any] | None:
        """Match a solver string to a registered database without ambiguity.

        ``Thermoddem V1.10 / PhreeqcRM`` must map to Thermoddem, not to
        ``phreeqc.dat`` merely because "phreeqc" is a prefix of "PhreeqcRM".
        """
        text = solver_version.lower()
        rules = (
            ("thermoddem", ("thermoddem",)),
            ("llnl", ("llnl",)),
            ("pitzer", ("pitzer",)),
            ("phreeqc.dat", ("phreeqc.dat", "phreeqc_dat", "phreeqc")),
        )
        for token, needles in rules:
            if token not in text:
                continue
            for entry in self._databases:
                haystack = (str(entry.get("display_name") or "")
                            + " " + str(entry.get("database_id") or "")).lower()
                if not any(needle in haystack for needle in needles):
                    continue
                if token == "phreeqc.dat" and ("thermoddem" in haystack
                                               or "llnl" in haystack
                                               or "pitzer" in haystack):
                    continue
                return entry
        return None

    @staticmethod
    def _normalise_status(value: Any) -> RunStatus:
        if not value:
            return RunStatus.COMPLETED
        return STATUS_ALIASES.get(str(value).strip().upper(), RunStatus.COMPLETED)

    @staticmethod
    def _run_kind(manifest: dict[str, Any]) -> str:
        run_type = str(manifest.get("run_type") or "").lower()
        if run_type in ("diagnostic", "audit", "qualification"):
            return RunKind.DIAGNOSTIC.value
        if run_type in ("candidate", "sensitivity"):
            return RunKind.CANDIDATE.value
        return RunKind.PRODUCTION.value

    @staticmethod
    def _grid_of(params: dict[str, Any]) -> str:
        for key in ("event_settings", "schedule"):
            section = params.get(key)
            if isinstance(section, dict) and section.get("grid"):
                return str(section["grid"])
        return ""

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any] | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

"""SQLite catalog: the single index over scientific objects and their physical files.

The catalog never owns scientific data.  VTI/VTP/NPZ files, checkpoints and
manifests stay where the scientific kernels wrote them; the catalog stores ids,
relations, search facets and a cache of imported headers.  Deleting the catalog
must never damage a research store.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from .object_model import (
    AnalysisPlan, Artifact, Checkpoint, DatabaseRef, Experiment, FieldSet, Model,
    ModelRevision, Project, TEMPORARY_PROJECT, Run, Sample, Scenario, stable_id, utc_now,
)

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS projects(
  id TEXT PRIMARY KEY, name TEXT, title TEXT, kind TEXT, store_path TEXT,
  description TEXT, created TEXT, updated TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS project_titles(
  project_id TEXT PRIMARY KEY, title TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS samples(
  id TEXT PRIMARY KEY, project_id TEXT, name TEXT, title TEXT, source_path TEXT,
  shape_json TEXT, spacing_json TEXT, origin_json TEXT, created TEXT, updated TEXT,
  meta_json TEXT);
CREATE TABLE IF NOT EXISTS models(
  id TEXT PRIMARY KEY, project_id TEXT, sample_id TEXT, name TEXT, title TEXT,
  kind TEXT, created TEXT, updated TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS model_revisions(
  id TEXT PRIMARY KEY, model_id TEXT, name TEXT, title TEXT, revision INTEGER,
  content_hash TEXT, note TEXT, spec_json TEXT, created TEXT, updated TEXT,
  meta_json TEXT);
CREATE TABLE IF NOT EXISTS databases(
  id TEXT PRIMARY KEY, name TEXT, title TEXT, filename TEXT, sha256 TEXT,
  version TEXT, engine TEXT, source_path TEXT, elements_json TEXT,
  minerals_json TEXT, species_json TEXT, registered INTEGER, created TEXT,
  updated TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS experiments(
  id TEXT PRIMARY KEY, project_id TEXT, name TEXT, title TEXT, campaign_path TEXT,
  created TEXT, updated TEXT, spec_json TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS scenarios(
  id TEXT PRIMARY KEY, experiment_id TEXT, name TEXT, title TEXT, branch TEXT,
  created TEXT, updated TEXT, spec_json TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS runs(
  id TEXT PRIMARY KEY, project_id TEXT, sample_id TEXT, model_revision_id TEXT,
  scenario_id TEXT, experiment_id TEXT, name TEXT, title TEXT, kind TEXT,
  status TEXT, purpose TEXT, solver TEXT, software_version TEXT,
  database_id TEXT, database_sha256 TEXT, grid TEXT, output_dir TEXT,
  source TEXT, identity_hash TEXT, parent_run_id TEXT, parent_checkpoint TEXT,
  accepted_s REAL, error TEXT, started_at TEXT, finished_at TEXT,
  manifest_path TEXT, created TEXT, updated TEXT, params_json TEXT, meta_json TEXT);
CREATE INDEX IF NOT EXISTS idx_runs_project ON runs(project_id);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_identity ON runs(identity_hash);
CREATE TABLE IF NOT EXISTS run_stages(
  run_id TEXT, seq INTEGER, name TEXT, fluid TEXT, temperature_C REAL,
  duration_s REAL, accepted_s REAL, checkpoint TEXT, spec_json TEXT,
  PRIMARY KEY(run_id, seq));
CREATE TABLE IF NOT EXISTS checkpoints(
  id TEXT PRIMARY KEY, run_id TEXT, name TEXT, title TEXT, path TEXT, time_s REAL,
  kind TEXT, sha256 TEXT, created TEXT, updated TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS artifacts(
  id TEXT PRIMARY KEY, run_id TEXT, name TEXT, title TEXT, path TEXT, kind TEXT,
  sha256 TEXT, size_bytes INTEGER, role TEXT, created TEXT, updated TEXT,
  meta_json TEXT);
CREATE TABLE IF NOT EXISTS field_sets(
  id TEXT PRIMARY KEY, run_id TEXT, name TEXT, title TEXT, path TEXT,
  format TEXT, stage TEXT, time_s REAL, shape_json TEXT, origin_json TEXT,
  spacing_json TEXT, created TEXT, updated TEXT, meta_json TEXT);
CREATE INDEX IF NOT EXISTS idx_field_sets_run ON field_sets(run_id);
CREATE INDEX IF NOT EXISTS idx_checkpoints_run_kind ON checkpoints(run_id, kind);
CREATE TABLE IF NOT EXISTS variables(
  id TEXT PRIMARY KEY, field_set_id TEXT, run_id TEXT, key TEXT, name TEXT,
  title TEXT, unit TEXT, domain TEXT, dtype TEXT, shape_json TEXT,
  ncomp INTEGER, components_json TEXT, native INTEGER, comparable INTEGER,
  source TEXT, description TEXT, created TEXT, updated TEXT, meta_json TEXT);
CREATE INDEX IF NOT EXISTS idx_variables_key ON variables(key);
CREATE TABLE IF NOT EXISTS analyses(
  id TEXT PRIMARY KEY, project_id TEXT, name TEXT, title TEXT, spec_json TEXT,
  created TEXT, updated TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS templates(
  id TEXT PRIMARY KEY, kind TEXT, name TEXT, title TEXT, payload_json TEXT,
  created TEXT, updated TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS bookmarks(
  object_type TEXT, object_id TEXT, note TEXT, created TEXT,
  PRIMARY KEY(object_type, object_id));
CREATE TABLE IF NOT EXISTS tags(
  object_type TEXT, object_id TEXT, tag TEXT, created TEXT,
  PRIMARY KEY(object_type, object_id, tag));
CREATE TABLE IF NOT EXISTS run_overlays(
  run_id TEXT PRIMARY KEY, favorite INTEGER DEFAULT 0, archived INTEGER DEFAULT 0,
  note TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS import_cache(
  path TEXT PRIMARY KEY, signature TEXT, kind TEXT, payload_json TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS audit(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, actor TEXT, action TEXT,
  object_type TEXT, object_id TEXT, detail_json TEXT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS desktop_removed(
  kind TEXT NOT NULL, object_id TEXT NOT NULL, title TEXT, removed_at TEXT,
  PRIMARY KEY(kind,object_id));
CREATE VIEW IF NOT EXISTS desktop_projects AS SELECT * FROM projects p
  WHERE NOT EXISTS (SELECT 1 FROM desktop_removed d WHERE d.kind='project' AND d.object_id=p.id);
CREATE VIEW IF NOT EXISTS desktop_experiments AS SELECT * FROM experiments e
  WHERE EXISTS (SELECT 1 FROM desktop_projects p WHERE p.id=e.project_id)
  AND NOT EXISTS (SELECT 1 FROM desktop_removed d WHERE d.kind='experiment' AND d.object_id=e.id);
CREATE VIEW IF NOT EXISTS desktop_scenarios AS SELECT * FROM scenarios s
  WHERE EXISTS (SELECT 1 FROM desktop_experiments e WHERE e.id=s.experiment_id)
  AND NOT EXISTS (SELECT 1 FROM desktop_removed d WHERE d.kind='scenario' AND d.object_id=s.id);
CREATE VIEW IF NOT EXISTS desktop_runs AS SELECT * FROM runs r
  WHERE NOT EXISTS (SELECT 1 FROM desktop_removed d WHERE d.kind='run' AND d.object_id=r.id)
  AND NOT EXISTS (SELECT 1 FROM desktop_removed d WHERE d.kind='project' AND d.object_id=r.project_id);
CREATE VIEW IF NOT EXISTS desktop_fields AS SELECT * FROM field_sets f
  WHERE EXISTS (SELECT 1 FROM desktop_runs r WHERE r.id=f.run_id);
CREATE TABLE IF NOT EXISTS scan_sources(
  path TEXT PRIMARY KEY, kind TEXT, last_scan TEXT, status TEXT, detail TEXT);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _loads(value: Any, default: Any = None) -> Any:
    if value in (None, ""):
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


RUN_COLUMNS = [
    "id", "project_id", "sample_id", "model_revision_id", "scenario_id",
    "experiment_id", "name", "title", "kind", "status", "purpose", "solver",
    "software_version", "database_id", "database_sha256", "grid", "output_dir",
    "source", "identity_hash", "parent_run_id", "parent_checkpoint", "accepted_s",
    "error", "started_at", "finished_at", "manifest_path", "created", "updated",
]


class Catalog:
    """Thread-safe enough for one writer at a time + readers (WAL)."""

    def __init__(self, path: str | Path | None = None):
        from .. import paths

        paths.ensure_dirs()
        self.path = Path(path or paths.CATALOG_PATH)
        self._lock = threading.RLock()
        self._local = threading.local()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        from .version import CATALOG_SCHEMA_VERSION

        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if version > CATALOG_SCHEMA_VERSION:
            raise RuntimeError(
                f"科研目录版本 {version} 高于本程序支持的 {CATALOG_SCHEMA_VERSION}。"
                f"请升级 FRReact Desktop，或把 {self.path} 移开后重新扫描"
                "（目录可重建，原始科研数据不受影响）。")
        self._conn.executescript(SCHEMA)
        if version < CATALOG_SCHEMA_VERSION:
            self._conn.execute(f"PRAGMA user_version={CATALOG_SCHEMA_VERSION}")
        self._conn.commit()

    # ------------------------------------------------------------------ basics
    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            depth = getattr(self._local, "depth", 0)
            savepoint = f"desktop_transaction_{depth}"
            self._conn.execute(f"SAVEPOINT {savepoint}")
            self._local.depth = depth + 1
            try:
                yield self._conn
                self._conn.execute(f"RELEASE {savepoint}")
            except BaseException:
                self._conn.execute(f"ROLLBACK TO {savepoint}")
                self._conn.execute(f"RELEASE {savepoint}")
                raise
            finally:
                self._local.depth = depth

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Defer commits inside a logical operation (bulk import).

        Thousands of individual commits dominate scan time on WAL; batching one
        run at a time keeps the writer lock short while removing the fsync storm.
        """
        with self._lock:
            depth = getattr(self._local, "depth", 0)
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth = depth
                if depth == 0:
                    self._conn.commit()

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            if getattr(self._local, "depth", 0) == 0:
                self._conn.commit()
            return cur

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)))

    def scalar(self, sql: str, params: Iterable[Any] = (), default: Any = None) -> Any:
        rows = self.query(sql, params)
        if not rows:
            return default
        value = rows[0][0]
        return default if value is None else value

    def audit(self, action: str, object_type: str = "", object_id: str = "",
              detail: dict[str, Any] | None = None, actor: str = "researcher") -> None:
        self.execute(
            "INSERT INTO audit(ts,actor,action,object_type,object_id,detail_json)"
            " VALUES(?,?,?,?,?,?)",
            (utc_now(), actor, action, object_type, object_id, _json(detail or {})),
        )

    # ------------------------------------------------------------------ upserts
    def temporary_project(self) -> str:
        if not self.get_project(TEMPORARY_PROJECT):
            self.upsert_project(Project(id=TEMPORARY_PROJECT, name="unassigned-runs",
                title="临时项目", kind="temporary", description="导入清单尚未确认归属的计算。"))
        return TEMPORARY_PROJECT

    def upsert_project(self, project: Project) -> None:
        self.execute(
            "INSERT INTO projects(id,name,title,kind,store_path,description,created,updated,meta_json)"
            " VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET"
            " name=excluded.name,title=coalesce((SELECT title FROM project_titles"
            " WHERE project_id=excluded.id), excluded.title),kind=excluded.kind,"
            "store_path=excluded.store_path,description=excluded.description,"
            "updated=excluded.updated,meta_json=excluded.meta_json",
            (project.id, project.name, project.title, project.kind, project.store_path,
             project.description, project.created, project.updated, _json(project.meta)),
        )

    def rename_project(self, project_id: str, title: str) -> None:
        """Persist the local display title across native re-indexing, without moving CT inputs."""
        title = title.strip()
        if not title or not title.isprintable():
            raise ValueError("请填写单行项目名称。")
        with self.transaction():
            self.execute("INSERT INTO project_titles(project_id,title) VALUES(?,?) "
                         "ON CONFLICT(project_id) DO UPDATE SET title=excluded.title", (project_id,title))
            previous = self.get_project(project_id)
            if not previous:
                raise ValueError("项目不存在，请刷新。")
            if any((p["title"] or p["name"]).casefold() == title.casefold() and p["id"] != project_id
                   for p in self.list_projects(include_archive=True)):
                raise ValueError("项目名称已使用。")
            self.execute("UPDATE projects SET title=?,updated=? WHERE id=?", (title,utc_now(),project_id))
            self.audit("rename_project","project",project_id,{"before":previous["title"],"after":title})

    def upsert_sample(self, sample: Sample) -> None:
        self.execute(
            "INSERT INTO samples(id,project_id,name,title,source_path,shape_json,spacing_json,"
            "origin_json,created,updated,meta_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(id) DO UPDATE SET project_id=excluded.project_id,"
            "name=excluded.name,title=excluded.title,source_path=excluded.source_path,"
            "shape_json=excluded.shape_json,spacing_json=excluded.spacing_json,"
            "origin_json=excluded.origin_json,updated=excluded.updated,meta_json=excluded.meta_json",
            (sample.id, sample.project_id, sample.name, sample.title, sample.source_path,
             _json(list(sample.shape_xyz)) if sample.shape_xyz else None,
             _json(list(sample.spacing_m)) if sample.spacing_m else None,
             _json(list(sample.origin_m)) if sample.origin_m else None,
             sample.created, sample.updated, _json(sample.meta)),
        )

    def upsert_model(self, model: Model) -> None:
        self.execute(
            "INSERT INTO models(id,project_id,sample_id,name,title,kind,created,updated,meta_json)"
            " VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET"
            " project_id=excluded.project_id,sample_id=excluded.sample_id,name=excluded.name,"
            "title=excluded.title,kind=excluded.kind,updated=excluded.updated,"
            "meta_json=excluded.meta_json",
            (model.id, model.project_id, model.sample_id, model.name, model.title,
             model.kind, model.created, model.updated, _json(model.meta)),
        )

    def upsert_revision(self, revision: ModelRevision) -> None:
        self.execute(
            "INSERT INTO model_revisions(id,model_id,name,title,revision,content_hash,note,"
            "spec_json,created,updated,meta_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(id) DO UPDATE SET model_id=excluded.model_id,name=excluded.name,"
            "title=excluded.title,revision=excluded.revision,content_hash=excluded.content_hash,"
            "note=excluded.note,spec_json=excluded.spec_json,updated=excluded.updated,"
            "meta_json=excluded.meta_json",
            (revision.id, revision.model_id, revision.name, revision.title,
             revision.revision, revision.content_hash, revision.note,
             _json(revision.spec), revision.created, revision.updated, _json(revision.meta)),
        )

    def upsert_database(self, database: DatabaseRef) -> None:
        self.execute(
            "INSERT INTO databases(id,name,title,filename,sha256,version,engine,source_path,"
            "elements_json,minerals_json,species_json,registered,created,updated,meta_json)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET"
            " name=excluded.name,title=excluded.title,filename=excluded.filename,"
            "sha256=excluded.sha256,version=excluded.version,engine=excluded.engine,"
            "source_path=excluded.source_path,elements_json=excluded.elements_json,"
            "minerals_json=excluded.minerals_json,species_json=excluded.species_json,"
            "registered=excluded.registered,updated=excluded.updated,meta_json=excluded.meta_json",
            (database.id, database.name, database.title, database.filename, database.sha256,
             database.version, database.engine, database.source_path,
             _json(database.elements), _json(database.minerals), _json(database.species),
             int(database.registered), database.created, database.updated, _json(database.meta)),
        )

    def upsert_experiment(self, experiment: Experiment) -> None:
        self.execute(
            "INSERT INTO experiments(id,project_id,name,title,campaign_path,created,updated,"
            "spec_json,meta_json) VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET"
            " project_id=excluded.project_id,name=excluded.name,title=excluded.title,"
            "campaign_path=excluded.campaign_path,updated=excluded.updated,"
            "spec_json=excluded.spec_json,meta_json=excluded.meta_json",
            (experiment.id, experiment.project_id, experiment.name, experiment.title,
             experiment.campaign_path, experiment.created, experiment.updated,
             _json(experiment.spec), _json(experiment.meta)),
        )

    def upsert_scenario(self, scenario: Scenario) -> None:
        self.execute(
            "INSERT INTO scenarios(id,experiment_id,name,title,branch,created,updated,"
            "spec_json,meta_json) VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET"
            " experiment_id=excluded.experiment_id,name=excluded.name,title=excluded.title,"
            "branch=excluded.branch,updated=excluded.updated,spec_json=excluded.spec_json,"
            "meta_json=excluded.meta_json",
            (scenario.id, scenario.experiment_id, scenario.name, scenario.title,
             scenario.branch, scenario.created, scenario.updated,
             _json(scenario.spec), _json(scenario.meta)),
        )

    def upsert_run(self, run: Run) -> None:
        row = [getattr(run, col, None) for col in RUN_COLUMNS]
        row.append(_json(run.params))
        row.append(_json(run.meta if hasattr(run, "meta") else {}))
        placeholders = ",".join("?" for _ in RUN_COLUMNS)
        # Rescans may reconstruct a Run with a fresh timestamp. Keep the first registration.
        updates = ",".join(f"{c}=excluded.{c}" for c in RUN_COLUMNS if c not in ("id", "created"))
        self.execute(
            f"INSERT INTO runs({','.join(RUN_COLUMNS)},params_json,meta_json)"
            f" VALUES({placeholders},?,?) ON CONFLICT(id) DO UPDATE SET {updates},"
            "params_json=excluded.params_json,meta_json=excluded.meta_json",
            row,
        )

    def upsert_field_set(self, field_set: FieldSet) -> None:
        self.execute(
            "INSERT INTO field_sets(id,run_id,name,title,path,format,stage,time_s,shape_json,"
            "origin_json,spacing_json,created,updated,meta_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(id) DO UPDATE SET run_id=excluded.run_id,name=excluded.name,"
            "title=excluded.title,path=excluded.path,format=excluded.format,stage=excluded.stage,"
            "time_s=excluded.time_s,shape_json=excluded.shape_json,origin_json=excluded.origin_json,"
            "spacing_json=excluded.spacing_json,updated=excluded.updated,meta_json=excluded.meta_json",
            (field_set.id, field_set.run_id, field_set.name, field_set.title, field_set.path,
             field_set.format, field_set.stage, field_set.time_s,
             _json(list(field_set.shape)) if field_set.shape else None,
             _json(list(field_set.origin)) if field_set.origin else None,
             _json(list(field_set.spacing)) if field_set.spacing else None,
             field_set.created, field_set.updated, _json(field_set.meta)),
        )

    def upsert_variable(self, descriptor: Any, run_id: str = "") -> None:
        from .object_model import VariableDescriptor

        v: VariableDescriptor = descriptor
        vid = stable_id("var", v.field_set_id, v.key)
        self.execute(
            "INSERT INTO variables(id,field_set_id,run_id,key,name,title,unit,domain,dtype,"
            "shape_json,ncomp,components_json,native,comparable,source,description,created,"
            "updated,meta_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(id) DO UPDATE SET field_set_id=excluded.field_set_id,"
            "run_id=excluded.run_id,key=excluded.key,name=excluded.name,title=excluded.title,"
            "unit=excluded.unit,domain=excluded.domain,dtype=excluded.dtype,"
            "shape_json=excluded.shape_json,ncomp=excluded.ncomp,"
            "components_json=excluded.components_json,native=excluded.native,"
            "comparable=excluded.comparable,source=excluded.source,"
            "description=excluded.description,updated=excluded.updated,meta_json=excluded.meta_json",
            (vid, v.field_set_id, run_id or self.scalar(
                "SELECT run_id FROM field_sets WHERE id=?", (v.field_set_id,), ""),
             v.key, v.label, v.label, v.unit, v.domain, v.dtype,
             _json(list(v.shape)) if v.shape else None, v.ncomp, _json(v.components),
             int(v.native), int(v.comparable), v.source or "", v.description,
             utc_now(), utc_now(), "{}"),
        )

    def upsert_artifact(self, artifact: Artifact) -> None:
        self.execute(
            "INSERT INTO artifacts(id,run_id,name,title,path,kind,sha256,size_bytes,role,"
            "created,updated,meta_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(id) DO UPDATE SET run_id=excluded.run_id,name=excluded.name,"
            "title=excluded.title,path=excluded.path,kind=excluded.kind,sha256=excluded.sha256,"
            "size_bytes=excluded.size_bytes,role=excluded.role,updated=excluded.updated,"
            "meta_json=excluded.meta_json",
            (artifact.id, artifact.run_id, artifact.name, artifact.title, artifact.path,
             artifact.kind, artifact.sha256, artifact.size_bytes, artifact.role,
             artifact.created, artifact.updated, _json(artifact.meta)),
        )

    def upsert_checkpoint(self, checkpoint: Checkpoint) -> None:
        self.execute(
            "INSERT INTO checkpoints(id,run_id,name,title,path,time_s,kind,sha256,created,updated,"
            "meta_json) VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET"
            " run_id=excluded.run_id,name=excluded.name,title=excluded.title,path=excluded.path,"
            "time_s=excluded.time_s,kind=excluded.kind,sha256=excluded.sha256,"
            "updated=excluded.updated,meta_json=excluded.meta_json",
            (checkpoint.id, checkpoint.run_id, checkpoint.name, checkpoint.title,
             checkpoint.path, checkpoint.time_s, checkpoint.kind, checkpoint.sha256,
             checkpoint.created, checkpoint.updated, _json(checkpoint.meta)),
        )

    def upsert_run_stage(self, run_id: str, seq: int, stage: dict[str, Any]) -> None:
        boundary = stage.get("boundary") or {}
        self.execute(
            "INSERT INTO run_stages(run_id,seq,name,fluid,temperature_C,duration_s,"
            "accepted_s,checkpoint,spec_json) VALUES(?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(run_id,seq) DO UPDATE SET name=excluded.name,fluid=excluded.fluid,"
            "temperature_C=excluded.temperature_C,duration_s=excluded.duration_s,"
            "accepted_s=excluded.accepted_s,checkpoint=excluded.checkpoint,spec_json=excluded.spec_json",
            (run_id, seq, str(stage.get("name") or stage.get("fluid") or f"stage {seq + 1}"),
             str(stage.get("fluid") or ""), _num(stage.get("temperature_C")),
             _num(stage.get("duration_s")), _num(stage.get("accepted_s")),
             str(stage.get("checkpoint") or ""), _json(stage)),
        )
        _ = boundary

    # ------------------------------------------------------------------ queries
    def list_projects(self, *, include_archive: bool = False) -> list[sqlite3.Row]:
        """Current research projects by default.

        Historical projects quarantined during the SEM-3-only consolidation are
        stored with ``kind='archive'``; they are hidden unless a caller
        explicitly asks for them (archival/export tools).
        """
        if include_archive:
            return self.query("SELECT * FROM desktop_projects ORDER BY updated DESC, name")
        return self.query(
            "SELECT * FROM desktop_projects WHERE coalesce(kind,'')!='archive'"
            " ORDER BY updated DESC, name")

    def list_databases(self) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM databases ORDER BY registered DESC, name")

    def list_experiments(self) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM desktop_experiments ORDER BY updated DESC, name")

    def get_project(self, project_id: str) -> sqlite3.Row | None:
        rows = self.query("SELECT * FROM projects WHERE id=?", (project_id,))
        return rows[0] if rows else None

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        rows = self.query("SELECT * FROM runs WHERE id=?", (run_id,))
        return rows[0] if rows else None

    def get_field_set(self, field_set_id: str) -> sqlite3.Row | None:
        rows = self.query("SELECT * FROM field_sets WHERE id=?", (field_set_id,))
        return rows[0] if rows else None

    def list_runs(self, *, project_id: str | None = None, status: str | None = None,
                  kind: str | None = None, scenario_id: str | None = None,
                  database_id: str | None = None, sample_id: str | None = None,
                  model_revision_id: str | None = None,
                  grid: str | None = None, search: str | None = None,
                  time_min_s: float | None = None, time_max_s: float | None = None,
                  fluid: str | None = None,
                  temperature_min: float | None = None,
                  temperature_max: float | None = None,
                  mineral: str | None = None,
                  has_fields: bool | None = None,
                  observations: bool | None = None,
                  scientific_overview: bool = False,
                  include_archived_projects: bool = True,
                  limit: int = 500, offset: int = 0,
                  order: str = "created DESC") -> list[sqlite3.Row]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_archived_projects:
            clauses.append(
                "NOT EXISTS(SELECT 1 FROM projects p"
                " WHERE p.id=r.project_id AND p.kind='archive')")
        if observations is not None:
            clauses.append("COALESCE(json_extract(r.meta_json,'$.imported_ct_package'),0)=?")
            params.append(int(observations))
        if scientific_overview:
            clauses.append(
                "(COALESCE(o.favorite,0)=1 OR (COALESCE(o.archived,0)=0 AND ("
                " (r.source='desktop' AND r.kind<>'synthetic')"
                " OR json_extract(r.meta_json,'$.imported_ct_package')=1"
                " OR json_extract(r.meta_json,'$.campaign_role') IN ('geohistory','software_benchmark')"
                " OR json_extract(r.meta_json,'$.publication')=1"
                " OR EXISTS(SELECT 1 FROM checkpoints c WHERE c.run_id=r.id AND c.kind='milestone'))))")
        if project_id:
            clauses.append("r.project_id=?")
            params.append(project_id)
        if sample_id:
            clauses.append("r.sample_id=?")
            params.append(sample_id)
        if status:
            clauses.append("r.status=?")
            params.append(status)
        if kind:
            clauses.append("r.kind=?")
            params.append(kind)
        if scenario_id:
            clauses.append("r.scenario_id=?")
            params.append(scenario_id)
        if database_id:
            clauses.append("r.database_id=?")
            params.append(database_id)
        if model_revision_id:
            clauses.append("r.model_revision_id=?")
            params.append(model_revision_id)
        if grid:
            clauses.append("r.grid=?")
            params.append(str(grid))
        if time_min_s is not None:
            clauses.append("r.accepted_s >= ?")
            params.append(float(time_min_s))
        if time_max_s is not None:
            clauses.append("r.accepted_s <= ?")
            params.append(float(time_max_s))
        if fluid:
            clauses.append(
                "EXISTS(SELECT 1 FROM run_stages s WHERE s.run_id=r.id AND s.fluid=?)")
            params.append(fluid)
        if temperature_min is not None:
            clauses.append(
                "EXISTS(SELECT 1 FROM run_stages s WHERE s.run_id=r.id"
                " AND s.temperature_C >= ?)")
            params.append(float(temperature_min))
        if temperature_max is not None:
            clauses.append(
                "EXISTS(SELECT 1 FROM run_stages s WHERE s.run_id=r.id"
                " AND s.temperature_C <= ?)")
            params.append(float(temperature_max))
        if mineral:
            clauses.append(
                "EXISTS(SELECT 1 FROM variables v JOIN field_sets f ON f.id=v.field_set_id"
                " WHERE f.run_id=r.id AND v.key LIKE ?)")
            params.append(f"%mineral_%{mineral}%_mol%")
        if has_fields:
            clauses.append(
                "EXISTS(SELECT 1 FROM field_sets f WHERE f.run_id=r.id AND NOT coalesce(json_extract(f.meta_json,'$.source_unavailable'),0))")
        if search:
            clauses.append("(r.name LIKE ? OR r.title LIKE ? OR r.purpose LIKE ? OR r.solver LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        # sort keys are whitelisted
        allowed = {"created DESC", "created ASC", "accepted_s DESC", "name ASC", "status ASC"}
        order = order if order in allowed else "created DESC"
        return self.query(
            f"SELECT r.*, COALESCE(o.favorite,0) AS favorite, COALESCE(o.archived,0) AS archived,"
            f" (SELECT COUNT(*) FROM field_sets f WHERE f.run_id=r.id AND NOT coalesce(json_extract(f.meta_json,'$.source_unavailable'),0)) AS field_set_count"
            f" FROM desktop_runs r LEFT JOIN run_overlays o ON o.run_id=r.id {where}"
            f" ORDER BY {order} LIMIT ? OFFSET ?",
            params + [limit, offset],
        )

    def count_runs(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for row in self.query("SELECT status, COUNT(*) AS n FROM desktop_runs GROUP BY status"):
            result[row["status"]] = row["n"]
        return result

    def stages(self, run_id: str) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM run_stages WHERE run_id=? ORDER BY seq", (run_id,))

    def checkpoints(self, run_id: str) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM checkpoints WHERE run_id=? ORDER BY created", (run_id,))

    def artifacts(self, run_id: str) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM artifacts WHERE run_id=? ORDER BY kind, path", (run_id,))

    def field_sets(self, run_id: str) -> list[sqlite3.Row]:
        return self.query(
            "SELECT * FROM field_sets WHERE run_id=? AND NOT coalesce(json_extract(meta_json,'$.source_unavailable'),0) ORDER BY"
            " (json_extract(meta_json,'$.accepted_checkpoint') IS NULL),"
            " CASE WHEN json_extract(meta_json,'$.accepted_checkpoint') IS NOT NULL THEN -time_s END,"
            " time_s, stage, name", (run_id,))

    def variables(self, field_set_id: str) -> list[sqlite3.Row]:
        return self.query(
            "SELECT * FROM variables WHERE field_set_id=? ORDER BY domain, key", (field_set_id,))

    def comparable_field_sets(self, run_ids: list[str] | None = None) -> list[sqlite3.Row]:
        if run_ids:
            marks = ",".join("?" for _ in run_ids)
            return self.query(
                f"SELECT * FROM desktop_fields WHERE run_id IN ({marks}) AND NOT coalesce(json_extract(meta_json,'$.source_unavailable'),0) ORDER BY run_id, time_s",
                run_ids)
        return self.query("SELECT * FROM desktop_fields WHERE NOT coalesce(json_extract(meta_json,'$.source_unavailable'),0) ORDER BY run_id, time_s LIMIT 2000")

    def all_field_sets(self, limit: int = 5000) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM desktop_fields WHERE NOT coalesce(json_extract(meta_json,'$.source_unavailable'),0) ORDER BY run_id, time_s LIMIT ?", (limit,))

    def runs_with_stages(self, project_id: str | None = None) -> list[sqlite3.Row]:
        if project_id:
            return self.query(
                "SELECT r.* FROM desktop_runs r WHERE r.project_id=? AND EXISTS"
                "(SELECT 1 FROM run_stages s WHERE s.run_id=r.id) ORDER BY r.created",
                (project_id,))
        return self.query(
            "SELECT r.* FROM desktop_runs r WHERE EXISTS"
            "(SELECT 1 FROM run_stages s WHERE s.run_id=r.id) ORDER BY r.created")

    def summaries(self) -> dict[str, Any]:
        counts = self.count_runs()
        return {
            "projects": self.scalar("SELECT COUNT(*) FROM desktop_projects", default=0),
            "samples": self.scalar("SELECT COUNT(*) FROM samples", default=0),
            "models": self.scalar("SELECT COUNT(*) FROM models", default=0),
            "revisions": self.scalar("SELECT COUNT(*) FROM model_revisions", default=0),
            "databases": self.scalar("SELECT COUNT(*) FROM databases", default=0),
            "experiments": self.scalar("SELECT COUNT(*) FROM desktop_experiments", default=0),
            "scenarios": self.scalar("SELECT COUNT(*) FROM desktop_scenarios", default=0),
            "runs": self.scalar("SELECT COUNT(*) FROM desktop_runs", default=0),
            "completed": counts.get("COMPLETED", 0),
            "running": counts.get("RUNNING", 0),
            "field_sets": self.scalar("SELECT COUNT(*) FROM desktop_fields WHERE NOT coalesce(json_extract(meta_json,'$.source_unavailable'),0)", default=0),
            "variables": self.scalar("SELECT COUNT(*) FROM variables v JOIN desktop_fields f ON v.field_set_id=f.id WHERE NOT coalesce(json_extract(f.meta_json,'$.source_unavailable'),0)", default=0),
            "analyses": self.scalar("SELECT COUNT(*) FROM analyses", default=0),
            "by_status": counts,
        }

    def find_reusable(self, identity_hash: str, excluding: str = "") -> sqlite3.Row | None:
        rows = self.query(
            "SELECT * FROM runs WHERE identity_hash=? AND status='COMPLETED'"
            " AND id<>? ORDER BY created DESC LIMIT 1",
            (identity_hash, excluding),
        )
        return rows[0] if rows else None

    def find_identity_any(self, identity_hash: str) -> list[sqlite3.Row]:
        return self.query(
            "SELECT * FROM runs WHERE identity_hash=? ORDER BY created DESC", (identity_hash,))

    def run_params(self, run_id: str) -> dict[str, Any]:
        row = self.get_run(run_id)
        return _loads(row["params_json"], {}) if row else {}

    # ------------------------------------------------------------------ overlays
    def set_overlay(self, run_id: str, *, favorite: bool | None = None,
                    archived: bool | None = None, note: str | None = None) -> None:
        current = self.query("SELECT * FROM run_overlays WHERE run_id=?", (run_id,))
        fav = int(current[0]["favorite"]) if current else 0
        arc = int(current[0]["archived"]) if current else 0
        if favorite is not None:
            fav = int(favorite)
        if archived is not None:
            arc = int(archived)
        self.execute(
            "INSERT INTO run_overlays(run_id,favorite,archived,note,updated) VALUES(?,?,?,?,?)"
            " ON CONFLICT(run_id) DO UPDATE SET favorite=excluded.favorite,"
            "archived=excluded.archived,note=excluded.note,updated=excluded.updated",
            (run_id, fav, arc, note if note is not None else (current[0]["note"] if current else ""),
             utc_now()),
        )

    # ------------------------------------------------------------------ cache
    def cached_import(self, path: str, signature: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM import_cache WHERE path=?", (path,))
        if not rows or rows[0]["signature"] != signature:
            return None
        return _loads(rows[0]["payload_json"], None)

    def store_import(self, path: str, signature: str, kind: str, payload: dict[str, Any]) -> None:
        self.execute(
            "INSERT INTO import_cache(path,signature,kind,payload_json,updated) VALUES(?,?,?,?,?)"
            " ON CONFLICT(path) DO UPDATE SET signature=excluded.signature,kind=excluded.kind,"
            "payload_json=excluded.payload_json,updated=excluded.updated",
            (path, signature, kind, _json(payload), utc_now()),
        )

    def record_scan(self, path: str, kind: str, status: str, detail: str = "") -> None:
        self.execute(
            "INSERT INTO scan_sources(path,kind,last_scan,status,detail) VALUES(?,?,?,?,?)"
            " ON CONFLICT(path) DO UPDATE SET last_scan=excluded.last_scan,"
            "status=excluded.status,detail=excluded.detail",
            (path, kind, utc_now(), status, detail[:2000]),
        )

    def save_analysis(self, plan: AnalysisPlan) -> None:
        self.execute(
            "INSERT INTO analyses(id,project_id,name,title,spec_json,created,updated,meta_json)"
            " VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET project_id=excluded.project_id,"
            "name=excluded.name,title=excluded.title,spec_json=excluded.spec_json,"
            "updated=excluded.updated,meta_json=excluded.meta_json",
            (plan.id, plan.project_id, plan.name, plan.title, _json(plan.spec),
             plan.created, plan.updated, _json(plan.meta)),
        )

    def list_analyses(self, project_id: str | None = None) -> list[sqlite3.Row]:
        if project_id:
            return self.query("SELECT * FROM analyses WHERE project_id=? ORDER BY updated DESC",
                              (project_id,))
        return self.query("SELECT * FROM analyses ORDER BY updated DESC")

    def save_template(self, kind: str, name: str, payload: dict[str, Any],
                      title: str = "") -> str:
        tid = stable_id("tpl", kind, name)
        self.execute(
            "INSERT INTO templates(id,kind,name,title,payload_json,created,updated,meta_json)"
            " VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,"
            "payload_json=excluded.payload_json,updated=excluded.updated",
            (tid, kind, name, title or name, _json(payload), utc_now(), utc_now(), "{}"),
        )
        return tid

    def list_templates(self, kind: str | None = None) -> list[sqlite3.Row]:
        if kind:
            return self.query("SELECT * FROM templates WHERE kind=? ORDER BY name", (kind,))
        return self.query("SELECT * FROM templates ORDER BY kind, name")

    @staticmethod
    def decode(row: sqlite3.Row, *json_fields: str) -> dict[str, Any]:
        data = dict(row)
        for field in json_fields:
            key = f"{field}_json" if f"{field}_json" in data else field
            if key in data:
                data[field] = _loads(data[key], {})
        return data


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

#!/usr/bin/env python3
"""The single ProjectResultStore.

Every scientific output of a B-side project is written below

    <projects_root>/<project_id>/results/<run_id>/

so that no module has to concatenate result paths itself.  The store records a
manifest with project/run/scenario IDs, A-package and input hashes, solver and
software versions, creation time and the output directory.  Folder names alone
are never accepted as provenance.
"""
from __future__ import annotations

import datetime as dt
import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager, ExitStack
from pathlib import Path
from typing import Any, Iterable, Mapping
from ctpro_version import VERSION

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'research' / 'projects'
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
RUN_SUBDIRS = ("fields", "tables", "figures", "diagnostics", "logs",
               "metadata", "exports", "solver", "analysis")
FIGURE_EXT = {".pdf", ".svg", ".png", ".tif", ".tiff"}


class StoreError(RuntimeError):
    """Raised when a result would leave its project or lacks provenance."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(value: str, kind: str) -> str:
    text = str(value or "").strip()
    if not NAME_RE.fullmatch(text):
        raise StoreError(f"invalid {kind}: {text!r}")
    return text


@contextmanager
def _path_lock(path: Path, *, wait_for_slot=False):
    """Serialize a manifest read/modify/write across GUI and scientific workers."""
    path.parent.mkdir(parents=True,exist_ok=True)
    lock=path.with_name(path.name+'.lock')
    with ExitStack() as streams:
        stream=streams.enter_context(lock.open('a+b'))
        if os.name=='nt':
            import msvcrt
            if stream.tell()==0:stream.write(b'\0');stream.flush()
            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(),msvcrt.LK_LOCK,1)
                    break
                except OSError as error:
                    if not wait_for_slot or error.errno not in (errno.EACCES,errno.EAGAIN,errno.EDEADLK):
                        raise
        else:
            import fcntl
            # A coordinator started before relocation reopens its original slot
            # at each stage. Fresh callers must serialize with that inode too.
            if path.name=='v250_native_compute':
                root=Path(__file__).resolve().parents[2]
                if path.parent.resolve()==root/'research/projects':
                    former=root/'ctpro_projects/projects'/lock.name
                    try:
                        previous=streams.enter_context(former.open('rb'))
                    except FileNotFoundError:
                        previous=None
                    if previous is not None and not os.path.samestat(os.fstat(previous.fileno()),os.fstat(stream.fileno())):
                        fcntl.flock(previous.fileno(),fcntl.LOCK_EX)
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX)
        try:yield
        finally:
            if os.name=='nt':
                stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                                         prefix='.'+path.name+'.',suffix='.tmp',delete=False) as stream:
            tmp=Path(stream.name)
            json.dump(data,stream,indent=2,ensure_ascii=False);stream.write('\n')
            stream.flush();os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


class ProjectResultStore:
    """Content-addressed, per-project result storage."""

    def __init__(self, root: str | Path | None = None,
                 software_version: str | None = None):
        self.root = Path(root or os.environ.get("CTPRO_PROJECTS_ROOT")
                         or DEFAULT_ROOT).expanduser().resolve()
        self.software_version = software_version or VERSION

    # ------------------------------------------------------------------ paths
    def project_dir(self, project_id: str) -> Path:
        pid = _safe_name(project_id, "project_id")
        path = (self.root / pid).resolve()
        if self.root not in path.parents:
            raise StoreError(f"project escapes projects root: {project_id}")
        if not path.is_dir():
            raise StoreError(f"project not found: {path}")
        return path

    def results_root(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "results"

    def run_dir(self, project_id: str, run_id: str, must_exist: bool = True) -> Path:
        rid = _safe_name(run_id, "run_id")
        path = (self.results_root(project_id) / rid).resolve()
        if self.results_root(project_id) not in path.parents:
            raise StoreError(f"run escapes results root: {run_id}")
        if must_exist and not path.is_dir():
            raise StoreError(f"run not found: {path}")
        return path

    # ------------------------------------------------------------------- runs
    def create_run(self, project_id: str, *, scenario_id: str,
                   title: str, run_type: str = "analysis",
                   run_id: str | None = None,
                   source_package: str | None = None,
                   source_package_sha256: str | None = None,
                   input_hashes: Mapping[str, str] | None = None,
                   solver_version: str | None = None,
                   status: str = "CREATED",
                   parameters: Mapping[str, Any] | None = None,
                   incremental_latest: bool = False) -> dict:
        project = self.project_dir(project_id)
        if not scenario_id:
            raise StoreError("scenario_id is required")
        rid = _safe_name(run_id or f"{run_type}_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%f')}",
                         "run_id")
        out = self.results_root(project_id) / rid
        if out.exists():
            raise StoreError(f"run already exists: {out}")
        for sub in RUN_SUBDIRS:
            (out / sub).mkdir(parents=True, exist_ok=False)
        receipt_path = project / "input/import_receipt.json"
        receipt = _read_json(receipt_path, {}) or {}
        explicit_package = source_package is not None
        if source_package is None:
            source_package = receipt.get("source_package")
        package_hash = source_package_sha256
        hash_origin = "caller" if package_hash else None
        unavailable = None
        receipt_hash = receipt.get("source_package_sha256") or receipt.get("source_package_hash")
        # A moved project must not open a historical absolute source to recover
        # a hash already frozen in its import receipt.
        if not package_hash and receipt_hash and (not explicit_package or source_package == receipt.get("source_package")):
            package_hash = receipt_hash
            hash_origin = "import_receipt"
        if not package_hash and source_package:
            package_path = Path(source_package).expanduser()
            if not package_path.is_absolute():
                package_path = project / package_path
            try:
                if package_path.is_file():
                    package_hash = sha256_file(package_path)
                    hash_origin = "computed_source_file"
                else:
                    unavailable = "source package file is not accessible; historical path retained as provenance only"
            except OSError as exc:
                unavailable = "source package file cannot be read: " + type(exc).__name__
        if not package_hash and unavailable is None:
            unavailable = "no source package hash or accessible source package was supplied or recorded in import receipt"
        recorded_inputs = dict(input_hashes or {})
        if receipt_path.is_file():
            recorded_inputs.setdefault("input/import_receipt.json", sha256_file(receipt_path))
        manifest = {
            "schema": "ctpro-project-run/1.0",
            "project_id": project_id,
            "project_path": str(project),
            "run_id": rid,
            "scenario_id": str(scenario_id),
            "run_type": run_type,
            "title": title,
            "status": status,
            "source_package": source_package,
            "source_package_hash": package_hash,
            "source_package_hash_origin": hash_origin,
            "source_package_hash_unavailable_reason": unavailable,
            "input_hashes": recorded_inputs,
            "solver_version": solver_version,
            "software_version": self.software_version,
            "creation_time": utc_now(),
            "output_directory": str(out),
            "artifacts": [],
            "figures": [],
            "parameters": dict(parameters or {}),
        }
        _write_json(out / "run_manifest.json", manifest)
        self._update_latest(project_id, rid, new_run=manifest if incremental_latest else None)
        return manifest

    def read_manifest(self, project_id: str, run_id: str) -> dict:
        path = self.run_dir(project_id, run_id) / "run_manifest.json"
        data = _read_json(path)
        if not data:
            raise StoreError(f"run manifest missing: {path}")
        data['recorded_output_directory'] = data.get('output_directory')
        data['output_directory'] = str(path.parent)
        data['project_path'] = str(self.project_dir(project_id))
        return data

    def update_run(self, project_id: str, run_id: str, **fields) -> dict:
        with _path_lock(self.run_dir(project_id,run_id)/'run_manifest.json'):
            manifest = self.read_manifest(project_id, run_id)
            manifest.update(fields)
            manifest["updated_time"] = utc_now()
            _write_json(self.run_dir(project_id, run_id) / "run_manifest.json", manifest)
            return manifest

    def list_runs(self, project_id: str, *, verify_dependencies: bool = True) -> list[dict]:
        root = self.results_root(project_id)
        runs = []
        if not root.is_dir():
            return runs
        archived = set()
        if self.software_version == '2.0-candidate':
            from .resource_trash import hidden_runs
            archived = hidden_runs(self.root, project_id)
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name in archived:
                continue
            manifest = _read_json(child / "run_manifest.json")
            if manifest:
                manifest['recorded_output_directory'] = manifest.get('output_directory')
                manifest['output_directory'] = str(child.resolve())
                manifest['project_path'] = str(self.project_dir(project_id))
                if verify_dependencies:
                    from .dependencies import run_validity
                    manifest['dependency_validity']=run_validity(self.project_dir(project_id),manifest)
                manifest["n_figures"] = len(manifest.get("figures") or [])
                runs.append(manifest)
        known = {r.get("run_id") for r in runs}
        # Legacy solver attempts written before the run store existed live in
        # results/flow/<case>/attempt_N.  They are exposed read-only instead of
        # being hidden from the GUI.
        flow = root / "flow"
        if flow.is_dir():
            for case in sorted(flow.iterdir()):
                if not case.is_dir():
                    continue
                for attempt in sorted(case.glob("attempt_*")):
                    summary_path = attempt / "summary.json"
                    job_path = attempt / "job.json"
                    if not summary_path.is_file() and not job_path.is_file():
                        continue
                    rid = "legacy_" + re.sub(r"[^A-Za-z0-9_.-]+", "_",
                                             f"{case.name}_{attempt.name}")
                    if rid in known:
                        continue
                    try:
                        summary = _read_json(summary_path, {}) or {}
                        job = _read_json(job_path, {}) or {}
                        if not summary:
                            st = job.get("status") or "INCOMPLETE_NO_SUMMARY"
                            if st in ("RUNNING", "QUEUED", "QUEUED_WAITING_FOR_SLOT", "CANCELLING"):
                                st = "INCOMPLETE_NO_SUMMARY"
                            summary = {"status": st}
                        mtime = dt.datetime.fromtimestamp(
                            (summary_path if summary_path.is_file() else attempt).stat().st_mtime,
                            dt.timezone.utc).replace(microsecond=0).isoformat()
                    except Exception:
                        summary, mtime = {}, utc_now()
                    runs.append({
                        "schema": "ctpro-project-run/1.0",
                        "project_id": project_id,
                        "run_id": rid,
                        "scenario_id": summary.get("case_id") or case.name,
                        "run_type": "solver_attempt",
                        "title": f"Legacy solver attempt {case.name}/{attempt.name}",
                        "status": summary.get("status") or "UNKNOWN",
                        "source_package": None,
                        "source_package_hash": None,
                        "input_hashes": {},
                        "solver_version": None,
                        "software_version": "legacy",
                        "creation_time": mtime,
                        "output_directory": str(attempt),
                        "legacy": True,
                        "artifacts": [{"path": "summary.json", "kind": "summary"}],
                        "figures": [],
                        "n_figures": 0,
                    })
                    known.add(rid)
        runs.sort(key=lambda m: m.get("creation_time") or "", reverse=True)
        return runs

    def latest(self, project_id: str) -> dict:
        root = self.results_root(project_id)
        latest = _read_json(root / "latest.json", {}) or {}
        if self.software_version != '2.0-candidate':
            return latest
        from .resource_trash import hidden_runs
        archived = hidden_runs(self.root, project_id)
        if not archived:
            return latest
        latest['runs'] = [r for r in latest.get('runs', []) if r.get('run_id') not in archived]
        if latest.get('latest_run') in archived:
            latest['latest_run'] = next((row['run_id'] for row in latest['runs']), None)
            latest['latest_figure'] = None
        return latest

    def delete_run(self, project_id: str, run_id: str) -> dict:
        """Permanently delete one canonical run directory and update latest.json.

        Legacy solver attempts (results/flow/...) have no run_manifest and are
        refused: they are read-only records, not canonical runs.
        """
        run = self.run_dir(project_id, run_id)
        if not (run / "run_manifest.json").is_file():
            raise StoreError("legacy attempt is read-only and cannot be deleted here")
        deleted_path = str(run)
        def _onerror(func, path, exc):
            try:
                os.chmod(path, 0o700)
                func(path)
            except Exception:
                raise
        shutil.rmtree(run, onerror=_onerror)
        latest_path = self.results_root(project_id) / "latest.json"
        with _path_lock(latest_path):
            data = _read_json(latest_path, {}) or {}
            remaining = self.list_runs(project_id)
            if data.get("latest_run") == run_id:
                data["latest_run"] = remaining[0]["run_id"] if remaining else None
                data["latest_figure"] = None
            data["project_id"] = project_id
            data["runs"] = [{"run_id": r["run_id"], "title": r.get("title"),
                             "status": r.get("status"),
                             "creation_time": r.get("creation_time")} for r in remaining]
            data["updated_utc"] = utc_now()
            _write_json(latest_path, data)
        return {"run_id": run_id, "deleted_path": deleted_path, "permanent": True}

    def _update_latest(self, project_id: str, run_id: str,
                       figure: dict | None = None, *, new_run: dict | None = None) -> None:
        path = self.results_root(project_id) / "latest.json"
        with _path_lock(path):
            data = _read_json(path, {}) or {}
            data.setdefault("project_id", project_id)
            data["latest_run"] = run_id
            data["updated_utc"] = utc_now()
            if figure:
                data["latest_figure"] = figure
            # This index contains display metadata only. Result consumers verify their
            # source dependencies when reading the relevant run or artifact.
            indexed = data.get("runs")
            if new_run is not None and isinstance(indexed, list):
                runs = [new_run, *(row for row in indexed if row["run_id"] != run_id)]
            else:
                runs = self.list_runs(project_id, verify_dependencies=False)
            data["runs"] = [{key: row.get(key) for key in ("run_id", "title", "status", "creation_time")}
                            for row in runs]
            _write_json(path, data)

    # -------------------------------------------------------------- artifacts
    def _artifact_path(self, project_id: str, run_id: str, sub: str,
                       name: str) -> Path:
        if sub not in RUN_SUBDIRS:
            raise StoreError(f"invalid run subdirectory: {sub}")
        run = self.run_dir(project_id, run_id)
        clean = Path(str(name)).name
        if not clean or clean.startswith("."):
            raise StoreError(f"invalid artifact name: {name}")
        path = (run / sub / clean).resolve()
        if run not in path.parents:
            raise StoreError("artifact escapes run directory")
        return path

    def _describe_artifact(self, project_id: str, run_id: str, path: Path, kind: str) -> dict:
        rel = path.relative_to(self.run_dir(project_id, run_id)).as_posix()
        return {"path": rel, "kind": kind, "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size}

    def _commit_artifacts(self, project_id: str, run_id: str, records: list[dict], *,
                          replace: bool = True) -> None:
        incoming = {record["path"]: record for record in records}
        if len(incoming) != len(records):
            raise StoreError("duplicate paths in artifact registration")
        path = self.run_dir(project_id, run_id) / "run_manifest.json"
        with _path_lock(path):
            manifest = self.read_manifest(project_id, run_id)
            previous = manifest.get("artifacts", [])
            if not replace:
                for row in previous:
                    key = row.get("path")
                    if key in incoming and row != incoming[key]:
                        raise StoreError(f"registered artifact has different content: {key}")
                if all(record in previous for record in records):
                    return
            manifest["artifacts"] = [row for row in previous if row.get("path") not in incoming] + records
            manifest["updated_time"] = utc_now()
            _write_json(path, manifest)

    def _record(self, project_id: str, run_id: str, sub: str, path: Path,
                kind: str, meta: Mapping[str, Any] | None = None) -> dict:
        record = self._describe_artifact(project_id, run_id, path, kind)
        if meta:
            record.update(dict(meta))
        self._commit_artifacts(project_id, run_id, [record])
        return record

    def save_field(self, project_id: str, run_id: str, name: str,
                   data: bytes | Path | Any, *, meta: Mapping[str, Any] | None = None) -> dict:
        path = self._artifact_path(project_id, run_id, "fields", name)
        if isinstance(data, (bytes, bytearray)):
            path.write_bytes(bytes(data))
        elif isinstance(data, Path):
            shutil.copyfile(data, path)
        else:  # numpy array or dict of arrays
            import numpy as np
            if isinstance(data, dict):
                with path.open("wb") as fh:
                    np.savez_compressed(fh, **data)
            else:
                with path.open("wb") as fh:
                    np.save(fh, np.asarray(data))
        return self._record(project_id, run_id, "fields", path, "field", meta)

    def save_table(self, project_id: str, run_id: str, name: str,
                   rows: Iterable[Mapping[str, Any]] | Path | str,
                   *, meta: Mapping[str, Any] | None = None) -> dict:
        path = self._artifact_path(project_id, run_id, "tables", name)
        if isinstance(rows, Path):
            shutil.copyfile(rows, path)
        elif isinstance(rows, str):
            path.write_text(rows, encoding="utf-8")
        else:
            import csv
            rows = list(rows)
            # Stage-specific reservoir and feedback measurements may first appear after A0.
            fields = list(dict.fromkeys(key for row in rows for key in row))
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        return self._record(project_id, run_id, "tables", path, "table", meta)

    def save_diagnostic(self, project_id: str, run_id: str, name: str,
                        data: Mapping[str, Any] | Path | str,
                        *, meta: Mapping[str, Any] | None = None) -> dict:
        path = self._artifact_path(project_id, run_id, "diagnostics", name)
        if isinstance(data, Path):
            shutil.copyfile(data, path)
        elif isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            _write_json(path, data)
        return self._record(project_id, run_id, "diagnostics", path, "diagnostic", meta)

    def save_log(self, project_id: str, run_id: str, name: str,
                 text: str, *, meta: Mapping[str, Any] | None = None) -> dict:
        path = self._artifact_path(project_id, run_id, "logs", name)
        path.write_text(text, encoding="utf-8")
        return self._record(project_id, run_id, "logs", path, "log", meta)

    def save_manifest(self, project_id: str, run_id: str,
                      extra: Mapping[str, Any]) -> dict:
        return self.update_run(project_id,run_id,**dict(extra))

    # ---------------------------------------------------------------- figures
    def save_figure(self, project_id: str, run_id: str, figure_id: str,
                    files: Mapping[str, Path], *, result_md: str,
                    manifest: Mapping[str, Any],
                    extra_files: Mapping[str, Path] | None = None,
                    overwrite: bool = True) -> dict:
        fid = _safe_name(figure_id, "figure_id")
        run = self.run_dir(project_id, run_id)
        dest = run / "figures" / fid
        if dest.exists():
            if not overwrite:
                raise StoreError(f"figure already exists: {dest}")
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        written = {}
        for ext, src in files.items():
            key = ext.lower().lstrip(".")
            if key not in {"pdf", "svg", "png", "tif", "tiff"}:
                raise StoreError(f"unsupported figure format: {ext}")
            src = Path(src)
            if not src.is_file():
                raise StoreError(f"figure file missing: {src}")
            target = dest / f"{fid}.{key}"
            shutil.copyfile(src, target)
            written[key] = {"path": target.relative_to(run).as_posix(),
                            "sha256": sha256_file(target),
                            "size_bytes": target.stat().st_size}
        extras = {}
        for name, src in (extra_files or {}).items():
            clean = Path(str(name)).name
            if clean != name or clean.startswith("."):
                raise StoreError(f"invalid attachment name: {name}")
            src = Path(src)
            if not src.is_file():
                raise StoreError(f"attachment missing: {src}")
            shutil.copyfile(src, dest / clean)
            extras[clean] = {"sha256": sha256_file(dest / clean),
                             "size_bytes": (dest / clean).stat().st_size}
        (dest / "result.md").write_text(result_md, encoding="utf-8")
        fig_manifest = dict(manifest)
        fig_manifest.update({
            "schema": "ctpro-figure-manifest/1.0",
            "figure_id": fid,
            "project_id": project_id,
            "run_id": run_id,
            "files": written,
            "attachments": extras,
            "result_md": (dest / "result.md").relative_to(run).as_posix(),
        })
        _write_json(dest / "figure_manifest.json", fig_manifest)
        record = {
            "figure_id": fid,
            "title": fig_manifest.get("title"),
            "status": fig_manifest.get("scientific_status"),
            "directory": dest.relative_to(run).as_posix(),
            "files": written,
            "result_md": fig_manifest["result_md"],
        }
        sidecars = []
        if self.software_version == '2.0-candidate':
            for name in (*extras, 'figure_manifest.json', 'result.md'):
                path = dest / name
                sidecars.append({"path": path.relative_to(run).as_posix(), "sha256": sha256_file(path),
                                 "size_bytes": path.stat().st_size, "kind": "figure_bundle"})
        with _path_lock(run/'run_manifest.json'):
            run_manifest = self.read_manifest(project_id, run_id)
            figures = [f for f in run_manifest.get("figures", [])
                       if f.get("figure_id") != fid]
            figures.append(record)
            run_manifest["figures"] = figures
            if sidecars:
                prefix = record["directory"] + "/"
                remaining = [a for a in run_manifest.get("artifacts", [])
                             if not (a.get("kind") == "figure_bundle" and a["path"].startswith(prefix))]
                run_manifest["artifacts"] = remaining + sidecars
            run_manifest["updated_time"] = utc_now()
            _write_json(run / "run_manifest.json", run_manifest)
        self._update_latest(project_id, run_id,
                            {"run_id": run_id, "figure_id": fid,
                             "png": written.get("png", {}).get("path")})
        return record

    def figure_dir(self, project_id: str, run_id: str, figure_id: str) -> Path:
        return self.run_dir(project_id, run_id) / "figures" / _safe_name(
            figure_id, "figure_id")

    # ----------------------------------------------------------------- export
    def export_run(self, project_id: str, run_id: str, destination: str | Path) -> dict:
        src = self.run_dir(project_id, run_id)
        dest = Path(destination).expanduser().resolve()
        if dest == src.resolve() or src.resolve() in dest.parents:
            raise StoreError("export destination must be outside the source run")
        if dest.exists():
            if not dest.is_dir() or any(dest.iterdir()):
                raise StoreError(f"export destination already exists and is not empty: {dest}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
        from .export_dependencies import export_dependencies
        dependencies = export_dependencies(self.project_dir(project_id), run_id, dest / "dependency_bundle")
        shutil.copytree(src, dest, dirs_exist_ok=True)
        files = []
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                files.append({"path": path.relative_to(dest).as_posix(),
                              "sha256": sha256_file(path),
                              "size_bytes": path.stat().st_size})
        record = {"schema": "ctpro-result-export/1.0",
                  "project_id": project_id, "run_id": run_id,
                  "exported_utc": utc_now(), "destination": str(dest),
                  "files": files, "dependency_refs": dependencies}
        _write_json(dest / "export_manifest.json", record)
        return record

    # ------------------------------------------------------------------ stats
    def project_summary(self, project_id: str) -> dict:
        project = self.project_dir(project_id)
        latest = self.latest(project_id)
        runs = self.list_runs(project_id)
        n_fig = sum(len(r.get("figures") or []) for r in runs)
        return {"project_id": project_id, "path": str(project),
                "results_root": str(self.results_root(project_id)),
                "n_runs": len(runs), "n_figures": n_fig,
                "latest_run": latest.get("latest_run"),
                "latest_figure": latest.get("latest_figure"),
                "runs": runs}

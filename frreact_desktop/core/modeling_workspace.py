"""Offline project workspace for desktop modeling decisions.

The workspace stores temporary or user working copies only.  It never writes a
formal revision, request, A0, checkpoint, result or archive.  Files are saved
atomically with a checksum envelope and one previous-good backup, can be
reopened/recovered, and can export CT cell inventories to CSV after verifying
the recorded SHA-256 of the read-only CT arrays.
"""
from __future__ import annotations

from copy import deepcopy
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
PROJECT_SCHEMA = "frreact.modeling-project/1"
PROJECT_SCHEMA_PREFIX = "frreact.modeling-project/"
EXPORT_SCHEMA = "frreact.cell-export/1"

# Directories that hold formal inputs, results, endpoints, requests, A0 or
# provenance.  A working project or export must never be written below them.
PROTECTED_ROOTS = (
    ROOT / "var/requests",
    ROOT / "var/run",
    ROOT / "var/catalog",
    ROOT / "research/studies",
    ROOT / "research/observations",
    ROOT / "research/_archive",
    ROOT / "runs",
    ROOT / "manuscript",
)


class WorkspaceError(RuntimeError):
    pass


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_bytes(obj, *, pretty=True):
    if pretty:
        return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def canonical_checksum(payload):
    return sha256(_json_bytes(payload, pretty=False)).hexdigest()


def _bytes_checksum(data):
    return sha256(data).hexdigest()


def _atomic_write(path, data):
    path = Path(path)
    _assert_not_protected(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def _assert_not_protected(path):
    resolved = Path(path).expanduser().resolve()
    for base in PROTECTED_ROOTS:
        try:
            base_resolved = base.resolve()
        except OSError:
            base_resolved = base
        if resolved == base_resolved or base_resolved in resolved.parents:
            raise WorkspaceError(f"拒绝写入受保护目录: {base_resolved}")
    return resolved


def _safe_component(name, default="project"):
    text = str(name or default).strip()
    keep = []
    for ch in text:
        if ch.isalnum() or ch in "-_.":
            keep.append(ch)
        else:
            keep.append("_")
    slug = "".join(keep).strip("._") or default
    return slug[:120]


def _read_project_file(path):
    """Parse an envelope, a legacy project dict or a raw legacy spec."""
    raw = Path(path).read_bytes()
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise WorkspaceError(f"JSON 解析失败: {exc}") from exc
    if not isinstance(obj, dict):
        raise WorkspaceError("项目顶层不是 JSON 对象")
    info = dict(legacy=False, schema=obj.get("schema"), checksum_ok=None,
                file_sha256=_bytes_checksum(raw))
    if obj.get("schema") == PROJECT_SCHEMA or (
            isinstance(obj.get("schema"), str) and obj["schema"].startswith(PROJECT_SCHEMA_PREFIX)):
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            raise WorkspaceError("项目信封缺少 payload")
        expected = obj.get("checksum")
        actual = canonical_checksum(payload)
        info["checksum_ok"] = bool(expected) and expected == actual
        info["expected_checksum"] = expected
        info["actual_checksum"] = actual
        info["schema"] = obj.get("schema")
        if not info["checksum_ok"]:
            raise WorkspaceError(
                f"项目校验和不一致: 记录 {expected} 实际 {actual}")
        return payload, info
    # Compatibility with old projects: either a project wrapper containing a
    # revision spec, or a bare old revision spec.  Never modify the old file.
    if isinstance(obj.get("spec"), dict):
        spec = obj["spec"]
        payload = dict(
            schema=PROJECT_SCHEMA, name=obj.get("name") or Path(path).stem,
            engine=obj.get("engine") or spec.get("chemistry_engine"),
            spec=spec, decisions=obj.get("decisions"),
            notes=obj.get("notes") or "", legacy_source=True,
            source_revision_id=obj.get("source_revision_id") or obj.get("revision_id"),
        )
        info["legacy"] = True
        return payload, info
    if any(k in obj for k in ("chemistry_engine", "phases", "solutions", "gem_ct")):
        payload = dict(
            schema=PROJECT_SCHEMA, name=Path(path).stem,
            engine=obj.get("chemistry_engine"),
            spec=obj, decisions=None, notes="", legacy_source=True,
        )
        info["legacy"] = True
        return payload, info
    raise WorkspaceError("无法识别的项目格式或缺少 schema/payload")


def _normalise_payload(payload, *, legacy=False):
    from frreact_desktop.core import modeling_decisions as md
    payload = deepcopy(payload)
    spec = payload.get("spec")
    if not isinstance(spec, dict):
        raise WorkspaceError("项目缺少有效修订 spec")
    decisions = payload.get("decisions")
    if not isinstance(decisions, dict):
        decisions = md.default_decisions(spec)
    else:
        # Fill missing fields from actual data while retaining user choices.
        base = md.default_decisions(spec)
        merged = dict(base)
        for key, value in decisions.items():
            if key == "schema":
                continue
            merged[key] = deepcopy(value)
        merged["schema"] = md.DECISIONS_SCHEMA
        decisions = md.default_decisions(spec)
        decisions.update({k: v for k, v in merged.items()
                          if k in decisions or k in ("native_valid", "workspace")})
        # Preserve explicit selections that are already part of the schema.
        for key in ("elements", "phase_classes", "sublibraries", "aqueous_dc",
                    "endmembers", "valence", "gas", "aqueous_model",
                    "selection_modes", "invalidated_native", "workspace"):
            if key in merged:
                decisions[key] = merged[key]
    payload["schema"] = PROJECT_SCHEMA
    payload["spec"] = spec
    payload["decisions"] = decisions
    payload.setdefault("name", "project")
    payload.setdefault("engine", decisions.get("engine") or spec.get("chemistry_engine"))
    payload.setdefault("notes", "")
    payload.setdefault("legacy_source", bool(legacy or payload.get("legacy_source")))
    now = _utc_now()
    payload.setdefault("created_utc", now)
    payload["updated_utc"] = now
    return payload


def load_catalog_spec(revision_id, catalog_path=None):
    """Read a revision spec from the catalog strictly read-only."""
    cat = Path(catalog_path) if catalog_path else ROOT / "var/catalog/frreact_catalog.sqlite"
    if not cat.is_file():
        raise WorkspaceError(f"目录数据库不存在: {cat}")
    try:
        con = sqlite3.connect(f"file:{cat}?mode=ro", uri=True)
        row = con.execute("select spec_json from model_revisions where id=?",
                          (str(revision_id),)).fetchone()
        con.close()
    except sqlite3.Error as exc:
        raise WorkspaceError(f"只读读取目录失败: {exc}") from exc
    if not row:
        raise WorkspaceError(f"目录中找不到修订 {revision_id}")
    try:
        return json.loads(row[0])
    except ValueError as exc:
        raise WorkspaceError(f"修订 spec 不是有效 JSON: {exc}") from exc


class ModelingWorkspace:
    """One working project directory under a caller-provided temporary root."""

    def __init__(self, root):
        self.root = Path(root).expanduser()
        # The root itself may be a temp directory; guard files at write time.
        self.project = None
        self.path = None
        self.meta = {}

    # -- project lifecycle -------------------------------------------------
    def new_project(self, name, spec, decisions=None, *, revision_id=None, notes=""):
        from frreact_desktop.core import modeling_decisions as md
        if not isinstance(spec, dict):
            raise WorkspaceError("修订 spec 必须是字典")
        now = _utc_now()
        payload = dict(
            schema=PROJECT_SCHEMA,
            project_id=uuid.uuid4().hex,
            name=str(name or Path(str(revision_id or "project")).stem),
            engine=spec.get("chemistry_engine") or md.default_decisions(spec).get("engine"),
            source_revision_id=revision_id,
            spec=deepcopy(spec),
            decisions=deepcopy(decisions) if isinstance(decisions, dict) else md.default_decisions(spec),
            notes=str(notes or ""),
            created_utc=now,
            updated_utc=now,
            legacy_source=False,
        )
        self.project = _normalise_payload(payload)
        self.path = None
        self.meta = {"legacy": False, "recovered_from_backup": False,
                     "file_sha256": None, "checksum_ok": None}
        return self.summary()

    def summary(self):
        p = self.project or {}
        md = p.get("decisions") or {}
        return dict(
            loaded=bool(self.project),
            name=p.get("name"),
            path=str(self.path) if self.path else None,
            engine=p.get("engine"),
            source_revision_id=p.get("source_revision_id"),
            data_source_id=md.get("data_source_id"),
            elements=len(md.get("elements") or []),
            aqueous_dc=len(md.get("aqueous_dc") or []),
            endmembers=len(md.get("endmembers") or []),
            notes=p.get("notes") or "",
            legacy=bool(self.meta.get("legacy") or p.get("legacy_source")),
            recovered_from_backup=bool(self.meta.get("recovered_from_backup")),
            file_sha256=self.meta.get("file_sha256"),
            schema=p.get("schema"),
            modeling_native_valid=bool(md.get("native_valid")),
            dispatchable_hint=bool(md.get("native_valid") and not md.get("invalidated_native")),
            draft_state=("dispatchable_hint" if md.get("native_valid") and not md.get("invalidated_native")
                         else "draft_with_issues"),
            writes_formal_revision=False,
            writes_formal_a0=False,
        )

    def _target(self, target=None):
        if target is None:
            if self.path:
                return Path(self.path)
            if self.project and self.project.get("name"):
                return self.root / (_safe_component(self.project.get("name")) + ".json")
            raise WorkspaceError("当前没有项目可保存")
        candidate = Path(target).expanduser()
        if not candidate.is_absolute():
            # Accept either a name inside the workspace or an existing relative
            # path (for example a legacy revision file passed by a script).
            if candidate.exists():
                candidate = candidate.resolve()
            else:
                candidate = self.root / candidate
        if candidate.suffix != ".json":
            candidate = candidate.with_suffix(".json")
        return candidate

    def save(self, target=None, *, note=None):
        if not self.project:
            raise WorkspaceError("当前没有已打开或新建的项目")
        target_path = self._target(target)
        resolved = _assert_not_protected(target_path)
        payload = deepcopy(self.project)
        if note is not None:
            payload["notes"] = str(note)
        payload = _normalise_payload(payload)
        payload["updated_utc"] = _utc_now()
        envelope = dict(
            schema=PROJECT_SCHEMA, saved_utc=payload["updated_utc"],
            checksum=canonical_checksum(payload), payload=payload,
        )
        data = _json_bytes(envelope)
        backup_path = resolved.with_name(resolved.name + ".bak")
        backup_written = False
        if resolved.exists():
            # Keep a backup only of a structurally valid envelope.
            try:
                _old_payload, old_info = _read_project_file(resolved)
                if old_info.get("checksum_ok") is not False:
                    _atomic_write(backup_path, resolved.read_bytes())
                    backup_written = True
            except WorkspaceError:
                # Do not overwrite an existing good backup with a corrupt file.
                pass
        _atomic_write(resolved, data)
        self.project = payload
        self.path = resolved
        self.meta = dict(legacy=False, recovered_from_backup=False,
                         file_sha256=_bytes_checksum(data), checksum_ok=True,
                         backup=str(backup_path) if backup_path.exists() else None)
        check = self.check_project(target=resolved)
        return dict(ok=True, path=str(resolved), sha256=self.meta["file_sha256"],
                    bytes=len(data), backup=str(backup_path) if backup_path.exists() else None,
                    backup_written=backup_written, schema=PROJECT_SCHEMA,
                    dispatchable=bool(check.get("dispatchable")),
                    draft_state=check.get("draft_state", "draft_with_issues"),
                    modeling_issues=check.get("modeling_issues", []),
                    writes_formal_revision=False, writes_formal_a0=False)

    def close(self):
        self.project = None
        self.path = None
        self.meta = {}

    def open_project(self, target, *, allow_recovery=True):
        target_path = self._target(target)
        errors = []
        payload = None
        info = None
        recovered = False
        if target_path.exists():
            try:
                payload, info = _read_project_file(target_path)
            except WorkspaceError as exc:
                errors.append(str(exc))
        else:
            errors.append(f"项目文件不存在: {target_path}")
        if payload is None and allow_recovery:
            backup = target_path.with_name(target_path.name + ".bak")
            if backup.exists():
                try:
                    payload, info = _read_project_file(backup)
                    recovered = True
                except WorkspaceError as exc:
                    errors.append("备份不可用: " + str(exc))
        if payload is None:
            raise WorkspaceError("; ".join(errors) or "无法打开项目")
        project = _normalise_payload(payload, legacy=bool(info and info.get("legacy")))
        self.project = project
        self.path = target_path
        self.meta = dict(
            legacy=bool(info.get("legacy")), recovered_from_backup=recovered,
            file_sha256=info.get("file_sha256"), checksum_ok=info.get("checksum_ok"),
            open_errors=errors,
        )
        return dict(ok=True, summary=self.summary(), issues=errors,
                    recovered_from_backup=recovered,
                    legacy=bool(info.get("legacy")),
                    checksum_ok=info.get("checksum_ok"))

    def check_project(self, target=None, *, spec=None, decisions=None):
        """Error-check file integrity, backup, legacy compatibility and model."""
        from frreact_desktop.core import modeling_decisions as md
        target_path = self._target(target) if (target is not None or self.path or self.project) else None
        report = dict(
            ok=False, path=str(target_path) if target_path else None,
            exists=bool(target_path and target_path.exists()),
            json_valid=False, schema_ok=False, checksum_ok=None,
            backup_exists=False, backup_valid=False, backup_checksum_ok=None,
            legacy=False, recoverable=False,
            file_errors=[], modeling_ok=False, dispatchable=False, draft_state="draft_with_issues",
            modeling_issues=[],
            grouped=dict(incompatible_record=[], duplicate_standard_state=[], missing_species=[]),
            errors=[], warnings=[], checked_utc=_utc_now(),
        )
        payload = None
        if target_path is not None:
            if target_path.exists():
                try:
                    payload, info = _read_project_file(target_path)
                    report["json_valid"] = True
                    report["schema_ok"] = True
                    report["checksum_ok"] = bool(info.get("checksum_ok"))
                    report["legacy"] = bool(info.get("legacy"))
                except WorkspaceError as exc:
                    report["file_errors"].append(str(exc))
            else:
                report["file_errors"].append("项目文件不存在")
            backup = target_path.with_name(target_path.name + ".bak")
            if backup.exists():
                report["backup_exists"] = True
                try:
                    _bp, binfo = _read_project_file(backup)
                    report["backup_valid"] = True
                    report["backup_checksum_ok"] = bool(binfo.get("checksum_ok"))
                except WorkspaceError as exc:
                    report["file_errors"].append("备份无效: " + str(exc))
            report["recoverable"] = bool(report["backup_valid"] and not report["json_valid"]
                                         or report["backup_valid"] and report["checksum_ok"] is False)
            if payload is None and report["backup_valid"]:
                try:
                    payload, _bi = _read_project_file(backup)
                except WorkspaceError:
                    payload = None
        if payload is not None:
            try:
                project = _normalise_payload(payload, legacy=report["legacy"])
            except WorkspaceError as exc:
                report["file_errors"].append(str(exc))
                project = None
            if project is not None:
                spec_obj = spec if isinstance(spec, dict) else project.get("spec")
                decisions_obj = decisions if isinstance(decisions, dict) else project.get("decisions")
                issues = md.check_modeling_issues(spec_obj, decisions_obj)
                report["modeling_ok"] = bool(issues.get("ok"))
                report["dispatchable"] = bool(issues.get("dispatchable"))
                report["draft_state"] = ("dispatchable" if issues.get("dispatchable")
                                         else "draft_with_issues")
                report["modeling_issues"] = issues.get("issues", [])
                report["grouped"] = issues.get("grouped", report["grouped"])
                report["errors"].extend(report["file_errors"])
                report["warnings"].extend(x for x in issues.get("issues", [])
                                          if x.get("level") != "error")
        elif isinstance(spec, dict) or (self.project and target is None):
            spec_obj = spec if isinstance(spec, dict) else self.project.get("spec")
            decisions_obj = decisions if isinstance(decisions, dict) else (
                self.project.get("decisions") if self.project else None)
            issues = md.check_modeling_issues(spec_obj, decisions_obj)
            report["modeling_ok"] = bool(issues.get("ok"))
            report["dispatchable"] = bool(issues.get("dispatchable"))
            report["draft_state"] = ("dispatchable" if issues.get("dispatchable")
                                     else "draft_with_issues")
            report["modeling_issues"] = issues.get("issues", [])
            report["grouped"] = issues.get("grouped", report["grouped"])
            report["errors"].extend(report["file_errors"])
            report["warnings"].extend(x for x in issues.get("issues", [])
                                      if x.get("level") != "error")
        else:
            report["errors"].extend(report["file_errors"])
        file_ok = bool((report["json_valid"] or report["legacy"] or payload is not None)
                       and not report["file_errors"])
        if target_path is None or not target_path.exists():
            file_ok = bool(report["json_valid"])
        report["ok"] = bool(file_ok and report["modeling_ok"])
        if not report["ok"] and not report["errors"]:
            report["errors"].extend(
                x.get("message", str(x)) for x in report["modeling_issues"]
                if x.get("level") == "error")
        return report

    def recover_project(self, target=None):
        target_path = self._target(target)
        resolved = _assert_not_protected(target_path)
        backup = resolved.with_name(resolved.name + ".bak")
        if not backup.exists():
            raise WorkspaceError("没有可用于恢复的 .bak 备份")
        # Validate backup before touching the main file.
        payload, info = _read_project_file(backup)
        project = _normalise_payload(payload, legacy=bool(info.get("legacy")))
        corrupt_copy = None
        if resolved.exists():
            corrupt_copy = resolved.with_name(resolved.name + ".corrupt")
            _atomic_write(corrupt_copy, resolved.read_bytes())
        data = backup.read_bytes()
        _atomic_write(resolved, data)
        self.project = project
        self.path = resolved
        self.meta = dict(legacy=bool(info.get("legacy")), recovered_from_backup=True,
                         file_sha256=_bytes_checksum(data), checksum_ok=info.get("checksum_ok"))
        return dict(ok=True, path=str(resolved), recovered_from=str(backup),
                    corrupted_copy=str(corrupt_copy) if corrupt_copy else None,
                    sha256=_bytes_checksum(data), summary=self.summary())

    def list_projects(self):
        rows = []
        if not self.root.is_dir():
            return rows
        for path in sorted(self.root.glob("*.json")):
            if path.name.endswith(".bak"):
                continue
            row = dict(name=path.stem, path=str(path), valid=False, legacy=False,
                       checksum_ok=None, error=None)
            try:
                payload, info = _read_project_file(path)
                row.update(valid=True, legacy=bool(info.get("legacy")),
                           checksum_ok=info.get("checksum_ok"),
                           name=payload.get("name") or path.stem,
                           engine=payload.get("engine"))
            except WorkspaceError as exc:
                row["error"] = str(exc)
            rows.append(row)
        return rows

    # -- per-cell export ---------------------------------------------------
    def _grid_input(self):
        if not self.project:
            raise WorkspaceError("没有已打开的项目")
        spec = self.project.get("spec") or {}
        plan = spec.get("gem_ct") or {}
        grid = (plan.get("inputs") or {}).get("grid") or {}
        if not grid.get("path"):
            raise WorkspaceError("当前项目没有 CT 网格输入")
        return grid, plan

    @staticmethod
    def _verify_sha(path, expected):
        p = Path(path)
        if not p.is_file():
            raise WorkspaceError(f"CT 网格文件不存在: {p}")
        digest = sha256(p.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise WorkspaceError(
                f"CT 网格 SHA-256 不一致: 记录 {expected} 实际 {digest}")
        return digest

    @staticmethod
    def _grid_layout(plan, shape):
        """Resolve the authored grid factor/native shape without a fixed CT size."""
        model = plan.get("model") or {}
        grid_cfg = ((plan.get("physical") or {}).get("grid") or {})
        declared_model = model.get("shape_zyx")
        declared_grid = grid_cfg.get("shape_zyx")
        if declared_model is not None and [int(x) for x in declared_model] != list(shape):
            raise WorkspaceError(f"CT 模型网格形状与输入不符: {declared_model} != {list(shape)}")
        if declared_grid is not None and [int(x) for x in declared_grid] != list(shape):
            raise WorkspaceError(f"CT 物理网格形状与输入不符: {declared_grid} != {list(shape)}")
        native = (model.get("native_shape_zyx")
                  or grid_cfg.get("native_coordinates", {}).get("shape_zyx")
                  or ((plan.get("ct_source") or {}).get("native_shape_zyx")))
        factor = grid_cfg.get("factor")
        if factor is None:
            if native is not None:
                native = [int(x) for x in native]
                if len(native) != 3:
                    raise WorkspaceError(f"不支持的 CT 天然体素形状: {native}")
                if any(n % c for n, c in zip(native, shape)):
                    raise WorkspaceError("CT 天然体素数不能被网格形状整除")
                ratios = [n // c for n, c in zip(native, shape)]
                if len(set(ratios)) != 1:
                    raise WorkspaceError("CT 各轴亚体素倍率不一致")
                factor = ratios[0]
            elif not (model.get("generic_ct") or model.get("generic_grid")
                      or model.get("source_capabilities")):
                # Historical projections without explicit metadata used factor 12.
                factor = 12
            else:
                raise WorkspaceError("CT 网格缺少亚体素倍率")
        if type(factor) is not int or factor < 1:
            raise WorkspaceError(f"不支持的 CT 亚体素倍率: {factor!r}")
        if native is not None:
            native = [int(x) for x in native]
            if len(native) != 3 or any(n <= 0 for n in native):
                raise WorkspaceError(f"不支持的 CT 天然体素形状: {native}")
            if native != [c * factor for c in shape]:
                raise WorkspaceError(
                    f"CT 天然体素形状 {native} 与网格 {list(shape)} × {factor} 不符")
        else:
            native = [c * factor for c in shape]
        return factor, native

    def _cell_rows(self, plan, grid, *, cell_index=None, dataset=None):
        import numpy as np
        npz_path = Path(grid["path"])
        grid_sha = self._verify_sha(npz_path, grid.get("sha256"))
        spec = self.project["spec"]
        materials = spec.get("materials") or []
        mat_by_label = {str(m.get("label")): m for m in materials}
        z = np.load(npz_path, allow_pickle=False)
        try:
            shape = tuple(int(x) for x in z["shape_zyx"])
            if len(shape) != 3 or any(x <= 0 for x in shape):
                raise WorkspaceError(f"不支持的 CT 网格形状: {shape}")
            factor, native = self._grid_layout(plan, shape)
            subvoxels = factor ** 3
            n_cells = int(np.prod(shape))
            count = np.asarray(z["count"])
            class_ids = [str(x) for x in np.asarray(z["class_ids"]).tolist()]
            class_roles = [str(x) for x in np.asarray(z["class_roles"]).tolist()]
            pore = np.asarray(z["pore_m3"], dtype=float)
            solid = np.asarray(z["solid_m3"], dtype=float)
            mobile = np.asarray(z["mobile_m3"], dtype=float)
            film_parent = np.asarray(z["film_parent"]).astype(int)
            film_m3 = np.asarray(z["film_m3"], dtype=float)
            wall = np.asarray(z["wall_area_m2"], dtype=float)
            initial_mol = np.asarray(z["initial_mol"], dtype=float)
            phase_names = [str(x) for x in np.asarray(z["phase"]).tolist()]
            water_components = [str(x) for x in np.asarray(z["water_components"]).tolist()]
            water_mol = np.asarray(z["water_mol"], dtype=float)
            free_water = np.asarray(z["free_water_kg"], dtype=float)
            rock = np.asarray(z["rock"], dtype=bool)
            isolated = np.asarray(z["isolated"], dtype=bool)
        finally:
            z.close()
        if count.shape != (n_cells, len(class_ids)):
            raise WorkspaceError("CT 分类计数形状不符")
        if not np.all(count.sum(axis=1) == subvoxels):
            raise WorkspaceError(f"CT 亚体素数不等于 {subvoxels}")
        if water_mol.shape != (n_cells + len(film_m3), len(water_components)):
            raise WorkspaceError("CT 水相行数与 mobile+film 单元不一致")
        if len(film_parent) != len(film_m3) or len(np.unique(film_parent)) != len(film_parent):
            raise WorkspaceError("CT 膜单元父索引重复或长度不符")
        film_pos_by_parent = {int(p): j for j, p in enumerate(film_parent.tolist())}
        selected = None if cell_index is None else [int(cell_index)]
        if selected is not None and not (0 <= selected[0] < n_cells):
            raise WorkspaceError(f"cell_index 越界: {cell_index}")
        indices = range(n_cells) if selected is None else selected
        if not np.all(np.isfinite(mobile)) or np.any(mobile <= 0):
            raise WorkspaceError("CT 移动水体积无效")
        columns = ["cell_index", "z", "y", "x", "material_label", "material_name",
                   "material_kind", "hydraulic_domain", "material_fraction",
                   "film_present", "pore_m3", "rock_solid_m3", "dense_solid_m3",
                   "mobile_m3", "film_m3", "wall_area_m2",
                   "free_water_mobile_kg", "free_water_film_kg"]
        columns += [f"class_count_{lab}" for lab in class_ids]
        columns += [f"water_mobile_mol_{comp}" for comp in water_components]
        columns += [f"water_film_mol_{comp}" for comp in water_components]
        columns += [f"rock_mol_{phase}" for phase in phase_names]
        rows = []
        for idx in indices:
            counts = count[idx].astype(int).tolist()
            dom = max(range(len(class_ids)), key=lambda j: counts[j])
            label = class_ids[dom]
            mat = mat_by_label.get(label, {})
            film_pos = film_pos_by_parent.get(idx)
            film_present = film_pos is not None
            film_row_idx = (n_cells + film_pos) if film_present else None
            row = {
                "cell_index": idx,
                "z": idx // (shape[1] * shape[2]),
                "y": (idx % (shape[1] * shape[2])) // shape[2],
                "x": idx % shape[2],
                "material_label": label,
                "material_name": mat.get("name") or label,
                "material_kind": mat.get("material_kind") or class_roles[dom],
                "hydraulic_domain": mat.get("hydraulic_domain") or "",
                "material_fraction": float(counts[dom]) / float(subvoxels),
                "film_present": bool(film_present),
                "pore_m3": float(pore[idx].sum()),
                "rock_solid_m3": float(solid[idx][rock].sum()),
                "dense_solid_m3": float(solid[idx][isolated].sum()) if isolated.any() else 0.0,
                "mobile_m3": float(mobile[idx]),
                "film_m3": float(film_m3[film_pos]) if film_present else 0.0,
                "wall_area_m2": float(wall[idx]),
                "free_water_mobile_kg": float(free_water[idx]),
                "free_water_film_kg": float(free_water[film_row_idx]) if film_present else 0.0,
            }
            for j, lab in enumerate(class_ids):
                row[f"class_count_{lab}"] = int(counts[j])
            for j, comp in enumerate(water_components):
                row[f"water_mobile_mol_{comp}"] = float(water_mol[idx, j])
                row[f"water_film_mol_{comp}"] = float(water_mol[film_row_idx, j]) if film_present else 0.0
            for j, phase in enumerate(phase_names):
                row[f"rock_mol_{phase}"] = float(initial_mol[idx, j])
            rows.append(row)
        metadata = dict(
            schema=EXPORT_SCHEMA, generated_utc=_utc_now(),
            dataset=dataset or self.project.get("name"),
            source_revision_id=self.project.get("source_revision_id"),
            grid_input=dict(grid),
            grid_sha256_actual=grid_sha,
            initial_input=((plan.get("inputs") or {}).get("initial") or None),
            shape_zyx=list(shape), total_cells=n_cells,
            grid_factor=factor, native_shape_zyx=native,
            subvoxels_per_cell=subvoxels,
            film_cells=int(len(film_m3)),
            water_rows=int(water_mol.shape[0]),
            exported_rows=len(rows), single_cell=(selected is not None),
            cell_index=(selected[0] if selected is not None else None),
            columns=columns, phase_names=phase_names,
            water_components=water_components,
            materials=[dict(label=str(m.get("label")), name=m.get("name"),
                            material_kind=m.get("material_kind"),
                            hydraulic_domain=m.get("hydraulic_domain"))
                       for m in materials],
            units=dict(volume="m3", length="m", moles="mol", mass="kg",
                       area="m2", fraction=f"count/{subvoxels}"),
            notes=("逐格 CSV 由只读 CT NPZ 导出；mobile 行位于 water_mol[0:n_cells]，"
                   "film 行位于 water_mol[n_cells:] 并与 film_parent 对应。"
                   "仅写工作区导出文件，不写正式 A0/请求/端点。"),
            writes_formal_a0=False, writes_formal_files=False,
            preview_only=False,
        )
        return rows, columns, metadata

    def export_cells(self, target=None, *, dataset=None, cell_index=None, out_path=None,
                     write_metadata=True):
        if target is not None:
            self.open_project(target)
        grid, plan = self._grid_input()
        rows, columns, metadata = self._cell_rows(plan, grid, cell_index=cell_index,
                                                   dataset=dataset)
        if out_path is None:
            stem = _safe_component(dataset or metadata.get("dataset") or "cells")
            if cell_index is not None:
                stem += f"_cell{int(cell_index)}"
            out = self.root / "exports" / (stem + "_cells.csv")
        else:
            out = Path(out_path).expanduser()
            if not out.is_absolute():
                out = self.root / out
        out = _assert_not_protected(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, out)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        digest = sha256(out.read_bytes()).hexdigest()
        meta_path = None
        if write_metadata:
            meta_path = out.with_name(out.name + ".metadata.json")
            metadata = dict(metadata, csv_path=str(out), csv_sha256=digest)
            _atomic_write(meta_path, _json_bytes(metadata))
        return dict(ok=True, path=str(out), sha256=digest, rows=len(rows),
                    columns=columns, metadata_path=str(meta_path) if meta_path else None,
                    metadata=dict(metadata, csv_path=str(out), csv_sha256=digest),
                    writes_formal_a0=False, writes_formal_files=False)

    def save_preview(self, preview, *, name="cell_preview", out_path=None):
        """Persist a computed preview JSON inside the working workspace only."""
        if not isinstance(preview, dict):
            raise WorkspaceError("预览结果必须是字典")
        if preview.get("writes_formal_a0") not in (False, None):
            raise WorkspaceError("拒绝保存可能写入正式 A0 的预览")
        if out_path is None:
            out = self.root / "previews" / (_safe_component(name) + ".json")
        else:
            out = Path(out_path).expanduser()
            if not out.is_absolute():
                out = self.root / out
        out = _assert_not_protected(out)
        envelope = dict(schema="frreact.cell-preview-export/1",
                        saved_utc=_utc_now(), writes_formal_a0=False,
                        writes_formal_files=False, preview=preview)
        data = _json_bytes(envelope)
        _atomic_write(out, data)
        return dict(ok=True, path=str(out), sha256=_bytes_checksum(data),
                    writes_formal_a0=False, writes_formal_files=False)


# Convenience functions for scripts/tests.
def create_project(root, name, spec, decisions=None, **kwargs):
    ws = ModelingWorkspace(root)
    ws.new_project(name, spec, decisions, **kwargs)
    return ws


def open_project(root, target, **kwargs):
    ws = ModelingWorkspace(root)
    info = ws.open_project(target, **kwargs)
    return ws, info


def build_stage_points(spec, workspace_root):
    """Compile only absent stage packages in the user's working directory."""
    from .gem_queue import validate
    from geochemistry.v250 import gem_conditions as conditions
    targets = conditions.required_points(spec)
    plan = validate(spec)
    if not plan["table"].get("balance_basis"):
        raise WorkspaceError("请使用原模型的体系生成流程")
    saved = plan.get("points") or {}
    directory = _assert_not_protected(Path(workspace_root) / "stage-points" / uuid.uuid4().hex)
    # Do not overwrite or silently repair a package with the wrong signature.
    points = {key: saved[key] for key in targets if key in saved}
    plan["points"] = points
    for key, (t, p) in targets.items():
        if key not in points:
            points[key] = conditions.compile_point(plan, t, p, directory / key)
        conditions.verify_point(plan, key, t, p)
    draft = dict(spec, gem_ct=plan)
    stage_document(draft)
    return draft


def stage_document(spec):
    """Self-checking offline model, with paths to immutable local native files."""
    from .gem_queue import validate
    from geochemistry.v250.gem_conditions import stage_manifest
    validate(spec)
    payload = dict(spec=spec, stages=stage_manifest(spec))
    return dict(schema="frreact.stage-document/1", payload=payload,
                checksum=canonical_checksum(payload))


def export_stages(spec, path):
    data = stage_document(spec)
    target = _assert_not_protected(path)
    if target.exists():
        raise WorkspaceError("请选择新的文件名，保留原模型")
    _atomic_write(target, _json_bytes(data))
    return data["payload"]["stages"]


def import_stages(path):
    doc = json.loads(Path(path).read_bytes())
    if not isinstance(doc,dict):
        raise WorkspaceError("请打开 GEMS3K 模型 JSON")
    if doc.get("schema") == "frreact.stage-document/1":
        payload = doc["payload"]
        if canonical_checksum(payload) != doc.get("checksum") or stage_document(payload["spec"]) != doc:
            raise WorkspaceError("阶段摘要或绑定已变化，请重建并重新导出")
        return payload["spec"]
    stage_document(doc)
    return doc

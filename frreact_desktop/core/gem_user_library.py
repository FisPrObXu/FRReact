"""Writable user library layered over read-only thermodynamic sources.

Relations
---------
* Origin libraries (Reaktoro/SUPCRTBL raw, SUPCRT/GEMBASE, MINES) are read
  only and are never modified in place.  Selected raw records may be copied
  into a user-owned subset record with explicit user overrides.
* This module owns immutable, append-only user records with numbered
  revisions.  Each revision is canonical JSON plus materialised artifacts for
  ``thermo_subset`` records; revision files are never overwritten.
* Public parameter sets and project overrides live as records too
  (``parameter_set``) or in :mod:`gem_system_library` (project bindings).
* Reaktoro's embedded raw database is copied into a rebuildable workspace
  cache keyed by the registered SHA-256.
* Exports are explicitly marked as restricted user records and never as a
  redistributable GEMBASE/MINES database.  License and citation conflicts are
  carried with the record and can be traced to affected keys.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from geochemistry.v250 import gem_models

from . import gem_library as library
from . import gem_source_registry as registry

RECORD_SCHEMA = "frreact.user-record/1"
LIBRARY_SCHEMA = "frreact.thermo-user-library/1"
EXPORT_FORMAT = "frreact.user-record-export/1"
EXPORT_RESTRICTION = (
    "受限制的用户记录导出（frreact.user-record-export/1）：仅保存用户选择的"
    "物种规格/覆盖参数与参数集，不是 GEMBASE/MINES 数据库，不含未被选择的原库"
    "记录，不得当作原库副本分发；导入时从本机已核验原库重建并校验摘要。")
_PARAMETER_EXPORT_RESTRICTION = (
    "受限制的参数集导出：仅包含已校验的模型参数值及来源标注，不包含数据库记录。")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha_bytes(data):
    return sha256(data).hexdigest()


def _sha_file(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(value):
    return library.canonical_bytes(value)


def _doc_bytes(payload):
    return _canonical(dict(payload=payload, sha256=_sha_bytes(_canonical(payload))))


def _write_new(path, data):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError("拒绝覆盖已有用户库文件 " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def root_dir(root=None):
    if root is not None:
        return Path(root).expanduser().resolve()
    override = os.environ.get("FRREACT_USER_LIBRARY")
    if override:
        return Path(override).expanduser().resolve()
    return library.ROOT / "var/runtime/chemistry/user-library"


def _record_id(value):
    value = str(value or "")
    if not _ID.match(value):
        raise ValueError("记录 ID 仅允许字母数字和 . _ -，长度 1–64")
    return value


@contextmanager
def _lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".lock"
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _revision_dirs(root, record_id):
    base = Path(root) / "records" / _record_id(record_id)
    if not base.is_dir():
        return []
    rows = []
    for child in sorted(base.iterdir()):
        if child.is_dir() and re.match(r"^rev-\d{4,}$", child.name):
            rows.append((int(child.name.split("-", 1)[1]), child))
    return [child for _, child in sorted(rows)]


def _load_doc(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"payload", "sha256"}:
        raise ValueError("用户记录格式无效")
    payload = doc["payload"]
    if doc["sha256"] != _sha_bytes(_canonical(payload)):
        raise ValueError("用户记录摘要被篡改")
    return payload


def _normalize_subset_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("子集规格须为对象")
    allowed = {"elements", "valence", "include_aqueous", "include_solids",
               "window", "title", "record_order", "overrides"}
    extra = set(spec) - allowed
    if extra:
        raise ValueError("子集规格含未知字段 " + "、".join(sorted(extra)))
    def strings(key, required=False):
        value = spec.get(key)
        if value is None:
            if required:
                raise ValueError("子集规格缺少 " + key)
            return []
        if (not isinstance(value, list)
                or not all(isinstance(x, str) and x for x in value)
                or len(set(value)) != len(value)):
            raise ValueError(f"子集规格 {key} 须为不重复的非空字符串列表")
        return list(value)
    elements = strings("elements", True)
    include_aqueous = strings("include_aqueous", True)
    include_solids = strings("include_solids")
    window = spec.get("window") or [[25.0, 300.0], [1e5, 20e6]]
    if (not isinstance(window, list) or len(window) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in window)):
        raise ValueError("子集窗口须为 [[Tmin,Tmax],[Pmin,Pmax]]")
    t0, t1 = float(window[0][0]), float(window[0][1])
    p0, p1 = float(window[1][0]), float(window[1][1])
    if not (t0 <= t1 and p0 <= p1 and p1 > 0):
        raise ValueError("子集温压窗口顺序或数值无效")
    overrides = spec.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError("记录覆盖 overrides 须为对象")
    out = dict(elements=list(elements), valence=deepcopy(spec.get("valence") or {}),
               include_aqueous=include_aqueous, include_solids=include_solids,
               window=[[t0, t1], [p0, p1]], title=str(spec.get("title") or "SUPCRTBL subset"),
               record_order=strings("record_order"),
               overrides=deepcopy(overrides))
    if out["valence"]:
        if any(not isinstance(v, (int, float)) for v in out["valence"].values()):
            raise ValueError("固定价态须为数值")
        out["valence"] = {str(k): v for k, v in sorted(out["valence"].items())}
    return out


def scientific_key(kind, spec, parameter_set=None):
    if kind == "thermo_subset":
        core = dict(kind=kind,
                    spec={k: v for k, v in spec.items() if k != "title"})
    elif kind == "parameter_set":
        core = dict(kind=kind, parameter_set=parameter_set)
    else:
        raise ValueError("未知用户记录类型 " + str(kind))
    return _sha_bytes(_canonical(core))


def _find_latest_by_key(root, kind, key):
    for row in list_records(root=root):
        if row.get("kind") != kind:
            continue
        try:
            payload = read_record(row["record_id"], row["revision"], root=root)
        except ValueError:
            continue
        if payload.get("scientific_key") == key:
            return payload
    return None


def _next_revision(root, record_id):
    dirs = _revision_dirs(root, record_id)
    return (int(dirs[-1].name.split("-", 1)[1]) + 1) if dirs else 1


def _source_metadata():
    meta = dict(library_source="gems:supcrtbl",
                source_raw_sha256=library.RAW_SHA256,
                source_raw_path=str(library.raw_supcrtbl_path()),
                source_license=(
                    "Reaktoro 2.13.0 分发包内嵌 SUPCRTBL；本地未绑定单独再分发许可"),
                source_license_status="unbound_no_local_license_evidence")
    for lib in library.libraries():
        if lib.get("id") == "gems:supcrtbl":
            meta.update(
                source_license=lib.get("license"),
                source_license_status=lib.get("license_status"),
                source_library_title=lib.get("title"),
                source_library_release=lib.get("release"),
                source_conflicts=deepcopy(lib.get("conflicts") or []))
            break
    return meta


def _build_subset_revision(root, record_id, revision, spec, title, parent_sha,
                           notes=""):
    root = Path(root)
    base = root / "records" / _record_id(record_id)
    destination = base / ("rev-%04d" % revision)
    if destination.exists() or destination.is_symlink():
        raise ValueError("用户记录修订目录已存在")
    source_dir = base / (".staging-%04d-%s" % (revision, os.urandom(4).hex()))
    try:
        built = library.build_subset(
            source_dir,
            elements=spec["elements"], valence=deepcopy(spec.get("valence") or {}),
            include_aqueous=spec["include_aqueous"],
            include_solids=spec["include_solids"], window=spec["window"],
            title=title, record_order=spec.get("record_order") or None,
            overrides=deepcopy(spec.get("overrides") or {}))
        source_dir.rename(destination)
    except BaseException:
        shutil.rmtree(source_dir, ignore_errors=True)
        raise
    # Paths returned by build_subset refer to the staging directory; rewrite
    # the template and its capability sidecar to the immutable revision
    # directory after the atomic rename (template digest changes with path).
    template_path = destination / "template.json"
    raw_name = Path(built["raw_path"]).name
    raw_path = destination / raw_name
    sidecar_path = destination / "template.json.capabilities.json"
    template = json.loads(template_path.read_text(encoding="utf-8"))
    template["database_file"]["path"] = str(raw_path)
    template_path.write_bytes(_canonical(template))
    tdigest = _sha_file(template_path)
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["template_sha256"] = tdigest
    sidecar["fingerprint"] = tdigest
    sidecar_path.write_bytes(_canonical(sidecar))
    resolved = registry.resolve_ct_source(str(template_path), require_supported=False)
    meta = _source_metadata()
    record_sha = _next_record_sha(parent_sha, record_id, revision,
                                  scientific_key("thermo_subset", spec),
                                  notes)
    payload = dict(
        schema=RECORD_SCHEMA, record_id=_record_id(record_id), kind="thermo_subset",
        revision=revision, parent_sha256=parent_sha,
        scientific_key=scientific_key("thermo_subset", spec),
        created_at=_now(), title=title, notes=str(notes or ""),
        spec=deepcopy(spec), artifacts=dict(
            source_dir=str(destination),
            template_path=str(template_path),
            template_sha256=_sha_file(template_path),
            raw_path=str(destination / raw_name),
            raw_sha256=_sha_file(destination / raw_name),
            sidecar_path=str(sidecar_path),
            sidecar_sha256=_sha_file(sidecar_path)),
        source=dict(id=resolved["source_id"], branch=resolved["branch"],
                    path=str(template_path), sha256=resolved["sha256"]),
        capabilities=deepcopy(resolved["capabilities"]),
        validation=dict(
            registered=True, elements=list(built["elements"]),
            species=list(built["species"]),
            raw_record_count=len(built["species"]),
            closed_cell_compiler=resolved["capabilities"]["capabilities"][
                "closed_cell"].get("compiler"),
            window=spec["window"], overrides_applied=sorted(
                spec.get("overrides") or {}),
            template_sha256=_sha_file(template_path),
            raw_sha256=_sha_file(destination / raw_name),
            export_format=EXPORT_FORMAT),
        license=meta["source_license"],
        license_status=meta["source_license_status"],
        source_conflicts=meta.get("source_conflicts") or [],
        conflict_scope=dict(kind="source_library",
                            keys=[],
                            message="用户记录未修改来源引用表；引用冲突仅随来源元数据携带"),
        export_restriction=EXPORT_RESTRICTION,
        ownership="user_copy_derived_from_readonly_source",
        record_sha256=record_sha)
    _write_new(destination / "record.json", _doc_bytes(payload))
    return payload


def _next_record_sha(parent_sha, record_id, revision, key, notes):
    # A short deterministic tag ties identical metadata together; the actual
    # document digest in record.json is authoritative.
    return _sha_bytes(_canonical(dict(parent=parent_sha, record_id=record_id,
                                      revision=revision, scientific_key=key,
                                      notes=notes)))


def create_subset(spec, *, title=None, record_id=None, notes="", root=None):
    """Create a new user subset record or return an identical latest revision."""
    root = root_dir(root)
    norm = _normalize_subset_spec(spec)
    title = str(title if title is not None else norm.get("title") or "SUPCRTBL subset")
    norm["title"] = title
    key = scientific_key("thermo_subset", norm)
    with _lock(root):
        existing = _find_latest_by_key(root, "thermo_subset", key)
        if existing is not None:
            if record_id is not None and existing["record_id"] != _record_id(record_id):
                raise ValueError("相同科学内容的子集已登记为 " + existing["record_id"])
            return existing
        if record_id is None:
            record_id = "subset-" + key[:12]
        record_id = _record_id(record_id)
        if _revision_dirs(root, record_id):
            raise ValueError("记录 ID 已存在且内容不同；请使用新 ID 或 edit_subset 追加修订")
        return _build_subset_revision(root, record_id, 1, norm, title, None, notes)


def _parameter_payload(root, record_id, revision, parameter_set, title, parent_sha,
                       notes=""):
    gem_models.validate_parameter_set(parameter_set)
    kind = parameter_set["kind"]
    key = scientific_key("parameter_set", None, parameter_set=parameter_set)
    return dict(
        schema=RECORD_SCHEMA, record_id=_record_id(record_id), kind="parameter_set",
        revision=revision, parent_sha256=parent_sha, scientific_key=key,
        created_at=_now(), title=title, notes=str(notes or ""),
        spec=None, artifacts=dict(),
        source=dict(id="user:parameter-set", branch=kind,
                    path=None, sha256=parameter_set["sha256"]),
        parameter_set=deepcopy(parameter_set),
        validation=dict(model=parameter_set.get("payload", {}).get("model"),
                        kind=kind, parameter_set_sha256=parameter_set["sha256"],
                        validated=True, units=parameter_set.get("payload", {}).get("units")),
        license=_PARAMETER_EXPORT_RESTRICTION,
        license_status="user_selected_parameter_values",
        source_conflicts=[],
        conflict_scope=dict(kind="parameter_set", keys=[],
                            message="参数集不嵌入原库记录；模型参数值随记录保存"),
        export_restriction=_PARAMETER_EXPORT_RESTRICTION,
        ownership="user_parameter_set",
        record_sha256=_next_record_sha(parent_sha, record_id, revision, key, notes))


def save_parameter_set(record, *, record_id=None, title=None, notes="", root=None):
    """Store a validated aqueous/gas parameter set as an immutable user record."""
    root = root_dir(root)
    gem_models.validate_parameter_set(record)
    key = scientific_key("parameter_set", None, parameter_set=record)
    model = (record.get("payload") or {}).get("model") or record.get("kind") or "params"
    title = str(title if title is not None else
                f"{record.get('kind')} {model} 参数集")
    with _lock(root):
        existing = _find_latest_by_key(root, "parameter_set", key)
        if existing is not None:
            if record_id is not None and existing["record_id"] != _record_id(record_id):
                raise ValueError("相同参数集已登记为 " + existing["record_id"])
            return existing
        if record_id is None:
            record_id = "params-" + key[:12]
        record_id = _record_id(record_id)
        if _revision_dirs(root, record_id):
            raise ValueError("参数集 ID 已存在且内容不同；请追加修订")
        payload = _parameter_payload(root, record_id, 1, record, title, None, notes)
        destination = root / "records" / record_id / "rev-0001"
        _write_new(destination / "record.json", _doc_bytes(payload))
        return payload


def _authorise_revision_path(payload, root, revision=None):
    if payload.get("schema") != RECORD_SCHEMA:
        raise ValueError("用户记录 schema 不符")
    record_id = payload.get("record_id")
    rev = int(payload.get("revision") or 0)
    if not _ID.match(str(record_id or "")) or rev < 1:
        raise ValueError("用户记录编号无效")
    expected = root / "records" / record_id / ("rev-%04d" % rev) / "record.json"
    return expected


def read_record(record_id, revision=None, *, root=None):
    root = root_dir(root)
    dirs = _revision_dirs(root, record_id)
    if not dirs:
        raise ValueError("找不到用户记录 " + str(record_id))
    if revision is None:
        target = dirs[-1]
    else:
        matches = [d for d in dirs if d.name == "rev-%04d" % int(revision)]
        if not matches:
            raise ValueError("找不到该用户记录修订")
        target = matches[0]
    path = target / "record.json"
    payload = _load_doc(path)
    _authorise_revision_path(payload, root)
    if payload["record_id"] != str(record_id):
        raise ValueError("记录 ID 与存储路径不符")
    if int(payload["revision"]) != int(target.name.split("-", 1)[1]):
        raise ValueError("修订号与存储路径不符")
    kind = payload.get("kind")
    if kind == "thermo_subset":
        artifacts = payload.get("artifacts") or {}
        for name, sha_key in (("template_path", "template_sha256"),
                              ("raw_path", "raw_sha256"),
                              ("sidecar_path", "sidecar_sha256")):
            file_path = Path(str(artifacts.get(name) or ""))
            if not file_path.is_file() or _sha_file(file_path) != artifacts.get(sha_key):
                raise ValueError("用户记录产物缺失或摘要不符：" + name)
        if not artifacts["template_path"].startswith(str(target)):
            raise ValueError("用户记录产物不在对应修订目录")
        resolved = registry.resolve_ct_source(artifacts["template_path"],
                                              require_supported=False)
        if (resolved["source_id"] != payload["source"]["id"]
                or resolved["branch"] != payload["source"]["branch"]
                or resolved["sha256"] != payload["source"]["sha256"]):
            raise ValueError("用户子集来源登记发生变化")
        if (resolved["capabilities"]["capabilities"].get("closed_cell") or {}).get(
                "compiler") != "frreact.gem_supcrtbl_full":
            raise ValueError("用户子集缺少已登记闭合单格能力")
    elif kind == "parameter_set":
        gem_models.validate_parameter_set(payload["parameter_set"])
    else:
        raise ValueError("未知用户记录类型 " + str(kind))
    return payload


def list_records(*, root=None, kind=None, query="", verify=True):
    root = root_dir(root)
    base = root / "records"
    if not base.is_dir():
        return []
    term = str(query or "").strip().casefold()
    out = []
    for entry in sorted(base.iterdir()):
        if not entry.is_dir() or not _ID.match(entry.name):
            continue
        dirs = _revision_dirs(root, entry.name)
        if not dirs:
            continue
        try:
            payload = read_record(entry.name, root=root) if verify else _load_doc(
                dirs[-1] / "record.json")
        except ValueError as exc:
            if verify:
                raise
            continue
        if kind and payload.get("kind") != kind:
            continue
        haystack = json.dumps([
            payload.get("record_id"), payload.get("title"),
            payload.get("spec"), payload.get("validation")], ensure_ascii=False).casefold()
        if term and term not in haystack:
            continue
        spec = payload.get("spec") or {}
        out.append(dict(
            record_id=payload["record_id"], kind=payload["kind"],
            revision=payload["revision"], revisions=len(dirs),
            scientific_key=payload["scientific_key"],
            title=payload.get("title"), sha256=payload.get("record_sha256"),
            elements=spec.get("elements"), species=(
                (payload.get("validation") or {}).get("species")),
            model=(payload.get("validation") or {}).get("model"),
            overrides=sorted(spec.get("overrides") or {}),
            license_status=payload.get("license_status"),
            export_restriction=payload.get("export_restriction")))
    return out


def known_revisions(record_id, *, root=None):
    root = root_dir(root)
    return [int(d.name.split("-", 1)[1]) for d in _revision_dirs(root, record_id)]


def _append_subset_revision(root, latest, spec, title=None, notes=None):
    norm = _normalize_subset_spec(spec)
    title = str(title if title is not None else latest.get("title") or norm["title"])
    norm["title"] = title
    notes = latest.get("notes", "") if notes is None else str(notes)
    key = scientific_key("thermo_subset", norm)
    if key == latest.get("scientific_key"):
        return latest
    record_id = latest["record_id"]
    revision = _next_revision(root, record_id)
    parent_sha = _sha_bytes((root / "records" / record_id /
                             ("rev-%04d" % latest["revision"]) /
                             "record.json").read_bytes()) if False else latest.get("record_sha256")
    return _build_subset_revision(root, record_id, revision, norm, title,
                                  parent_sha, notes)


def edit_subset(record_id, *, patch=None, overrides=None, title=None, notes=None,
                root=None):
    """Append a new revision of a user-owned subset record.

    ``patch`` may update spec keys (elements/include_aqueous/include_solids/
    window/valence/record_order/title).  ``overrides`` replaces the whole raw
    override map; use :func:`set_override` for a single record edit.
    """
    root = root_dir(root)
    with _lock(root):
        latest = read_record(record_id, root=root)
        if latest["kind"] != "thermo_subset":
            raise ValueError("只有 thermo_subset 用户记录支持 edit_subset")
        spec = deepcopy(latest["spec"])
        if patch:
            if not isinstance(patch, dict):
                raise ValueError("patch 须为对象")
            for key, value in patch.items():
                if key in ("record_id", "kind", "revision"):
                    raise ValueError("不允许修改记录身份字段")
                spec[key] = deepcopy(value)
        if overrides is not None:
            if not isinstance(overrides, dict):
                raise ValueError("overrides 须为对象")
            spec["overrides"] = deepcopy(overrides)
        if title is not None:
            spec["title"] = str(title)
            title = str(title)
        return _append_subset_revision(root, latest, spec, title=title, notes=notes)


def set_override(record_id, species, family, values, *, root=None):
    """Merge one model family override into a copy of the latest spec."""
    if not isinstance(values, dict) or not values:
        raise ValueError("覆盖值须为非空对象")
    root = root_dir(root)
    with _lock(root):
        latest = read_record(record_id, root=root)
        if latest["kind"] != "thermo_subset":
            raise ValueError("只有 thermo_subset 用户记录支持参数覆盖")
        spec = deepcopy(latest["spec"])
        overrides = spec.setdefault("overrides", {})
        entry = overrides.setdefault(species, {})
        if not isinstance(entry, dict):
            raise ValueError("该物种覆盖格式无效")
        family_values = entry.setdefault(family, {})
        if not isinstance(family_values, dict):
            raise ValueError("模型族覆盖格式无效")
        family_values.update(deepcopy(values))
        return _append_subset_revision(root, latest, spec)


def copy_record(record_id, *, new_id=None, title=None, root=None):
    """Make an independent user record copy (new source paths, same science)."""
    root = root_dir(root)
    with _lock(root):
        latest = read_record(record_id, root=root)
        kind = latest["kind"]
        if kind == "thermo_subset":
            spec = deepcopy(latest["spec"])
            if title is not None:
                spec["title"] = str(title)
            if new_id is None:
                new_id = "copy-" + latest["record_id"][:52]
            new_id = _record_id(new_id)
            if _revision_dirs(root, new_id):
                raise ValueError("新记录 ID 已存在")
            norm = _normalize_subset_spec(spec)
            return _build_subset_revision(root, new_id, 1, norm,
                                          str(title if title is not None else latest["title"]),
                                          None, latest.get("notes", ""))
        if kind == "parameter_set":
            if new_id is None:
                new_id = "copy-" + latest["record_id"][:52]
            new_id = _record_id(new_id)
            if _revision_dirs(root, new_id):
                raise ValueError("新记录 ID 已存在")
            payload = _parameter_payload(
                root, new_id, 1, latest["parameter_set"],
                str(title if title is not None else latest["title"]), None,
                latest.get("notes", ""))
            _write_new(root / "records" / new_id / "rev-0001" / "record.json",
                       _doc_bytes(payload))
            return payload
        raise ValueError("不支持复制的记录类型")


def undo_record(record_id, *, root=None):
    """Append a new revision restoring the previous revision's scientific content."""
    root = root_dir(root)
    with _lock(root):
        dirs = _revision_dirs(root, record_id)
        if len(dirs) < 2:
            raise ValueError("该记录没有可撤销的上一修订")
        latest = read_record(record_id, root=root)
        previous = read_record(record_id, latest["revision"] - 1, root=root)
        if latest["kind"] != previous["kind"]:
            raise ValueError("修订类型不一致")
        if latest["kind"] == "thermo_subset":
            spec = deepcopy(previous["spec"])
            revision = _next_revision(root, record_id)
            payload = _build_subset_revision(
                root, record_id, revision, _normalize_subset_spec(spec),
                previous["title"], latest.get("record_sha256"),
                f"撤销至修订 {previous['revision']}")
            return payload
        revision = _next_revision(root, record_id)
        payload = _parameter_payload(
            root, record_id, revision, previous["parameter_set"], previous["title"],
            latest.get("record_sha256"), f"撤销至修订 {previous['revision']}")
        _write_new(root / "records" / record_id / ("rev-%04d" % revision) /
                   "record.json", _doc_bytes(payload))
        return payload


def _diff_json(left, right, path=()):
    changes = []
    if type(left) is not type(right):
        return [dict(path=list(path), before=left, after=right)]
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left:
                changes.append(dict(path=list(path) + [key], before=None,
                                    after=right[key]))
            elif key not in right:
                changes.append(dict(path=list(path) + [key], before=left[key],
                                    after=None))
            else:
                changes.extend(_diff_json(left[key], right[key], tuple(path) + (key,)))
    elif isinstance(left, list):
        if left != right:
            changes.append(dict(path=list(path), before=left, after=right))
    elif left != right:
        changes.append(dict(path=list(path), before=left, after=right))
    return changes


def diff_revisions(record_id, left, right, *, root=None):
    a = read_record(record_id, left, root=root)
    b = read_record(record_id, right, root=root)
    spec_changes = _diff_json(a.get("spec"), b.get("spec"))
    raw_changes = []
    if a["kind"] == "thermo_subset" and b["kind"] == "thermo_subset":
        ra = json.loads(Path(a["artifacts"]["raw_path"]).read_text())["Species"]
        rb = json.loads(Path(b["artifacts"]["raw_path"]).read_text())["Species"]
        for name in sorted(set(ra) | set(rb)):
            if name not in ra or name not in rb:
                raw_changes.append(dict(species=name, before=ra.get(name),
                                        after=rb.get(name)))
            else:
                delta = _diff_json(ra[name], rb[name])
                if delta:
                    raw_changes.append(dict(species=name, changes=delta))
    return dict(record_id=record_id, left=left, right=right,
                left_sha256=(a.get("artifacts") or {}).get("template_sha256")
                or a.get("source", {}).get("sha256"),
                right_sha256=(b.get("artifacts") or {}).get("template_sha256")
                or b.get("source", {}).get("sha256"),
                scientific_key_changed=a.get("scientific_key") != b.get("scientific_key"),
                spec_changes=spec_changes, raw_changes=raw_changes,
                left_title=a.get("title"), right_title=b.get("title"))


def diff_latest_against(record_id, candidate_spec, *, root=None):
    root = root_dir(root)
    latest = read_record(record_id, root=root)
    if latest["kind"] != "thermo_subset":
        raise ValueError("仅 thermo_subset 支持规格差异预览")
    norm = _normalize_subset_spec(candidate_spec)
    return dict(record_id=record_id, base_revision=latest["revision"],
                changed=latest["scientific_key"] != scientific_key("thermo_subset", norm),
                spec_changes=_diff_json(latest["spec"], norm),
                before=latest["spec"], after=norm)


def export_record(record_id, path, *, revision=None, root=None):
    """Export a restricted portable JSON record (never a database dump)."""
    payload = read_record(record_id, revision, root=root)
    path = Path(path).expanduser()
    if path.exists() or path.is_symlink():
        raise ValueError("请使用新的导出文件名，保留已有文件")
    if payload["kind"] == "thermo_subset":
        doc = dict(
            format=EXPORT_FORMAT, restriction=EXPORT_RESTRICTION,
            schema=RECORD_SCHEMA, kind="thermo_subset",
            record_id=payload["record_id"], title=payload["title"],
            notes=payload.get("notes", ""), spec=deepcopy(payload["spec"]),
            validation=deepcopy(payload.get("validation")),
            template_sha256=payload["artifacts"]["template_sha256"],
            raw_sha256=payload["artifacts"]["raw_sha256"],
            source=dict(id=payload["source"]["id"], branch=payload["source"]["branch"],
                        sha256=payload["source"]["sha256"]),
            source_raw_sha256=library.RAW_SHA256,
            license=payload.get("license"),
            license_status=payload.get("license_status"),
            source_conflicts=deepcopy(payload.get("source_conflicts") or []),
            export_limitation=EXPORT_RESTRICTION,
            contains_full_database=False)
    elif payload["kind"] == "parameter_set":
        doc = dict(
            format=EXPORT_FORMAT, restriction=_PARAMETER_EXPORT_RESTRICTION,
            schema=RECORD_SCHEMA, kind="parameter_set",
            record_id=payload["record_id"], title=payload["title"],
            notes=payload.get("notes", ""),
            parameter_set=deepcopy(payload["parameter_set"]),
            validation=deepcopy(payload.get("validation")),
            license=payload.get("license"),
            export_limitation=_PARAMETER_EXPORT_RESTRICTION,
            contains_full_database=False)
    else:
        raise ValueError("未知记录类型")
    data = _canonical(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return str(path)


def import_record(path, *, root=None, preserve_id=True, new_id=None):
    """Import a restricted JSON record, rebuilding artifacts inside this root."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("format") != EXPORT_FORMAT or doc.get("contains_full_database") is not False:
        raise ValueError("仅支持本软件导出的受限制用户记录格式")
    root = root_dir(root)
    kind = doc.get("kind")
    if kind == "thermo_subset":
        if doc.get("source_raw_sha256") != library.RAW_SHA256:
            raise ValueError("导出记录的原库摘要与本机不匹配，拒绝虚构可重编译性")
        spec = _normalize_subset_spec(doc.get("spec"))
        spec["title"] = str(doc.get("title") or spec["title"])
        record_id = new_id or (doc.get("record_id") if preserve_id else None)
        with _lock(root):
            if record_id and _revision_dirs(root, record_id):
                raise ValueError("导入的记录 ID 已存在；请使用新 ID 或保留历史并另存")
        payload = create_subset(spec, title=doc.get("title"), record_id=record_id,
                                notes=doc.get("notes", ""), root=root)
        # Template files embed their absolute raw path, so the template digest
        # can only match when materialised at the original path.  The raw
        # subset bytes and species list are path independent and must match.
        expected_raw = doc.get("raw_sha256") or (
            doc.get("validation") or {}).get("raw_sha256")
        if expected_raw and payload["artifacts"]["raw_sha256"] != expected_raw:
            raise ValueError("导入记录重建后的原始子集摘要与导出记录不符")
        expected_count = (doc.get("validation") or {}).get("raw_record_count")
        if expected_count and len(payload["validation"]["species"]) != expected_count:
            raise ValueError("导入记录的物种数量与导出记录不符")
        return payload
    if kind == "parameter_set":
        record_id = new_id or (doc.get("record_id") if preserve_id else None)
        payload = save_parameter_set(doc.get("parameter_set"), record_id=record_id,
                                     title=doc.get("title"),
                                     notes=doc.get("notes", ""), root=root)
        return payload
    raise ValueError("导出记录类型未知")


def rebuild_cache(root=None):
    """Verify or rebuild the read-only raw cache then re-verify user records."""
    raw_path = library.raw_supcrtbl_path(refresh=False)
    if _sha_file(raw_path) != library.RAW_SHA256:
        raw_path = library.raw_supcrtbl_path(refresh=True)
    root = root_dir(root)
    verified = []
    for row in list_records(root=root, verify=False):
        payload = read_record(row["record_id"], root=root)
        verified.append(dict(record_id=payload["record_id"],
                             revision=payload["revision"],
                             kind=payload["kind"]))
    return dict(raw_path=str(raw_path), raw_sha256=library.RAW_SHA256,
                cache_root=str(library.cache_root()),
                user_root=str(root), records_verified=verified,
                rebuildable=True)


def cache_status(root=None):
    raw_path = Path(library.raw_supcrtbl_path(),)
    return dict(raw_path=str(raw_path), raw_sha256=_sha_file(raw_path),
                expected_raw_sha256=library.RAW_SHA256,
                cache_root=str(library.cache_root()),
                user_root=str(root_dir(root)),
                relation="read_only_origin -> embedded_raw_cache -> user_record_revisions -> project_overrides")


def library_index(root=None):
    """Summarize the read-only/user/cache relationship for UI and evidence."""
    root = root_dir(root)
    return dict(
        schema=LIBRARY_SCHEMA,
        read_only=[dict(id=lib["id"], title=lib["title"], release=lib.get("release"),
                        branch=lib.get("branch"), path=lib.get("location"),
                        sha256=lib.get("sha256"), license_status=lib.get("license_status"),
                        conflicts=lib.get("conflicts"),
                        conflict_details=lib.get("conflict_details") or [])
                   for lib in library.libraries()],
        user=dict(root=str(root), records=list_records(root=root)),
        parameter_sets=[row for row in list_records(root=root, kind="parameter_set")],
        cache=cache_status(root),
        export_format=EXPORT_FORMAT, export_restriction=EXPORT_RESTRICTION)

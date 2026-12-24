"""Public chemistry system library and project bindings with explicit upgrades.

* A *chemistry system* is an immutable, append-only public revision carrying a
  complete validated design: source/branch, stable keys, elements, phases,
  species, minerals, exclusions, model codes and parameters with units,
  temperature/pressure, recipe text, selection policy and validation summary.
* A *project* points at one exact system revision plus its own local
  overrides (for example temperature, pressure or activity parameters).
  Editing a project never mutates the public system or another project.
* Moving to a newer public revision requires :func:`preview_upgrade` and an
  explicit confirmation token passed to :func:`upgrade_project`; reading an
  old project never silently follows the latest revision.
* Source files are verified on demand; moving or changing a source requires
  an explicit :func:`migrate_system` revision and a project upgrade.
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

from . import gem_source_registry as registry
from .gem_chemical_design import Catalogue, SCHEMA as DESIGN_SCHEMA

SYSTEM_SCHEMA = "frreact.chemistry-system/1"
PROJECT_SCHEMA = "frreact.chemistry-project/1"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
OVERRIDE_FIELDS = (
    "temperature_C", "pressure_Pa", "aqueous_model", "aqueous_params",
    "aqueous_background", "aqueous_mode", "gas_eos", "gas_parameters",
)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonical(value):
    return registry.canonical_json_bytes(value)


def _sha(value):
    return sha256(value).hexdigest()


def _payload_digest(payload):
    core = {k: v for k, v in payload.items()
            if k not in ("system_sha256", "project_sha256")}
    return _sha(_canonical(core))


def _doc_bytes(payload, digest_field):
    return _canonical(dict(payload=payload,
                           sha256=_sha(_canonical(payload))))


def _encode_payload(payload):
    return _canonical(dict(payload=payload, sha256=_sha(_canonical(payload))))


def _decode_doc(path, kind):
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"{kind}文件缺失或不可读") from exc
    if (not isinstance(doc, dict) or set(doc) != {"payload", "sha256"}
            or not isinstance(doc["payload"], dict)):
        raise ValueError(f"{kind}文件格式无效")
    if doc["sha256"] != _sha(_canonical(doc["payload"])):
        raise ValueError(f"{kind}文件内容被篡改（摘要不符）")
    return doc["payload"]


def _write_new(path, data):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError("拒绝覆盖已有公共化学体系修订")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _write_replace(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp-" + os.urandom(4).hex())
    with tmp.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def system_root(root=None):
    if root is not None:
        return Path(root).expanduser().resolve()
    override = os.environ.get("FRREACT_CHEM_SYSTEM_LIBRARY")
    if override:
        return Path(override).expanduser().resolve()
    return registry.ROOT / "var/runtime/chemistry/system-library"


def project_root(root=None):
    if root is not None:
        return Path(root).expanduser().resolve()
    override = os.environ.get("FRREACT_CHEM_PROJECTS")
    if override:
        return Path(override).expanduser().resolve()
    return registry.ROOT / "var/runtime/chemistry/projects"


def _check_id(value, label):
    value = str(value or "")
    if not _ID.match(value):
        raise ValueError(f"{label}仅允许字母数字和 . _ -，长度 1–64")
    return value


@contextmanager
def _lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(root / ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _revisions(base, pattern="rev-"):
    if not base.is_dir():
        return []
    rows = []
    for child in sorted(base.iterdir()):
        if child.is_dir() and child.name.startswith(pattern):
            tail = child.name[len(pattern):]
            if tail.isdigit():
                rows.append((int(tail), child))
    return [d for _, d in sorted(rows)]


def _catalogue_for_source(source):
    source_id = str(source.get("id") or "")
    if source_id.startswith("gems:mines:"):
        branch = source.get("branch") or source_id.split(":")[-1]
        record = registry.mines_source_record(source["path"], branch)
        if (record["id"] != source_id or record.get("branch") != branch
                or record["sha256"] != source.get("sha256")):
            raise ValueError("MINES 来源身份或内容指纹与登记不符")
        entry = dict(kind="mines", record=record)
        resolved = dict(
            path=record["path"], sha256=record["sha256"], table=dict(
                database="MINES DB19.1", version=record.get("version"),
                sha256=record.get("sha256"), valence=record.get("valence") or {}),
            capabilities=record.get("capabilities"), source_id=record["id"],
            source_name=record.get("name"), source_role=record.get("source_role"),
            branch=record.get("branch"), fingerprint=record.get("fingerprint"),
            registration=None, supported=False)
        return Catalogue(entry), resolved
    if source_id in ("gems:supcrt1998", "gems:psinagra2020"):
        record = registry.gembase_source_record(
            source["path"], source_id, source.get("branch"))
        if (record["id"] != source_id
                or record.get("branch") != source.get("branch")
                or record["sha256"] != source.get("sha256")):
            raise ValueError("GEMBASE 来源身份或内容指纹与登记不符")
        entry = dict(kind="gemsdb", record=record)
        resolved = dict(
            path=record["path"], sha256=record["sha256"], table=dict(
                database=record.get("source_kind") or source_id,
                version=record.get("version"),
                sha256=record.get("sha256"), valence=record.get("valence") or {}),
            capabilities=record.get("capabilities"), source_id=record["id"],
            source_name=record.get("title") or record.get("name"),
            source_role=record.get("source_role"), branch=record.get("branch"),
            fingerprint=record.get("fingerprint"), registration=None,
            supported=False)
        return Catalogue(entry), resolved
    resolved = registry.resolve_ct_source(
        {"path": source["path"], "sha256": source["sha256"],
         "branch": source.get("branch")}, require_supported=False)
    return Catalogue(resolved), resolved


def _selection_encode(draft, selection=None):
    supplied = deepcopy(selection) if isinstance(selection, dict) else {}
    aq = draft.get("aqueous_species") or []
    requested = ((supplied.get("aqueous_species") or {}).get("policy")
                 if isinstance(supplied.get("aqueous_species"), dict) else None)
    if aq:
        policy = "explicit_list"
    elif requested == "explicit_empty":
        policy = "explicit_empty"
    else:
        policy = "rule_generated"
    if policy == "explicit_empty" and "aqueous" in (draft.get("phase_classes") or []):
        raise ValueError("显式空选水相物种须关闭水相相类；启用时可留空按规则生成或列出限定物种")
    minerals = draft.get("minerals") or []
    elements = draft.get("elements") or []
    return dict(
        elements=dict(policy="explicit_list" if elements else "explicit_empty",
                      items=list(elements)),
        phase_classes=dict(policy="explicit_list" if draft.get("phase_classes")
                           else "explicit_empty",
                           items=list(draft.get("phase_classes") or [])),
        aqueous_species=dict(policy=policy, items=list(aq)),
        minerals=dict(policy="explicit_list" if minerals else "explicit_empty",
                      items=list(minerals)))


def _system_content_key(title, design, source_info, selection, recipe_text,
                        model_meta, units):
    return _sha(_canonical(dict(design=design, source=source_info,
                                selection=selection, recipe_text=recipe_text,
                                model=model_meta, units=units, title=title)))


def _make_system_payload(draft, catalogue, resolved, *, recipe_text="",
                         selection=None, title="", notes="", revision=1,
                         parent_sha256=None, migration=None):
    catalogue.validate(draft)
    issues = catalogue.issues(draft)
    if issues:
        raise ValueError("化学体系尚未通过校验：" + "；".join(issues))
    source = dict(draft["source"])
    table = resolved.get("table") or {}
    valence = {k: v for k, v in (table.get("valence") or {}).items()
               if k in draft.get("elements") or k == "O"}
    model_meta = dict(
        aqueous_code=draft.get("aqueous_model"),
        aqueous_native_key=(catalogue.aqueous_descriptor(draft.get("aqueous_model"))
                            .get("native_key") if draft.get("aqueous_model") else None),
        aqueous_sMod=(catalogue.aqueous_descriptor(draft.get("aqueous_model"))
                      .get("sMod") if draft.get("aqueous_model") else None),
        aqueous_descriptor=(catalogue.aqueous_descriptor(draft.get("aqueous_model"))
                            if draft.get("aqueous_model") else None),
        aqueous_parameters=list(draft.get("aqueous_params") or []),
        aqueous_background=draft.get("aqueous_background"),
        aqueous_mode=draft.get("aqueous_mode"),
        gas_code=draft.get("gas_eos") or "-",
        gas_descriptor=catalogue.gas_descriptor(draft.get("gas_eos") or "-"),
        gas_parameters_present=draft.get("gas_parameters") is not None,
        source_version=catalogue.version)
    units = dict(temperature="degC", pressure="Pa",
                 aqueous_parameters="PMc[0:5] 原生活度模型参数",
                 aqueous_concentration="molal (mol/kgw) for solution recipes",
                 recipe_amounts="按 recipe_text 显式单位；用户子集 mol/mmol/umol/µmol")
    enc = _selection_encode(draft, selection)
    exclusions = catalogue.exclusions(draft)
    tables = catalogue.parameter_tables(draft)
    parameter_summary = {
        "errors": list(tables.get("errors") or []),
        "warnings": list(tables.get("warnings") or []),
        "aqueous_sha256": (tables.get("aqueous") or {}).get("sha256")
        if isinstance(tables.get("aqueous"), dict) else None,
        "gas_status": ("disabled" if draft.get("gas_eos") == "-" else
                       ("parameter_set" if isinstance(tables.get("gas"), dict)
                        and "payload" in tables.get("gas") else "source_native")),
    }
    validation = dict(
        validated=True, issues=issues, exclusions=exclusions,
        parameter_summary=parameter_summary,
        closed_cell_capability=deepcopy(catalogue.cap),
        window=list(catalogue.window) if catalogue.window else None,
        source_verified=True, design_schema=draft.get("schema"))
    source_info = dict(
        id=source["id"], path=source["path"], branch=source.get("branch"),
        sha256=source["sha256"], source_name=resolved.get("source_name"),
        database=table.get("database"), version=table.get("version"),
        database_sha256=table.get("sha256"),
        template_sha256=source["sha256"], source_role=resolved.get("source_role"))
    content_key = _system_content_key(title, draft, source_info, enc,
                                      str(recipe_text or ""), model_meta, units)
    payload = dict(
        schema=SYSTEM_SCHEMA, system_id=None, revision=revision,
        parent_sha256=parent_sha256, content_key=content_key,
        created_at=_now(), title=title, notes=str(notes or ""),
        source=source_info, branch=source.get("branch"),
        stable_keys=dict(elements=list(draft.get("elements") or []),
                         aqueous_species=list(draft.get("aqueous_species") or []),
                         minerals=list(draft.get("minerals") or []),
                         record_keys=dict(
                             aqueous_species=list(draft.get("aqueous_species") or []),
                             minerals=list(draft.get("minerals") or []))),
        elements_valence=valence,
        design=deepcopy(draft),
        selection=enc,
        exclusions=deepcopy(exclusions),
        model=model_meta, units=units,
        temperature_C=draft.get("temperature_C"),
        pressure_Pa=draft.get("pressure_Pa"),
        recipe_text=str(recipe_text or ""),
        validation=validation,
        migration=deepcopy(migration),
        source_fingerprint=source.get("sha256"))
    return payload, source_info, model_meta, units, enc, content_key


def _systems_dir(root):
    return system_root(root) / "systems"


def _system_dir(system_id, root=None):
    return _systems_dir(root) / _check_id(system_id, "化学体系 ID")


def _load_system_payload(path):
    payload = _decode_doc(path, "化学体系")
    if payload.get("schema") != SYSTEM_SCHEMA:
        raise ValueError("化学体系 schema 不符")
    if payload.get("system_sha256") != _payload_digest(payload):
        raise ValueError("化学体系内容摘要不符")
    return payload


def save_system(design, *, catalogue=None, resolved=None, recipe_text="",
                selection=None, title=None, notes="", system_id=None,
                root=None):
    """Persist a validated chemistry system (idempotent for same content)."""
    if not isinstance(design, dict) or design.get("schema") != DESIGN_SCHEMA:
        raise ValueError("请提供 frreact.gem-chemical-design/2 草稿")
    if catalogue is None:
        catalogue, resolved = _catalogue_for_source(design["source"])
    if resolved is None:
        catalogue.verify()
        resolved = registry.resolve_ct_source(design["source"],
                                              require_supported=False)
    title = str(title if title is not None else
                f"{design['source']['id']} 化学体系")
    root = system_root(root)
    with _lock(root):
        provisional, source_info, _model_meta, _units, _enc, content_key = (
            _make_system_payload(design, catalogue, resolved,
                                 recipe_text=recipe_text, selection=selection,
                                 title=title, notes=notes))
        # Idempotence: identical content in the same system (or auto id) adds
        # neither a source nor a scientific revision.
        if system_id is None:
            for row in list_systems(root=root):
                if row["content_key"] == content_key:
                    return read_system(row["system_id"], row["revision"], root=root)
            system_id = "chem-" + content_key[:12]
        system_id = _check_id(system_id, "化学体系 ID")
        base = _system_dir(system_id, root)
        dirs = _revisions(base)
        if dirs:
            latest = read_system(system_id, root=root)
            if latest.get("content_key") == content_key:
                return latest
            revision = latest["revision"] + 1
            parent = latest["system_sha256"]
        else:
            revision = 1
            parent = None
        payload, _s, _m, _u, _e, _key = _make_system_payload(
            design, catalogue, resolved, recipe_text=recipe_text,
            selection=selection, title=title, notes=notes, revision=revision,
            parent_sha256=parent)
        payload["system_id"] = system_id
        payload["system_sha256"] = _payload_digest(payload)
        destination = base / ("rev-%04d" % revision) / "system.json"
        _write_new(destination, _encode_payload(payload))
        return payload


def save_design(design, **kwargs):
    """Alias used by the desktop design dialog."""
    return save_system(design, **kwargs)


def read_system(system_id, revision=None, root=None):
    base = _system_dir(system_id, root)
    dirs = _revisions(base)
    if not dirs:
        raise ValueError("找不到化学体系 " + str(system_id))
    if revision is None:
        target = dirs[-1]
    else:
        matches = [d for d in dirs if d.name == "rev-%04d" % int(revision)]
        if not matches:
            raise ValueError("找不到该化学体系修订")
        target = matches[0]
    payload = _load_system_payload(target / "system.json")
    if payload.get("system_id") != str(system_id):
        raise ValueError("化学体系 ID 与存储路径不符")
    if int(payload.get("revision") or 0) != int(target.name.split("-", 1)[1]):
        raise ValueError("化学体系修订号与路径不符")
    return payload


def list_systems(*, root=None, verify=True):
    base = _systems_dir(root)
    if not base.is_dir():
        return []
    out = []
    for entry in sorted(base.iterdir()):
        if not entry.is_dir() or not _ID.match(entry.name):
            continue
        dirs = _revisions(entry)
        if not dirs:
            continue
        payload = read_system(entry.name, root=root)
        entry_row = dict(
            system_id=payload["system_id"], revision=payload["revision"],
            revisions=len(dirs), content_key=payload["content_key"],
            system_sha256=payload["system_sha256"], title=payload.get("title"),
            source=deepcopy(payload.get("source")),
            temperature_C=payload.get("temperature_C"),
            pressure_Pa=payload.get("pressure_Pa"),
            elements=payload.get("stable_keys", {}).get("elements"),
            selection=payload.get("selection", {}),
            recipe_present=bool(payload.get("recipe_text")))
        if verify:
            try:
                verify_system(entry.name, root=root)
                entry_row["source_status"] = "verified"
            except ValueError as exc:
                entry_row["source_status"] = "error: " + str(exc)
        out.append(entry_row)
    return out


def verify_system(system_id, revision=None, root=None):
    payload = read_system(system_id, revision, root=root)
    source = payload["source"]
    try:
        catalogue, resolved = _catalogue_for_source(source)
    except (ValueError, OSError, FileNotFoundError) as exc:
        raise ValueError("热力学来源缺失、迁移或内容变化，请显式迁移："
                         + str(exc)) from exc
    if (resolved["source_id"] != source["id"]
            or resolved.get("branch") != source.get("branch")
            or resolved["sha256"] != source.get("sha256")):
        raise ValueError("热力学来源身份与体系登记不符，请显式迁移")
    catalogue.validate(payload["design"])
    if payload["design"].get("source") != {
            "id": source["id"], "path": source["path"],
            "branch": source.get("branch"), "sha256": source["sha256"]}:
        raise ValueError("体系草稿来源与登记来源不符")
    issues = catalogue.issues(payload["design"])
    if issues:
        raise ValueError("体系校验问题：" + "；".join(issues))
    return dict(ok=True, system_id=payload["system_id"],
                revision=payload["revision"], content_key=payload["content_key"],
                source=source, catalogue=catalogue, resolved=resolved,
                cache_key=payload["content_key"])


def migrate_system(system_id, new_source_path, *, title=None, notes="",
                   root=None):
    """Create a new public revision pointing at a moved identical source file."""
    root = system_root(root)
    with _lock(root):
        latest = read_system(system_id, root=root)
        new_path = Path(new_source_path).expanduser().resolve()
        if not new_path.is_file():
            raise ValueError("新来源文件不存在")
        resolved_new = registry.resolve_ct_source({"path": str(new_path)},
                                                  require_supported=False)
        old_source = latest["source"]
        if (resolved_new["source_id"] != old_source["id"]
                or resolved_new.get("branch") != old_source.get("branch")):
            raise ValueError("迁移来源的库身份或分支与旧体系不一致")
        new_table = resolved_new.get("table") or {}
        if (new_table.get("database") != old_source.get("database")
                or new_table.get("version") != old_source.get("version")
                or new_table.get("sha256") != old_source.get("database_sha256")):
            raise ValueError("迁移来源的标准库身份不一致，不能静默替换科学来源")
        design = deepcopy(latest["design"])
        design["source"] = dict(
            id=resolved_new["source_id"], path=str(new_path),
            branch=resolved_new.get("branch"),
            sha256=resolved_new["sha256"])
        catalogue = Catalogue(resolved_new)
        # Preserve selection policy including explicit_empty when deriving.
        selection = deepcopy(latest.get("selection"))
        payload, *_ = _make_system_payload(
            design, catalogue, resolved_new,
            recipe_text=latest.get("recipe_text", ""), selection=selection,
            title=title if title is not None else latest.get("title"),
            notes=notes or f"源文件迁移自修订 {latest['revision']}",
            revision=latest["revision"] + 1,
            parent_sha256=latest["system_sha256"],
            migration=dict(from_revision=latest["revision"],
                           from_path=old_source["path"], to_path=str(new_path),
                           template_sha256_changed=(
                               resolved_new["sha256"] != old_source.get("sha256"))))
        payload["system_id"] = latest["system_id"]
        payload["system_sha256"] = _payload_digest(payload)
        destination = _system_dir(system_id, root) / (
            "rev-%04d" % payload["revision"]) / "system.json"
        _write_new(destination, _encode_payload(payload))
        return payload


# ---------------------------------------------------------------------------
# Projects


def _project_file(project_id, root=None):
    return project_root(root) / "projects" / _check_id(project_id, "项目 ID") / "project.json"


def _project_base(payload):
    return dict(payload["base_system"])


def _write_project_file(path, payload):
    _write_replace(path, _encode_payload(payload))


def _read_project_unchecked(project_id, root=None):
    path = _project_file(project_id, root)
    payload = _decode_doc(path, "项目")
    if payload.get("schema") != PROJECT_SCHEMA:
        raise ValueError("项目绑定 schema 不符")
    if payload.get("project_id") != str(project_id):
        raise ValueError("项目 ID 与路径不符")
    if payload.get("project_sha256") != _payload_digest(payload):
        raise ValueError("项目绑定内容摘要不符")
    return payload


def read_project(project_id, root=None, *, system_root=None):
    payload = _read_project_unchecked(project_id, root)
    base = payload["base_system"]
    system = read_system(base["system_id"], base["revision"], root=system_root)
    if system.get("system_sha256") != base.get("system_sha256"):
        raise ValueError("项目引用的公共体系修订摘要不符（禁止静默替换）")
    return payload


def _apply_overrides(draft, overrides, recipe_text=None, system_recipe=""):
    if not isinstance(overrides, dict):
        raise ValueError("项目覆盖须为对象")
    extra = set(overrides) - set(OVERRIDE_FIELDS) - {"recipe_text"}
    if extra:
        raise ValueError("项目覆盖含不允许的字段 " + "、".join(sorted(extra)))
    d = deepcopy(draft)
    for key, value in overrides.items():
        if key == "recipe_text":
            continue
        d[key] = deepcopy(value)
    recipe = overrides.get("recipe_text") if "recipe_text" in overrides else (
        recipe_text if recipe_text is not None else system_recipe)
    return d, str(recipe or "")


def _validate_effective(catalogue, draft, overrides):
    d, _ = _apply_overrides(draft, overrides)
    catalogue.validate(d)
    issues = catalogue.issues(d)
    if issues:
        raise ValueError("项目覆盖后的化学体系未通过校验：" + "；".join(issues))
    return d


def _effective_content_key(system, overrides):
    core = dict(base_system=dict(
        system_id=system["system_id"], revision=system["revision"],
        system_sha256=system["system_sha256"]),
        overrides=deepcopy(overrides))
    return _sha(_canonical(core))


def create_project(project_id, system_id, revision=None, *, overrides=None,
                   recipe_text=None, root=None, system_root=None):
    project_id = _check_id(project_id, "项目 ID")
    payload = None
    with _lock(project_root(root)):
        path = _project_file(project_id, root)
        if path.exists():
            raise ValueError("项目已存在；请打开现有项目或使用另存/升级")
        check = verify_system(system_id, revision, root=system_root)
        system = read_system(system_id, revision, root=system_root)
        overrides = deepcopy(overrides or {})
        catalogue = check["catalogue"]
        effective = _validate_effective(catalogue, system["design"], overrides)
        if recipe_text is not None:
            overrides = dict(overrides, recipe_text=str(recipe_text))
        payload = dict(
            schema=PROJECT_SCHEMA, project_id=project_id,
            created_at=_now(), updated_at=_now(),
            base_system=dict(system_id=system["system_id"],
                             revision=system["revision"],
                             system_sha256=system["system_sha256"]),
            overrides=overrides,
            effective_content_key=_effective_content_key(system, overrides),
            cache_key=_sha(_canonical(dict(
                base_system=dict(system_id=system["system_id"],
                                 revision=system["revision"],
                                 system_sha256=system["system_sha256"]),
                overrides=overrides))),
            history=[dict(action="create", time=_now(),
                          system_id=system["system_id"],
                          revision=system["revision"])])
        payload["project_sha256"] = _payload_digest(payload)
        _write_project_file(path, payload)
    return payload


def list_projects(*, root=None, system_root=None):
    base = project_root(root) / "projects"
    if not base.is_dir():
        return []
    out = []
    for entry in sorted(base.iterdir()):
        if entry.is_dir() and (entry / "project.json").is_file():
            try:
                payload = read_project(entry.name, root=root, system_root=system_root)
                out.append(dict(
                    project_id=payload["project_id"],
                    base_system=deepcopy(payload["base_system"]),
                    overrides=deepcopy(payload["overrides"]),
                    effective_content_key=payload["effective_content_key"],
                    updated_at=payload["updated_at"]))
            except ValueError as exc:
                out.append(dict(project_id=entry.name, error=str(exc)))
    return out


def effective_project(project_id, *, root=None, system_root=None):
    payload = read_project(project_id, root=root, system_root=system_root)
    base = payload["base_system"]
    system = read_system(base["system_id"], base["revision"], root=system_root)
    check = verify_system(base["system_id"], base["revision"], root=system_root)
    catalogue = check["catalogue"]
    draft, recipe_text = _apply_overrides(
        system["design"], payload["overrides"],
        system_recipe=system.get("recipe_text", ""))
    catalogue.validate(draft)
    issues = catalogue.issues(draft)
    return dict(project=payload, system=system, draft=draft,
                recipe_text=recipe_text, issues=issues,
                catalogue=catalogue, resolved=check["resolved"],
                overrides=deepcopy(payload["overrides"]),
                effective_content_key=_effective_content_key(
                    system, payload["overrides"]))


def project_override(project_id, overrides=None, *, reset=False,
                     recipe_text=None, root=None, system_root=None):
    """Update only this project's local overrides; public system is unchanged."""
    with _lock(project_root(root)):
        payload = read_project(project_id, root=root, system_root=system_root)
        base = payload["base_system"]
        check = verify_system(base["system_id"], base["revision"], root=system_root)
        system = read_system(base["system_id"], base["revision"], root=system_root)
        merged = {} if reset else deepcopy(payload.get("overrides") or {})
        if overrides:
            if not isinstance(overrides, dict):
                raise ValueError("overrides 须为对象")
            merged.update(deepcopy(overrides))
        if recipe_text is not None:
            merged["recipe_text"] = str(recipe_text)
        _validate_effective(check["catalogue"], system["design"], merged)
        payload["overrides"] = merged
        payload["updated_at"] = _now()
        payload["effective_content_key"] = _effective_content_key(system, merged)
        payload["cache_key"] = payload["effective_content_key"]
        payload["history"].append(dict(
            action="override", time=_now(), fields=sorted(merged)))
        payload["project_sha256"] = _payload_digest(payload)
        _write_project_file(_project_file(project_id, root), payload)
        return payload


def save_project_as(project_id, new_project_id, *, root=None, system_root=None):
    new_project_id = _check_id(new_project_id, "项目 ID")
    with _lock(project_root(root)):
        source = read_project(project_id, root=root, system_root=system_root)
        target = _project_file(new_project_id, root)
        if target.exists():
            raise ValueError("另存项目 ID 已存在")
        payload = deepcopy(source)
        payload["project_id"] = new_project_id
        payload["created_at"] = _now()
        payload["updated_at"] = _now()
        payload["history"] = list(payload.get("history") or []) + [
            dict(action="save_as", time=_now(), from_project=project_id)]
        payload["project_sha256"] = _payload_digest(payload)
        _write_project_file(target, payload)
        return payload


def _system_diff(old_system, old_draft, old_recipe, new_system, new_draft,
                 new_recipe, overrides):
    changes = []

    def add(field, before, after):
        if before != after:
            changes.append(dict(field=field, before=before, after=after))

    add("source", old_system["source"], new_system["source"])
    add("temperature_C", old_draft.get("temperature_C"), new_draft.get("temperature_C"))
    add("pressure_Pa", old_draft.get("pressure_Pa"), new_draft.get("pressure_Pa"))
    for key in ("elements", "phase_classes", "aqueous_species", "minerals",
                "aqueous_model", "aqueous_params", "aqueous_background",
                "aqueous_mode", "gas_eos", "gas_parameters"):
        add(key, old_draft.get(key), new_draft.get(key))
    add("recipe_text", old_recipe, new_recipe)
    add("selection",
        old_system.get("selection", {}).get("aqueous_species"),
        new_system.get("selection", {}).get("aqueous_species"))
    return changes


def preview_upgrade(project_id, target_revision=None, *, root=None, system_root=None):
    """Preview a public revision upgrade without modifying the project."""
    payload = read_project(project_id, root=root, system_root=system_root)
    base = payload["base_system"]
    old_system = read_system(base["system_id"], base["revision"], root=system_root)
    target = read_system(base["system_id"],
                         target_revision if target_revision is not None
                         else None, root=system_root)
    old_check = verify_system(base["system_id"], base["revision"], root=system_root)
    new_check = verify_system(base["system_id"], target["revision"], root=system_root)
    old_draft, old_recipe = _apply_overrides(
        old_system["design"], payload["overrides"],
        system_recipe=old_system.get("recipe_text", ""))
    new_draft, new_recipe = _apply_overrides(
        target["design"], payload["overrides"],
        system_recipe=target.get("recipe_text", ""))
    try:
        _validate_effective(new_check["catalogue"], target["design"],
                            payload["overrides"])
        issues = []
    except ValueError as exc:
        issues = [str(exc)]
    changes = _system_diff(old_system, old_draft, old_recipe, target, new_draft,
                           new_recipe, payload["overrides"])
    token_core = dict(project=project_id, from_revision=old_system["revision"],
                      from_sha256=old_system["system_sha256"],
                      to_revision=target["revision"],
                      to_sha256=target["system_sha256"],
                      overrides=payload["overrides"], changes=changes)
    token = _sha(_canonical(token_core))
    return dict(project_id=project_id,
                from_system=dict(id=base["system_id"],
                                 revision=old_system["revision"],
                                 system_sha256=old_system["system_sha256"]),
                to_system=dict(id=target["system_id"],
                               revision=target["revision"],
                               system_sha256=target["system_sha256"]),
                changes=changes, no_changes=not changes, issues=issues,
                valid=not issues, requires_confirmation=bool(changes),
                confirmation_token=token)


def upgrade_project(project_id, target_revision, confirm_token, *, root=None,
                    system_root=None):
    """Apply a pre-viewed revision upgrade only with the matching token."""
    with _lock(project_root(root)):
        preview = preview_upgrade(project_id, target_revision, root=root,
                                  system_root=system_root)
        if confirm_token != preview["confirmation_token"]:
            raise ValueError("升级确认令牌不符；请重新查看升级差异")
        if preview["issues"]:
            raise ValueError("目标修订在保留当前项目覆盖后无效：" +
                             "；".join(preview["issues"]))
        payload = read_project(project_id, root=root, system_root=system_root)
        target = read_system(preview["to_system"]["id"],
                             preview["to_system"]["revision"], root=system_root)
        if not preview["no_changes"]:
            payload["base_system"] = dict(
                system_id=target["system_id"], revision=target["revision"],
                system_sha256=target["system_sha256"])
            payload["updated_at"] = _now()
            payload["effective_content_key"] = _effective_content_key(
                target, payload["overrides"])
            payload["cache_key"] = payload["effective_content_key"]
            payload["history"].append(dict(
                action="upgrade", time=_now(),
                from_revision=preview["from_system"]["revision"],
                to_revision=target["revision"]))
            payload["project_sha256"] = _payload_digest(payload)
            _write_project_file(_project_file(project_id, root), payload)
        return dict(preview=preview, project=payload,
                    upgraded=bool(not preview["no_changes"]))


def project_diff_against(project_id, design, recipe_text="", *, root=None,
                         system_root=None):
    """Compare a draft in the designer against the project's effective state."""
    effective = effective_project(project_id, root=root, system_root=system_root)
    changes = []
    for key in ("elements", "phase_classes", "aqueous_species", "minerals",
                "temperature_C", "pressure_Pa", "aqueous_model",
                "aqueous_params", "aqueous_background", "aqueous_mode",
                "gas_eos", "gas_parameters", "source"):
        if design.get(key) != effective["draft"].get(key):
            changes.append(dict(field=key, draft=design.get(key),
                                project=effective["draft"].get(key)))
    if str(recipe_text or "") != effective["recipe_text"]:
        changes.append(dict(field="recipe_text", draft=str(recipe_text or ""),
                            project=effective["recipe_text"]))
    return dict(project_id=project_id,
                base_system=effective["project"]["base_system"],
                overrides=effective["overrides"],
                changes=changes, equal=not changes)


def project_status(project_id, *, root=None, system_root=None):
    payload = read_project(project_id, root=root, system_root=system_root)
    base = payload["base_system"]
    try:
        check = verify_system(base["system_id"], base["revision"], root=system_root)
        source_ok = True
        error = None
        cache_key = check["cache_key"]
    except ValueError as exc:
        source_ok = False
        error = str(exc)
        cache_key = None
    expected_cache = _effective_content_key(
        read_system(base["system_id"], base["revision"], root=system_root),
        payload["overrides"])
    consistent = expected_cache == payload["effective_content_key"]
    return dict(project_id=project_id, base_system=base,
                overrides=payload["overrides"],
                effective_content_key=payload["effective_content_key"],
                cache_key_consistent=consistent,
                cache_valid=bool(source_ok and consistent),
                cache_invalidated=not bool(source_ok and consistent),
                source_verified=source_ok, error=error,
                history=list(payload.get("history") or []))


def migrate_project_source(project_id, new_source_path, *, root=None,
                           system_root=None):
    """Explicitly migrate a project's base system to a moved identical source."""
    with _lock(project_root(root)):
        payload = read_project(project_id, root=root, system_root=system_root)
        base = payload["base_system"]
        migrated = migrate_system(base["system_id"], new_source_path,
                                  root=system_root)
        preview = preview_upgrade(project_id, migrated["revision"], root=root,
                                  system_root=system_root)
        applied = upgrade_project(project_id, migrated["revision"],
                                  preview["confirmation_token"], root=root,
                                  system_root=system_root)
        return dict(migrated_system=migrated, preview=preview,
                    project=applied["project"])


def bind_project_to_system(project_id, system_id, revision=None, *,
                           root=None, system_root=None):
    """Use a public system in a new project; existing projects need upgrade."""
    project_id = _check_id(project_id, "项目 ID")
    path = _project_file(project_id, root)
    if not path.exists():
        return create_project(project_id, system_id, revision, root=root,
                              system_root=system_root)
    existing = read_project(project_id, root=root, system_root=system_root)
    system = read_system(system_id, revision, root=system_root)
    base = existing["base_system"]
    if (base["system_id"] == system["system_id"]
            and base["revision"] == system["revision"]
            and base["system_sha256"] == system["system_sha256"]):
        return existing
    raise ValueError("当前项目已绑定其他体系/修订；请查看并确认升级差异")

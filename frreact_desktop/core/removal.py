"""Deletion of owned desktop data and persistent removal of read-only catalogue entries."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import stat
from uuid import uuid4

from .. import paths
from .object_model import utc_now

FINAL_STATES = frozenset(("FAILED", "REJECTED", "COMPLETED", "ARCHIVED", "SUPERSEDED", "DRAFT", "CANCELLED"))


@dataclass(frozen=True)
class Deletion:
    kind: str
    key: str
    title: str
    runs: tuple[str, ...]
    path: Path | None
    owned: bool
    extras: tuple[Path, ...] = ()
    files: int = 0
    size: int = 0
    snapshot: str = ""
    route: str = ""
    paused: bool = False

    @property
    def targets(self):
        return ((self.path,) if self.path else ()) + self.extras


def _inventory(targets, rows):
    """Capture the confirmation scope. Endpoint hard links count towards bytes only once."""
    stamp = sha256()
    for row in rows:
        stamp.update(repr(tuple(row)).encode())
    seen = set()
    size = files = 0
    for target in targets:
        if not target.is_absolute() or target.resolve() != target:
            raise ValueError(f"结果路径越界或包含链接，已停止删除。{target}")
        device = target.lstat().st_dev
        pending = [target]
        while pending:
            p = pending.pop()
            s = p.lstat()
            if s.st_dev != device or stat.S_ISLNK(s.st_mode) or (stat.S_ISDIR(s.st_mode) and p.is_mount()):
                raise ValueError(f"结果目录包含链接或挂载点，已停止删除。{p}")
            stamp.update(repr((str(p),s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns)).encode())
            if stat.S_ISDIR(s.st_mode):
                pending.extend(sorted(p.iterdir()))
            elif stat.S_ISREG(s.st_mode):
                files += 1
                inode = (s.st_dev,s.st_ino)
                if inode not in seen:
                    seen.add(inode)
                    size += s.st_size
            else:
                raise ValueError(f"结果目录中有特殊文件，已停止删除。{p}")
    return files, size, stamp.hexdigest()


def _request_tree(row, params, dispatch):
    """Derive the private work directory from a verified request, never from output_dir alone."""
    route = dispatch["kind"]
    key = dispatch.get("key")
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("计算请求编号无效。")
    root = paths.VAR_DIR.resolve() / "requests" / route / key
    request = root / (key + ".json")
    if root.resolve() != root or not root.is_dir() or request.is_symlink() or not request.is_file():
        raise ValueError(f"无法核对独立工单目录，已停止删除。{root}")
    blob = request.read_bytes()
    ref = params.get("input") or {}
    if sha256(blob).hexdigest() != ref.get("sha256"):
        raise ValueError("工单文件与登记摘要不一致。")
    if route in ("gem-ct","rm-ht"):
        from frreact_core.geochemistry.v250.gem_system import fingerprint
        data = json.loads(blob)
        expected = "frreact.native-gem-request/1" if route=="gem-ct" else "frreact.phreeqcrm-hydrothermal/1"
        valid = (isinstance(data, dict) and data.get("schema") == expected
                 and fingerprint(data) == key == row["identity_hash"]
                 and row["id"] == "run_" + key[:16] == dispatch.get("task")
                 and dispatch.get("route") == route and row["kind"] == "production"
                 and str(root) == row["output_dir"]
                 and str(request) == ref.get("path") == row["manifest_path"]
                 and data.get("revision") == row["model_revision_id"]
                 and data.get("kind") == row["purpose"]
                 and all(data.get(k) == row[k] for k in ("project_id","sample_id")))
    else:
        from .ct_dispatch import check
        req = params["request"]
        resources = {k: req[k] for k in ("requested_cores","mpi_ranks","component_groups")}
        valid = (row["kind"] == "candidate" and dispatch.get("route") == "experiment"
                 and dispatch.get("task") == "ct-" + key and params["identity"] == row["identity_hash"]
                 and all(req[k] == row[k] for k in ("project_id","sample_id","model_revision_id"))
                 and not (root/"binding.json").is_symlink()
                 and check(dispatch, dict(req, input=ref, identity=params["identity"],resources=resources)) == root
                 and row["output_dir"] in ("", str(root/"run"))
                 and (not row["manifest_path"] or Path(row["manifest_path"]).resolve().is_relative_to(root)))
        if valid and (root/"status.json").exists():
            job = json.loads((root/"status.json").read_bytes())
            from frreact_core.native_status import workers
            valid = (not job.get("starting") and not workers(root)
                     and job.get("task",dispatch["task"]) == dispatch["task"]
                     and job.get("input_sha256",key) == key
                     and job.get("state") in ("全历史完成","故障暂停","提交失败","维护暂停","服务中断"))
    if not valid:
        raise ValueError("工单身份、运行状态或输出位置与登记信息不一致。")
    return root


def _extra_results(cat, key, root, route):
    """Include run-specific caches. Unmanaged files are never silently left behind."""
    extra = set()
    cache = paths.CACHE_DIR.resolve()
    if key and Path(key).name == key and key not in (".",".."):
        flows = cache/"streamlines"/key
        if flows.is_symlink() or (flows.exists() and not flows.is_dir()):
            raise ValueError(f"流线缓存位置异常。{flows}")
        if flows.is_dir():
            extra.add(flows)
    for table in ("field_sets", "checkpoints", "artifacts"):
        for row in cat.query(f"SELECT path,meta_json FROM {table} WHERE run_id=? AND path<>''",(key,)):
            p = Path(row["path"].split("::",1)[0])
            if root and p.resolve().is_relative_to(root):
                continue
            if route == "native-ct" and table == "field_sets":
                meta = json.loads(row["meta_json"] or "{}")
                package, manifest = meta.get("package_sha256",""), meta.get("manifest_sha256","")
                if (re.fullmatch("[0-9a-f]{64}",package) and re.fullmatch("[0-9a-f]{64}",manifest)
                        and p.parent == cache/"accepted-fields"/package
                        and p.name in (manifest+".npz",manifest+"-dual.npz",manifest+"-dual-pores.npz")
                        and p.resolve() == p and p.is_file()):
                    extra.add(p)
                    continue
            raise ValueError(f"有结果文件位于独立计算目录之外，无法安全删除全部结果。{p}")
    return tuple(sorted(extra))


def _owned_root(service, project):
    """Only a single project created by this installation can own a tree."""
    root = Path(project["store_path"] or "")
    base = Path(service.projects_dir).resolve()
    if (not root.is_absolute() or root.parent.resolve() != base or root.is_symlink()
            or root.resolve().parent != base or root.name != project["name"]):
        return None
    manifest = root/"project.json"
    if not manifest.is_file() or manifest.is_symlink():
        return None
    try:
        data = json.loads(manifest.read_bytes())
    except (ValueError, OSError):
        return None
    if (data.get("id") != project["id"] or data.get("name") != project["name"]
            or data.get("meta", {}).get("schema") != "frreact.desktop-project/1"):
        return None
    return root.resolve()


def _check_references(cat, keys, path, project_id, extras=()):
    for key in keys:
        for child in cat.query("SELECT id FROM runs WHERE parent_run_id=?", (key,)):
            if child["id"] not in keys:
                raise ValueError(f"计算 {key} 仍是其他计算的父态，请先处理依赖。")
        for table, column in (("analyses","spec_json"), ("templates","payload_json")):
            if cat.scalar(f"SELECT 1 FROM {table} x WHERE instr(x.{column},?)>0 OR "
                          f"EXISTS (SELECT 1 FROM field_sets f WHERE f.run_id=? "
                          f"AND instr(x.{column},f.id)>0) LIMIT 1", (key,key)):
                raise ValueError(f"分析方案或视图模板仍引用计算 {key}。")
        if not project_id:
            for table in ("model_revisions","scenarios","experiments"):
                if cat.scalar(f"SELECT 1 FROM {table} WHERE instr(spec_json,?)>0 LIMIT 1",
                              (json.dumps(key),)):
                    raise ValueError(f"模型修订或实验仍使用计算 {key}，请先处理依赖。")
            if cat.scalar("SELECT 1 FROM runs WHERE id<>? AND (instr(params_json,?)>0 OR "
                          "parent_checkpoint IN (SELECT id FROM checkpoints WHERE run_id=?)) LIMIT 1",
                          (key,json.dumps(key),key)):
                raise ValueError(f"其他计算仍引用工单或检查点 {key}。")
    if project_id:
        if cat.scalar("SELECT 1 FROM runs r JOIN model_revisions v ON r.model_revision_id=v.id "
                      "JOIN models m ON m.id=v.model_id WHERE m.project_id=? AND r.project_id<>? LIMIT 1",
                      (project_id,project_id)):
            raise ValueError("其他项目的计算仍使用这里的模型版本。")
    if not path and not extras:
        return
    roots = ([path] if path else []) + [p for p in extras if p.is_dir()]
    individual = {p for p in extras if not p.is_dir()}
    for tree in roots:
        for table, column in (("analyses","spec_json"),("templates","payload_json"),
                              ("model_revisions","spec_json"),("experiments","spec_json"),
                              ("scenarios","spec_json"),("runs","params_json")):
            for ref in cat.query(f"SELECT id FROM {table} WHERE instr({column},?)>0",(str(tree)+"/",)):
                if table != "runs" or ref[0] not in keys:
                    raise ValueError(f"结果目录仍被 {ref[0]} 使用。")
    # Resolve repeated parent directories once per check, including symlink aliases.
    parents = {}
    prefixes = tuple(str(p)+"/" for p in roots)
    for table, owner, name in (("projects","id","store_path"), ("runs","id","output_dir"),
                              ("runs","id","manifest_path"),
                              ("field_sets","run_id","path"), ("artifacts","run_id","path"),
                              ("checkpoints","run_id","path"), ("samples","project_id","source_path"),
                              ("databases","id","source_path")):
        for ref in cat.query(f"SELECT DISTINCT {owner},{name} FROM {table} WHERE {name}<>''"):
            if table in ("projects","samples") and project_id and ref[0]==project_id:
                continue
            if table not in ("projects","samples","databases") and ref[0] in keys:
                continue
            src = Path(ref[1].split("::",1)[0])
            if src.parent not in parents:
                parents[src.parent] = src.parent.resolve()
            target = parents[src.parent]/src.name
            if target.is_symlink() or src.name == "..":
                target = target.resolve()
            if target in individual or target in roots or str(target).startswith(prefixes):
                raise ValueError(f"目录内的文件仍被 {ref[0]} 引用。")


def _desktop_run(row):
    meta = json.loads(row["meta_json"] or "{}")
    return (row["source"] == "desktop" and isinstance(meta,dict)
            and not any(meta.get(k) for k in ("imported_ct_package","campaign_role","protected","read_only")))


def plan(service, kind, key, *, allow_paused=False):
    cat = service.catalog
    if kind == "run":
        item = cat.get_run(key)
        if not item:
            raise ValueError("计算已不存在，请刷新。")
        project = cat.get_project(item["project_id"])
        rows = [item]
    elif kind == "project":
        item = project = cat.get_project(key)
        rows = cat.query("SELECT * FROM runs WHERE project_id=? ORDER BY id", (key,))
    else:
        raise ValueError("请选择项目或计算。")
    if not project:
        raise ValueError("原项目不存在，请刷新。")
    paused = kind == "run" and item["status"] == "PAUSED" and allow_paused
    for r in rows:
        if r["status"] not in FINAL_STATES and not paused:
            raise ValueError(f"计算 {r['title'] or r['name']} 处于 {r['status']}，仍有执行或恢复任务。")
    root = _owned_root(service, project)
    keys = tuple(r["id"] for r in rows)
    owned = bool(root and all(_desktop_run(r) and r["kind"]!="production" for r in rows))
    path, extras, route = None, (), ""
    if kind == "run":
        params = cat.run_params(key)
        dispatch = params.get("dispatch") or {} if isinstance(params, dict) else {}
        if not isinstance(dispatch, dict):
            raise ValueError("计算调度记录异常，已停止删除。")
        if (_desktop_run(item)
                and (dispatch.get("kind") in ("gem-ct","rm-ht") or
                     (dispatch.get("kind") == "native-ct" and dispatch.get("route") == "experiment"))):
            route = dispatch["kind"]
            try:
                path = _request_tree(item, params, dispatch)
            except (KeyError,TypeError,AttributeError) as exc:
                raise ValueError("工单登记信息不完整，已停止删除。") from exc
            owned = True
    if owned and kind=="project":
        # A project with controlled CT inputs, exports or other unrecognised
        # material is removable from the index only.
        safe = {"project.json","model.json","revisions","runs","exports"}
        owned = all(p.name in safe and not p.is_symlink() for p in root.iterdir())
        owned = owned and all(p.name in keys and not p.is_symlink() for p in (root/"runs").glob("*"))
        owned = owned and all(not r["output_dir"] or Path(r["output_dir"]).resolve()==root/"runs"/r["id"]
                              for r in rows)
        owned = owned and not any((root/"exports").glob("*"))
        if owned:
            path = root
    elif owned and not route:
        location = root/"runs"/key
        if (not key or Path(key).name!=key or key in (".","..")
                or (root/"runs").is_symlink() or location.is_symlink()
                or location.resolve().parent!=root/"runs"
                or (item["output_dir"] and Path(item["output_dir"]).resolve()!=location)):
            owned = False
        elif location.exists():
            if not location.is_dir():
                raise ValueError("运行目录异常，已取消删除。")
            path = location
    if paused and not owned:
        raise ValueError("只能取消或删除归属已核验的本地暂停任务。")
    if owned:
        if kind == "run":
            extras = _extra_results(cat,key,path,route)
        _check_references(cat,keys,path,key if kind=="project" else "",extras)
    totals = _inventory(((path,) if path else ()) + extras,rows) if owned else (0,0,"")
    return Deletion(kind,key,item["title"] or item["name"],keys,path,owned,extras,*totals,route,paused)


def _forget(cat, kind, key):
    for name in ("bookmarks","tags"):
        cat.execute(f"DELETE FROM {name} WHERE object_type=? AND object_id=?", (kind,key))


def _delete_records(cat, item):
    for root in item.targets:
        cat.execute("DELETE FROM import_cache WHERE path=? OR instr(path,?)=1 OR instr(path,?)=1",
                    (str(root),str(root)+"/",str(root)+"::"))
    for key in item.runs:
        for table, kind in (("variables","variable"),("field_sets","field_set"),
                            ("artifacts","artifact"),("checkpoints","checkpoint")):
            for name in ("bookmarks","tags"):
                cat.execute(f"DELETE FROM {name} WHERE object_type=? AND object_id IN "
                            f"(SELECT id FROM {table} WHERE run_id=?)",(kind,key))
        cat.execute("DELETE FROM variables WHERE field_set_id IN (SELECT id FROM field_sets WHERE run_id=?)", (key,))
        for table in ("variables","field_sets","artifacts","checkpoints","run_stages","run_overlays"):
            cat.execute(f"DELETE FROM {table} WHERE run_id=?", (key,))
        _forget(cat,"run",key)
        cat.execute("DELETE FROM runs WHERE id=?", (key,))
        cat.execute("DELETE FROM desktop_removed WHERE kind='run' AND object_id=?", (key,))
    if item.kind=="project":
        cat.execute("DELETE FROM model_revisions WHERE model_id IN (SELECT id FROM models WHERE project_id=?)",(item.key,))
        cat.execute("DELETE FROM scenarios WHERE experiment_id IN (SELECT id FROM experiments WHERE project_id=?)",(item.key,))
        for table in ("analyses","experiments","models","samples"):
            cat.execute(f"DELETE FROM {table} WHERE project_id=?", (item.key,))
        _forget(cat,"project",item.key)
        cat.execute("DELETE FROM project_titles WHERE project_id=?", (item.key,))
        cat.execute("DELETE FROM projects WHERE id=?", (item.key,))


def _lock_request(stack, item):
    if not item.route:
        return
    import fcntl
    for name in ("submission.lock","stage.lock","service.lock"):
        lock = item.path/name
        if not lock.exists():
            continue
        if lock.is_symlink() or not lock.is_file():
            raise ValueError(f"工单锁异常。{lock}")
        guard = stack.enter_context(lock.open("rb"))
        try:
            fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"计算 {item.key} 正在由服务使用，无法删除。") from exc


def cancel_paused(service, keys):
    """Stop scheduling a paused request. Its data and pause receipt stay intact."""
    cat = service.catalog
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("请选择要取消的暂停任务。")
    with ExitStack() as locks, cat.transaction():
        cat.execute("UPDATE runs SET status=status WHERE 0")
        for key in keys:
            row = cat.get_run(key)
            if not row or row["status"] != "PAUSED" or not _desktop_run(row):
                raise ValueError("只可取消已暂停的本地任务。请刷新状态。")
            params = cat.run_params(key)
            dispatch = params.get("dispatch") or {}
            if dispatch.get("kind") in ("gem-ct","rm-ht","native-ct"):
                root = _request_tree(row,params,dispatch)
                _lock_request(locks,Deletion("run",key,row["name"],(key,),root,True,route=dispatch["kind"]))
            elif not plan(service,"run",key,allow_paused=True).owned:
                raise ValueError("无法核对任务归属。")
            params["continue_after_restart"] = False
            changed = cat.execute("UPDATE runs SET status='CANCELLED',params_json=?,updated=? "
                                  "WHERE id=? AND status='PAUSED'",
                                  (json.dumps(params,ensure_ascii=False),utc_now(),key))
            if changed.rowcount != 1:
                raise ValueError("任务状态已变化。")
            cat.audit("cancel_paused","run",key,dict(previous="PAUSED",current="CANCELLED"))


def apply(service, requests):
    """Recheck the complete selection under a write lock and roll back moves on error."""
    moves = []
    if not requests or len({(r.kind,r.key) for r in requests})!=len(requests) or len({r.kind for r in requests})!=1:
        raise ValueError("请一次选择同类且不重复的项目或计算。")
    if len({r.owned for r in requests}) != 1:
        raise ValueError("不能混合删除本地结果和移除外部记录。")
    with ExitStack() as locks:
        _apply_locked(service, requests, locks, moves)
    failures = []
    for _,temp in moves:
        try:
            if temp.is_dir():
                shutil.rmtree(temp)
            else:
                temp.unlink()
        except OSError as exc:
            failures.append(f"{temp}  {exc}")
    if failures:
        raise OSError("目录记录已删除，以下文件未清理完毕。\n"+"\n".join(failures))


def _apply_locked(service, requests, locks, moves):
    cat = service.catalog
    try:
        with cat.transaction():
            cat.execute("DELETE FROM desktop_removed WHERE 0")
            for item in requests:
                if plan(service,item.kind,item.key,allow_paused=item.paused)!=item:
                    raise ValueError("数据或引用关系已变化，请刷新后重新确认。")
                _lock_request(locks,item)
            for item in requests:
                if not item.owned:
                    cat.execute("INSERT OR REPLACE INTO desktop_removed VALUES (?,?,?,?)",
                                (item.kind,item.key,item.title,utc_now()))
                    cat.audit("remove_from_workbench",item.kind,item.key)
                    continue
                if item.route and _inventory(item.targets,[cat.get_run(item.key)])[2] != item.snapshot:
                    raise ValueError("结果目录已变化，请重新确认。")
                for path in item.targets:
                    temp = path.with_name(".deleting-"+uuid4().hex)
                    path.rename(temp)
                    moves.append((path,temp))
                _delete_records(cat,item)
                cat.audit("delete_"+item.kind,item.kind,item.key,dict(runs=item.runs,path=str(item.path or ""),
                          files=item.files,bytes=item.size,extra_paths=len(item.extras)))
    except BaseException:
        for path,temp in reversed(moves):
            temp.rename(path)
        raise


def restore(cat, kind, key):
    with cat.transaction():
        cat.execute("DELETE FROM desktop_removed WHERE kind=? AND object_id=?",(kind,key))
        cat.audit("restore_to_workbench",kind,key)

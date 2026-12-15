"""Deletion of owned desktop data and persistent removal of read-only catalogue entries."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from uuid import uuid4

from .object_model import utc_now


@dataclass(frozen=True)
class Deletion:
    kind: str
    key: str
    title: str
    runs: tuple[str, ...]
    path: Path | None
    owned: bool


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


def _check_references(cat, keys, path, project_id):
    for key in keys:
        for child in cat.query("SELECT id FROM runs WHERE parent_run_id=?", (key,)):
            if child["id"] not in keys:
                raise ValueError(f"计算 {key} 仍是其他计算的父态，请先处理依赖。")
        for table, column in (("analyses","spec_json"), ("templates","payload_json")):
            if cat.scalar(f"SELECT 1 FROM {table} x WHERE instr(x.{column},?)>0 OR "
                          f"EXISTS (SELECT 1 FROM field_sets f WHERE f.run_id=? "
                          f"AND instr(x.{column},f.id)>0) LIMIT 1", (key,key)):
                raise ValueError(f"分析方案或视图模板仍引用计算 {key}。")
    if project_id:
        if cat.scalar("SELECT 1 FROM runs r JOIN model_revisions v ON r.model_revision_id=v.id "
                      "JOIN models m ON m.id=v.model_id WHERE m.project_id=? AND r.project_id<>? LIMIT 1",
                      (project_id,project_id)):
            raise ValueError("其他项目的计算仍使用这里的模型版本。")
    if not path:
        return
    # Other projects/runs must never lose a referenced file when this tree moves.
    for table, owner, name in (("projects","id","store_path"), ("runs","id","output_dir"),
                              ("field_sets","run_id","path"), ("artifacts","run_id","path"),
                              ("checkpoints","run_id","path"), ("samples","project_id","source_path"),
                              ("databases","id","source_path")):
        for ref in cat.query(f"SELECT DISTINCT {owner},{name} FROM {table} WHERE {name}<>''"):
            if table in ("projects","samples") and project_id and ref[0]==project_id:
                continue
            if table not in ("projects","samples","databases") and ref[0] in keys:
                continue
            if Path(ref[1]).resolve().is_relative_to(path):
                raise ValueError(f"目录内的文件仍被 {ref[0]} 引用。")


def plan(service, kind, key):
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
    for r in rows:
        if r["status"] not in ("FAILED","REJECTED","COMPLETED","ARCHIVED","SUPERSEDED","DRAFT"):
            raise ValueError(f"计算 {r['title'] or r['name']} 处于 {r['status']}，仍有执行或恢复任务。")
    root = _owned_root(service, project)
    keys = tuple(r["id"] for r in rows)
    owned = bool(root and all(r["source"]=="desktop" and r["kind"]!="production"
                              and not json.loads(r["meta_json"] or "{}").get("imported_ct_package")
                              and not json.loads(r["meta_json"] or "{}").get("campaign_role") for r in rows))
    path = None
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
    elif owned:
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
    if owned:
        _check_references(cat,keys,path,key if kind=="project" else "")
    return Deletion(kind,key,item["title"] or item["name"],keys,path,owned)


def _forget(cat, kind, key):
    for name in ("bookmarks","tags"):
        cat.execute(f"DELETE FROM {name} WHERE object_type=? AND object_id=?", (kind,key))


def _delete_records(cat, item):
    for key in item.runs:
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


def apply(service, requests):
    """Recheck the complete selection under a write lock and roll back moves on error."""
    cat = service.catalog
    moves = []
    if not requests or len({(r.kind,r.key) for r in requests})!=len(requests) or len({r.kind for r in requests})!=1:
        raise ValueError("请一次选择同类且不重复的项目或计算。")
    try:
        with cat.transaction():
            cat.execute("DELETE FROM desktop_removed WHERE 0")
            for item in requests:
                if plan(service,item.kind,item.key)!=item:
                    raise ValueError("数据或引用关系已变化，请刷新后重新确认。")
                if not item.owned:
                    cat.execute("INSERT OR REPLACE INTO desktop_removed VALUES (?,?,?,?)",
                                (item.kind,item.key,item.title,utc_now()))
                    cat.audit("remove_from_workbench",item.kind,item.key)
                    continue
                if item.path:
                    temp = item.path.with_name(".deleting-"+uuid4().hex)
                    item.path.rename(temp)
                    moves.append((item.path,temp))
                _delete_records(cat,item)
                cat.audit("delete_"+item.kind,item.kind,item.key,dict(runs=item.runs,path=str(item.path or "")))
    except BaseException:
        for path,temp in reversed(moves):
            temp.rename(path)
        raise
    for _,temp in moves:
        try:
            shutil.rmtree(temp)
        except OSError as exc:
            raise OSError(f"目录记录已删除，文件未清理完毕，请核查 {temp}") from exc


def restore(cat, kind, key):
    with cat.transaction():
        cat.execute("DELETE FROM desktop_removed WHERE kind=? AND object_id=?",(kind,key))
        cat.audit("restore_to_workbench",kind,key)

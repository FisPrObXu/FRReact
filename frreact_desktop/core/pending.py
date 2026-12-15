"""Edit or withdraw a desktop request before the production handoff."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from . import removal
from .governance import RunRequest
from .object_model import utc_now


def editable(run, params):
    return bool(run and run["source"] == "desktop" and run["status"] == "QUEUED"
                and not any(run[k] for k in ("started_at", "finished_at", "output_dir",
                                              "manifest_path", "accepted_s"))
                and params.get("request") and params.get("input") and not params.get("dispatch"))


def _load(context, key):
    cat = context.catalog
    run = cat.get_run(key)
    params = cat.run_params(key) or {}
    if (not editable(run, params) or Path(key).name != key
            or cat.get_project(run["project_id"])["kind"] != "research"
            or context.production.tickets_for(key)
            or context.production.tickets_for_identity(run["identity_hash"])):
        raise ValueError("仅可修改尚未生成工单的本地研究请求。")
    path = context.compute.request_dir / (key + ".json")
    if path.is_symlink() or not path.is_file():
        raise ValueError("找不到对应的本地请求文件。")
    record = json.loads(path.read_bytes())
    ref = params["input"]
    if (record.get("run_id") != key or record.get("input") != ref
            or record.get("identity") != run["identity_hash"]
            or record.get("model_revision_id") != run["model_revision_id"]
            or record.get("project_id") != run["project_id"]
            or hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest() != ref["sha256"]):
        raise ValueError("请求与已登记输入不符。")
    return run, params, path, record


def update(context, key, *, settings=None, withdraw=False, expected_input=None):
    """Recheck under the same writer lock as ticket creation. Never edit saved input files."""
    if (settings is None) != withdraw:
        raise ValueError("请选择修改或撤销。")
    cat = context.catalog
    backup = temp = None
    try:
        with cat.transaction():
            cat.execute("UPDATE runs SET id=id WHERE 0")
            run, params, path, record = _load(context, key)
            if expected_input is not None and params["request"] != expected_input:
                raise ValueError("请求已变化，请刷新后重试。")
            if withdraw:
                if run["kind"] not in ("candidate", "diagnostic"):
                    raise ValueError("仅可撤销本地候选或诊断请求。")
                if not context.compute.transition(key, "REJECTED", "撤销未发出工单的请求"):
                    raise ValueError("请求状态已变化。")
                item = removal.plan(context.project_service, "run", key)
                if not item.owned or item.path:
                    raise ValueError("此项已有输出目录或不属于当前工作台。")
                removal.apply(context.project_service, [item])
            else:
                if (set(settings) != {"title", "requested_cores", "mpi_ranks", "component_groups"}
                        or not settings["title"].strip() or settings["mpi_ranks"] is None):
                    raise ValueError("请填写任务名称和 MPI 进程数。")
                request = RunRequest(**(params["request"] | settings))
                report = context.compute.preflight(request)
                if report.identity_hash != run["identity_hash"] or not report.approved:
                    raise ValueError("、".join(c.message for c in report.failures)
                                     or "模型、数据库或可复用结果已更新，请重新检查。")
                saved = context.compute.archive_input(request)
                params["request"].update(settings)
                params["input"] = {"path": str(saved), "sha256": saved.stem}
                params["preflight_report"] = [vars(c) for c in report.checks]
                record.update(input=params["input"], title=request.title, resources=request.resources(),
                              preflight=params["preflight_report"])
                cat.execute("UPDATE runs SET title=?, name=?, params_json=?, updated=? WHERE id=?",
                            (request.title, request.title, json.dumps(params, ensure_ascii=False), utc_now(), key))
                cat.audit("edit_request", "run", key, {"old_title": run["title"], **settings})
                temp = path.with_suffix("." + uuid4().hex + ".tmp")
                temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            backup = path.with_suffix("." + uuid4().hex + ".bak")
            path.rename(backup)
            if temp:
                temp.replace(path)
    except BaseException:
        if backup and backup.exists():
            backup.replace(path)
        if temp:
            temp.unlink(missing_ok=True)
        raise
    backup.unlink()

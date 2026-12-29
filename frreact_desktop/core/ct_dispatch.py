"""Desktop and CLI share a single task and results directory per frozen CT input."""
import fcntl
import json
from pathlib import Path
import subprocess

from . import geo_request as geo
from ..paths import entry_point
from ..tools.ct_execution import folder


def command(action, path):
    return [str(entry_point(geo.RUNTIME_HOME)), "native", action, str(path)]


def check(dispatch, request):
    key = dispatch["key"]
    root = folder(key)
    blob = (root/"binding.json").read_bytes()
    binding = json.loads(blob)
    if (geo.digest(blob) != dispatch["binding_sha256"] or request["input"]["sha256"] != key
            or geo.digest((root/(key+".json")).read_bytes()) != key
            or binding["input_sha256"] != key or binding["task_id"] != dispatch["task"]
            or binding["sample_id"] != dispatch["sample"] or binding["sample_id"] != request["sample_id"]
            or any(binding[k] != request[k]
                for k in ("model_revision_id", "project_id", "identity", "resources"))):
        raise ValueError("已预检的实验与当前计算请求不一致")
    return root


def status(dispatch):
    from frreact_core.native_status import read_status
    root = folder(dispatch["key"])
    update = read_status(root)
    if update["state"] == "故障暂停" and not update["job"].get("first_failure"):
        from ..tools.ct_recovery import diagnosis
        reason = diagnosis(root/"initial")
        if reason:
            update["job"]["first_failure"] = reason
            update["error"] = update["job"]["error"] = f'首次故障 · {reason}。{update["error"]}'
    return update


def launch(dispatch, *, resume=False, reconcile=None):
    key = dispatch["key"]
    root = folder(key)
    with (root/"submission.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = status(dispatch)
        if reconcile:
            decision = reconcile(old)
            if decision != "可接续":
                return decision
        if old["state"] not in ("等待提交", "提交失败", "维护暂停", "服务中断", "故障暂停"):
            return True
        if not resume and old["state"] not in ("等待提交", "提交失败"):
            raise ValueError("已存在计算记录，请使用恢复")
        # The native "resume" command also clears an operator pause. Automatic
        # recovery must take the same continuation path without clearing any flag.
        action = "resume" if resume and not reconcile else "execute"
        args = ["systemd-run", "--user", "--collect", "--service-type=exec",
                "--unit=frreact-ct-"+key, "--working-directory="+str(geo.RUNTIME_HOME),
                "--setenv=FRREACT_DESKTOP_VAR="+str(root.parents[2]),
                *command(action, root/(key+".json"))]
        path = root/"status.json"
        # Keep only the service journal, never persist transient status observations.
        job = json.loads(path.read_bytes()) if path.exists() else {}
        geo.store(path, geo.encode(dict(job, state="等待准备服务", starting=True)))
        try:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return "等待服务确认" if reconcile else False
        except OSError as exc:
            geo.store(path, geo.encode(dict(job, state="提交失败", error=str(exc))))
            raise
        if proc.returncode:
            geo.store(path, geo.encode(dict(job, state="提交失败", error=proc.stderr)))
            raise ValueError(proc.stderr or "启动计算服务失败")
        return "已请求接续" if reconcile else True


def control(params, action):
    dispatch = params["dispatch"]
    request = params["request"]
    resources = {k: request[k] for k in ("requested_cores", "mpi_ranks", "component_groups")}
    root = check(dispatch, dict(request, input=params["input"], identity=params["identity"], resources=resources))
    if action == "pause":
        from .object_model import utc_now
        from frreact_core.native_status import lock_held
        marker = root/"pause-after-commit"
        with (root/"submission.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not marker.exists():
                info = dict(reason="用户请求在接受点暂停", task=dispatch["task"], at=utc_now(),
                            service="frreact-ct-"+root.name, lock=str(root/"service.lock"),
                            service_lock_held=lock_held(root/"service.lock"))
                geo.store(marker, geo.encode(info))
    elif action == "resume":
        launch(dispatch, resume=True)
    else:
        raise ValueError("请先暂停并核对恢复点")


def publish(cat, row, *, snapshot=None, cutoff=None):
    """Attach fields to the submitting desktop run without creating a research history."""
    if cat.scalar("SELECT status FROM runs WHERE id=?", (row["id"],)) in (None, "CANCELLED"):
        return
    from .accepted_fields import digest, register_accepted_fields, verified_package
    from .object_model import utc_now
    params = json.loads(row["params_json"])
    dispatch = params["dispatch"]
    request = params["request"]
    resources = {k: request[k] for k in ("requested_cores", "mpi_ranks", "component_groups")}
    root = check(dispatch, dict(request, input=params["input"], identity=row["identity_hash"], resources=resources))
    if any(row[k] != request[k] for k in ("model_revision_id", "project_id", "sample_id")):
        raise ValueError("项目、样品或修订与计算请求不符")
    if snapshot is None:
        update = status(dispatch)
    else:
        if (snapshot["task"] != dispatch["task"] or snapshot["request_id"] != row["id"]
                or snapshot["input_sha256"] != root.name or snapshot.get("unverified")
                or row["accepted_s"] > snapshot["accepted_clock_s"]):
            raise ValueError("计算目录与原生快照不符，保留已有场")
        update = dict(job=snapshot, state=snapshot["execution"])
        params["cutoff"] = cutoff
    job = update.get("job") or {}
    state = update["state"]
    time_s = job.get("accepted_clock_s", 0.)
    stamp = [state, job.get("updated_at"), time_s, job.get("attempted_end_s"), job.get("fluid")]
    unchanged = snapshot is None and stamp == params.get("sync_stamp") and not row["error"]
    run = row["id"]
    finished = state == "全历史完成"
    paused = state in ("服务中断", "维护暂停", "故障暂停", "提交失败")
    if state == "服务中断":
        # An observer can see the interruption before the user manager starts.
        # Preserve the previously authorized running state across that catalog refresh.
        params.setdefault("continue_after_restart", row["status"] in ("RUNNING","QUEUED"))
    else:
        params["continue_after_restart"] = not (finished or paused or state == "已请求暂停")
    phase = "COMPLETED" if finished else "PAUSED" if paused else "RUNNING" if state in (
        "正式运行", "阶段冷读回", "阶段已发布", "已请求暂停") else "QUEUED"
    work = root/"run"
    plan_path = work/"adaptive-plan.json"
    parent = None
    if plan_path.is_file():
        plan = json.loads(plan_path.read_bytes())
        initial = root/"initial"
        a0 = json.loads((initial/"a0.json").read_bytes())
        if (a0["input_file_sha256"] != root.name or a0["checkpoint"] != plan["parent"]["checkpoint"]
                or plan["task_id"] != dispatch["task"] or plan["package_sha256"] != a0["package_sha256"]
                or Path(plan["package"]) != initial/"package" or a0["database_sha256"] != row["database_sha256"]
                or a0["checkpoint_sha256"] != plan["parent"]["checkpoint_sha256"]):
            raise ValueError("A0、数据库或运行标识不符")
        parent = a0["checkpoint"]
        unchanged = unchanged and params.get("physical_plan") == plan
        package = verified_package(plan)
        register_accepted_fields(cat, run, plan, package, package["path"]/"states",
                                 dict(id=parent, sha256=a0["checkpoint_sha256"]), 0.)
        markers = {m["stage"]: m for m in job.get("endpoints", [])}
        source = None
        if snapshot is not None:
            from frreact_core.completion_status import STUDY
            from .stage_fields import native_history_source, register_stage
            params.pop("stage_history", None)
            view = dict(job, id=job["task"], kind="geohistory", a0=parent, observation_stage="",
                        endpoints=[dict(m, native_fluid=m["fluid"], fluid=m["fluid"].split("_")[0])
                                   for m in markers.values()])
            source = native_history_source(STUDY, work, view)
            if source:
                view.update(source[1]["task"])
                params["stage_history"] = view
        for index, window in enumerate(plan["schedule"], 1):
            marker = markers.get(index, {})
            if marker:
                path = Path(marker["path"])
                if (path != work/"milestones"/f"stage-{index}.json" or digest(path) != marker["marker_sha256"]
                        or marker["elapsed_s"] != window["end_s"]):
                    raise ValueError("归档阶段端点摘要不符")
                absolute = register_accepted_fields(cat, run, plan, package, path.parent/"states",
                        dict(id=marker["checkpoint"], sha256=marker["checkpoint_sha256"]),
                        marker["elapsed_s"], archive_source=dict(receipt=str(path), sha256=digest(path)))
                if snapshot is not None:
                    initial = markers[index-1]["checkpoint"] if index>1 else parent
                    register_stage(cat, run, source, package, view, view["endpoints"][index-1], initial, absolute)
            if not unchanged:
                cat.upsert_run_stage(run, index-1, dict(window, checkpoint=marker.get("checkpoint", ""),
                            accepted_s=marker.get("elapsed_s"), duration_s=window["end_s"]-window["start_s"]))
        if time_s and not any(m["elapsed_s"] == time_s for m in markers.values()):
            register_accepted_fields(cat, run, plan, package, work/"checkpoints", job["recovery_head"], time_s)
        params["physical_plan"] = plan
    if unchanged:
        return
    params.update(live=job, sync_stamp=stamp)
    cat.execute("""UPDATE runs SET status=?, accepted_s=?, output_dir=?, manifest_path=?, parent_checkpoint=?,
                 solver=?, params_json=?, updated=?, error=? WHERE id=? AND identity_hash=?""",
                (phase, time_s, str(work), str(plan_path if parent else root/"binding.json"), parent or "",
                 f"PETSc · PhreeqcRM · {resources['mpi_ranks']} ranks", json.dumps(params, ensure_ascii=False),
                 utc_now(), update.get("error", ""), run, row["identity_hash"]))


def refresh(cat):
    rows = cat.query("""SELECT * FROM desktop_runs WHERE source='desktop' AND status<>'CANCELLED'
                    AND json_extract(params_json,'$.dispatch.route')='experiment'""")
    for row in rows:
        try:
            with cat.transaction():
                publish(cat, row)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            cat.execute("UPDATE runs SET error=? WHERE id=?", (f"实验结果核对失败 · {exc}", row["id"]))

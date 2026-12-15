"""Shared, read-only CT status. The service journal is updated only at stage boundaries."""
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import time


def digest(blob):
    return sha256(blob).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()


def lock_held(path):
    try:
        with path.open("rb") as guard:
            fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def workers(root):
    """Report only exact native worker argv matches. Hidden /proc is not evidence of a stop."""
    matched = []
    for process in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = process.read_bytes().rstrip(b"\0").split(b"\0")
        except OSError:
            continue
        if (len(argv) >= 6 and argv[-1] == bytes(root)
                and argv[-4].endswith(b"/ct_native_worker.py")
                and argv[-3] in (b"advance", b"verify") and argv[-2].isdigit()
                and argv[-5] == b"-B" and b"mpiexec" not in argv and b"-n" not in argv):
            matched.append((int(process.parent.name), argv[-3].decode(), int(argv[-2])))
    return sorted(matched)


def _attempt(path, since, job, plan):
    """Progress is transient. A valid trial qualifies only its current parent and stage."""
    try:
        if path.stat().st_mtime_ns < since:
            return None
        trial = json.loads(path.read_bytes())
        index = trial["stage"]
        if type(index) is not int or index < 0 or index + 1 != job["stage"]:
            return None
        window = plan["schedule"][index]
        clock, end, dt = (trial[k] for k in ("accepted_clock_s", "attempted_end_s", "dt_s"))
        if (trial["state"] == "attempting" and clock == job["accepted_clock_s"]
                and window["fluid"] == job["fluid"]
                and window["start_s"] <= clock < end <= window["end_s"]
                and plan["clock"]["minimum_s"] <= dt <= plan["clock"]["maximum_s"]
                and math.isfinite(end) and math.isclose(end-clock, dt, rel_tol=0, abs_tol=1e-5)):
            return end
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
        pass
    return None


def _check_publications(work, plan, job, completed):
    """Check the cold publication prefix independently of the rolling generations."""
    markers = job.get("endpoints", [])
    windows = plan["schedule"]
    ranks = json.loads((work.parent/"binding.json").read_bytes())["resources"]["mpi_ranks"]
    if len(markers) > len(windows) or (completed and (not markers or len(markers) != len(windows))):
        raise ValueError("已发布阶段与实验计划不符")
    for index, marker in enumerate(markers, 1):
        window = windows[index-1]
        base = work/"milestones"
        path = base/f"stage-{index}.json"
        blob = path.read_bytes()
        cold = json.loads((base/f"stage-{index}-reopened-native.json").read_bytes())
        expected = json.loads(blob) | dict(path=str(path), marker_sha256=digest(blob),
                                          cold_sha256=digest(encode(cold)))
        if (marker != expected or marker != json.loads((base/f"verified-{index}.json").read_bytes())
                or marker["stage"] != index or marker["fluid"] != window["fluid"]
                or marker["elapsed_s"] != window["end_s"] or marker["elapsed_s"] > job["accepted_clock_s"]
                or cold["clock_s"] != marker["elapsed_s"] or cold["checkpoint"] != marker["checkpoint"]
                or cold["logical_shards"] != ranks or cold["communicator_size"] != ranks
                or cold["identical_rank_files"] != 2*ranks
                or (marker["elapsed_s"] == job["accepted_clock_s"]
                    and job["recovery_head"] != dict(id=marker["checkpoint"], sha256=marker["checkpoint_sha256"]))):
            raise ValueError(f"第 {index} 阶段的归档、冷读回或接受记录不一致")
    if completed and job["accepted_clock_s"] != windows[-1]["end_s"]:
        raise ValueError("完成时钟与实验终点不符")


def read_status(root):
    file = root/"status.json"
    if not file.is_file():
        return dict(state="等待提交")
    job = json.loads(file.read_bytes())
    state = job["state"]
    held = lock_held(root/"service.lock")
    if state not in ("全历史完成", "维护暂停", "故障暂停", "提交失败"):
        if (root/"pause-after-commit").exists():
            state = "已请求暂停"
        elif not held and (not job.get("starting") or time.time()-file.stat().st_mtime > 120):
            state = "服务中断"
    work = root/"run"
    plan = work/"adaptive-plan.json"
    head = work/"checkpoints/HEAD.json"
    for name in ("attempted_end_s", "accepted_stage", "attempted_stage", "next_stage", "recovery_previous"):
        job.pop(name, None)
    job["service_active"] = held
    job.setdefault("accepted_clock_s", 0.)
    if (job.get("task", "ct-"+root.name) != "ct-"+root.name
            or job.get("input_sha256", root.name) != root.name):
        raise ValueError("原生状态与实验输入不一致")
    if (job.get("accepted_clock_s") or head.is_file() or job.get("endpoints")
            or state == "全历史完成") and not (head.is_file() and plan.is_file()):
        raise ValueError("已接受计算缺少计划或 HEAD")
    frozen = json.loads(plan.read_bytes()) if plan.is_file() else None
    if frozen is not None and frozen["task_id"] != "ct-"+root.name:
        raise ValueError("原生计划与实验输入不一致")
    if frozen is not None and head.is_file():
        from frreact_core.geochemistry.v250.runtime_checkpoint import RollingStore, json_bytes
        generations = json.loads(head.read_bytes())
        if not isinstance(generations, list) or not generations or not isinstance(generations[0], dict):
            raise ValueError("原生 HEAD 缺少有效的已接受提交")
        ref = generations[0]
        store = RollingStore(head.parent)
        generations = store._history()
        if not generations or generations[0] != ref:
            raise FileNotFoundError("HEAD rotated")
        manifest = store._open(ref).manifest
        if len(generations) == 2:
            prior = store._open(generations[1]).manifest
            if (manifest["parent"] != prior["id"] or prior["clock_s"] >= manifest["clock_s"]
                    or prior["metadata"]["model"]["adaptive_plan_sha256"] != digest(json_bytes(frozen))):
                raise ValueError("原生上一代与当前 HEAD 不符")
            job["recovery_previous"] = generations[1]
        if manifest["metadata"]["model"]["adaptive_plan_sha256"] != digest(json_bytes(frozen)):
            raise ValueError("原生检查点与实验计划不一致")
        previous = job.get("accepted_clock_s", 0.)
        if manifest["clock_s"] < previous or (previous and manifest["clock_s"] == previous
                                               and ref != job["recovery_head"]):
            raise ValueError("当前 HEAD 与已发布记录冲突")
        job.update(recovery_head=ref, accepted_clock_s=manifest["clock_s"],
                   accepted_fluid=manifest["metadata"]["fluid"])
        if state != "正式运行":
            job["fluid"] = job["accepted_fluid"]
    if job.get("endpoints") or state == "全历史完成":
        _check_publications(work, frozen, job, state == "全历史完成")
    if frozen is not None and state == "正式运行":
        end = _attempt(work/"progress.json", file.stat().st_mtime_ns, job, frozen)
        if end is not None:
            job["attempted_end_s"] = end
    if frozen:
        clock = job["accepted_clock_s"]
        for index, window in enumerate(frozen["schedule"], 1):
            if window["start_s"] < clock <= window["end_s"]:
                if job.get("accepted_fluid") != window["fluid"]:
                    raise ValueError("已接受流体与计划不符")
                job["accepted_stage"] = index
            if clock < window["end_s"]:
                job.setdefault("next_stage", index)
        if job.get("attempted_end_s") is not None:
            job["attempted_stage"] = job["stage"]
    return dict(state=state, job=job, error=job.get("error", ""))



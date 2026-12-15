"""Explicit, serialized handoff of one desktop experiment to the native queue."""
import json
import re
import subprocess
from hashlib import sha256

from . import geo_request as geo, pending, ct_dispatch
from .object_model import utc_now

KIND = "native-ct"


def spatial_experiment(spec):
    zones = spec.get("materials") or []
    return bool(zones and all("phase_rules" in r for r in zones))


def supported(run, params):
    request = params.get("request") or {}
    spec = request.get("spec") or {}
    return (run["kind"] == "candidate" and pending.editable(run, params)
            and spec.get("authoring_mode") == "ct-conditioned"
            and (spatial_experiment(spec) or [s.get("fluid") for s in spec.get("stages", [])] ==
                 ["G_S010", "W_Ron11_background", "N_S140"]))


def receipt(key):
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("排队凭据编号有误")
    return geo.INTAKE / key / "request.json"


def status(dispatch):
    try:
        if dispatch.get("route") == "experiment":
            return ct_dispatch.status(dispatch)
        result = geo.read_status(receipt(dispatch["key"]).parent)
        if result.get("state") in ("已提交正式队列", "已登记，唤醒正式队列"):
            snapshot = geo.RUNTIME_HOME / "var/run/ct/active-jobs.json"
            if snapshot.is_file():
                job = json.loads(snapshot.read_bytes()).get("queue", {}).get(dispatch["task"])
                if job and job.get("sample") == dispatch["sample"]:
                    result.update(state=job.get("execution") or job["state"], job=job)
        return result
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(state="排队凭据待核对", error=str(exc))


def _check(context, key):
    run, params, path, request = pending._load(context, key)
    decision = context.production.can_dispatch(key)
    if not (decision.allowed or decision.waiting):
        raise ValueError(decision.reason)
    if (not supported(run, params) or request["title"] != run["title"]
            or request["title"] != params["request"]["title"]):
        raise ValueError("请求信息已变化，请刷新计算管理器")
    return params, path, request


def preview_command(context, key):
    params, path, request = _check(context, key)
    if spatial_experiment(params["request"]["spec"]):
        return ct_dispatch.command("stage", request["input"]["path"])
    return geo.command("stage", path)


def verified(key):
    path = receipt(key)
    blob = path.read_bytes()
    if geo.digest(blob) != key:
        raise ValueError("排队文件有变化，请重新检查")
    return json.loads(blob)


def confirm(context, key, preview):
    """Compare the preview under the writer lock used by edit, delete and ticket creation."""
    cat = context.catalog
    with cat.transaction():
        cat.execute("UPDATE runs SET id=id WHERE 0")
        params = cat.run_params(key) or {}
        previous = params.get("dispatch") or {}
        if previous.get("kind") == KIND and status(previous)["state"] == "提交失败":
            if preview != previous:
                raise ValueError("请从原排队记录重试")
            cat.execute("UPDATE runs SET params_json=? WHERE id=?",
                        (json.dumps({k:v for k,v in params.items() if k != "dispatch"}), key))
        params, _, request = _check(context, key)
        if preview.get("route") == "experiment":
            ct_dispatch.check(preview, dict(request, sample_id=cat.get_run(key)["sample_id"]))
            if not spatial_experiment(params["request"]["spec"]):
                raise ValueError("请重新核对分区反应权限")
            dispatch = dict(preview, kind=KIND)
            cat.execute("UPDATE runs SET params_json=?,updated=? WHERE id=?",
                        (json.dumps(dict(params, dispatch=dispatch), ensure_ascii=False), utc_now(), key))
            cat.audit("native_queue", "run", key, dispatch)
            return ct_dispatch.launch(dispatch)
        data = verified(preview["key"])
        sample = data["record"]["sample"]
        identity = sample
        if "task_scope" in data:
            if data["task_scope"] != "input-v1":
                raise ValueError("未知的任务标识版本")
            identity = [sample, request["input"]["sha256"]]
        task = "geo-" + sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()[:16]
        if (data["schema"] != "frreact.native-ct-request/1" or data["request"] != request
                or preview["sample"] != sample or preview["task"] != task):
            raise ValueError("任务与预检结果不一致，请刷新后重试")
        spec = verified(data["provenance"])["spec"]
        dispatch = dict(preview, kind=KIND)
        cat.execute("UPDATE runs SET params_json=?,updated=? WHERE id=?",
                    (json.dumps(dict(params, dispatch=dispatch), ensure_ascii=False), utc_now(), key))
        cat.audit("native_queue", "run", key, dispatch)
        try:
            geo.submit(spec, receipt(preview["key"]))
        except subprocess.TimeoutExpired:
            # The service may have started. Keep the receipt and do not issue another.
            return False
    return True

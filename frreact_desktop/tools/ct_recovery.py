"""Read first-failure evidence and archive failed zero-time attempts under the service lock."""
from functools import lru_cache
import json
from uuid import uuid4

from frreact_desktop.core.geo_request import digest, encode, store


def read(path):
    return json.loads(path.read_bytes())


def failed_action(base):
    for action in ("equilibrate", "reopen"):
        if not (base/f"{action}-worker.json").exists() and (base/f"{action}.log").is_file():
            return action


@lru_cache(maxsize=16)
def _diagnosis(base, action, stamp):
    log = base/f"{action}.log"
    reason = ""
    with log.open(errors="replace") as stream:
        for line in stream:
            kind, sep, detail = line.strip().partition(":")
            if sep and kind.endswith(("Error", "Exception", "Failure")):
                reason = line.strip()[:500]
                break
    if not reason:
        return f"{action} 未取得完整回执，详见 {log}"
    if "non-nested precipitation sites" in reason:
        from .ct_experiment import grid_capacity
        import numpy as np
        params = read(base/"input/a0-input.json")["parameters"]
        grid = params["grid"]
        labels = np.fromfile(base/"input/labels.uint8.raw", np.uint8)
        labels = labels.reshape(grid["native_coordinates"]["shape_zyx"])
        result = grid_capacity(params["config"], grid["geohistory_input"]["source"], labels, grid["factor"])
        reason = (f'原共享孔容算法拒绝同格多区沉淀，区 {"、".join(result["labels"])}，'
                  f'{result["multi_cells"]}/{result["cells"]} 格，独立界面区 {result["interface"]}')
    return f"{action} · {reason}"


def diagnosis(base):
    action = failed_action(base)
    if not action:
        return ""
    try:
        return _diagnosis(base, action, (base/f"{action}.log").stat().st_mtime_ns)
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        return f"{action} 初态诊断失败 · {exc}"


def check_attempt(root, status):
    """Never infer safety from a zero clock alone. Fail closed on partial commits."""
    base = root/"initial"
    action = failed_action(base)
    if (not action or base.is_symlink() or (root/"run").exists() or status.get("accepted_clock_s") != 0
            or status.get("checkpoint") or status.get("recovery_head") or status.get("endpoints")
            or any((base/name).exists() for name in (
                "a0.json", "phase-audit.json", "independent-readback.json", "reopen-worker.json"))):
        raise ValueError("存在已验或不明确的初态、检查点或运行记录，禁止重建")
    if action == "equilibrate" and any((base/name).exists() for name in (
            "build-receipt.json", "package", "checkpoints", "reopen.log")):
        raise ValueError("存在未核对的原生输出，禁止重新预平衡")
    usage = base/f"{action}-usage.json"
    if not usage.is_file() or not read(usage).get("exit_status"):
        raise ValueError("缺少明确的非零退出记录，禁止自动重试")
    if action == "reopen":
        if ((base/"reopened-native.json").exists() or not (base/"build-receipt.json").is_file()
                or not (base/"equilibrate-worker.json").is_file()):
            raise ValueError("冷读回现场不完整，禁止重试")
    if digest((base/"source.json").read_bytes()) != root.name:
        raise ValueError("初态来源与原工单不一致")
    prepared = read(base/"preparation.json")
    saved = read(base/"source.json")
    for name, expected in (("a0-input.json", prepared["template_sha256"]),
                           ("database.dat", saved["database_sha256"]),
                           ("labels.uint8.raw", saved["ct_labels"]["array"]["sha256"])):
        if digest((base/"input"/name).read_bytes()) != expected:
            raise ValueError("初态输入损坏，保留现场 · "+name)
    return action


def archive_attempt(root, status, action):
    """Archive by same-filesystem rename; never discard or overwrite a failed attempt."""
    base = root/"initial"
    dest = root/"failed-initializations"/uuid4().hex
    dest.mkdir(parents=True)
    store(dest/"failure.json", encode(dict(action=action, status=status, reason=diagnosis(base))))
    if action == "equilibrate":
        base.rename(dest/"initial")
    else:
        # A successful warm worker is never rerun to retry an independent readback.
        for name in ("reopen-usage.json", "reopen.log"):
            (base/name).rename(dest/name)
    return str(dest.relative_to(root))

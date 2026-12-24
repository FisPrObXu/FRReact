"""Single-slot execution and restart of immutable desktop CT experiments."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

from frreact_desktop.core.geo_request import digest, encode, store
from frreact_desktop.tools.ct_experiment import compile_input, input_keys, require
from frreact_desktop.tools.submit_geohistory import environment, idle, read, ROOT, DRIVER
from frreact_desktop.paths import VAR_DIR
from frreact_desktop.tools import ct_recovery as recovery


def folder(key):
    require(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "无效输入摘要")
    return VAR_DIR/"requests"/"native-ct"/key


def once(path, data):
    if not path.exists():
        store(path, data)
    require(path.read_bytes() == data, f"任务文件与冻结内容不一致 · {path.name}")


def binding_for(saved, key):
    from transport_runtime.ct_worker import sources
    from transport_runtime.contract import checked_contract, sha256_file, CONTRACT
    contract = checked_contract()
    files = ["tools/ct_execution.py", "tools/ct_recovery.py", "tools/ct_experiment.py", "tools/submit_geohistory.py",
             "core/authoring.py", "core/material_rules.py", "core/model_inputs.py"]
    return dict(task_id="ct-"+key, input_sha256=key, project_id=saved["project_id"],
                model_revision_id=saved["model_revision_id"], sample_id=saved["sample_id"],
                identity=saved["identity"], resources=saved["resources"], transport="superlu-dist-local",
                sources=sources(contract), contract_sha256=sha256_file(CONTRACT),
                adapter={f: sha256_file(ROOT/"frreact_desktop"/f) for f in files},
                libraries=contract["libraries"], **input_keys(saved))


def stage(path):
    """Freeze a checked copy. Acceptance is a separate explicit action."""
    from project_results.store import _path_lock
    blob = path.read_bytes()
    key = digest(blob)
    require(path.name == key+".json", "输入内容已变化")
    root = folder(key)
    saved = json.loads(blob)
    binding = binding_for(saved, key)
    with _path_lock(root/"stage", wait_for_slot=True):
        source = root/(key+".json")
        once(source, blob)
        if not (root/"binding.json").exists():
            with TemporaryDirectory(prefix="frreact-preflight-") as tmp:
                previous = Path.cwd()
                os.chdir(tmp)
                try:
                    summary = compile_input(source, Path(tmp)/"input")
                finally:
                    os.chdir(previous)
            summary.pop("template_sha256")
            once(root/"preflight.json", encode(summary))
        once(root/"binding.json", encode(binding))
    return dict(key=key, task=binding["task_id"], sample=saved["sample_id"],
                binding_sha256=digest(encode(binding)), route="experiment")


def validate(root, *, retry=False):
    key = root.name
    source = root/(key+".json")
    require(digest(source.read_bytes()) == key, "冻结输入摘要不符")
    saved = read(source)
    binding = binding_for(saved, key)
    original = (root/"binding.json").read_bytes()
    require(original == encode(binding), "恢复涉及未预期的程序变更")
    require(not (root/"retry-binding.json").exists(), "存在其他恢复版本")
    return saved, binding


def verify_initial(root, binding):
    """Only a self-consistent cold readback, native store and stock ledger admit a parent."""
    import numpy as np
    from geochemistry.v250 import interface_package
    from transport_runtime.mineral_checks import verify_support
    from transport_runtime.contract import sha256_file

    base = root/"initial"
    report = read(base/"build-receipt.json")
    cold = read(base/"independent-readback.json")
    warm, again = [read(base/f"{action}-worker.json") for action in ("equilibrate", "reopen")]
    saved = read(base/"source.json")
    template = sha256_file(base/"input/a0-input.json")
    require(sha256_file(base/"source.json") == binding["input_sha256"]
            and report["input_sha256"] == template == read(base/"preparation.json")["template_sha256"]
            and report["database_sha256"] == saved["database_sha256"]
            and report["checkpoint"] == cold["checkpoint"] and report["native_clock_s"] == report["clock_s"] == 0.
            and cold["clock_s"] == 0 and warm["process_id"] != again["process_id"]
            and cold["communicator_size"] == cold["logical_shards"] == binding["resources"]["mpi_ranks"]
            and cold["identical_rank_files"] == 2*cold["logical_shards"], "静态 A0 或冷读回身份不一致")
    for action, job in (("equilibrate", warm), ("reopen", again)):
        require(job["action"] == action and job["clock_s"] == 0 and job["checkpoint"] == report["checkpoint"]
                and job["ranks"] == cold["communicator_size"] and job["input_sha256"] == template
                and job["libraries"] == binding["libraries"]
                and read(base/f"{action}-usage.json")["exit_status"] == 0, "A0 进程与原生库凭据不符")
    package = base/"package"
    require(sha256_file(package/"package.json") == report["package_sha256"], "原生包摘要不符")
    index, data = interface_package.load(package)
    point = interface_package.open_state(package, index, 0.)
    point.verify()
    require(point.manifest["id"] == report["checkpoint"] and
            sha256_file(point.directory/"manifest.json") == report["checkpoint_sha256"], "A0 检查点不符")
    marker = data["grid"]["geohistory_input"]
    require(marker["initial_sha256"] == binding["initial_sha256"]
            and marker["history_sha256"] == binding["history_sha256"]
            and marker["label_mapping"]["native_sha256"] == saved["ct_labels"]["array"]["sha256"],
            "CT 或实验身份与 A0 不符")
    review = marker["phase_review"]
    audit = verify_support(data, report, dict(sources=dict(phase_review=dict(sha256=digest(encode(review))))))
    material = data["materials"]
    for label, slot in marker["label_mapping"]["source_to_model"].items():
        amounts = saved["model"]["class_inventory_mol"][label]
        expected = [amounts.get(name, 0.) for name in material.phases]
        np.testing.assert_allclose(material.initial_stock[:, material.ids.index(slot)].sum(axis=0),
                                   expected, rtol=2.e-10, atol=1.e-22)
    once(base/"phase-audit.json", encode(audit))
    return report | dict(input_file_sha256=binding["input_sha256"], cold_sha256=sha256_file(base/"independent-readback.json"),
                         phase_audit_sha256=sha256_file(base/"phase-audit.json"))


def initialize(root, saved, binding, report):
    from transport_runtime.initial import launch
    from transport_runtime.contract import checked_contract, sha256_file
    base = root/"initial"
    base.mkdir(exist_ok=True)
    receipt = base/"a0.json"
    once(base/"source.json", (root/(root.name+".json")).read_bytes())
    prepared = base/"preparation.json"
    if not prepared.exists():
        require(not (base/"input").exists() and not (base/"checkpoints").exists(),
                "初始化存在未核对的输出，保留现场")
        report("A0 构建中")
        with TemporaryDirectory(prefix="frreact-a0-") as scratch:
            previous = Path.cwd()
            os.chdir(scratch)
            try:
                summary = compile_input(root/(root.name+".json"), base/"input")
            finally:
                os.chdir(previous)
        template = summary.pop("template_sha256")
        if binding.get("prior_binding_sha256"):
            once(root/"retry-capacity.json", encode(summary.pop("shared_capacity")))
        require(summary == read(root/"preflight.json"), "排队后预检内容发生变化")
        once(prepared, encode(dict(template_sha256=template,
            capacity_sources={name: binding["sources"][name] for name in ("multisite.py", "reaction.py")},
            implementation={
             name: h for name, h in binding["sources"].items() if (DRIVER/name).is_file()})))
    require(sha256_file(base/"input/a0-input.json") == read(prepared)["template_sha256"], "A0 输入变化")
    for action, label in (("equilibrate", "A0 构建中"), ("reopen", "A0 独立冷读回")):
        if not (base/f"{action}-worker.json").exists():
            require(not receipt.exists() and not (base/f"{action}.log").exists(),
                    f"{action} 上次启动未取得完整收据，保留现场")
            report(label)
            launch(base, action, checked_contract())
    admission = verify_initial(root, binding)
    once(receipt, encode(admission))
    report("A0 已验", checkpoint=admission["checkpoint"], native_clock_s=0.)
    return admission


_PHASE = rb'[A-Za-z0-9_()+.,:-]+'
_EMPTY_PHASE = re.compile(rb'WARNING: Element [A-Za-z]+ is contained in ' + _PHASE +
                          rb' \(which has 0\.0 mass\),\t\r?\n')
_RETRY = re.compile(
    rb'WARNING: (?:Element in phase, ' + _PHASE + rb', is not in model\.|'
    rb'Maximum iterations exceeded, \d+|\d+ delta equal NaN|'
    rb'Unknown input, no keyword has been specified\.|'
    rb'Numerical method failed with this set of convergence parameters\.|'
    rb'Trying (?:diagonal scaling|(?:diagonal scaling and )?(?:reduced|increased) tolerance [0-9e.+-]+|'
    rb'smaller step size, pe step size [0-9., ]+) \.\.\. *)\r?\n')


def _relay_phreeqc(source, stream):
    """Count only complete, known warnings. Keep errors and mixed MPI lines verbatim."""
    counts = {}
    pending = None
    skip_blank = False

    def report():
        for warning, count in counts.items():
            if count > 1:
                stream.write(f'[FRReact] x {count} including first occurrence: '.encode() + warning)
        counts.clear()

    for line in source:
        if skip_blank and line in (b'\n', b'\r\n'):
            skip_blank = False
            continue
        skip_blank = False
        warning = None
        if pending is not None:
            if line in (b'but is not in solution or other phases.\n',
                        b'but is not in solution or other phases.\r\n'):
                warning = pending + line
            else:
                stream.write(pending)
            pending = None
        if warning is None:
            if _EMPTY_PHASE.fullmatch(line):
                pending = line
                continue
            if not _RETRY.fullmatch(line):
                if line.startswith((b'ERROR:', b'Traceback ', b'Fatal ')):
                    report()
                    stream.write(line)
                    stream.flush()
                else:
                    stream.write(line)
                continue
            warning = line
        if warning not in counts:
            if len(counts) >= 256:
                report()
            stream.write(warning)
            stream.flush()
        else:
            skip_blank = True
        counts[warning] = counts.get(warning, 0) + 1
    report()
    if pending is not None:
        stream.write(pending)


def launch_stage(root, binding, action, stage):
    from transport_runtime.contract import checked_contract, now, sha256_file
    from transport_runtime.ct_worker import sources
    contract = checked_contract()
    require(sources(contract) == binding["sources"], "计算实现变更")
    work = root/"run"
    name = uuid4().hex
    usage = work/f"usage-{name}.json"
    receipt = work/f"{action}-{name}.json"
    petsc = ROOT/"var/runtime/petsc"
    ranks = str(binding["resources"]["mpi_ranks"])
    lib = str(petsc/"distributed-3.26.1/lib")
    env = os.environ | contract["threads"] | dict(LC_NUMERIC="C", FRREACT_LAUNCHER_HOLDS_SLOT="1",
        FRREACT_SLOT_TASK=binding["task_id"], FRREACT_MPI_RANKS=ranks, FRREACT_LAUNCH_ID=name,
        FRREACT_CT_PARENT_SHA=sha256_file(root/"initial/a0.json"),
        FRREACT_CT_BINDING_SHA=digest(encode(binding)), FRREACT_PETSC_LIBRARY_DIR=lib,
        PYTHONPATH=os.environ["PYTHONPATH"]+os.pathsep+sysconfig.get_path("purelib"),
        LD_LIBRARY_PATH=lib+os.pathsep+os.environ.get("LD_LIBRARY_PATH", ""))
    args = ["/usr/bin/time", "-q", "-f",
            '{"wall_s":%e,"user_s":%U,"system_s":%S,"max_single_rss_KiB":%M,"exit_status":%x}',
            "-o", str(usage), "mpiexec", "--bind-to", "none", "-n", ranks,
            str(petsc/"venv/bin/python"), "-B", str(DRIVER/"ct_worker.py"),
            action, str(stage), str(root)]
    record = dict(task=binding["task_id"], stage=stage, command=args, started_at=now(),
                  action=action, launch_id=name, parent_sha256=env["FRREACT_CT_PARENT_SHA"])
    log = work/f"launch-{name}.json"
    store(log, encode(record))
    started = monotonic()
    with (work/f"{action}-{name}.log").open("xb") as stream:
        with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            _relay_phreeqc(proc.stdout, stream)
    record.update(finished_at=now(), wall_s=monotonic()-started, exit_status=proc.returncode)
    if usage.is_file() and usage.stat().st_size:
        resources = read(usage)
        record.update(usage=resources, cpu_core_s=resources["user_s"]+resources["system_s"])
    if receipt.is_file():
        record.update(receipt=receipt.name, receipt_sha256=sha256_file(receipt))
    store(log, encode(record))
    require(not proc.returncode and receipt.is_file() and "usage" in record,
            f"MPI 作业未完成，请核对 {log}")
    result = read(receipt)
    require(result["input_sha256"] == binding["input_sha256"] and result["stage"] == stage
            and result["action"] == action and result["launch_id"] == name
            and result["status"] == "passed" and result["loaded_libraries"] == binding["libraries"],
            "MPI 作业凭据不符")
    return result


def current(work, plan):
    """Inspect only committed generations. Never fall back to a different parent."""
    from geochemistry.v250.runtime_checkpoint import RollingStore, json_bytes
    path = work/"checkpoints"/"HEAD.json"
    if not path.exists():
        ledger = work/"steps.jsonl"
        if any((work/"milestones").glob("stage-*.json")) or (ledger.exists() and any(
                json.loads(line).get("event") == "accepted" for line in ledger.read_bytes().splitlines())):
            raise ValueError("已有接受步但 HEAD 缺失，禁止从零开始")
        return 0., None
    ref = read(path)[0]
    point = RollingStore(path.parent)._open(ref)
    point.verify()
    model = point.manifest["metadata"]["model"]
    require(model["adaptive_plan_sha256"] == digest(json_bytes(plan))
            and model["continuation_origin"] == plan["parent"], "恢复计划或父态指纹不符")
    ledger = work/"steps.jsonl"
    if ledger.is_file():
        with ledger.open("rb") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("event") == "accepted":
                    require(event["clock_s"] < point.manifest["clock_s"] or
                            (event["clock_s"] == point.manifest["clock_s"] and event["checkpoint"] == ref["id"]),
                            "接受账本与当前 HEAD 冲突，禁止回退")
    return point.manifest["clock_s"], ref


def endpoint(work, stage, window, binding):
    from transport_runtime.contract import sha256_file
    from geochemistry.v250.runtime_archive import CheckpointArchive
    base = work/"milestones"
    path = base/f"stage-{stage}.json"
    marker = read(path)
    cold = read(base/f"stage-{stage}-reopened-native.json")
    point = CheckpointArchive(base/"states").open(marker["checkpoint"])
    point.verify()
    require(point.manifest["clock_s"] == cold["clock_s"] == marker["elapsed_s"] == window["end_s"]
            and marker["stage"] == stage and marker["fluid"] == window["fluid"]
            and cold["checkpoint"] == marker["checkpoint"] and sha256_file(point.directory/"manifest.json")
            == marker["checkpoint_sha256"] and cold["communicator_size"] == binding["resources"]["mpi_ranks"]
            and cold["logical_shards"] == cold["communicator_size"]
            and cold["identical_rank_files"] == 2*cold["logical_shards"], "阶段端点独立读回不符")
    return marker | dict(path=str(path), cold_sha256=digest(encode(cold)), marker_sha256=sha256_file(path))


def advance(root, saved, binding, a0, report, *, completed=False):
    from transport_runtime.ct_worker import plan_for
    from transport_runtime.slot import PAUSE
    work = root/"run"
    work.mkdir(exist_ok=True)
    data, parent, plan = plan_for(root/"initial/package", a0, saved, binding)
    del data, parent
    previous = read(root/"status.json")
    if completed or previous.get("accepted_clock_s"):
        require((work/"adaptive-plan.json").is_file(), "缺少已接受任务的计划")
    once(work/"adaptive-plan.json", encode(plan))
    clock, ref = current(work, plan)
    prior = previous.get("accepted_clock_s", 0.)
    require(clock >= prior and (clock != prior or not prior or ref == previous["recovery_head"]),
            "HEAD 与已发布状态不一致，禁止回退")
    if completed:
        require(clock == prior == plan["schedule"][-1]["end_s"], "缺少已完成的终态")
    endpoints = []
    for stage, window in enumerate(plan["schedule"], 1):
        end = window["end_s"]
        if clock < end:
            require(clock >= window["start_s"], "接受时钟不在阶段范围内")
            if PAUSE.exists() or (root/"pause-after-commit").exists():
                report("维护暂停", accepted_clock_s=clock, recovery_head=ref, endpoints=endpoints)
                return
            report("正式运行", accepted_clock_s=clock, recovery_head=ref, stage=stage,
                   fluid=window["fluid"], endpoints=endpoints)
            result = launch_stage(root, binding, "advance", stage)
            clock, ref = current(work, plan)
            require(result["end_clock_s"] == clock and clock <= end, "推进作业与 HEAD 时钟不同")
            if clock < end:
                require(PAUSE.exists() or (root/"pause-after-commit").exists(), "作业未抵达阶段端点")
                report("维护暂停", accepted_clock_s=clock, recovery_head=ref, endpoints=endpoints)
                return
        proof = work/"milestones"/f"verified-{stage}.json"
        if not proof.exists():
            require(not completed and len(previous.get("endpoints", [])) < stage, "缺少已发布的端点凭据")
            require(clock == end, "早期阶段冷读回凭据缺失")
            report("阶段冷读回", accepted_clock_s=clock, recovery_head=ref, stage=stage,
                   fluid=window["fluid"], endpoints=endpoints)
            result = launch_stage(root, binding, "verify", stage)
            row = endpoint(work, stage, window, binding)
            require(row["checkpoint"] == result["verified_checkpoint"] == ref["id"], "端点与当前 HEAD 不符")
            once(proof, encode(row))
        row = endpoint(work, stage, window, binding)
        require(row == read(proof), "阶段凭据发生变化")
        if clock == end:
            require(row["checkpoint"] == ref["id"], "归档端点与 HEAD 不符")
        if len(previous.get("endpoints", [])) >= stage:
            require(row == previous["endpoints"][stage-1], "端点与已发布结果不一致")
        endpoints.append(row)
        if not completed and clock == end:
            report("阶段已发布", accepted_clock_s=clock, recovery_head=ref, stage=stage, endpoints=endpoints)
    require(clock == plan["schedule"][-1]["end_s"], "历史终点不符")
    if completed:
        require(previous["endpoints"] == endpoints, "已完成任务的端点清单不符")
        return
    report("全历史完成", accepted_clock_s=clock, recovery_head=ref, endpoints=endpoints)


def acquire(guard, pause, global_pause):
    """Only wait on the supervisor. A paused waiter releases its service immediately."""
    while not (pause.exists() or global_pause.exists()):
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            sleep(2.)
    return False


def execute(root, *, retry=False):
    from transport_runtime.contract import now
    from transport_runtime.slot import SLOT, PAUSE, CONTROL, QUEUE
    CONTROL.mkdir(parents=True, exist_ok=True)
    from project_results.store import _path_lock
    with (root/"service.lock").open("a+b") as service:
        try:
            fcntl.flock(service, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return read(root/"status.json") if (root/"status.json").exists() else dict(state="等待准备服务")
        file = root/"status.json"
        status = read(file) if file.is_file() else {}
        completed = status.get("state") == "全历史完成"
        status.pop("error", None)
        status.pop("starting", None)
        status.setdefault("registered_at", now())
        status.setdefault("accepted_clock_s", 0.)
        status.setdefault("endpoints", [])

        def report(state, **changes):
            status.update(state=state, updated_at=now(), **changes)
            store(file, encode(status))

        try:
            saved, binding = validate(root, retry=retry)
            if completed:
                receipt = read(root/"initial/a0.json")
                require(receipt == verify_initial(root, binding), "已完成任务的初态不符")
                advance(root, saved, binding, receipt, report, completed=True)
                return status
            if status.get("checkpoint") or status["accepted_clock_s"] or (root/"run").exists():
                require((root/"initial/a0.json").is_file(), "已验 A0 凭据丢失，禁止重新初始化")
            report("等待计算槽", input_sha256=root.name, task=binding["task_id"],
                   target_s=sum(s["duration_s"] for s in saved["model"]["stages"]))
            with (CONTROL/"supervisor.lock").open("a+b") as guard:
                if not acquire(guard, root/"pause-after-commit", PAUSE):
                    report("维护暂停")
                    return status
                with _path_lock(SLOT, wait_for_slot=True):
                    if PAUSE.exists() or (root/"pause-after-commit").exists():
                        report("维护暂停")
                        return status
                    if QUEUE.exists():
                        idle(read(QUEUE), [])
                    saved, binding = validate(root, retry=retry)
                    if recovery.failed_action(root/"initial"):
                        require(retry, "初态失败，核对原因后请手动恢复")
                        action = recovery.check_attempt(root, status)
                        if binding.get("prior_binding_sha256"):
                            once(root/"retry-binding.json", encode(binding))
                        status.setdefault("first_failure", recovery.diagnosis(root/"initial"))
                        status["failure_archive"] = recovery.archive_attempt(root, status, action)
                        report("A0 构建中")
                    a0 = initialize(root, saved, binding, report)
                    advance(root, saved, binding, a0, report)
        except Exception as exc:
            reason = recovery.diagnosis(root/"initial")
            error = f"{type(exc).__name__} · {exc}"
            if reason:
                status.setdefault("first_failure", reason)
                current = "" if reason == status["first_failure"] else f"本次 · {reason}。"
                error = f'首次故障 · {status["first_failure"]}。{current}{error}'
            report("故障暂停", error=error)
            raise
        return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["stage", "execute", "run", "status", "pause", "resume"])
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    path = args.input.resolve(strict=True)
    environment()
    key = path.stem
    root = folder(key)
    require(path.name == key+".json" and digest(path.read_bytes()) == key, "文件名与内容不一致")
    if args.action in ("run", "stage"):
        preview = stage(path)
        if args.action == "stage":
            print(json.dumps(preview, ensure_ascii=False))
            return
    else:
        require((root/"binding.json").is_file(), "输入尚未登记")
    if args.action == "status":
        from frreact_desktop.core.ct_dispatch import status
        live = status(dict(key=key))
        result = dict(live.get("job", {}), state=live["state"])
    elif args.action == "pause":
        store(root/"pause-after-commit", b"pause")
        result = dict(state="已请求暂停")
    else:
        if args.action == "resume":
            (root/"pause-after-commit").unlink(missing_ok=True)
        result = execute(root, retry=args.action == "resume")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Reconcile persisted, explicitly submitted desktop CT experiments with a user manager.

Run with python -m frreact_desktop.tools.reconcile_ct. The default is inspection.
--apply may reattach interrupted work but never creates a new request, A0 or binding.
"""
import argparse
import json
import sqlite3
import subprocess

from frreact_core.completion_status import QUEUE, STUDY, ROOT
from frreact_core.native_status import lock_held, workers
from frreact_desktop import paths
from frreact_desktop.core import ct_dispatch
from frreact_desktop.core.geo_request import digest
from frreact_desktop.tools.ct_execution import folder


def manager_idle(key):
    """An unreachable user bus or failed unit is not authorization to start."""
    try:
        proc = subprocess.run(["systemctl","--user","show","--property=LoadState,ActiveState",
                              "frreact-ct-"+key+".service"], capture_output=True, text=True, timeout=5)
        state = dict(line.split("=",1) for line in proc.stdout.splitlines() if "=" in line)
        return (proc.returncode == 0 and state.get("LoadState") in ("not-found", "loaded")
                and state.get("ActiveState") == "inactive")
    except (subprocess.SubprocessError, OSError):
        return False


def decision(root, row, dispatch, update):
    """Fail closed. Repeated just before a launch under the existing submission lock."""
    if update['state'] != '服务中断':
        return update['state']
    persisted = json.loads(row['params_json']).get('continue_after_restart', False)
    if (row['status'] not in ('RUNNING','QUEUED') and not (row['status']=='PAUSED' and persisted)) or row['error']:
        return '未确认运行意图'
    if any(p.exists() for p in (root/'pause-after-commit', QUEUE.parent/'pause-after-commit')):
        return '已请求暂停'
    if (lock_held(root/'service.lock') or lock_held(QUEUE.parent/'supervisor.lock')
            or lock_held(ROOT/'research/projects/v250_native_compute.lock') or workers(root)):
        return '执行者或计算槽仍在使用'
    queue = json.loads(QUEUE.read_bytes())
    registrations = json.loads((STUDY/'registrations.json').read_bytes())
    if (queue.get('shared_fault') or queue.get('active') or queue.get('policy')!='run_to_target'
            or queue.get('geology_order',[]) != [r['task']['id'] for r in registrations]
            or any(r['state'] not in ('COMPLETED','CANCELLED') for r in queue['cases'].values())):
        return '已有待办、暂停或共享故障'
    saved = json.loads((root.parents[1]/(row['id']+'.json')).read_bytes())
    if (saved['run_id'] != row['id'] or row['identity_hash'] != saved['identity']
            or any(saved[k] != row[k] for k in ('model_revision_id','project_id'))
            or ct_dispatch.check(dispatch,dict(saved,sample_id=row['sample_id'])) != root):
        return '原绑定不一致'
    job = update['job']
    if (job.get('state') not in ('正式运行','阶段已发布','阶段冷读回','等待准备服务','等待计算槽')
            or job.get('task') != dispatch['task'] or job.get('input_sha256') != root.name
            or job['accepted_clock_s'] < (row['accepted_s'] or 0) or job.get('error')):
        return '原任务未确认'
    # A saved waiter may rejoin only if it has not even begun initialization.
    work = root/'run'
    if job.get('state')=='等待计算槽' and not (root/'initial').exists() and not work.exists():
        return '可接续' if manager_idle(root.name) else '用户服务未确认空闲'
    if not job.get('recovery_head') or not (root/'initial/a0.json').is_file():
        return '缺少原生恢复证据'
    a0 = json.loads((root/'initial/a0.json').read_bytes())
    plan = json.loads((work/'adaptive-plan.json').read_bytes())
    if (a0['input_file_sha256'] != root.name or a0['checkpoint'] != plan['parent']['checkpoint']
            or a0['cold_sha256'] != digest((root/'initial/independent-readback.json').read_bytes())
            or a0['checkpoint_sha256'] != plan['parent']['checkpoint_sha256']
            or plan['task_id'] != dispatch['task']):
        return '原生 A0 身份不一致'
    last = None
    with (work/'steps.jsonl').open('rb') as ledger:
        for line in ledger:
            event = json.loads(line)
            if event['event']=='accepted':
                last = event
    if (not last or last['checkpoint'] != job['recovery_head']['id']
            or last['clock_s'] != job['accepted_clock_s']):
        return '接受账本与 HEAD 不一致'
    if not manager_idle(root.name):
        return '用户服务未确认空闲'
    # The launcher verifies the A0 and frozen libraries again before advancing.
    from frreact_core.geochemistry.v250.runtime_checkpoint import RollingStore
    point = RollingStore(work/'checkpoints')._open(job['recovery_head'])
    point.verify()
    return '可接续'


def reconcile(row, apply=False):
    dispatch = json.loads(row['params_json'])['dispatch']
    root = folder(dispatch['key'])
    def inspect(update):
        return decision(root,row,dispatch,update)
    result = inspect(ct_dispatch.status(dispatch))
    if apply and result == '可接续':
        result = ct_dispatch.launch(dispatch, resume=True, reconcile=inspect)
    return dict(run=row['id'], task=dispatch['task'], decision=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true',help='wake an eligible interrupted original request')
    parser.add_argument('--attach-evidence',action='store_true',
                        help='attach the optional observer to a registered CT service after wakeup')
    options = parser.parse_args()
    with sqlite3.connect(f'file:{paths.CATALOG_PATH}?mode=ro',uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT * FROM desktop_runs WHERE source='desktop'
                         AND json_extract(params_json,'$.dispatch.route')='experiment'
                         AND json_extract(params_json,'$.dispatch.kind')='native-ct'
                         ORDER BY created,id""").fetchall()
    for row in rows:
        try:
            result = reconcile(row, options.apply)
        except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
            result = dict(run=row['id'],decision='保留现场',error=str(exc))
        if (options.apply and options.attach_evidence and result["decision"] in ("正式运行","已请求接续")
                and (STUDY/"queued-samples.json").is_file()):
            registry = json.loads((STUDY/"queued-samples.json").read_bytes())
            if any(r["task_id"] == result["task"] and r["request_id"] == row["id"]
                   for r in registry["samples"]):
                key = json.loads(row["params_json"])["dispatch"]["key"]
                observer = "frreact-ct-evidence@"+key+".service"
                proc = subprocess.run(["systemctl","--user","start","--no-block",observer],
                                      timeout=10,capture_output=True,text=True)
                result["evidence"] = "已请求监听" if not proc.returncode else proc.stderr
        print(json.dumps(result,ensure_ascii=False))
        if options.apply and result['decision'] in ('已请求接续','等待服务确认'):
            break


if __name__ == '__main__':
    main()

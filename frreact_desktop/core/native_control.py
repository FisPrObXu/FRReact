"""User controls for signed desktop requests already owned by the serial supervisor."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
import subprocess
from tempfile import NamedTemporaryFile

from frreact_core.completion_status import QUEUE, STUDY, registered_order
from .geo_request import encode, store
from .completion_runs import desktop_binding
from .object_model import utc_now


def _read(path):
    return json.loads(path.read_bytes())


def _binding(catalog, run_id):
    params = catalog.run_params(run_id) or {}
    key = (params.get('dispatch') or {}).get('task')
    entries = _read(STUDY/'registrations.json')
    q = _read(QUEUE)
    if key not in registered_order(q,entries) or key not in q['cases']:
        raise ValueError("正式队列没有接收此请求。")
    reg = next(e for e in entries if e['task']['id']==key)
    binding = desktop_binding(catalog,reg)
    if not binding or binding[0]['id']!=run_id:
        raise ValueError("项目、计算或原生登记不匹配。")
    return q,key,reg


def _marker(key):
    return f"用户暂停 · {key}"


def _flag():
    return QUEUE.parent/'pause-after-commit'


def _owned(key):
    return _flag().exists() and _flag().read_text().strip()==_marker(key)


def inspect(catalog,run_id):
    q,key,_ = _binding(catalog,run_id)
    state = q['cases'][key]['state']
    if state=='CANCELLED':
        return '已撤销',()
    if q.get('active')!=key or q.get('shared_fault'):
        return state,()
    if state=='RUNNING' and not _flag().exists():
        return '运行中',('pause',)
    if _owned(key):
        if state=='PAUSED':
            return '已暂停',('resume','cancel')
        if state=='RUNNING':
            return '已请求暂停，等待接受点',()
    return state,()


@contextmanager
def _lock(name):
    with (QUEUE.parent/name).open('a+b') as out:
        try:
            fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('调度器正在提交，请刷新后重试。') from exc
        yield


def _request_pause(key):
    # The existing worker polls existence. Never replace a maintenance stop.
    with NamedTemporaryFile('w',dir=QUEUE.parent) as f:
        f.write(_marker(key))
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name,_flag())
    q=_read(QUEUE)
    if q['active']!=key or q['cases'][key]['state'] not in ('RUNNING','PAUSED'):
        if _owned(key):
            _flag().unlink()
        raise ValueError('当前任务已切换，请刷新。')


def _wake():
    try:
        subprocess.run(['systemctl','--user','start','--no-block','frreact-completion.service'],
                       capture_output=True,timeout=10,check=True)
    except (OSError,subprocess.SubprocessError) as exc:
        raise ValueError('操作已登记，调度服务尚未确认启动。请检查 frreact-completion.service。') from exc


def _forget(catalog,run_id):
    # Preserve the source, immutable A0, checkpoints, receipts and analysis references.
    with catalog.transaction():
        row=catalog.get_run(run_id)
        catalog.execute("UPDATE runs SET status='CANCELLED' WHERE id=?",(run_id,))
        catalog.execute("INSERT OR IGNORE INTO desktop_removed VALUES ('run',?,?,?)",
                        (run_id,row['title'],utc_now()))
        catalog.audit('cancel_registered_run','run',run_id)


def control(catalog,run_id,action):
    """No PID signalling. The supervisor must release its lock before any terminal action."""
    if action not in ('pause','resume','cancel'):
        raise ValueError('未知调度操作。')
    with _lock('desktop-control.lock'):
        q,key,reg = _binding(catalog,run_id)
        if action=='pause':
            if _owned(key) and q['active']==key:
                return
            if q['active']!=key or q.get('shared_fault') or q['cases'][key]['state']!='RUNNING':
                raise ValueError('只能暂停当前执行的任务，请刷新。')
            _request_pause(key)
            catalog.audit('pause_after_commit','run',run_id,dict(task=key))
            return
        with _lock('supervisor.lock'):
            q,key,reg = _binding(catalog,run_id)
            entry=q['cases'][key]
            if action=='cancel' and entry['state']=='CANCELLED':
                _forget(catalog,run_id)
                if _owned(key):
                    _flag().unlink()
                return
            if (q['active']!=key or q.get('shared_fault') or not _owned(key)
                    or entry['state']!='PAUSED' or entry.get('reason')!=_marker(key)):
                raise ValueError('等待本任务确认暂停。其他维护暂停不能在这里解除。')
            from frreact_core.completion_status import snapshot
            job=snapshot()['queue'][key]
            point=job['recovery_head']
            if not point or not point.get('id') or job.get('state')!='PAUSED':
                raise ValueError('缺少已核实的恢复点，保持暂停。')
            event=dict(task=key,at=utc_now(),action=action,run_id=run_id,
                       checkpoint=point['id'],accepted_s=job['accepted_clock_s'],
                       input_sha256=reg['record']['desktop_origin']['input_sha256'])
            entry.setdefault('user_actions',[]).append(event)
            if action=='cancel':
                q['active']=None
                entry.update(state='CANCELLED',reason='用户撤销并从计算列表删除')
            else:
                entry.update(state='RESUMABLE',reason='用户请求接续')
            q['updated_at']=event['at']
            store(QUEUE,encode(q))
            if _owned(key):
                _flag().unlink()
            if action=='cancel':
                _forget(catalog,run_id)
            else:
                catalog.audit('resume_registered_run','run',run_id,event)
        if action=='resume' or any(c['state'] in ('RESUMABLE','QUEUED') for c in q['cases'].values()):
            _wake()

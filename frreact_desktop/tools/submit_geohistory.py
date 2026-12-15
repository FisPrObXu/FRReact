"""Explicit desktop intake for a reviewed G/W/N revision. No daemon or polling.

Check uses a private reader. Submission waits for the existing run-to-target
supervisor, then acquires its compute slot. No active history is interrupted.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT/'frreact_core/transport_runtime'
LABEL = DRIVER/'labels.py'


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def sha(blob):
    return sha256(blob).hexdigest()


def environment():
    paths = [ROOT,ROOT/'frreact_core',ROOT/'frreact_core/gui',ROOT/'var/runtime/native-build/v192rc3/phreeqcrm_runtime',
             ROOT/'frreact_core/geochemistry/v250/native_g1']
    os.chdir(ROOT)
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str,paths))
    os.environ['FRREACT_RUNTIME_ROOT'] = str(ROOT)
    for k in ('OMP','OPENBLAS','MKL','NUMEXPR','NUMBA'):
        os.environ[k+'_NUM_THREADS']='1'
    sys.path[:0]=[str(DRIVER),*map(str,paths)]


def load(path):
    from frreact_desktop.core.geo_request import INTAKE, FIELDS, SOURCES, reviewed
    blob = path.read_bytes()
    check(path.resolve()==INTAKE/sha(blob)/'request.json','提交文件或摘要已更改')
    data = json.loads(blob)
    check('schema' not in data, 'Registered intake requires the host plugin')
    base = reviewed(data['spec'])
    record = data['record']
    for k in FIELDS:
        base[k] = record[k]
    base['observation_rows']=record['observation_rows']
    for k in SOURCES:
        item = record['sources'][k]
        p = (ROOT/item['path']).resolve()
        check(p.parent==INTAKE/'evidence'/item['sha256'] and sha(p.read_bytes())==item['sha256'],
              '化验原件已变化')
        base['sources'][k] = item
    check(base==record,'样品输入与审核版本不同')
    return record


def idle(queue,entries):
    check(queue['policy']=='run_to_target' and not queue.get('shared_fault') and not queue.get('active')
          and queue.get('geology_order',[])==[e['task']['id'] for e in entries]
          and all(c['state'] in ('COMPLETED','CANCELLED') for c in queue['cases'].values()),'原队列仍有未结束任务，请在接续后重试')


@contextmanager
def activation(record, folder):
    # Single-body support is compiled into the immutable label reader.
    yield


def run(path,record,report):
    import fcntl
    from frreact_registered.completion_queue import CONTROL, SLOT, QUEUE, PAUSE, STUDY
    from project_results.store import _path_lock, _write_json
    from frreact_registered.geohistory_initial import build, inspect_specimen
    from frreact_registered.geohistory_registration import REGISTRY, append_registration, fingerprint, preflight, observation_intake
    from frreact_registered.study_window import checked_contract
    from frreact_registered.geohistory_registration import task_id
    key=task_id(record)
    report('等待前序任务完成')
    with (CONTROL/'supervisor.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        entries=read(REGISTRY)
        check(not PAUSE.exists() and not read(QUEUE).get('shared_fault'),'生产暂停，请先检查计算管理器')
        existing = next((r for r in entries if r['task']['id']==key),None)
        if existing:
            check(existing['record']==dict(record,a0=existing['record']['a0']),'该样品已有另一份登记')
        else:
            idle(read(QUEUE),entries)
            with _path_lock(SLOT,wait_for_slot=True), _path_lock(REGISTRY):
                entries=read(REGISTRY)
                idle(read(QUEUE),entries)
                check(not PAUSE.exists() and len(entries)<5,'生产暂停或登记已满')
                checked_contract()
                check(load(path)==record,'样品输入已改变')
                base=STUDY/'initial-states'/key[4:]
                with TemporaryDirectory(dir=path.parent) as tmp, activation(record,Path(tmp)):
                    report('核对原始输入')
                    inspect_specimen(record)
                    verified = next((p for p in sorted(base.glob('attempt-*/sample.json'))
                                     if dict(read(p),a0=record['a0'])==record),None)
                    if not verified:
                        folder=base/('attempt-'+fingerprint(record)[:16]+'-'+str(1+len(list(base.glob('attempt-*')))))
                        report('A0 平衡与独立读回',directory=str(folder))
                        build(record,folder)
                        verified=folder/'sample.json'
                    report('核对 A0 与注册条件',manifest=str(verified))
                    model=read(verified)
                    observation_intake(model)
                    entry=preflight(model)
                    check(entry['task']['id']==key and entry['sources'][LABEL.name]==sha(LABEL.read_bytes())
                          and not PAUSE.exists(),'新样品登记中止')
                    if append_registration(entries,entry):
                        _write_json(REGISTRY,entries)
    report('已登记，唤醒正式队列',task=key)
    subprocess.run(['systemctl','--user','start','--no-block','frreact-completion.service'],check=True)
    report('已提交正式队列',task=key)


if __name__ == '__main__':
    raise SystemExit("Registered research intake requires the host plugin. Use bin/frreact native for CT.")

"""Local, read-only checks of the registered HT histories, independent of MPI."""
from contextlib import closing
from datetime import datetime,timezone
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time

from geochemistry.v250.ct_verification_store import load
from geochemistry.v250.gem_system import fingerprint,require
from geochemistry.v250.runtime_checkpoint import RollingStore
from geochemistry.v250 import rm_ht_plan
from ..core.geo_request import store,encode
from ..core.rm_ht_queue import SERVICE,SOLVER,ROOT
from ..paths import CATALOG_PATH,VAR_DIR

OUTPUT=VAR_DIR/'run'/'rm-ht-monitor'


def check_history(root,task,summary):
    """A commit can rotate HEAD between files. Retry a moving read once."""
    for attempt in range(2):
        reader=RollingStore(root/'checkpoints')
        before=reader.head.read_bytes() if reader.head.exists() else None
        try:
            states=reader.retained() if before else ()
            for cp in states:
                cp.verify()
            if len(states)==2:
                require(states[0].manifest['parent']==states[1].manifest['id'],'Broken generation chain')
            data=summary(root,task)
            data['verified']=[cp.manifest['id'] for cp in states]
            status=load(root/'status.json') if (root/'status.json').exists() else {}
            data.update(event=status.get('event'),trial_s=status.get('trial_s'),
                        loaded=status.get('step_policy',status.get('renewal_policy')),
                        controller=status.get('renewal_controller'),
                        last_observed_at=status.get('at'))
            if states:
                m=states[0].manifest
                data.update(committed_s=m['clock_s'],publishing=status.get('checkpoint')!=m['id'])
        except (ValueError,OSError):
            if attempt or not reader.head.exists() or before==reader.head.read_bytes():
                raise
            continue
        if not reader.head.exists() or before==reader.head.read_bytes():
            return data
    raise ValueError('Checkpoint rotation during both reads')


def alerts(job,previous):
    flags=[]
    if job['status']=='FAILED':
        flags.append('计算失败')
    if job['status'] in ('FAILED','RUNNING') and job.get('consecutive_rejections',0)>=2:
        flags.append('连续拒步')
    # A one-shot inspection sees lifetime counters, without a last observation.
    if previous and job.get('rejections',0)>previous.get('rejections',0):
        flags.append('发生新拒步')
    if previous and job.get('longest_s',0)>=182.*86400>previous.get('longest_s',0):
        flags.append('首次达到约半年步长')
    if job['status']=='RUNNING':
        if previous.get('status')=='RUNNING' and not job.get('loaded'):
            flags.append('运行进程未报告步进策略')
        if previous.get('status')=='RUNNING' and previous.get('committed_s')==job.get('committed_s'):
            flags.append('与上次核验相比没有新提交')
        if job.get('resolved_streak',0)>=48:
            flags.append('连续 48 步未进入换液积分')
    return flags


def watched_requests():
    """Monitor a replacement cohort without changing solver restart permissions."""
    path=OUTPUT/'watch.json'
    if not path.exists():
        return load(Path(rm_ht_plan.__file__).with_name('rm_ht_numerical_revision.json'))['renewal']['requests']
    keys=load(path)
    require(isinstance(keys,list) and bool(keys) and
            all(isinstance(k,str) and len(k)==64 and all(c in '0123456789abcdef' for c in k) for k in keys)
            and len(set(keys))==len(keys),'Invalid HT monitoring list')
    return keys


def inspect(summary,previous):
    scope=watched_requests()
    with closing(sqlite3.connect(CATALOG_PATH.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        rows=db.execute("""SELECT id,status,identity_hash,accepted_s FROM runs WHERE solver=?
            ORDER BY json_extract(params_json,'$.dispatch.priority'),created,id""",(SOLVER,)).fetchall()
    active=subprocess.run(['systemctl','--user','is-active','--quiet',SERVICE],
                          timeout=15,check=False).returncode==0
    free=shutil.disk_usage(ROOT).free/2**30
    flags=[] if free>=5 else ['剩余磁盘低于 5 GiB']
    data=dict(at=datetime.now(timezone.utc).astimezone().isoformat(),service_active=active,free_GiB=free,flags=flags,jobs={})
    for row in rows:
        key=row['identity_hash']
        if key not in scope:
            continue
        root=ROOT/key
        task=row['id']
        item=dict(status=row['status'],catalog_s=row['accepted_s'],sample=task)
        data['jobs'][task]=item
        try:
            request=load(root/(key+'.json'))
            require(fingerprint(request)==key and task=='run_'+key[:16],'Changed request')
            policy=rm_ht_plan.production_policy(request)
            item.update(sample=request['plan']['model']['sample'],configured=bool(policy),configured_policy=policy)
            item.update(check_history(root,task,summary))
            item['flags']=alerts(item,previous.get('jobs',{}).get(task,{}))
        except (KeyError,OSError,ValueError,RuntimeError) as exc:
            item['flags']=[str(exc)[:260]]
        flags.extend(item['sample']+' '+note for note in item['flags'])
    jobs=list(data['jobs'].values())
    if len(jobs)!=len(scope):
        flags.append('已登记任务与监测清单不同')
    if sum(j['status']=='RUNNING' for j in jobs)>1:
        flags.append('同时运行的正式任务超过一单')
    if previous.get('jobs') and list(previous['jobs'])!=list(data['jobs']):
        flags.append('队列顺序或成员变化')
    if not active and any(j['status'] in ('RUNNING','QUEUED') for j in jobs):
        flags.append('存在未完成任务但服务未运行')
    data['finished']=not any(j['status'] in ('RUNNING','QUEUED','PAUSED') for j in jobs)
    return data


def report(data):
    lines=['# FRReact 高温步进监测','',data['at']+' · 余量 %.2f GiB'%data['free_GiB'],'',
           '时长单位为天。当前策略从最近一次切换起统计，同策略恢复后继续累计。'
           '连续半年步只计已接受且不短于 182.625 天的步，遇拒步或短步重新计数。'
           '任务累计拒步包括全部历史策略。','',
           '|样品|状态|已加载策略|已接受至|末步|最长步|连续半年步|当前策略拒步|任务累计拒步|换液积分步数|已核验代数|',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def days(s):
        return '—' if s is None else f'{s/86400:.6f}'
    for row in data['jobs'].values():
        last=row.get('last_accepted') or {}
        current=row.get('loaded') and row['loaded']==row.get('current_policy')
        fields=[row['sample'],row['status'],row.get('loaded') or '—',
                days(row.get('committed_s')),days(last.get('duration_s')),
                days(row.get('longest_s') or None),row['half_year_streak'] if current else '—',
                row['policy_rejections'] if current else '—',row.get('total_rejections','—'),
                row.get('integrated_steps',0),len(row.get('verified',[]))]
        lines.append('|'+'|'.join(map(str,fields))+'|')
    lines+=['',*['- '+message for message in data['flags']],'','[逐样明细](latest.json)','']
    return '\n'.join(lines).encode()


def monitor(summary,hourly):
    previous={}
    while True:
        try:
            latest=inspect(summary,previous)
            store(OUTPUT/'latest.json',encode(latest))
            store(OUTPUT/'status.md',report(latest))
            if latest['flags']!=previous.get('flags') or latest['finished']:
                print(report(latest).decode(),flush=True)
            previous=latest
            if not hourly or latest['finished']:
                return
        except (OSError,ValueError,KeyError,RuntimeError,sqlite3.Error,subprocess.SubprocessError) as exc:
            if not hourly:
                raise
            print('RM_HT monitor error',str(exc)[:300],flush=True)
        time.sleep(3600)

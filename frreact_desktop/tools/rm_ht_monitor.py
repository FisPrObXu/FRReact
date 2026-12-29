"""Local, read-only checks of the registered HT histories, independent of MPI."""
from contextlib import closing
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

from geochemistry.v250.ct_verification_store import hashfile,load
from geochemistry.v250.gem_system import fingerprint,require
from geochemistry.v250.runtime_checkpoint import Checkpoint,RollingStore
from geochemistry.v250 import rm_ht_plan, rm_throughflow, rm_precipitation, step_clock
from ..core import rm_ht_health
from ..core.geo_request import store,encode
from ..core.rm_ht_progress import describe,read_trial
from ..core.rm_ht_queue import SERVICE,SOLVER,ROOT
from ..paths import CATALOG_PATH,FRREACT_HOME,VAR_DIR

OUTPUT=VAR_DIR/'run'/'rm-ht-monitor'


def clock_status(status):
    """Distinguish the last worker receipt from a later update on disk."""
    sources=status.get('numerical_sources',{})
    recorded=None
    same_module=None
    if sources:
        recorded='legacy'
        if 'geochemistry.v250.step_clock' in sources:
            current=rm_ht_plan.implementation()
            same_module=sources['geochemistry.v250.step_clock']==current['step_clock.py']
            match=all(sources.get('geochemistry.v250.'+name[:-3])==current[name] for name in
                      ('step_clock.py','gem_production.py','rm_contact.py','rm_cycle_contact.py'))
            recorded=step_clock.VERSION if match else 'different_revision'
    return dict(recorded_clock=recorded,installed_clock=step_clock.VERSION,clock_module_match=same_module)


def check_contact(cp):
    """Independently check node receipts and the last accepted resolution."""
    interval=load(cp.directory/'interval.json')
    renewal=interval.get('renewal',{})
    if 'time_plan' in interval:
        from geochemistry.v250.gem_coupling_clock import limits
        from transport_runtime.contract import LIMITS
        step_clock.verify(interval,limits(LIMITS))
        require(not renewal or interval.get('clock_rule')==step_clock.VERSION,'缺少分份时钟依据')
    if renewal.get('parcel_contact')==rm_throughflow.LEGACY_CONTACT:
        old=[load(cp.directory/f'native-node-{i}-chemical.json')['exchange_pairs']
             for i in range(renewal['window']['nodes'])]
        require(old and len(set(old))==1,'旧版节点配对数不一致')
        return old[0]
    if renewal.get('parcel_contact')!=rm_throughflow.CONTACT_RULE:
        return
    control=renewal['control']
    n=renewal['window']['nodes']
    rm_throughflow.verify_control(control,rm_throughflow.policy(),n)
    require(renewal['site_rule']==rm_precipitation.SITE_RULE and
            cp.manifest['parent']==interval['parent'] and
            cp.manifest['clock_s']==interval['end_s'] and
            control['duration_s']==interval['duration_s']==n*renewal['window']['interval'],
            '换液复核与检查点不符')
    calls=0
    points=None
    if 'clock_rule' in interval:
        require(interval['clock_rule']==step_clock.VERSION,'未知换液时钟')
        points=step_clock.partition(interval['start_s'],interval['end_s'],n)
    for i in range(n):
        meta=load(cp.directory/f'native-node-{i}-chemical.json')
        controls=meta['controls']
        step=renewal['window']['interval']
        left,right=(points[i:i+2] if points is not None else
                    (interval['start_s']+i*step,interval['start_s']+(i+1)*step))
        sub=dict(parent=interval['parent'],parent_support=interval['parent_support'],start_s=left,end_s=right,
                 duration_s=step,bath=interval['bath'],node=i,window=renewal['window'],
                 parcel_contact=renewal['parcel_contact'],contact_plan=renewal['contact_plan'],
                 site_rule=renewal['site_rule'])
        require(controls.get('local')==control.get('local'),'局部细分范围与节点回执不符')
        require(meta['exchange_pairs']==renewal['exchange_pairs']
                and controls['interval']==fingerprint(sub) and controls['site_rule']==renewal['site_rule'],
                '节点交换配对、孔容或时间记录不符')
        calls+=meta['amr_native_calls']
    require(calls==control['attempts'][-1]['calls'],'节点化学调用与复核记录不符')
    return renewal['exchange_pairs']


def check_history(root,task,summary,*,run=None,quick=False,boundaries=()):
    """A commit can rotate HEAD between files. Retry a moving read once."""
    for attempt in range(2):
        reader=RollingStore(root/'checkpoints')
        before=reader.head.read_bytes() if reader.head.exists() else None
        try:
            states=reader.retained() if before else ()
            pairs=[]
            if not quick:
                for cp in states:
                    cp.verify()
                    pairs.append(check_contact(cp))
            if len(states)==2:
                require(states[0].manifest['parent']==states[1].manifest['id'],'Broken generation chain')
            data=summary(root,task)
            data['retained' if quick else 'verified']=[cp.manifest['id'] for cp in states]
            status=load(root/'status.json') if (root/'status.json').exists() else {}
            if run is not None and run['status']=='COMPLETED':
                require(len(states)==2 and all(cp.manifest['metadata']['model']['request']==root.name
                        for cp in states),'完成任务缺少当前请求的双代检查点')
                require(status['task']==task and status['accepted_s']==states[0].manifest['clock_s'],
                        '完成状态与当前请求或检查点不符')
            data.update(event=status.get('event'),trial_s=status.get('trial_s'),trial_progress=None,
                        checkpoint=status.get('checkpoint'),bath=status.get('bath'),
                        loaded=status.get('step_policy',status.get('renewal_policy')),
                        controller=status.get('renewal_controller'),
                        last_observed_at=status.get('at'),**clock_status(status))
            if run is not None and run['status']=='RUNNING':
                data.update(rm_ht_health.throughput(rm_ht_health.recent_decisions(root,task),status,boundaries))
            if states:
                m=states[0].manifest
                data.update(committed_s=m['clock_s'],publishing=status.get('checkpoint')!=m['id'])
                if run is not None and not data['publishing'] and data['event']=='TRIAL':
                    data['trial_progress']=read_trial(root,run,status)
                if pairs and not data['publishing'] and pairs[0] is not None:
                    data['verified_pairs']=pairs[0]
        except (ValueError,OSError):
            if attempt or not reader.head.exists() or before==reader.head.read_bytes():
                raise
            continue
        if not reader.head.exists() or before==reader.head.read_bytes():
            return data
    raise ValueError('Checkpoint rotation during both reads')


def check_completion(root,task,request,job,*,quick):
    """Cross-check endpoints, durable receipts, final HEAD and the catalog clock."""
    stages=request['schedule']
    require(stages and job['catalog_s']==job.get('committed_s')==stages[-1]['end_s']
            and not job.get('publishing') and job['event'] in ('ACCEPTED','RECOVERED'),
            '完成状态与末次提交时刻不符')
    accepted={}
    with (root/'ledger.jsonl').open('rb') as f:
        for line in f:
            require(line.endswith(b'\n'),'完成账本末条不完整')
            row=json.loads(line)
            require(row['task']==task,'Unexpected task in CT ledger')
            if row['event']=='ACCEPTED':
                accepted[row['checkpoint']]=row['accepted_s']
    endpoints={}
    for tag,clock in [('A0',0)]+[(s['bath'],s['end_s']) for s in stages]:
        require(tag and Path(tag).name==tag and tag!='..' and tag not in endpoints,'Invalid endpoint label')
        folder=root/'endpoints'/tag
        path=folder/'manifest.json'
        manifest=load(path)
        ref=manifest['id']
        require(len(ref)==32 and all(c in '0123456789abcdef' for c in ref)
                and manifest['metadata']['model']['request']==root.name
                and (not clock or manifest['metadata']['bath']==tag)
                and accepted.get(ref)==manifest['clock_s']==clock,'端点与接受账本不符 '+tag)
        receipt=load(root/'balances'/(ref+'.json'))
        require(receipt['checkpoint']==ref and receipt['clock_s']==clock
                and receipt['manifest_sha256']==hashfile(path),'端点与收支回执不符 '+tag)
        if not quick:
            cp=Checkpoint(folder,manifest)
            cp.verify()
            check_contact(cp)
        endpoints[tag]=ref
    require(endpoints[stages[-1]['bath']]==job['checkpoint'] and
            receipt['manifest_sha256']==hashfile(root/'checkpoints'/ref/'manifest.json'),'最终端点与 HEAD 不符')
    return endpoints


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
        if job.get('recent_storage_stalls',0)>=3:
            flags.append('最近 8 次判定中至少 3 次储水质量残差未收敛')
        if job.get('recent_refinement_failures',0)>=3:
            flags.append('最近 8 次试算中至少 3 次换液细分未收敛')
        if (previous.get('status')=='RUNNING' and not job.get('loaded') and
                (job.get('last_observed_at') or job.get('idle_s',900)>=900)):
            flags.append('运行进程未报告步进策略')
        progress=job.get('trial_progress')
        if 'idle_s' in job:
            flags.extend(rm_ht_health.warnings(job))
        elif (previous.get('status')=='RUNNING' and previous.get('committed_s')==job.get('committed_s')
                and (not progress or progress==previous.get('trial_progress'))):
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


def watchdog(previous=None):
    """Poll read-only without opening cell arrays. Pass the preceding snapshot for liveness."""
    from .rm_ht import step_summary
    return inspect(step_summary,previous or {},quick=True)


def inspect(summary,previous,*,quick=False):
    from ..core.ct_snapshots import read_times
    scope=watched_requests()
    with closing(sqlite3.connect(CATALOG_PATH.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        rows=db.execute("""SELECT id,status,identity_hash,accepted_s FROM runs WHERE solver=?
            ORDER BY json_extract(params_json,'$.dispatch.priority'),created,id""",(SOLVER,)).fetchall()
    try:
        code=subprocess.run(['systemctl','--user','is-active','--quiet',SERVICE],
                            timeout=15,check=False,capture_output=True).returncode
        active={0:True,3:False,4:False}.get(code)
    except (OSError,subprocess.TimeoutExpired):
        active=None
    free=shutil.disk_usage(ROOT).free/2**30
    flags=[] if free>=5 else ['剩余磁盘低于 5 GiB']
    data=dict(at=datetime.now(timezone.utc).astimezone().isoformat(),service_active=active,free_GiB=free,
              flags=flags,jobs={},verification='manifests' if quick else 'artifacts')
    notices=[]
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
            prior=previous.get('jobs',{}).get(task,{})
            boundaries={s['end_s'] for s in request['schedule']}
            if item['status']=='RUNNING':
                boundaries.update(read_times(root))
            item.update(check_history(root,task,summary,run=row,quick=quick,boundaries=boundaries))
            if item['status']=='RUNNING':
                item.update(rm_ht_health.activity(item,prior,time.monotonic()))
                item['diagnosis']=rm_ht_health.diagnose(item,request['plan']['model'].get('phases',()))
            if item['status']=='COMPLETED':
                item['endpoints']=check_completion(root,task,request,item,quick=quick)
            item['flags']=alerts(item,prior)
            notices.extend(item['sample']+' '+s for s in item['flags'] if s in ('发生新拒步','首次达到约半年步长'))
        except (KeyError,OSError,ValueError,RuntimeError,TypeError,IndexError) as exc:
            item['flags']=[str(exc)[:260]]
        flags.extend(item['sample']+' '+note for note in item['flags'])
    jobs=list(data['jobs'].values())
    if len(jobs)!=len(scope):
        flags.append('已登记任务与监测清单不同')
    if sum(j['status']=='RUNNING' for j in jobs)>1:
        flags.append('同时运行的正式任务超过一单')
    if previous.get('jobs') and list(previous['jobs'])!=list(data['jobs']):
        flags.append('队列顺序或成员变化')
    if active is False and any(j['status'] in ('RUNNING','QUEUED') for j in jobs):
        flags.append('存在未完成任务但服务未运行')
    data['issues']=[s for s in flags if s not in notices]
    data['finished']=bool(jobs) and len(jobs)==len(scope) and all(
        j['status']=='COMPLETED' and j.get('endpoints') for j in jobs)
    return data


def report(data):
    lines=['# FRReact 高温步进监测','',data['at']+' · 余量 %.2f GiB'%data['free_GiB'],'',
           '时长单位为天。当前策略从最近一次切换起统计，同策略恢复后继续累计。'
           '连续半年步只计已接受且不短于 182.625 天的步，遇拒步或短步重新计数。'
           '任务累计拒步包括全部历史策略。','',
           '内部节点数取末次提交，复核次数与额外化学调用仅统计已提交外步。','',
           '|样品|状态|已加载策略|已接受至|末步|最长步|连续半年步|当前策略拒步|任务累计拒步|换液积分步数|已核验代数|内部节点|时间复核|额外化学调用|',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def days(s):
        return '—' if s is None else f'{s/86400:.6f}'
    for row in data['jobs'].values():
        last=row.get('last_accepted') or {}
        current=row.get('loaded') and row['loaded']==row.get('current_policy')
        fields=[row['sample'],row['status'],row.get('loaded') or '—',
                days(row.get('committed_s')),days(last.get('duration_s')),
                days(row.get('longest_s') or None),row['half_year_streak'] if current else '—',
                row['policy_rejections'] if current else '—',row.get('total_rejections','—'),
                row.get('integrated_steps',0),len(row.get('verified',[])),
                (last.get('renewal_window') or {}).get('nodes','—'),
                row.get('time_audits',0),row.get('extra_chemistry_calls',0)]
        lines.append('|'+'|'.join(map(str,fields))+'|')
    for row in data['jobs'].values():
        if row['status']!='RUNNING':
            continue
        last=row.get('last_accepted') or {}
        proof=last.get('time_control') or {}
        if 'last_days_per_hour' in row:
            lines+=['',f"{row['sample']} 最近一次接受步每墙钟小时推进 {row['last_days_per_hour']:.3f} 天，"
                    f"每秒化学调用 {row['last_calls_per_s']:.1f} 次。单步用时不含其他拒步和停机。"]
        if row.get('speed_ratios'):
            rates='、'.join(f'{x:.1%}' for x in row['speed_ratios'])
            lines.append(f"最近三步相对同类历史中位速率由新到旧为 {rates}。")
        detail=row.get('diagnosis') or {}
        if detail.get('phase') and detail.get('peak') is not None:
            where='最近拒步' if detail.get('rejected_s') else '末次接受步'
            lines.append(f"{where}的复核记录为 {detail['phase']}，最大误差比 {detail['peak']:.5g}。")
        if row.get('event')=='TRIAL' and row.get('trial_s') is not None and not row.get('publishing'):
            lines+=['',f"{row['sample']} 已提交至第 {days(row.get('committed_s'))} 天，"
                    f"正在试算第 {days(row['trial_s'])} 天。"]
            progress=row.get('trial_progress')
            if progress:
                lines.append(describe(progress)+'。本轮尚未提交。')
                if progress['source']=='solver':
                    lines.append(f"最近更新于 {progress['at']}。")
        stalls=row.get('recent_storage_stalls',0)
        if stalls:
            lines.append(f"最近 8 次判定中有 {stalls} 次储水质量残差未收敛。")
        local=last.get('contact_recovery')
        if local:
            lines.append(f"上一步接受的反应分份中，痕量耗尽试算 {local['trace_trials']} 次，"
                         f"通过欠饱和检查 {local['trace_resolved']} 次，"
                         f"有 {local['extended_contacts']} 组接触在第 10 次孔容调整后继续求解。")
        if row.get('consecutive_rejections') and row.get('event')=='TRIAL':
            lines.append(f"本步已拒绝 {row['consecutive_rejections']} 次，正在缩步重试。")
        if row.get('installed_clock'):
            recorded=row.get('recorded_clock')
            if recorded==row['installed_clock']:
                lines+=['',f"{row['sample']} 当前进程使用时间规则 `{recorded}`。"]
            elif row.get('clock_module_match'):
                lines+=['',f"{row['sample']} 当前进程的时钟模块与已安装版本一致，"
                        "部分步进代码有更新，下一次启动时加载。"]
            elif recorded:
                lines+=['',f"{row['sample']} 当前进程仍使用旧版时间规则。"
                         f"下次启动时将加载 `{row['installed_clock']}`。"]
        if proof.get('parcel_contact'):
            pairs=row.get('verified_pairs',last.get('exchange_pairs'))
            pair_text=f"核对了 {pairs} 对流体交换，" if pairs is not None else ''
            lines+=['',f"{row['sample']} 末次接受使用 `{proof['parcel_contact']}`，"
                    f"{pair_text}"
                    f"最近 8 次判定中有 {row.get('recent_refinement_failures',0)} 次细分未通过。"]
        recovery=row.get('last_checked_recovery')
        if recovery:
            lines.append(f"缩步并复核通过共 {row['checked_recoveries']} 次。最近一次从第 "
                         f"{days(recovery['parent_s'])} 天重新试算，目标由第 {days(recovery['rejected_s'])} 天"
                         f"缩短至第 {days(recovery['accepted_s'])} 天，最终采用 {recovery['nodes']} 份。")
    lines+=['',*['- '+message for message in data['flags']],'','[逐样明细](latest.json)','']
    return '\n'.join(lines).encode()


def _fresh_sample(previous,*,quick=False):
    """Reload solver and monitor code in an isolated process, never a queue action.

    The command and working directory come only from this checkout. Keep job
    data on stdin and preserve insertion order for the queue comparison.
    """
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP')}
    command=[str(FRREACT_HOME/'bin/frreact'),'python','-B','-P','-m','frreact_desktop.tools.rm_ht_monitor']
    child=subprocess.run(command+(['--watchdog'] if quick else []),
                         input=json.dumps(previous,allow_nan=False).encode(),
                         stdout=subprocess.PIPE,cwd=FRREACT_HOME,env=env,check=True,timeout=1800)
    response=json.loads(child.stdout)
    return response['data'],response['report'].encode()


def _remember(latest,previous):
    """Persist transitions before escalating. Preserve catalog order across restarts."""
    def status(sample):
        return [(key,j.get('status')) for key,j in sample.get('jobs',{}).items()]
    if (status(latest)!=status(previous) or latest['flags']!=previous.get('flags') or
            latest['finished']!=previous.get('finished')):
        fields=('sample','status','committed_s','trial_s','checkpoint','idle_s','trial_progress',
                'consecutive_rejections','recent_rejections','speed_ratios','call_rate_ratios',
                'last_days_per_hour','last_calls_per_s','slow_reason','diagnosis','flags')
        event={k:v for k,v in latest.items() if k!='jobs'}
        event['jobs']={key:{k:j[k] for k in fields if k in j} for key,j in latest['jobs'].items()}
        OUTPUT.mkdir(parents=True,exist_ok=True)
        with (OUTPUT/'watchdog-events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(event,allow_nan=False,ensure_ascii=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
    store(OUTPUT/'watchdog.json',json.dumps(latest,allow_nan=False,ensure_ascii=False).encode())


def monitor(summary,hourly):
    previous={}
    quick=False
    full_due=0
    if hourly:
        try:
            snapshot=load(OUTPUT/'watchdog.json')
            if isinstance(snapshot,dict) and isinstance(snapshot.get('jobs'),dict):
                previous=snapshot
        except (OSError,ValueError):
            pass
    while True:
        try:
            if hourly:
                if quick and time.monotonic()>=full_due:
                    quick=False
                latest,rendered=_fresh_sample(previous,quick=True) if quick else _fresh_sample(previous)
                if quick and latest['finished']:
                    # Publish completion only after verifying all endpoint contents.
                    quick=False
                    continue
                _remember(latest,previous)
                new_issues=set(latest.get('issues',()))-set(previous.get('issues',()))
                if quick and new_issues:
                    previous=latest
                    quick=False
                    continue
            else:
                latest=inspect(summary,previous)
                rendered=report(latest)
            if not quick:
                store(OUTPUT/'latest.json',encode(latest))
                store(OUTPUT/'status.md',rendered)
                full_due=time.monotonic()+3600
            if latest['flags']!=previous.get('flags') or latest['finished'] or (not quick and latest.get('issues')):
                print(rendered.decode(),flush=True)
            previous=latest
            if not hourly or latest['finished']:
                return
            quick=bool(latest.get('issues')) or any(j.get('status') in ('RUNNING','QUEUED','PAUSED','FAILED')
                                                    for j in latest['jobs'].values())
        except (OSError,ValueError,KeyError,RuntimeError,sqlite3.Error,subprocess.SubprocessError) as exc:
            if not hourly:
                raise
            print('RM_HT monitor error',str(exc)[:300],flush=True)
            full_due=0
            quick=True
        time.sleep(30 if quick else 3600)


if __name__=='__main__':
    from .rm_ht import step_summary
    data=inspect(step_summary,json.load(sys.stdin),quick='--watchdog' in sys.argv)
    json.dump(dict(data=data,report=report(data).decode()),sys.stdout,allow_nan=False)

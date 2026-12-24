"""Sample the single-slot queue and its committed manifests at one consistent cutoff."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from time import sleep

from .petsc_study import ROOT, optional_bytes

STUDY = ROOT/'var/optional/registered'
QUEUE = ROOT/'var/run/verification-geohistory/queue.json'
FORMAL_SAMPLES = 5
LABELS={'CANCELLED':'已撤销','WAIT_INPUT':'等待输入','QUEUED':'未开始排队','RUNNING':'运行中','RESUMABLE':'已开始待接续',
        'FAILED':'故障暂停','PAUSED':'用户或维护暂停','COMPLETED':'已完成','SUPERSEDED':'被新目标替代'}
CT_STATES={
    '等待提交':('QUEUED','等待提交'),'等待准备服务':('QUEUED','等待准备服务'),
    '等待计算槽':('QUEUED','等待计算槽'),'维护暂停':('PAUSED','维护暂停'),
    'A0 构建中':('RUNNING','A0 构建中'),'A0 独立冷读回':('RUNNING','A0 独立冷读回'),
    'A0 已验':('QUEUED','A0 已验，等待运行'),'正式运行':('RUNNING','正式运行'),
    '阶段冷读回':('RUNNING','阶段冷读回'),'阶段已发布':('RUNNING','阶段已发布'),
    '全历史完成':('COMPLETED','全历史完成'),'故障暂停':('FAILED','故障暂停'),
    '提交失败':('FAILED','提交失败'),'服务中断':('RESUMABLE','服务中断'),
    '已请求暂停':('RUNNING','已请求暂停'),
}


def registered_order(q, entries):
    """The supervisor consumes an append-only prefix between complete histories."""
    assigned=q.get('geology_order',[])
    order=[e['task']['id'] for e in entries]
    if (len(order)>5 or len(set(order))!=len(order) or order[:len(assigned)]!=assigned
            or set(q['cases'])!=set(q['order']+assigned)):
        raise ValueError('Unexpected registration order or queue membership')
    for item in entries:
        task=item['task']
        key=task['id']
        if (not re.fullmatch('geo-[0-9a-f]{16}',key) or task['kind']!='geohistory'
                or item.get('record',{}).get('synthetic') or item['a0'].get('synthetic')
                or item['study_sha256']!=q['contract_sha256']):
            raise ValueError('Invalid geological registration')
        if key in assigned:
            digest=sha256(json.dumps(item,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()
            case=q['cases'][key]
            if case['registration_sha256']!=digest or case['target_s']!=task['target_s']:
                raise ValueError('Geological source identity differs from registered task')
    return order


def preparation_rows(samples, histories, read, records):
    """Label vacant UI rows only. A comparison input cannot become a queue entry."""
    slots = [dict(row) for row in samples[len(histories):]]
    vacant = iter(i for i,row in enumerate(slots)
                  if row['state']=='WAIT_INPUT' and row['id'].startswith('待登记样品'))
    used = {job['sample'] for job in histories} | {row['id'] for row in slots}
    base = STUDY/'specimens'
    try:
        items = read(base/'preparations.json') or []
        if not isinstance(items,list):
            return slots
        for item in items:
            if not isinstance(item,dict):
                continue
            sample,reason = item.get('sample'),item.get('reason')
            if (not isinstance(sample,str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}',sample)
                    or sample in used or not isinstance(reason,str) or not reason.strip()):
                continue
            proof = read(base/sample/'material-check.json')
            if not isinstance(proof,dict) or proof.get('sample')!=sample:
                continue
            if not re.fullmatch('[a-f0-9]{64}',str(item.get('verification_sha256',''))):
                continue
            if item['verification_sha256']!=sha256(records[base/sample/'material-check.json']).hexdigest():
                continue
            pos=next(vacant,None)
            if pos is None:
                break
            slots[pos]=dict(id=sample,state='WAIT_INPUT',reason=reason,
                            preparation_sha256=item['verification_sha256'])
            used.add(sample)
    except (OSError,ValueError,TypeError):
        # Optional display information must never prevent reporting running jobs.
        pass
    return slots


def queued_rows(read):
    """Join only designated CT histories by immutable request, task and input identity."""
    from .native_status import read_status, workers, digest
    definition=read(STUDY/'queued-samples.json') or {}
    rows=[]
    seen={}
    for item in definition.get('samples',[]):
        key=item['input_sha256']
        root=ROOT/'var/requests/native-ct'/key
        file=root/'status.json'
        if (not re.fullmatch('[0-9a-f]{64}',key) or item['task_id']!='ct-'+key
                or ROOT/item['status_file']!=file or item['route']!='native-ct'
                or not re.fullmatch('run_[0-9a-z]+',item['request_id'])):
            raise ValueError('Invalid native CT registration')
        if key in seen:
            if seen[key]!=item:
                raise ValueError('Conflicting CT registration '+key)
            continue
        seen[key]=item
        stages=item['stages']
        work=root/'run'
        head=work/'checkpoints/HEAD.json'
        row=dict(id=item['id'],sample=item['id'],kind='ct-experiment',order=item.get('order'),
            target_s=item['target_s'],recovery=str(head) if head.is_file() else '',
            task=item['task_id'],request_id=item['request_id'],stages=stages,backend='PETSc',
            input_sha256=key,model_revision_id=item['model_revision_id'],
            revision=item.get('revision',''),project_id=item['project_id'],sample_name=item.get('sample_name'),
            roi_id=item['roi_id'],route=item['route'],service=item.get('service'),database_sha256=item['database_sha256'],
            mpi_ranks=item['mpi_ranks'],flow_m3_s=item.get('flow_m3_s'),area_m2=item.get('area_m2'),
            darcy_m_s=item.get('darcy_m_s'),queue_position=item.get('queue_position'),
            verification_link=item.get('verification_link'),observations=item.get('observations',''))
        rows.append(row)
        try:
            request=read(ROOT/'var/requests'/(item['request_id']+'.json'))
            binding=read(root/'binding.json')
            blob=(root/(key+'.json')).read_bytes()
            saved=json.loads(blob)
            if (digest(blob)!=key or binding['input_sha256']!=request['input']['sha256'] or
                    binding['input_sha256']!=key or binding['task_id']!=row['task'] or
                    item['request_id']!=request['run_id'] or item['sample_id']!=binding['sample_id'] or
                    saved['sample_id']!=binding['sample_id'] or item['roi_id']!=saved['model']['ct_source']['roi_id'] or
                    saved['database_sha256']!=row['database_sha256'] or
                    any(binding[k]!=saved[k] or binding[k]!=request[k] for k in
                        ('project_id','model_revision_id','resources','identity')) or
                    any(binding[k]!=item[k] for k in ('project_id','model_revision_id')) or
                    request['resources']['mpi_ranks']!=row['mpi_ranks'] or
                    request['stages']!=saved['model']['stages'] or stages!=[
                        dict(fluid=v['fluid'],duration_s=v['duration_s']) for v in request['stages']] or
                    sum(v['duration_s'] for v in stages)!=row['target_s']):
                raise ValueError('CT 请求、修订、ROI、数据库或冻结输入不符')
            row['component_groups']=binding['resources']['component_groups']
            # Record mutable inputs for the snapshot's optimistic concurrency check.
            for path in (file,head,work/'adaptive-plan.json',work/'progress.json'):
                read(path)
            status=read_status(root)
            job=status.get('job',{})
            state,execution=CT_STATES[status['state']]
            accepted=job.get('accepted_clock_s',0.)
            if state=='QUEUED' and accepted:
                state='RESUMABLE'
            a0=read(root/'initial/a0.json')
            if a0:
                cold=root/'initial/independent-readback.json'
                if (a0['input_file_sha256']!=key or a0['database_sha256']!=row['database_sha256']
                        or digest(cold.read_bytes())!=a0['cold_sha256']
                        or json.loads(cold.read_bytes())['checkpoint']!=a0['checkpoint']):
                    raise ValueError('A0 与独立冷读回不符')
            elif accepted:
                raise ValueError('已有接受记录，A0 凭据缺失')
            def fluid(index):
                return stages[index-1]['fluid'] if index else None
            service=job.get('service_active',False)
            observed=workers(root) if service else []
            stage=job.get('attempted_stage') or job.get('accepted_stage') or 1
            row.update(state=state,label=execution,execution=execution,accepted_clock_s=accepted,
                attempted_end_s=job.get('attempted_end_s'),stage=stage,fluid=fluid(stage),
                accepted_fluid=job.get('accepted_fluid'),accepted_stage=job.get('accepted_stage'),
                attempted_stage=job.get('attempted_stage'),attempted_fluid=fluid(job.get('attempted_stage')),
                next_stage=job.get('next_stage'),next_fluid=fluid(job.get('next_stage')),
                service_active=service,active_ranks=len(observed) if observed else None,
                worker_pids=[pid for pid,_,_ in observed],worker_stages=sorted({i for _,_,i in observed}),
                recovery_head=job.get('recovery_head'),recovery_previous=job.get('recovery_previous'),
                endpoints=[dict(m,cold_verified=True) for m in job.get('endpoints',[])],
                reason=status.get('error',''),a0_verified=bool(a0),a0_checkpoint=a0 and a0['checkpoint'],
                a0=str(root/'initial/a0.json') if a0 else 'pending')
        except (OSError,ValueError,KeyError,TypeError,IndexError,AttributeError) as exc:
            # Keep identity visible, never silently fall back to the last boundary or to A0.
            row.update(state='FAILED',label='凭据待核',execution='凭据待核',reason=str(exc),
                accepted_clock_s=0,attempted_end_s=None,fluid='—',stage=None,recovery_head=None,
                recovery_previous=None,endpoints=[],a0_verified=False,a0='pending',unverified=True)
    return rows


def snapshot():
    if not QUEUE.is_file():
        return None
    for _ in range(8):
        records={}
        def read(path):
            raw=records[path]=optional_bytes(path)
            return None if raw is None else json.loads(raw)
        q=read(QUEUE)
        definition=read(STUDY/'study.json')
        if sha256(records[STUDY/'study.json']).hexdigest()!=q['contract_sha256']:
            raise ValueError('Study definition fingerprint differs')
        cutoff=datetime.now().astimezone().isoformat()
        jobs=[]
        try:
            entries=read(STUDY/'registrations.json') or []
            history_order=registered_order(q,entries)
            registrations={e['task']['id']:e for e in entries}
            pause=QUEUE.parent/'pause-after-commit'
            records[pause]=optional_bytes(pause)
            paused=records[pause] is not None
            for order,key in enumerate(q['order']+history_order,1):
                reg=registrations.get(key)
                task=reg['task']|dict(order=order) if reg else definition['tasks'][key]
                folder=STUDY/'runs'/key
                pending=key not in q['cases']
                if pending:
                    # Never borrow state from an unrelated directory before dispatch.
                    entry=dict(state='QUEUED',reason='已登记，等待调度器接收')
                    heads,trial,session=[],{},{}
                else:
                    entry=q['cases'][key]
                    heads=read(folder/'checkpoints/HEAD.json') or []
                    trial=read(folder/'progress.json') or {}
                    session=read(folder/'current-session.json') or {}
                a0=reg['a0'] if reg else definition['a0']
                ref=heads[0] if heads else dict(id=a0['checkpoint'],sha256=a0['checkpoint_sha256'])
                store=folder/'checkpoints' if heads else ROOT/a0['package']/'states'
                manifest=store/ref['id']/'manifest.json'
                point=read(manifest)
                if not point:
                    raise FileNotFoundError(str(manifest))
                if point['id']!=ref['id'] or sha256(records[manifest]).hexdigest()!=ref['sha256']:
                    raise ValueError(f'Unexpected recovery identity for {key}')
                clock=point['clock_s']
                if not heads and clock!=0:
                    raise ValueError(f'Unexpected initial clock for {key}')
                active=q['active']==key and entry['state']=='RUNNING'
                attempted=trial.get('attempted_end_s') if (active and session.get('command')=='advance' and
                    trial.get('state')=='attempting' and trial.get('accepted_clock_s')==clock) else None
                stage=0
                end=0
                markers=[]
                for i,s in enumerate(task['stages'],1):
                    end+=s['duration_s']
                    if not stage and (attempted or clock)<=end:
                        stage=i
                    note=folder/'milestones'/f'stage-{i}.json'
                    if end>clock:
                        continue
                    marker=read(note)
                    publication=read(note.with_name(f'stage-{i}-published.json')) if reg else None
                    if marker and marker['elapsed_s']==end and (not reg or (publication and publication['marker']==marker)):
                        cold_path=note.with_name(f'stage-{i}-reopened-native.json')
                        cold=read(cold_path) or {}
                        markers.append(dict(**marker,path=str(note),cold_verified=(
                            cold.get('checkpoint')==marker['checkpoint'] and cold.get('clock_s')==end
                            and (not reg or publication.get('cold_sha256')==sha256(records[cold_path]).hexdigest())
                            and cold.get('identical_rank_files')==60 and cold.get('communicator_size')==task['mpi_ranks'])))
                state=entry['state']
                if state=='QUEUED' and clock:
                    state='RESUMABLE'
                action='独立冷读回' if active and session.get('command')=='verify' else (
                    '端点核对' if active and clock==task['target_s'] else LABELS[state])
                reason=entry.get('reason','')
                if state=='QUEUED' and (paused or q.get('shared_fault')):
                    reason='等待解除暂停' if paused else f"等待故障判定 · {q['shared_fault']}"
                jobs.append(dict(**task,state=state,label=LABELS[state],execution=action,accepted_clock_s=clock,
                    attempted_end_s=attempted,stage=stage,fluid=task['stages'][stage-1]['fluid'],recovery_head=ref,
                    recovery_previous=heads[1] if len(heads)>1 else None,recovery=str(manifest),a0=a0['checkpoint'],
                    plan=str(folder/'adaptive-plan.json'),endpoints=markers,reason=reason,
                    pending_dispatch=pending,
                    database_sha256=a0['database_sha256'],loaded_backend=session.get('requested_backend') if active else None,
                    effective_backend=point['metadata'].get('checks',{}).get('adaptive',{}).get('effective_backend'),
                    active_ranks=session.get('mpi_ranks',0) if active else 0))
        except FileNotFoundError:
            sleep(.05)
            continue
        geo=read(STUDY/'geology.json') or {}
        samples=geo.get('samples',[dict(id=f'待登记样品 {i}',state='WAIT_INPUT',reason='待研究者确认样品、流体和观测节点') for i in range(1,FORMAL_SAMPLES+1)])
        histories=[j for j in jobs if j['kind']=='geohistory']
        queued=queued_rows(read)
        formal=histories+queued
        # Formal samples: verified geohistory rows plus registered CT-route
        # rows; vacant UI slots only fill the remaining positions.
        pending=preparation_rows(samples,histories,read,records)
        samples=histories+pending[:max(0,FORMAL_SAMPLES-len(formal))]
        if any(optional_bytes(p)!=raw for p,raw in records.items()):
            sleep(.05)
            continue
        windows=[j for j in jobs if j['kind']=='benchmark']
        jobs_by_id={j['id']:j for j in jobs}
        current=jobs_by_id.get(q['active'])
        next_id=None
        if not q.get('shared_fault') and not paused:
            for j in jobs:
                predecessor=q['cases'].get(j['id'],{}).get('depends_on')
                if predecessor and q['cases'][predecessor]['state']!='COMPLETED':
                    continue
                if j['state'] in ('QUEUED','RESUMABLE') and j['id']!=q['active']:
                    next_id=j['id']
                    break
        active=bool(current and current['state']=='RUNNING')
        ct_active=any(r['state']=='RUNNING' for r in queued)
        ct_queued=any(r['state'] in ('QUEUED','RESUMABLE') for r in queued)
        states={r['state'] for r in jobs} | {r['state'] for r in queued}
        overall=('RUNNING' if active or ct_active else 'FAILED' if q.get('shared_fault') or 'FAILED' in states else
                 'PAUSED' if paused or 'PAUSED' in states else 'QUEUED' if next_id or ct_queued else
                 'WAIT_INPUT' if any(s['state']=='WAIT_INPUT' for s in samples) else
                 'COMPLETED' if (states=={'COMPLETED'} and len(formal)==FORMAL_SAMPLES
                                 and not any(s['state']=='WAIT_INPUT' for s in samples)) else 'IDLE')
        ct_jobs={r['task']:r for r in queued}
        ct_running=[k for k,r in ct_jobs.items() if r['state']=='RUNNING']
        queues=dict(completion=dict(active=q['active'],running_tasks=int(active),order=list(jobs_by_id),
                    configured_ranks=current['mpi_ranks'] if active else 0,next=next_id),
                    native_ct=dict(active=ct_running[0] if ct_running else None,order=list(ct_jobs),
                    running_tasks=len(ct_running),configured_ranks=sum(ct_jobs[k]['mpi_ranks'] for k in ct_running)))
        if not paused and not q.get('shared_fault') and not next_id:
            next_id=next((k for k,r in ct_jobs.items() if r['state'] in ('QUEUED','RESUMABLE')),None)
        return dict(state=overall,schema='frreact.active-jobs/2',campaign_role='verification_geohistory',updated_at=cutoff,
            active=q['active'] if active else queues['native_ct']['active'],queues=queues,
            jobs=windows,queue=jobs_by_id|ct_jobs,queue_path=str(QUEUE),order=list(jobs_by_id)+list(ct_jobs),policy=q['policy'],contract_sha256=q['contract_sha256'],
            configured_ranks=sum(v['configured_ranks'] for v in queues.values()),
            running_tasks=sum(v['running_tasks'] for v in queues.values()),next=next_id,
            pending_dispatch=history_order[len(q.get('geology_order',[])):],pause_requested=paused,
            shared_fault=q.get('shared_fault'),counts=dict(Counter(j['state'] for j in windows)),
            verified_stage_count=sum(e['cold_verified'] for j in windows for e in j['endpoints']),
            geological_stage_count=sum(e['cold_verified'] for j in formal for e in j['endpoints']),
            geology=samples,queued_ct=queued,formal_sample_count=FORMAL_SAMPLES)
    raise RuntimeError('Queue or checkpoint changed while sampling')

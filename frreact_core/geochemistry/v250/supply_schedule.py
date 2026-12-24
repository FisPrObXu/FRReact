"""Advance staged supply from the coupled solver's committed native checkpoints."""
import json
import math
import fcntl
import os
import subprocess
import time
from time import perf_counter
from functools import lru_cache
from pathlib import Path

from geochemistry.v200.aqueous_preparation import raw_state
from project_results import resource_trash
from project_results.store import _path_lock, sha256_file
from project_results.workflow import local_file
from . import supply_recovery as recovery
from . import g1_fields, g1_progress, implicit_transport, supply_time
from . import g1_events as events, g1_source_receipt as recipes, project_pipeline

SCENARIO = 'v250_continuous_supply'
TEMPLATE = 'v250_continuous_supply_template'
COMMON = {'grid','a0_mode','rock_sr_ug_g','restart_run','stages','numerical_policy','checkpoint_mode'}
STAGE = {'fluid','temperature_C','duration_s','boundary','feedback','transport_steps',
         'checkpoint_every'}
BOUNDARY = {'inlet','outlet','mode','value'}


def stage_step(stage):
    if 'step_s' in stage:
        return float(stage['step_s'])
    return stage['duration_s'] / stage['updates']


def settings_at(config, stage, duration, count, parent, *, intervals=None):
    fluid = stage['fluid']
    cfg = {k:v for k,v in config.items() if k in ('grid','a0_mode','rock_sr_ug_g','numerical_policy','checkpoint_mode')}
    cfg.update(event=fluid+'_supply' if fluid!='sealed_hold' else fluid,
               splits=count, transport_steps=stage['transport_steps'], duration_s=duration, inlet_labels=True)
    if intervals is not None:
        cfg['step_durations_s']=intervals
    if parent:
        cfg.update(restart_run=parent,continue_from_checkpoint=True)
    mode=stage['boundary']['mode']
    if mode=='pressure':
        cfg.update(target_dp_Pa=stage['boundary']['value'],hydraulic_feedback='coarse-fixed-pressure')
    elif mode=='discharge':
        if 'value' in stage['boundary']:
            cfg['target_q_m3_s']=stage['boundary']['value']
        if stage['feedback']=='dynamic':
            cfg['hydraulic_feedback']='coarse-fixed-discharge'
    return cfg


def preview(db, project, config, **env):
    if not isinstance(config,dict) or set(config)-COMMON:
        raise ValueError('无法识别的连续供液配置')
    config=dict(config)
    config.setdefault('numerical_policy',events.charge_policy.VERSION)
    config.setdefault('checkpoint_mode',events.g1_checkpoint.MODE)
    stages=config.get('stages')
    if not isinstance(stages,list) or not 1<=len(stages)<=128:
        raise ValueError('计划需要 1–128 个阶段')
    faces=events.catalogue(project)['supply_boundary']
    if not faces:
        raise ValueError('本项目尚无已登记的原生供液网格')
    feeds={}
    for stage in stages:
        if not isinstance(stage,dict) or set(stage)-{'result_every'} not in (STAGE|{'updates'}, STAGE|{'step_s'}):
            raise ValueError('阶段表字段不完整')
        fluid=stage['fluid']
        sealed=fluid=='sealed_hold'
        boundary=stage['boundary']
        if not isinstance(boundary,dict) or set(boundary)-BOUNDARY or any(boundary.get(k)!=faces[k] for k in ('inlet','outlet')):
            raise ValueError(f"阶段入口和出口须与已登记的水力网格 {faces['inlet']} → {faces['outlet']} 一致")
        mode=boundary.get('mode')
        if sealed:
            if mode!='closed' or 'value' in boundary or stage['feedback']!='frozen' or stage['temperature_C']!='inherited':
                raise ValueError('封闭段要求零流量、继承温度')
        else:
            if fluid not in recipes.FEED_EVENTS.values():
                raise ValueError('请选择已登记的供液端元')
            path=local_file(events.CASE/'observed_feed_02',recipes.FEED_FILES[fluid])
            if stage['temperature_C']!=raw_state(path.read_text())['temp']:
                raise ValueError(f'{fluid} 温度须与冻结配方一致')
            feeds[fluid]=sha256_file(path)
            if (mode not in ('pressure','discharge') or stage['feedback'] not in ('dynamic','frozen')
                    or (mode=='pressure' and ('value' not in boundary or stage['feedback']!='dynamic'))):
                raise ValueError('开放段须选择固定流量或固定压差反馈')
            if 'value' in boundary:
                events.positive(boundary['value'],'边界值')
        events.positive(stage['duration_s'],'阶段历时')
        if 'step_s' in stage:
            events.positive(stage['step_s'],'目标耦合步长')
        else:
            events.checked_int(stage['updates'],'物性更新数',range(1,100001))
        events.checked_int(stage['checkpoint_every'],'每批原生更新数',range(1,65))
        if 'result_every' in stage:
            events.checked_int(stage['result_every'],'完整三维结果发布频率',range(100001))
        implicit_transport.normalize(stage['transport_steps'])
    s=stages[0]
    first,_=events.preview(db,project,settings_at(config,s,min(s['duration_s'],stage_step(s)),1,
                                                config.get('restart_run')),**env)
    plan=dict(project=project,config=config,feeds=feeds,first_event_identity=first['submission_identity'],
              planned_duration_s=math.fsum(s['duration_s'] for s in stages))
    return plan|{'identity':project_pipeline.identity(plan)}


def save(db,project,config,name,**env):
    plan=preview(db,project,config,**env)
    config=plan['config']
    if not isinstance(name,str) or not 0<len(name.strip())<=120:
        raise ValueError('请输入计划名称')
    with _path_lock(db.results_root(project)/'supply_registration'):
        for saved in db.list_runs(project,verify_dependencies=False):
            if (saved['scenario_id']==TEMPLATE and saved['status']=='COMPLETED' and
                    saved['title']==name.strip() and saved['parameters']['schedule']==config):
                return saved['run_id']
        row=db.create_run(project,scenario_id=TEMPLATE,title=name.strip(),parameters={'schedule':config},status='CREATED')
        db.update_run(project,row['run_id'],status='COMPLETED')
        return row['run_id']


def queue(db,project,config,identity,**env):
    plan=preview(db,project,config,**env)
    config=plan.get('config',config)
    if plan['identity']!=identity:
        raise ValueError('供液计划或起点身份已改变')
    with _path_lock(db.results_root(project)/'supply_registration'):
        for row in db.list_runs(project,verify_dependencies=False):
            if row['scenario_id']==SCENARIO and row['parameters']['identity']==identity and row['status'] in ('QUEUED','RUNNING'):
                return row['run_id'],False
        row=db.create_run(project,scenario_id=SCENARIO,title='连续供液 · '+' → '.join(s['fluid'] for s in config['stages']),
                          parameters={'schedule':config,'identity':identity},status='CREATED')
        db.save_diagnostic(project,row['run_id'],'supply_plan.json',plan)
        db.update_run(project,row['run_id'],status='QUEUED',stage_index=0,stage_elapsed_s=0.,accepted_s=0.,
                      last_checkpoint=config.get('restart_run'),active_child=None,windows=[])
        return row['run_id'],True


@lru_cache(maxsize=512)
def completed_window(path, signature):
    """Sum applied advective volumes and work in one finalized native window."""
    rows=[r for r in events.read_json(path)['stages'] if r['state']=='ACCEPTED']
    return (len(rows),sum('hydraulic_feedback' in r['boundary_transport'] for r in rows),
            math.fsum(r['boundary_transport'].get('inward_volume_m3_s',0.)*r['geologic_clock']['interval_s'] for r in rows),
            math.fsum(r['boundary_transport'].get('outward_volume_m3_s',0.)*r['geologic_clock']['interval_s'] for r in rows))


def plan_totals(db,project,row):
    stored=row.get('completed_budget')
    if stored and stored['windows']==len(row['windows']) and stored['checkpoint']==row['last_checkpoint']:
        return stored['totals']
    totals=[0,0,0.,0.]
    for window in row.get('windows',[]):
        native=db.run_dir(project,window['run'])/'fields/g1_native/result.json'
        stat=native.stat()
        values=completed_window(native,(stat.st_size,stat.st_mtime_ns))
        totals=[a+b for a,b in zip(totals,values,strict=True)]
    return totals


def checkpoint_budget(db,project,row):
    totals=plan_totals(db,project,row)
    budget=dict(updates=totals[0],hydraulic_solves=totals[1],plan_advective_in_m3=totals[2],
                plan_advective_out_m3=totals[3])
    parent=row.get('last_checkpoint')
    if parent:
        fields=db.run_dir(project,parent)/'fields'
        native=fields/'g1_native/result.json'
        if db.read_manifest(project,parent).get('scientific_validation')==events.g1_checkpoint.ACCEPTED:
            last=events.g1_checkpoint.stages(events.read_json(native))[-1]
            account=last['budget']
        elif (fields/'g1_audit/audit.json').is_file():
            account=events.read_json(fields/'g1_audit/audit.json')
            last=account['verified_stages'][-1]
        else:
            return budget
        budget.update(clock_s=last.get('end_s'),pore_m3=last.get('pore_volume_m3'),
                          liquid_m3=last.get('liquid_volume_m3'),nominal_pv=last.get('cumulative_nominal_inlet_PV'),
                          actual_wr=last.get('cumulative_actual_inlet_solvent_to_initial_dry_rock_kg_per_kg'),
                          inlet_kg=account.get('cumulative_inlet_kg'),outlet_kg=account.get('cumulative_outlet_kg'))
    return budget


def worker_running(folder):
    # The scheduler holds this lock for its lifetime, including queued MPI windows.
    path=folder/'supply_worker.lock'
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream,fcntl.LOCK_UN)
    return False


def native_process_running(native):
    target=os.fsencode(native)
    for cmdline in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=cmdline.read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
        if target in args:
            return True
    return False


def status(db,project,job):
    row=db.read_manifest(project,job)
    if row['scenario_id']!=SCENARIO:
        raise ValueError('选择连续供液计划')
    result={k:row.get(k) for k in ('status','stage_index','stage_elapsed_s','accepted_s','active_child',
                                     'last_checkpoint','error','windows','charge_replay','recovery_history','stop_reason','no_progress_requeues',
                                     'last_spatial_export','spatial_export_error')}
    if result['status']=='RUNNING' and not worker_running(db.run_dir(project,job)):
        result.update(status='INTERRUPTED',error='调度进程已停止；可从已登记的原生检查点恢复。')
    result['charge_mode']='strict' if row.get('charge_replay') or row.get('retry_charge_budget') else 'regular'
    active=row.get('active_child')
    summary=g1_progress.read(db.run_dir(project,active)/'fields/g1_native') if active else None
    result.update(g1_progress.supply(db.results_root(project),row,summary))
    result['config']=row['parameters']['schedule']
    result['checkpoint_mode']=result['config'].get('checkpoint_mode','historical_external_audit')
    result['submitted_charge_policy_version']=result['config'].get('numerical_policy')
    result['schedule_identity']=row['parameters']['identity']
    result['budget']=checkpoint_budget(db,project,row)
    result['effective_controls']=None
    result['last_accepted_step']=None
    reference=row.get('active_child') or row.get('last_checkpoint')
    if reference:
        child_dir=db.run_dir(project,reference)
        child=db.read_manifest(project,reference)
        external=events.g1_archive.anchor(events.archive_case(child),child)
        native=child_dir/'fields/g1_native'
        if external:
            native=external[0]
        cfg_path=native/'configuration.json'
        if cfg_path.is_file():
            registered=next((v['sha256'] for v in child['artifacts'] if v['path']=='fields/g1_native/configuration.json'),None)
            digest=sha256_file(cfg_path)
            if registered and digest!=registered:
                raise ValueError('Frozen control configuration identity changed')
            frozen=events.read_json(cfg_path)
            core=recipes.entrypoint_dir(events.ROOT)
            fingerprints=frozen.get('source_snapshot_sha256') or {}
            version=(None if external and not fingerprints else
                     recipes.record_format(frozen,sha256_file(core/recipes.AUDITOR),sha256_file(core/recipes.DRIVER)))
            fields=('numerical_policy','native_controls','element_balance_policy','checkpoint_mode','pressure_range_Pa',
                    'pressure_storage','liquid_eos','implicit_substeps','charge_A0','current_charge_mode',
                    'open_charge_budget','sealed_charge_budget','event_splits','interval_duration_s','event_intervals',
                    'step_durations_s',
                    'temperature_control','diffusion_m2_s','dispersivity_m','hydraulic_feedback','imposed_advection',
                    'inlet_sources','rock_sr_tracer','MPI_ranks')
            loaded={k:frozen[k] for k in fields if k in frozen}
            actual_mode=frozen.get('current_charge_mode') or ('strict' if
                frozen.get('open_charge_budget') or frozen.get('sealed_charge_budget') else 'regular')
            loaded.update(source='registered_external_configuration' if external else 'native_configuration',source_run=reference,configuration_sha256=digest,
                          native_record_format=version,charge_policy=frozen.get('numerical_policy'),
                          native_mode=actual_mode,producer_sha256={k:fingerprints[k] for k in
                          (recipes.DRIVER,recipes.AUDITOR) if k in fingerprints})
            result['effective_controls']=loaded
        elif row.get('active_child'):
            submitted=events.read_json(child_dir/'diagnostics/g1_event_plan.json')
            result['submitted_controls']={k:submitted[k] for k in ('submission_identity','native_controls',
                                                  'numerical_policy','settings') if k in submitted}
    view_id=row.get('active_child') or row.get('last_checkpoint')
    for run in dict.fromkeys((view_id,row.get('last_checkpoint'))):
        if not run:
            continue
        if run==active and summary:
            if accepted:=summary.get('last_clock'):
                result['last_accepted_step']=accepted|dict(run=run)
                break
            continue
        saved=db.run_dir(project,run)/'fields/g1_native/result.json'
        if not saved.is_file():
            continue
        stages=events.read_json(saved)['stages']
        if accepted:=next((s.get('geologic_clock') for s in reversed(stages)
                          if s['state']=='ACCEPTED' and s.get('geologic_clock')),None):
            result['last_accepted_step']=accepted|dict(run=run)
            break
    result['event']=events.status(db,project,view_id,summary=summary) if view_id else None
    return result


def amend_future(db,project,job,future,expected_identity,**env):
    folder=db.run_dir(project,job)
    if db.read_manifest(project,job)['status']!='PAUSED':
        raise ValueError('Only a paused plan can be edited')
    with _path_lock(folder/'supply_worker',wait_for_slot=True):
        row=db.read_manifest(project,job)
        if (row['scenario_id']!=SCENARIO or row['status']!='PAUSED' or row.get('active_child')
                or row.get('charge_replay') or row.get('pending_failure') or row.get('retry_step_s')):
            raise ValueError('Only an independently paused plan at a completed window can be edited')
        params=row['parameters']
        if params['identity']!=expected_identity:
            raise ValueError('The paused plan revision has changed')
        old=params['schedule']
        past=old['stages'][:row['stage_index']]
        if row['stage_elapsed_s']:
            updates=0
            for window in row['windows']:
                if window['stage']==row['stage_index']:
                    native=db.run_dir(project,window['run'])/'fields/g1_native/result.json'
                    updates+=sum(s['state']=='ACCEPTED' for s in events.read_json(native)['stages'])
            executed={k:v for k,v in old['stages'][row['stage_index']].items() if k!='step_s'}
            past=past+[executed|dict(duration_s=row['stage_elapsed_s'],updates=updates)]
        if not isinstance(future,list) or not future or len(past)+len(future)>128:
            raise ValueError('Supply plan needs 1–128 stages, including accepted stages')
        options={k:v for k,v in old.items() if k not in ('restart_run','stages')}
        if 'numerical_policy' not in options:
            raise ValueError('Create a versioned continuation from this historical checkpoint')
        checked=preview(db,project,options|dict(restart_run=row['last_checkpoint'],stages=future),**env)
        config=old|{'stages':past+future}
        revision=project_pipeline.identity(dict(previous=expected_identity,parent=row['last_checkpoint'],
                                                future=checked['identity']))
        name='supply_revision_'+revision+'.json'
        db.save_diagnostic(project,job,name,dict(previous_identity=expected_identity,
             accepted_s=row['accepted_s'],last_checkpoint=row['last_checkpoint'],future=checked))
        db.update_run(project,job,parameters=params|dict(schedule=config,identity=revision),
                      stage_index=len(past),stage_elapsed_s=0.,stage_accepted_updates=0,last_revision=name)
        return dict(run=job,status='PAUSED',identity=revision,last_checkpoint=row['last_checkpoint'])


def arm_charge_replay(db,project,job,row,source,settings,*,prior_submission=None,**env):
    plan,_=events.preview(db,project,settings,**env)
    key=recovery.window_key(plan)
    if prior_submission and (key!=recovery.window_key(prior_submission) or
                             plan['submission_identity']!=prior_submission['submission_identity']):
        raise recovery.RecoveryStop('REPLAY_RESULT_OR_PARENT_CHANGED',child=source)
    if row.get('charge_replay'):
        recovery.stop_replay(db,project,row['charge_replay']['key'],source)
    if settings.get('restart_run')!=row['last_checkpoint']:
        raise recovery.RecoveryStop('STRICT_PARENT_IDENTITY',window=key,child=source)
    strict=settings|{'open_charge_budget':True}
    strict_plan,_=events.preview(db,project,strict,**env)
    with resource_trash.guard(db):
        child=recovery.replay_child(db,project,key,source,recovery.attempt_key(strict_plan),
              lambda:events.queue(db,project,strict,strict_plan['submission_identity'],**env)[0])
        entry=dict(key=key,attempt=recovery.attempt_key(strict_plan),source=source,child=child,parent=row['last_checkpoint'],
                   policy=plan.get('numerical_policy'),status='reserved')
        history=[v for v in row.get('recovery_history',[]) if v['key']!=key]+[entry]
        db.update_run(project,job,active_child=child,charge_replay=entry,recovery_history=history,pending_failure=None,
                      charge_retry_source=source)


def spatial_milestones(cadence, previous_updates, accepted, phase_end):
    if cadence is None:
        return []
    return [s['stage'] for index,s in enumerate(accepted,1)
            if (cadence and (previous_updates+index)%cadence==0) or (phase_end and index==len(accepted))]


def publish_spatial_milestones(db,project,job,pending):
    """Publish selected view files after committing reactor states and the plan clock."""
    child=pending['run']
    folder=db.run_dir(project,child)
    native=folder/'fields/g1_native'
    records={r['stage']:r for r in events.read_json(native/'result.json')['stages'] if r['state']=='ACCEPTED'}
    config=events.read_json(native/'configuration.json')
    registered={r['path']:r for r in db.read_manifest(project,child)['artifacts']}
    published=[]
    for stage in pending['stages']:
        record=records[stage]
        state=record['framework_checkpoint']
        field=local_file(native,stage+'.npz')
        relative='exports/'+stage+'.vti'
        output=folder/relative
        if sha256_file(field)!=state['field_sha256']:
            raise ValueError('已保存的空间场与原生检查点不符')
        if relative not in registered:
            temporary=output.with_suffix('.vti.pending')
            try:
                g1_fields.export_stage(native,record,field,temporary,config)
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            artifact=db._describe_artifact(project,child,output,'field')
            artifact.update(field_source_sha256=state['field_sha256'],geologic_clock=record['geologic_clock'])
            db._commit_artifacts(project,child,[artifact],replace=False)
        elif sha256_file(output)!=registered[relative]['sha256']:
            raise ValueError('已发布的 VTI 与登记记录不符')
        published.append(dict(run=child,stage=stage,seconds=state['end_s'],artifact=relative))
    db.update_run(project,job,pending_spatial_exports=None,last_spatial_export=published[-1],spatial_export_error=None)


def execute(db,project,job,**env):
    folder=db.run_dir(project,job)
    with _path_lock(folder/'supply_worker',wait_for_slot=True):
        row=db.read_manifest(project,job)
        if row['scenario_id']!=SCENARIO or row['status']=='COMPLETED':
            return
        config=row['parameters']['schedule']
        if row.get('stop_reason'):
            raise ValueError(f"Stopped supply branch: {row['stop_reason']}")
        db.update_run(project,job,status='RUNNING',error=None,pause_requested=False)
        try:
            for index in range(row['stage_index'],len(config['stages'])):
                stage=config['stages'][index]
                goal=float(stage['duration_s'])
                base=stage_step(stage)
                while True:
                    row=db.read_manifest(project,job)
                    if spatial:=row.get('pending_spatial_exports'):
                        try:
                            publish_spatial_milestones(db,project,job,spatial)
                        except (OSError,ValueError,RuntimeError,KeyError) as error:
                            db.update_run(project,job,pending_spatial_exports=None,spatial_export_error=str(error))
                    if pending:=row.get('pending_failure'):
                        rejected=pending['record']
                        if pending['strict_key']:
                            strict=events.read_json(db.run_dir(project,pending['source'])/'diagnostics/g1_event_plan.json')
                            recovery.stop_replay(db,project,recovery.window_key(strict),pending['source'])
                        if rejected['state']=='REJECTED_CUMULATIVE_CHARGE':
                            settings=settings_at(config,stage,rejected['elapsed_s'],1,row['last_checkpoint'])
                            arm_charge_replay(db,project,job,row,pending['source'],settings,**env)
                        else:
                            smaller=recovery.shortened(rejected['elapsed_s'],base)
                            db.update_run(project,job,retry_step_s=smaller,pending_failure=None)
                        continue
                    have=row['stage_elapsed_s']
                    remaining=goal-have
                    if remaining<=max(1e-10,goal*1e-14):
                        break
                    child=row.get('active_child')
                    if row.get('pause_requested') and not child:
                        db.update_run(project,job,status='PAUSED',pause_requested=False)
                        return
                    if not child:
                        dt=min(base,row.get('retry_step_s') or base)
                        limit=stage['checkpoint_every'] if row['last_checkpoint'] else 1
                        intervals=supply_time.batch_intervals(remaining,dt,limit)
                        settings=settings_at(config,stage,math.fsum(intervals),len(intervals),
                                             row['last_checkpoint'],intervals=intervals)
                        started=perf_counter()
                        plan,_=events.preview(db,project,settings,**env)
                        preview_s=perf_counter()-started
                        with resource_trash.guard(db):
                            child,_=events.queue_validated(db,project,plan,plan['submission_identity'],preview_s=preview_s)
                            db.update_run(project,job,active_child=child)
                    child_row=db.read_manifest(project,child)
                    submitted=events.read_json(db.run_dir(project,child)/'diagnostics/g1_event_plan.json')
                    key=recovery.window_key(submitted)
                    if active:=row.get('charge_replay'):
                        attempt=recovery.attempt_key(submitted)
                        if (child!=active['child'] or active['key'] not in (key,recovery.legacy_window_key(submitted))
                                or attempt!=active.get('attempt',attempt)):
                            raise recovery.RecoveryStop('STRICT_PARENT_IDENTITY',child=child,window=key)
                        if active['key']!=key:
                            migrated=active|dict(key=key,attempt=attempt)
                            history=[migrated if v['key']==active['key'] else v for v in row.get('recovery_history',[])]
                            db.update_run(project,job,charge_replay=migrated,recovery_history=history)
                            row=db.read_manifest(project,job)
                    if child_row['status']=='RUNNING':
                        # This worker acquired the exclusive plan lock. A detached native
                        # child can still be flushing its last accepted update.
                        native=db.run_dir(project,child)/'fields/g1_native'
                        with _path_lock(db.root/'v250_native_compute',wait_for_slot=True):
                            while native_process_running(native):
                                time.sleep(2)
                            if db.read_manifest(project,child)['status']=='RUNNING':
                                db.update_run(project,child,status='INTERRUPTED',error='原调度进程中断')
                    if child_row['status']=='QUEUED':
                        try:
                            events.execute(db,project,child,**env)
                        except Exception:
                            if db.read_manifest(project,child)['status']!='FAILED':
                                raise
                    child_row=db.read_manifest(project,child)
                    native=db.run_dir(project,child)/'fields/g1_native'
                    result=events.read_json(native/'result.json') if (native/'result.json').is_file() else {}
                    if child_row['status'] in ('FAILED','INTERRUPTED'):
                        steps=result.get('stages',[])
                        accepted=any(s['state']=='ACCEPTED' for s in steps)
                        if accepted:
                            try:
                                events.recover_prefix(db,project,child,**env)
                            except events.ChargeRejected:
                                arm_charge_replay(db,project,job,row,child,submitted['settings'],prior_submission=submitted,**env)
                                continue
                            child_row=db.read_manifest(project,child)
                        elif child_row['status']=='INTERRUPTED':
                            if row.get('charge_replay'):
                                recovery.stop_replay(db,project,key,child)
                            if row.get('pause_requested'):
                                db.update_run(project,job,status='PAUSED',pause_requested=False,active_child=None)
                                return
                            count=recovery.interrupted(db,project,key,child,recovery.attempt_key(submitted))
                            db.update_run(project,job,active_child=None,no_progress_requeues=count)
                            continue
                        elif (result.get('execution_status') in ('NUMERICAL_STOP','SCIENTIFIC_STOP')
                              and steps and steps[-1]['state'].startswith('REJECTED')):
                            if row.get('charge_replay'):
                                recovery.stop_replay(db,project,key,child)
                            if steps[-1]['state']=='REJECTED_CUMULATIVE_CHARGE':
                                arm_charge_replay(db,project,job,row,child,submitted['settings'],prior_submission=submitted,**env)
                                continue
                            smaller=recovery.shortened(steps[-1]['elapsed_s'],base)
                            db.update_run(project,job,active_child=None,retry_step_s=smaller)
                            continue
                        else:
                            if row.get('charge_replay'):
                                recovery.stop_replay(db,project,key,child)
                            old=child_row['parameters']
                            current,_=events.preview(db,project,old['event_settings'],**env)
                            if old['event_identity']==current['submission_identity']:
                                raise ValueError(f'{child} 原生启动失败，请核对记录的错误 {child_row.get("error")}')
                            db.update_run(project,job,active_child=None)
                            continue
                    framework=submitted.get('checkpoint_mode')==events.g1_checkpoint.MODE
                    if (child_row['status']!='COMPLETED' or child_row.get('scientific_validation')!=
                            (events.g1_checkpoint.ACCEPTED if framework else events.g1_checkpoint.HISTORICAL)):
                        raise ValueError(f'{child} 尚未保存可接续的原生末态')
                    accepted=[s for s in result['stages'] if s['state']=='ACCEPTED']
                    advanced=math.fsum(s['geologic_clock']['interval_s'] for s in accepted)
                    if not 0.<advanced<=remaining+max(1e-9,goal*1e-13):
                        raise ValueError('原生阶段时钟越界')
                    failed=result['execution_status'] in ('NUMERICAL_STOP','SCIENTIFIC_STOP')
                    rejected=next((s for s in result['stages'] if s['state'].startswith('REJECTED')),None)
                    if failed and not rejected:
                        raise ValueError('需要检查原生停止原因')
                    history=row.get('recovery_history',[])
                    if row.get('charge_replay'):
                        history=[(entry|{'status':'prefix' if failed else 'accepted' if framework else 'audited'}) if entry['key']==key
                                 else entry for entry in history]
                    # Advance the plan only once, after the native prefix is committed.
                    completed_budget={}
                    if framework:
                        file=native/'result.json'
                        stat=file.stat()
                        added=completed_window(file,(stat.st_size,stat.st_mtime_ns))
                        totals=[a+b for a,b in zip(plan_totals(db,project,row),added,strict=True)]
                        completed_budget=dict(completed_budget=dict(windows=len(row['windows'])+1,checkpoint=child,totals=totals))
                    previous_updates=row.get('stage_accepted_updates',0)
                    milestones=spatial_milestones(stage.get('result_every') if framework else None,previous_updates,
                               accepted,math.isclose(have+advanced,goal,rel_tol=1e-14,abs_tol=1e-10))
                    db.update_run(project,job,last_checkpoint=child,active_child=None,stage_elapsed_s=have+advanced,
                                  accepted_s=row['accepted_s']+advanced,retry_step_s=None,
                                  stage_accepted_updates=previous_updates+len(accepted),
                                  pending_spatial_exports=dict(run=child,stages=milestones) if milestones else None,
                                  charge_replay=None,retry_charge_budget=False,recovery_history=history,no_progress_requeues=0,
                                  pending_failure=(dict(source=child,record=rejected,strict_key=key if row.get('charge_replay') else None)
                                                   if failed else None),
                                  windows=row['windows']+[dict(stage=index,run=child,accepted_s=advanced)],**completed_budget)
                db.update_run(project,job,stage_index=index+1,stage_elapsed_s=0.,stage_accepted_updates=0,retry_step_s=None)
            db.update_run(project,job,status='COMPLETED')
        except Exception as error:
            db.update_run(project,job,status='INTERRUPTED',error=str(error),
                          stop_reason=error.reason if isinstance(error,recovery.RecoveryStop) else None)
            raise

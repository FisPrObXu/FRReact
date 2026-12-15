"""Read committed PETSc migration evidence for both the desktop and handover."""
import json
import os
from pathlib import Path

from .locations import ROOT as SOURCE_ROOT

ROOT = Path(os.environ.get('FRREACT_RUNTIME_ROOT',SOURCE_ROOT)).resolve()
STUDY = ROOT/'var/optional/parallel'
ACCEPTED_INTERVAL_SCHEMAS = ('frreact.accepted-petsc-retry-interval/1', 'frreact.accepted-petsc-interval/1')


def read_json(path):
    return json.loads(path.read_bytes())


def optional_bytes(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def accepted_interval_source(receipt, study=STUDY):
    """Read an archived interval whose accepted event is in the original job ledger."""
    from hashlib import sha256

    native = read_json(receipt)
    if native.get('schema') not in ACCEPTED_INTERVAL_SCHEMAS:
        raise ValueError('Expected a preserved formal PETSc interval')
    folder = study/native['sample']/native['branch']
    job = study.parents[2]/native['source_job']
    plan = folder/'adaptive-plan.json'
    if (folder.parent.parent != study or job.parent != folder or not job.name.startswith('advance-')
            or not job.resolve().is_relative_to(folder.resolve())):
        raise ValueError('The formal interval does not belong to the recorded branch')
    raw_job = job.read_bytes()
    if (sha256(raw_job).hexdigest()!=native['source_job_sha256']
            or sha256(plan.read_bytes()).hexdigest()!=native['registered_plan_sha256']):
        raise ValueError('Formal interval differs from its registered plan or MPI receipt')
    run = json.loads(raw_job)
    bounds = run['journal_range']
    begin, end = native['interval_s']
    if (run['campaign_role']!='petsc_production' or run['status']!='passed'
            or run['effective_backend']!='PETSc' or native['backend']!='PETSc'
            or run['sample']!=native['sample'] or f"{run['flow']}-{run['order']}"!=native['branch']
            or bounds!=native['journal_range'] or not run['start_clock_s']<=begin<end<=run['end_clock_s']):
        raise ValueError('Expected an accepted formal PETSc interval')
    with (folder/'steps.jsonl').open('rb') as stream:
        stream.seek(bounds['start_byte'])
        segment = stream.read(bounds['end_byte']-bounds['start_byte'])
    events = [e for e in map(json.loads, segment.splitlines()) if e.get('interval_s')==[begin,end]
              or (e.get('clock_s'),e.get('attempted_end_s'))==(begin,end)]
    if sha256(segment).hexdigest()!=bounds['sha256'] or events!=native['events']:
        raise ValueError('The preserved step differs from the signed acceptance journal')
    accepted, = (e for e in events if e['event']=='accepted')
    if (accepted['clock_s'],accepted['parent'],accepted['checkpoint'])!=(end,native['parent'],native['endpoint']):
        raise ValueError('The preserved interval identifies a different accepted state')
    return native, plan


def accepted_transport(records):
    transport=next((r for r in records if r.get('equation')=='mobile_interface_transport'),{})
    fields=('ksp','pc','component_groups','ranks_per_component_group','film_condensation','mobile_rows',
            'eliminated_film_rows','verified_original_rows','full_matrix_reason','centered_transport',
            'minimum_centered_substeps','executed_substep_rhs','reused_substep_rhs','logical_substep_rhs',
            'ordinary_transport_reason','full_communicator_factorizations')
    return {key:transport[key] for key in fields if key in transport}


def window_costs(path,receipt):
    """Keep the nested solver timers separate from elapsed job and restart costs."""
    from collections import Counter, defaultdict
    from hashlib import sha256
    journal=path.parent/'steps.jsonl'
    events=[]
    scope='accepted interval coordinates'
    if journal.exists():
        with journal.open('rb') as stream:
            if bounds:=receipt.get('journal_range'):
                stream.seek(bounds['start_byte'])
                data=stream.read(bounds['end_byte']-bounds['start_byte'])
                if sha256(data).hexdigest()!=bounds['sha256']:
                    return dict(event_scope='unavailable',error='Journal byte range differs from the immutable receipt')
                events=[json.loads(row) for row in data.splitlines()]
                scope='verified journal byte range'
            else:
                for line in stream:
                    if not line.endswith(b'\n'):
                        break
                    event=json.loads(line)
                    when=event.get('clock_s')
                    if when is None:
                        continue
                    lo,hi=receipt['start_clock_s'],receipt['end_clock_s']
                    inside=lo<when<=hi if event['event']=='accepted' else lo<=when<hi
                    if inside:
                        events.append(event)
    accepted=[r for r in events if r['event']=='accepted']
    timings=Counter()
    operations={}
    for step in accepted:
        timings.update(step.get('transport_timing_s',{}))
    for eq in receipt['equations']:
        row=operations.setdefault(eq['equation'],Counter())
        for key in ('setup_and_scatter_s','solve_and_exchange_s','rhs_count','executed_substep_rhs','reused_substep_rhs'):
            if key in eq:
                row[key]+=eq[key]
    resources=receipt['resources']
    rejected=[r for r in events if r['event']=='rejected']
    internal_kinds=('native_activity_retry','native_parent_activity_retry','native_mode_retry','parent_activity_guess_retry')
    internal=[r for r in events if r['event'] in internal_kinds]
    pending=defaultdict(list)
    accepted_retries=[]
    rejected_retries=[]
    for event in events:
        kind=event['event']
        if kind in internal_kinds:
            pending[event.get('clock_s'),event.get('attempted_end_s')].append(event)
        elif kind=='accepted' and 'interval_s' in event:
            accepted_retries.extend(pending.pop(tuple(event['interval_s']),()))
        elif kind=='rejected':
            rejected_retries.extend(pending.pop((event.get('clock_s'),event.get('attempted_end_s')),()))

    def measured_total(rows, key):
        values=[row.get(key) for row in rows]
        return None if None in values else sum(values)

    rejected_wall=measured_total(rejected,'wall_s')
    accepted_retries_wall=measured_total(accepted_retries,'failed_trial_wall_s')
    rejected_retries_wall=measured_total(rejected_retries,'failed_trial_wall_s')
    total_retry_wall=(rejected_wall+accepted_retries_wall
                      if not pending and rejected_wall is not None and accepted_retries_wall is not None else None)
    return dict(event_scope=scope,events=dict(Counter(r['event'] for r in events)),accepted_steps=len(accepted),
                attempted_equation_totals={k:dict(v) for k,v in operations.items()},
                accepted_transport_timing_s=dict(timings),
                # These timers overlap across ranks and with enclosing assembly/solve wall timers.
                chemistry_max_accumulated_rank_s=max(r['chemistry_wall_s'] for r in resources),
                chemistry_sum_rank_wall_s=sum(r['chemistry_wall_s'] for r in resources),
                peak_single_rank_MiB=max(r['peak_rss_KiB'] for r in resources)/1024,
                accepted_checkpoint_write_s=sum(r.get('checkpoint_wall_s',0) for r in accepted),
                accepted_hydraulic_feedback_wall_s=sum(r['conservation'].get('hydraulic_wall_s',0) for r in accepted),
                native_rank_calls_on_accepted_attempts=sum(r.get('native_rank_calls',0) for r in accepted),
                failed_native_rank_calls_on_accepted_attempts=sum(r.get('failed_native_rank_calls',0) for r in accepted),
                rejected_attempt_wall_s=rejected_wall,
                failed_internal_trial_wall_s=measured_total(internal,'failed_trial_wall_s'),
                accepted_attempt_internal_retry_wall_s=accepted_retries_wall,
                rejected_attempt_internal_retry_wall_s=rejected_retries_wall,
                unclosed_internal_retry_count=sum(map(len,pending.values())),
                retry_and_rejection_wall_s=total_retry_wall,
                retries=[{k:r[k] for k in ('event','clock_s','attempted_end_s','reason','reused_transport',
                                            'failed_trial_wall_s','wall_s') if k in r}
                         for r in events if r['event']=='rejected' or r['event'] in internal_kinds],
                interpretation='Equation totals cover attempted solves and step timers cover accepted steps. '
                    'Rank maxima and nested phases overlap. The combined retry and rejection cost counts internal retries '
                    'in accepted attempts plus the full wall time of rejected attempts. Full job wall and CPU include all attempts.')


def slice_performance(path, receipt):
    from datetime import datetime
    from hashlib import sha256
    elapsed=receipt['elapsed_s']
    used=sum(r['cpu_s'] for r in receipt['resources'])
    delta=receipt['end_clock_s']-receipt['start_clock_s']
    rate=delta/31557600*3600/elapsed
    end_year=receipt['end_clock_s']/31557600
    target=next((year for year in (50,100,150) if end_year<year),None)
    summary=dict(source=str(path),sha256=sha256(path.read_bytes()).hexdigest(),status=receipt['status'],
                start_clock_s=receipt['start_clock_s'],end_clock_s=receipt['end_clock_s'],wall_s=elapsed,
                mpi_ranks=receipt['mpi_ranks'],rank_cpu_s=used,mean_busy_cores=used/elapsed,
                accepted_years_per_wall_hour=rate,target_year=target,
                conditional_compute_hours=(target-end_year)/rate if rate>0 and target else None,
                includes='setup, attempts including rejected work, committed checkpoint writing; excludes queue waiting',
                costs=window_costs(path,receipt))
    def finish_time(file, data):
        if value:=data.get('measurement_finished_at'):
            return datetime.fromisoformat(value)
        local=datetime.strptime(file.stem,'advance-%Y%m%d-%H%M%S-%f')
        return local.replace(tzinfo=datetime.fromisoformat(data['at']).tzinfo)
    previous=max((p for p in path.parent.glob('advance-*.json') if p.name<path.name),default=None)
    if previous:
        prior=read_json(previous)
        begin,finish=finish_time(previous,prior),finish_time(path,receipt)
        seconds=(finish-begin).total_seconds()
        if seconds>0 and prior['end_clock_s']==receipt['start_clock_s']:
            calendar_rate=delta/31557600*3600/seconds
            summary['calendar_window']=dict(start=begin.isoformat(),end=finish.isoformat(),wall_s=seconds,
                prior_receipt=previous.name,prior_sha256=sha256(previous.read_bytes()).hexdigest(),
                start_clock_s=prior['end_clock_s'],end_clock_s=receipt['end_clock_s'],
                accepted_years_per_wall_hour=calendar_rate,target_year=target,
                conditional_hours_to_target=(target-end_year)/calendar_rate if calendar_rate>0 and target else None,
                includes='all elapsed wall time between successive slice ends, including other histories and maintenance')
    return summary


def validation_cases(root=STUDY):
    rows = []
    for plan_path in sorted((root/'qualification').glob('*/adaptive-plan.json')):
        folder=plan_path.parent
        plan=read_json(plan_path)
        files=sorted([*folder.glob('advance-*.json'),*folder.glob('verify-*.json'),*folder.glob('startup-*.json'),*folder.glob('rollback-*.json')],
                     key=lambda p:p.name.split('-',1)[1])
        receipts=[read_json(p) for p in files]
        active=folder/'current-session.json'
        session=json.loads(optional_bytes(active) or b'{}')
        live=session
        if live:
            try:
                os.kill(live['pid'],0)
            except ProcessLookupError:
                live={}
        launcher_path=None
        launcher_failure=None
        if session and not live and not receipts and session.get('slot_acquired_at'):
            command=session.get('command')
            if command in ('advance','verify','startup','rollback'):
                candidate=max(folder.glob(f'launcher-{command}-*.json'),default=None)
                if candidate is not None:
                    launch=read_json(candidate)
                    if launch.get('exit_status') and launch.get('slot_acquired_at')==session['slot_acquired_at']:
                        launcher_path=candidate
                        launcher_failure=launch
        if not receipts and not live and launcher_failure is None:
            continue
        latest=receipts[-1] if receipts else session
        source=live or latest
        advance=[r for r in receipts if r['command']=='advance']
        head_path=folder/'checkpoints/HEAD.json'
        head=read_json(head_path)[0] if head_path.is_file() else None
        manifest=read_json(folder/'checkpoints'/head['id']/'manifest.json') if head else {}
        clock=manifest.get('clock_s',plan.get('migration_parent',{}).get('elapsed_s',0.))
        adaptive=manifest.get('metadata',{}).get('checks',{}).get('adaptive',{})
        progress_path=folder/'progress.json'
        progress=read_json(progress_path) if live and progress_path.is_file() else {}
        completed=[r for r in advance if r['status']=='passed' and r['end_clock_s']>r['start_clock_s']]
        equations={e['equation'] for r in receipts for e in r['equations'] if e['rhs_count']>0}
        measured=next((r['effective_backend'] for r in reversed(receipts) if r.get('effective_backend')),None)
        rows.append(dict(case=folder.name,sample=source['sample'],branch=f"{source['flow']}-{source['order']}",
            folder=str(folder),source=str(files[-1] if files else launcher_path or active),
            campaign_role=plan['campaign_role'],reference_backend=plan['reference_backend'],requested_backend=plan['requested_backend'],
            effective_backend=measured,mpi_ranks=source['mpi_ranks'],threads_per_rank=source['threads_per_rank'],
            accepted_clock_s=clock,attempted_end_s=progress.get('attempted_end_s'),recovery_head=head,
            a0=plan['parent']['checkpoint'],migration_parent=plan.get('migration_parent'),equations=sorted(equations),
            native_start_mode=source.get('native_start_mode'),native_activity_seed=source.get('native_activity_seed'),
            accepted_native_mode=manifest.get('metadata',{}).get('checks',{}).get('native_charge_mode'),
            accepted_transport=accepted_transport(adaptive.get('transport_factorization',{}).get('factors',[])),
            validation_transport=dict(method=source.get('transport_method') if source['requested_backend']=='PETSc' else 'SciPy',
                                      groups=source.get('component_groups',1),
                                      film=source.get('requested_film_condensation',False),
                                      centered=source.get('requested_centered_tail',False),
                                      defer_full_factor=source.get('deferred_full_transport_factor',False)),
            status='RUNNING' if live else 'COMPLETED' if latest.get('status')=='passed' else 'FAILED',
            cold_receipts=[str(p) for p in sorted(folder.glob('cold-*.json'))],
            successful_intervals=len(completed),retries=sum(1 for r in advance if r['status']=='failed'),
            launcher_failure=launcher_failure,
            error=(f"MPI 启动器退出码 {launcher_failure['exit_status']}，未生成耦合收据。"
                   if launcher_failure else latest.get('error','') if not live else '')))
    return rows


def production_snapshot():
    from collections import Counter
    from datetime import datetime
    from hashlib import sha256
    from time import sleep
    queue_path=ROOT/'var/run/petsc-all-phase-150y/queue.json'
    if not queue_path.is_file():
        return None
    for _ in range(6):
        queue_bytes=queue_path.read_bytes()
        queue=json.loads(queue_bytes)
        jobs=[]
        versions={}
        cutoff=datetime.now().astimezone().isoformat()
        deployment_file=STUDY/'transport-deployment.json'
        config_raw=optional_bytes(deployment_file)
        versions[deployment_file]=config_raw
        profiles=json.loads(config_raw)['flows'] if config_raw else {}
        config_sha=sha256(config_raw).hexdigest() if config_raw else None
        def observed(p):
            raw=optional_bytes(p)
            versions[p]=raw
            return json.loads(raw) if raw is not None else None

        scope=None
        pointer=observed(queue_path.with_name('centered-driver.json'))
        if pointer and len(identity:=pointer.get('sha256',''))==64 and all(c in '0123456789abcdef' for c in identity):
            path=STUDY/'implementation'/(identity+'.json')
            target=observed(path)
            if (target and target['case']==pointer.get('case') and target['transport_sha256']==config_sha
                    and sha256(versions[path]).hexdigest()==identity):
                scope=dict(target,sha256=identity,path=str(path))
        for key,state in queue['cases'].items():
            folder=STUDY/key
            head_path=folder/'checkpoints/HEAD.json'
            refs=observed(head_path)
            progress=observed(folder/'progress.json') or {}
            session=observed(folder/'current-session.json')
            if session and (key!=queue['active'] or
                    datetime.fromisoformat(session['at'])<datetime.fromisoformat(queue['updated_at'])):
                session=None
            performance=observed(folder/'last-slice.json')
            head=refs[0] if refs else None
            manifest_path=folder/'checkpoints'/head['id']/'manifest.json' if head else None
            if head:
                body=manifest_path.read_bytes()
                if sha256(body).hexdigest()!=head['sha256']: raise ValueError(f'PETSc HEAD hash changed: {key}')
                checkpoint=json.loads(body)
                clock=checkpoint['clock_s']
                adaptive=checkpoint['metadata']['checks']['adaptive']
                effective=adaptive['effective_backend']
            else:
                clock=0.
                effective=None
            attempted=None
            if (session and session['command']=='advance' and progress.get('state')=='attempting'
                    and progress.get('accepted_clock_s')==clock):
                try:
                    if (folder/'progress.json').stat().st_mtime_ns >= (folder/'current-session.json').stat().st_mtime_ns:
                        attempted=progress.get('attempted_end_s')
                except FileNotFoundError:
                    pass
            execution=state['state'].lower()
            if execution=='running':
                execution='attempting' if attempted is not None else 'initializing_or_saving' if session else 'awaiting_compute_slot'
            endpoints=[]
            publications={}
            for stage in (1,2,3):
                marker=observed(folder/'milestones'/f'stage-{stage}.json')
                cold_path=folder/'milestones'/f'stage-{stage}-reopened-native.json'
                cold=observed(cold_path)
                if (marker and cold and marker['checkpoint']==cold['checkpoint'] and marker['native_clock_s']==cold['clock_s']
                        and cold['communicator_size']==30 and cold['identical_rank_files']==60):
                    endpoints.append(dict(marker,cold_readback=str(cold_path),cold_sha256=sha256(versions[cold_path]).hexdigest()))
                    spatial=folder/'spatial'/f'year-{50*stage}'
                    proof=spatial/'verification.json'
                    receipt=observed(proof)
                    if receipt and receipt['checkpoints'][-1]==marker['checkpoint'] and all(
                            (spatial/name).is_file() for name in ('phase-constraints.json','hydraulic-attribution.json')):
                        publications[str(proof)]=marker['checkpoint']
            factors=adaptive.get('transport_factorization',{}).get('factors',[]) if head else []
            profile=profiles.get(folder.name.split('-')[0],{})
            configured=dict(method=profile.get('transport_method','gmres-asm'),groups=profile.get('component_groups',1),
                            film=profile.get('film_condensation',False),centered=profile.get('centered_transport',False),
                            minimum_centered_substeps=profile.get('minimum_centered_substeps'),
                            sha256=config_sha if profile else None)
            accepted=accepted_transport(factors)
            if scope and key==scope['case']:
                match=refs==[scope['parent'],scope['previous']]
                selection=dict(sha256=scope['sha256'],path=scope['path'],interval_s=scope['interval_s'],eligible_parent=match)
                if scope.get('kind')=='grouped':
                    configured['scoped_grouped_driver']=selection
                else:
                    configured['scoped_centered_driver']=dict(**selection,minimum_substeps=scope['minimum_centered_substeps'])
            if performance and accepted:
                path=Path(performance['source'])
                if path.parent==folder and path.name.startswith('advance-'):
                    receipt=observed(path)
                    if (receipt and sha256(versions[path]).hexdigest()==performance['sha256']
                            and receipt.get('end_clock_s')==clock):
                        if receipt.get('centered_driver'):
                            accepted['scoped_centered_driver']=dict(mode=receipt['centered_driver'],
                                source=performance['source'],sha256=receipt['implementation_source_sha256']['petsc_transport_centered_profile.py'])
                        if receipt.get('grouped_driver'):
                            accepted['scoped_grouped_driver']=dict(mode=receipt['grouped_driver'],
                                source=performance['source'],sha256=receipt['implementation_source_sha256']['petsc_history.py'])
            jobs.append(dict(id=key,state=state['state'],execution=execution,accepted_clock_s=clock,attempted_end_s=attempted,
                             a0=state['a0'],reference_backend='SciPy',requested_backend='PETSc',effective_backend=effective,
                             accepted_native_mode=checkpoint['metadata']['checks'].get('native_charge_mode') if head else None,
                             accepted_transport=accepted,
                             deployed_transport=configured,
                             accepted_config_sha256=adaptive.get('transport_deployment_sha256') if head else None,
                             loaded_config_sha256=session.get('transport_deployment_sha256') if session else None,
                             loaded_centered_driver=session.get('centered_driver') if session else None,
                             loaded_grouped_driver=session.get('grouped_driver') if session else None,
                             recovery_previous=refs[1] if refs and len(refs)>1 else None,
                             mpi_ranks=30,threads_per_rank=1,latest_accepted_work={k:adaptive.get(k) for k in
                                ('dt_s','transport_substeps','native_rank_calls','failed_native_rank_calls','previously_rejected_attempts')} if head else {},
                             recovery_head=head,recovery=str(manifest_path) if head else str(STUDY/'startup'/key.split('/')[0]/'startup.json'),
                             plan=str(folder/'adaptive-plan.json'),endpoints=endpoints,publications=publications,
                             last_compute_window=performance,error=state.get('error','')))
        comparisons=STUDY/'comparisons'
        pairs={kind:[str(p) for p in sorted(comparisons.glob(pattern))] for kind,pattern in
               (('samples','*/year-*/paired-samples.json'),('orders','*/*/year-*/paired-orders.json'))}
        outcome=observed(STUDY/'implementation/high-centered-column-profile/formal-day-38/outcome.json')
        retry_outcome=observed(STUDY/'implementation/high-centered-column-profile/formal-retry/outcome.json')
        grouped_outcome=observed(STUDY/'implementation/medium-half-year-groups/formal/outcome.json')
        if queue_bytes==queue_path.read_bytes() and all(optional_bytes(p)==raw for p,raw in versions.items()):
            return dict(updated_at=cutoff,campaign_role='petsc_production',active=queue['active'],jobs=jobs,
                        queue_path=str(queue_path),configured_ranks=30,counts=dict(Counter(j['state'] for j in jobs)),
                        paired_publications=pairs,scoped_centered_outcome=retry_outcome or outcome,
                        scoped_grouped_outcome=grouped_outcome,
                        verified_stage_count=sum(len(j['endpoints']) for j in jobs))
        sleep(.03)
    raise RuntimeError('PETSc queue advanced while sampling; retry the snapshot')

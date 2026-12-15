"""Persistent limits for a physical supply window across worker and plan restarts."""
from project_results.store import _path_lock, _write_json
import json
from math import isfinite
from .project_pipeline import identity

MAX_REQUEUES=3


class RecoveryStop(ValueError):
    def __init__(self, code, **context):
        self.reason=dict(code=code,**context)
        super().__init__(json.dumps(self.reason,ensure_ascii=False))


def shortened(interval, base):
    value=interval/2
    if not isfinite(value) or not isfinite(base) or base<=0 or value<base*2**-16:
        raise RecoveryStop('MINIMUM_STEP',failed_interval_s=interval,base_step_s=base)
    return value


def legacy_window_key(plan):
    parent=plan.get('restart') or {}
    # The local ID is a locator. Native state, physical window and policy identify a replay.
    settings={k:v for k,v in plan['settings'].items() if k not in ('restart_run','open_charge_budget')}
    return identity(dict(parent={k:parent.get(k) for k in ('configuration_sha256','result_sha256','stage','audit_sha256')},
                         policy=plan.get('numerical_policy'),settings=settings,feeds=plan['source_hashes'],
                         geometry=plan['sha256']['anchor']))


def window_key(plan):
    """Count recoveries for the same physical exposure, independent of the integrator."""
    settings=plan['settings']
    parent=plan.get('restart')
    start=({k:parent.get(k) for k in ('result_sha256','configuration_sha256','stage')}
           if parent else dict(A0=settings.get('a0_mode'), initial_states=plan['source_hashes'],
                               grid=settings.get('grid'), anchor=plan['sha256'].get('r4_a0_audit') or plan['sha256']['anchor']))
    hydraulic=settings.get('hydraulic_feedback') or 'held-faces'
    boundary=(dict(mode='pressure',value=settings['target_dp_Pa']) if 'target_dp_Pa' in settings
              else dict(mode='discharge',value=plan.get('imposed_discharge_m3_s',settings.get('target_q_m3_s'))))
    forcing=dict(event=settings.get('event'),feed=plan['sha256'].get('continuation_feed'),
                 duration_s=plan.get('modeled_duration_s',settings.get('duration_s')),
                 temperature=settings.get('temperature_C'),thermal_onset=settings.get('advective_thermal_onset',False),
                 hydraulics=hydraulic,boundary=boundary,rock_sr_ug_g=settings.get('rock_sr_ug_g'),
                 phases=plan.get('phase_profile'),database=plan['sha256'].get('database'),
                 gas_overlay=plan['sha256'].get('gas_overlay'))
    return identity(dict(start=start,forcing=forcing,charge_policy=plan.get('numerical_policy')))


def attempt_key(plan):
    """Describe the submitted discretization, modes and recorded code/input identities."""
    settings={k:v for k,v in plan['settings'].items() if k!='restart_run'}
    return identity(dict(window=window_key(plan),settings=settings,sources=plan['sha256'],
                         native_controls=plan.get('native_controls'),ranks=plan.get('mpi_ranks')))


def _import_legacy(db,project,folder,key,record):
    # Old keys included the discretization. Recover their physical identity from
    # the submitted child rather than granting a fresh budget after an upgrade.
    for path in folder.glob('*.json'):
        old=json.loads(path.read_bytes())
        if old.get('schema') or old.get('window')==key:
            continue
        child=old.get('strict_child') or next(iter(old.get('requeues',())),None)
        if not child:
            continue
        plan=json.loads((db.run_dir(project,child)/'diagnostics/g1_event_plan.json').read_bytes())
        if legacy_window_key(plan)!=old['window']:
            raise RecoveryStop('LEGACY_RECOVERY_IDENTITY',child=child)
        if window_key(plan)!=key:
            continue
        for prior in old.get('requeues',()):
            if prior not in record['requeues']:
                record['requeues'].append(prior)
        if old.get('strict_child'):
            if record.get('strict_child') not in (None,child):
                record['stopped']=True
            record.update(strict_child=child,strict_attempt=attempt_key(plan),charge_rejection=old.get('charge_rejection'))
        record['stopped']=record.get('stopped',False) or old.get('stopped',False)


def update(db,project,key,edit):
    path=db.project_dir(project)/'model'/'supply_recovery'/(key+'.json')
    with _path_lock(path):
        if path.is_file():
            record=json.loads(path.read_bytes())
            if record.get('schema')!='frreact.supply-recovery/2' or record.get('window')!=key:
                raise RecoveryStop('RECOVERY_RECORD_IDENTITY',window=key)
        else:
            record=dict(schema='frreact.supply-recovery/2',window=key,requeues=[],attempts={})
            _import_legacy(db,project,path.parent,key,record)
        result=edit(record)
        _write_json(path,record)
        return result


def replay_child(db,project,key,source,attempt,create):
    def reserve(record):
        if record.get('stopped') or record.get('strict_attempt',attempt)!=attempt:
            raise RecoveryStop('STRICT_REPLAY_EXHAUSTED',window=key,child=record.get('strict_child'))
        record.setdefault('strict_attempt',attempt)
        record.setdefault('charge_rejection',source)
    # Persist intent before queue registration. A crash in the queue callback
    # may leave a recoverable queued child, but cannot grant a different attempt.
    update(db,project,key,reserve)
    def claim(record):
        reserve(record)
        if 'strict_child' not in record:
            record['strict_child']=create()
        return record['strict_child']
    return update(db,project,key,claim)


def stop_replay(db,project,key,child):
    def stop(record):
        if record.get('strict_child')!=child:
            raise RecoveryStop('STRICT_PARENT_IDENTITY',window=key,child=child)
        record['stopped']=True
    update(db,project,key,stop)
    raise RecoveryStop('STRICT_REPLAY_EXHAUSTED',window=key,child=child)


def interrupted(db,project,key,child,attempt):
    def record_interruption(record):
        if child not in record['requeues']:
            if len(record['requeues'])>=MAX_REQUEUES:
                raise RecoveryStop('NO_PHYSICAL_PROGRESS',window=key,automatic_requeues=MAX_REQUEUES,child=child)
            record['requeues'].append(child)
            record['attempts'][child]=attempt
        return len(record['requeues'])
    return update(db,project,key,record_interruption)

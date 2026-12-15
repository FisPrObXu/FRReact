"""Durable envelope for the bounded 55R whole-domain verification sprint."""

from datetime import datetime, timezone
import hashlib
import json
import math
import re
from pathlib import Path

from project_results.store import _path_lock, _write_json


ROLE_LIMITS={'candidate':2.,'fine_reference':2.,'candidate_product':.25}
PV_LIMIT=4.25
TERMINAL={'COMPLETED','FAILED','CANCELLED','INTERRUPTED'}
SCHEMA='ctpro-55r-verification-budget-v1'
STANDARD_NATIVE_PROCESS_LIMIT=16
UNIFORM_REFERENCE_PROCESS_LIMIT=32


def check_native_process_count(count, *, uniform_reference=False):
    limit=UNIFORM_REFERENCE_PROCESS_LIMIT if uniform_reference else STANDARD_NATIVE_PROCESS_LIMIT
    if type(count) is not int or not 1<=count<=limit:
        raise ValueError('invalid native process count for the registered role')


def savepoint_options(steps, savepoint_steps, resume_checkpoint_step, native_processes, checkpoint_step, resume_run):
    """Validate plan data before reserving an attempt or naming a folder."""
    if (not isinstance(savepoint_steps,(list,tuple)) or any(type(v) is not int or not 0<v<steps
            for v in savepoint_steps) or list(savepoint_steps)!=sorted(set(savepoint_steps))):
        raise ValueError('savepoint steps must be unique interior steps in order')
    if resume_checkpoint_step is not None and (type(resume_checkpoint_step) is not int
            or not 0<resume_checkpoint_step<steps or resume_run is None):
        raise ValueError('select an interior savepoint step with its source run')
    if (savepoint_steps or resume_checkpoint_step is not None) and (
            native_processes<2 or checkpoint_step is not None):
        raise ValueError('durable savepoints require native groups and a continuing run')
    if resume_checkpoint_step is not None and any(v<=resume_checkpoint_step for v in savepoint_steps):
        raise ValueError('all new savepoints must follow the restored savepoint')


def active_uniform_reference(path, attempt, draft):
    """Confirm a larger worker layout is bound to the running reference."""
    entries=_read(Path(path))['attempts']
    if type(attempt) is not int or not 1<=attempt<=len(entries):
        raise ValueError('unknown verification attempt')
    entry=entries[attempt-1]
    return (entry['status']=='RUNNING' and entry['role']=='fine_reference'
            and entry['model_fingerprint']==model_fingerprint(draft)
            and draft.get('native_fixed_cadence') is None)


def model_fingerprint(draft):
    # Physically equivalent candidate/reference configurations can use
    # different reaction clocks, but share all underlying input IDs.
    model={k:v for k,v in draft.items() if k not in {'reaction_steps','reaction_times_s','native_fixed_cadence'}}
    return hashlib.sha256(json.dumps(model,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _read(path):
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema')!=SCHEMA:
        raise ValueError('unknown verification budget revision')
    return data


def _bound(value, description, *, positive=False):
    if type(value) not in (int,float) or not math.isfinite(value) or value<0 or positive and value==0:
        raise ValueError(f'invalid {description}')
    return float(value)


def initialize(path, *, wall_limit_s, attempt_limit, pore_volume_m3, source):
    """Create a single budget tied to an externally verified resource receipt."""
    path=Path(path)
    wall_limit_s=_bound(wall_limit_s,'wall budget',positive=True)
    pore_volume_m3=_bound(pore_volume_m3,'registered physical water volume',positive=True)
    if type(attempt_limit) is not int or attempt_limit<=0 or not isinstance(source,dict) or not source:
        raise ValueError('attempt bound and provenance are required')
    with _path_lock(path):
        if path.exists():
            raise FileExistsError('verification budget already exists')
        _write_json(path,dict(schema=SCHEMA,wall_limit_s=wall_limit_s,attempt_limit=attempt_limit,
                              pore_volume_m3=pore_volume_m3,source=source,attempts=[]))


def begin(path, *, role, job_id, reserved_advancement_pv, physical_endpoint_pv,
          expected_wall_s, planned_peak_bytes, available_bytes, model_fingerprint):
    """Reserve one serial attempt before starting a resource-bound process."""
    path=Path(path)
    pv=_bound(reserved_advancement_pv,'reserved advancement',positive=True)
    endpoint=_bound(physical_endpoint_pv,'physical endpoint',positive=True)
    wall=_bound(expected_wall_s,'attempt wall bound',positive=True)
    peak=_bound(planned_peak_bytes,'planned memory',positive=True)
    available=_bound(available_bytes,'available memory',positive=True)
    if role not in ROLE_LIMITS or endpoint>ROLE_LIMITS[role] or not isinstance(job_id,str) or not job_id.strip():
        raise ValueError('job role or physical endpoint exceeds registered scope')
    if not isinstance(model_fingerprint,str) or not re.fullmatch('[0-9a-f]{64}',model_fingerprint):
        raise ValueError('verified model fingerprint is required')
    if pv>endpoint or peak>.8*available:
        raise ValueError('attempt resources exceed the admitted envelope')
    with _path_lock(path):
        data=_read(path)
        runs=data['attempts']
        if any(x['status']=='RUNNING' for x in runs):
            raise ValueError('previous attempt must be settled before another starts')
        if any(x['role']==role and x['job_id']!=job_id or x['job_id']==job_id and x['role']!=role for x in runs):
            raise ValueError('cannot substitute a different job for the registered role')
        if any((x['role']==role or x['role']!='candidate_product' and role!='candidate_product')
               and x['model_fingerprint']!=model_fingerprint for x in runs):
            raise ValueError('paired verification requires the same model fingerprint')
        if len(runs)>=data['attempt_limit']:
            raise ValueError('verification start/restart budget exhausted')
        if math.fsum(x['actual_pv']+x.get('uncertain_pv_upper',0.) for x in runs)+pv>PV_LIMIT:
            raise ValueError('verification PV budget exhausted')
        if math.fsum(x['elapsed_wall_s'] for x in runs)+wall>data['wall_limit_s']:
            raise ValueError('verification wall-time budget exhausted')
        entry=dict(attempt=len(runs)+1,role=role,job_id=job_id,status='RUNNING',
                   started_utc=datetime.now(timezone.utc).isoformat(),elapsed_wall_s=0.,actual_pv=0.,
                   reserved_advancement_pv=pv,physical_endpoint_pv=endpoint,
                   expected_wall_s=wall,planned_peak_bytes=peak,available_bytes=available,
                   model_fingerprint=model_fingerprint)
        data['attempts'].append(entry)
        _write_json(path,data)
    return entry


def account(path, attempt, *, cumulative_new_inflow_m3, status='RUNNING'):
    """Persist cumulative observed work for one attempt, even when a planned limit is exceeded.

    The launcher tracks admitted physical flow per executed segment. If a
    rejected interval is executed again, count its incoming volume again.
    Repeated polling of the same observation must reuse the cumulative value.
    """
    path=Path(path)
    influx=_bound(cumulative_new_inflow_m3,'observed cumulative injection')
    if status not in TERMINAL|{'RUNNING'}:
        raise ValueError('invalid observed status')
    with _path_lock(path):
        data=_read(path)
        pv=influx/data['pore_volume_m3']
        if not math.isfinite(pv):
            raise ValueError('invalid observed advancement')
        runs=data['attempts']
        if type(attempt) is not int or not 1<=attempt<=len(runs):
            raise ValueError('unknown verification attempt')
        row=runs[attempt-1]
        if row['status'] in TERMINAL:
            if pv==row['actual_pv'] and status==row['status']:
                return row
            raise ValueError('a terminal verification attempt cannot be changed')
        if 'frozen_inflow_m3_s' in row:
            raise ValueError('metered attempts require graph observations and meter settlement')
        if pv<row['actual_pv']:
            raise ValueError('observed advancement cannot decrease')
        start=datetime.fromisoformat(row['started_utc'])
        elapsed=max(row['elapsed_wall_s'],(datetime.now(timezone.utc)-start).total_seconds())
        row.update(actual_pv=pv,elapsed_wall_s=elapsed,status=status,
                   within_attempt_limits=pv<=row['reserved_advancement_pv'] and elapsed<=row['expected_wall_s'])
        _write_json(path,data)
        return row

def transport_transition(path, attempt, stage, start_s, end_s, inflow_m3):
    """Journal a single graph solve before entry and after successful return.

    An interrupted or ambiguous solve leaves a durable held volume. A later
    attempt cannot silently reclaim it. Failed chemistry after a returned
    transport solve retains the accounted inflow.
    """
    path=Path(path)
    start=_bound(start_s,'transport interval start')
    end=_bound(end_s,'transport interval end')
    volume=_bound(inflow_m3,'transport interval inflow')
    if end<=start or stage not in {'before','after'}:
        raise ValueError('invalid transport observation')
    with _path_lock(path):
        data=_read(path)
        rows=data['attempts']
        if type(attempt) is not int or not 1<=attempt<=len(rows) or rows[attempt-1]['status']!='RUNNING':
            raise ValueError('transport requires a running verification attempt')
        row=rows[attempt-1]
        interval={'start_s':start,'end_s':end,'inflow_m3':volume}
        pore=data['pore_volume_m3']
        pending=row.get('pending_transport')
        elapsed=max(row['elapsed_wall_s'],(datetime.now(timezone.utc)-datetime.fromisoformat(row['started_utc'])).total_seconds())
        previous=row.get('observed_transport_m3',0.)
        increment=volume-row.get('inflow_compensation_m3',0.)
        amount=previous+increment
        if not math.isfinite(amount):
            raise ValueError('observed volume overflow')
        if stage=='before':
            if pending is not None:
                raise ValueError('previous transport still holds its reservation')
            if elapsed>=row['expected_wall_s']:
                raise ValueError('verification wall limit reached before transport')
            next_pv=amount/pore
            reserved=row['reserved_advancement_pv']
            if next_pv>reserved+8*math.ulp(reserved):
                raise ValueError('transport would exceed the admitted PV')
            if end*row['frozen_inflow_m3_s']/pore>row['physical_endpoint_pv']+8*math.ulp(row['physical_endpoint_pv']):
                raise ValueError('transport would exceed the registered physical endpoint')
            row['pending_transport']=interval
        else:
            if pending!=interval:
                raise ValueError('transport completion differs from the held interval')
            row.update(actual_pv=amount/pore,observed_transport_m3=amount,pending_transport=None,
                       inflow_compensation_m3=(amount-previous)-increment,
                       observed_transport_steps=row.get('observed_transport_steps',0)+1)
        row['elapsed_wall_s']=elapsed
        _write_json(path,data)


def bind_transport(path, attempt, *, frozen_inflow_m3_s, model_pores_m3):
    """Bind the admitted attempt to the actual graph before starting transport."""
    path=Path(path)
    rate=_bound(frozen_inflow_m3_s,'frozen boundary inflow',positive=True)
    pores=_bound(model_pores_m3,'frozen mesh pore volume',positive=True)
    with _path_lock(path):
        data=_read(path)
        rows=data['attempts']
        if type(attempt) is not int or not 1<=attempt<=len(rows) or rows[attempt-1]['status']!='RUNNING':
            raise ValueError('graph binding requires a running verification attempt')
        row=rows[attempt-1]
        if abs(pores-data['pore_volume_m3'])>8*math.ulp(data['pore_volume_m3']):
            raise ValueError('frozen mesh pore volume differs from the registered denominator')
        if 'frozen_inflow_m3_s' in row:
            raise ValueError('attempt already bound to a frozen graph')
        row['frozen_inflow_m3_s']=rate
        _write_json(path,data)
    def observe(stage,start,end):
        transport_transition(path,attempt,stage,start,end,rate*(end-start))
    return observe

def settle_meter(path, attempt, *, status, exit_observation=None):
    """Finalize from the durable meter, leaving ambiguous advancement held."""
    if status not in TERMINAL:
        raise ValueError('meter settlement requires terminal status')
    with _path_lock(Path(path)):
        data=_read(Path(path))
        rows=data['attempts']
        if type(attempt) is not int or not 1<=attempt<=len(rows):
            raise ValueError('unknown verification attempt')
        row=rows[attempt-1]
        if row['status'] in TERMINAL:
            if row['status']!=status:
                raise ValueError('a terminal verification attempt cannot be changed')
            return row
        pending=row.get('pending_transport')
        if pending is not None:
            if exit_observation is None:
                return None
            if status not in {'INTERRUPTED','FAILED','CANCELLED'}:
                raise ValueError('completed attempt cannot have an unobserved transport')
            # The supervisor reaped this worker. Keep the actual measurement
            # and provision for at most the outstanding work separately.
            row.update(interrupted_transport=pending,pending_transport=None,
                       uncertain_pv_upper=pending['inflow_m3']/data['pore_volume_m3'])
        if exit_observation is not None:
            elapsed=_bound(exit_observation['elapsed_monotonic_s'],'supervised elapsed time')
            row['worker_exit']=exit_observation
        else:
            start=datetime.fromisoformat(row['started_utc'])
            elapsed=max(row['elapsed_wall_s'],(datetime.now(timezone.utc)-start).total_seconds())
        row.update(status=status,elapsed_wall_s=elapsed,
                   within_attempt_limits=row['actual_pv']+row.get('uncertain_pv_upper',0.)<=row['reserved_advancement_pv']+8*math.ulp(row['reserved_advancement_pv'])
                   and elapsed<=row['expected_wall_s'])
        _write_json(Path(path),data)
        return row

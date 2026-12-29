"""Read-only triage for HT histories. No solver decisions are made here."""
import json
from statistics import median

from geochemistry.v250.gem_system import require


def recent_decisions(root, task):
    """Only complete ledger entries, bounded even for a long production run."""
    path=root/'ledger.jsonl'
    if not path.exists():
        return []
    with path.open('rb') as f:
        offset=max(0,f.seek(0,2)-512*1024)
        f.seek(offset)
        if offset:
            f.readline()
        rows=[]
        trial=None
        for line in f:
            if not line.endswith(b'\n'):
                break
            row=json.loads(line)
            require(row['task']==task,'Unexpected task in CT ledger')
            if row['event']=='TRIAL':
                trial=row
            if row['event']=='REJECTED' and trial and row.get('trial_s')==trial.get('trial_s'):
                row.setdefault('bath',trial.get('bath'))
            if row['event'] in ('REJECTED','ACCEPTED') and (row['accepted_s'] or row['event']=='REJECTED'):
                rows.append(row)
    return rows


def _mode(row):
    control=row.get('time_control') or {}
    return ((row.get('renewal_window') or {}).get('nodes'), bool(control.get('reason')),
            bool(control.get('local')))


def throughput(rows, status, boundaries):
    """Compare each of three accepted steps with earlier work of the same kind.

    advance_s excludes restart downtime. The published call count already includes
    discarded quadrature passes. Rejects are tracked separately from accepted speed.
    """
    context=('step_policy','numerical_sources')
    bath=status.get('bath') or (rows[-1].get('bath') if rows else None)
    recent=[]
    for row in reversed(rows):
        if row.get('bath')!=bath or any(row.get(k)!=status.get(k) for k in context):
            break
        recent.append(row)
    result=dict(recent_rejections=sum(r['event']=='REJECTED' for r in recent[:8]))
    accepted=[r for r in recent if r['event']=='ACCEPTED']
    if not accepted:
        return result
    def rate(row):
        return row['duration_s']/24/row['advance_s']
    def calls(row):
        return row['calls']/row['advance_s']
    if any(not all((r.get(k) or 0)>0 for k in ('duration_s','advance_s','calls')) or
           r['accepted_s'] in boundaries for r in accepted[:3]):
        return result
    result.update(last_days_per_hour=rate(accepted[0]),last_calls_per_s=calls(accepted[0]))
    if len(accepted)<7:
        return result
    speed,capacity=[],[]
    for step in accepted[:3]:
        base=[r for r in accepted[3:] if _mode(r)==_mode(step) and r['accepted_s'] not in boundaries
              and all((r.get(k) or 0)>0 for k in ('duration_s','advance_s','calls'))][:8]
        if len(base)<4:
            return result
        speed.append(rate(step)/median(map(rate,base)))
        capacity.append(calls(step)/median(map(calls,base)))
    result.update(speed_ratios=speed,call_rate_ratios=capacity)
    if max(speed)<0.25:
        result['slow_reason']='call_rate' if median(capacity)<0.4 else 'work_per_day'
    return result


def activity(job, previous, now):
    """A new timestamp or a transiently unavailable receipt is not solver motion."""
    state=[job.get(k) for k in ('committed_s','checkpoint','event','trial_s')]
    progress=job.get('trial_progress') or {}
    signature=[progress.get(k) for k in ('pass_number','nodes','completed_nodes','phase',
                                         'calls','domains_done','pass_receipt_calls')]
    same=previous.get('status')=='RUNNING' and previous.get('activity_state')==state
    if same and not progress:
        signature=previous.get('activity_signature')
    since=now
    if same and signature==previous.get('activity_signature'):
        since=min(now,previous.get('activity_since',now))
    return dict(activity_state=state,activity_signature=signature,activity_since=since,idle_s=now-since)


def warnings(job):
    flags=[]
    if job.get('idle_s',0)>=900:
        flags.append('连续 15 分钟未观察到提交或内部进展，请检查工单锁和计算进程')
    if job.get('recent_rejections',0)>=3:
        flags.append('最近 8 次外步判定中至少 3 次拒步')
    reason=job.get('slow_reason')
    if reason:
        hint='每秒化学调用下降，请检查并行负载及单次迭代成本' if reason=='call_rate' else (
            '每模拟日化学工作量增加，请检查限制矿物和时间复核')
        flags.append('连续 3 个接受步的推进速率均低于同类历史中位数的 25%，'+hint)
    return flags


def diagnose(job,phases):
    """Retain the observed limiter and failed phase rather than guessing from speed."""
    last=job.get('last_accepted') or {}
    detail=dict(limiter=last.get('limiter'),duration_s=last.get('duration_s'),
                nodes=(last.get('renewal_window') or {}).get('nodes'))
    failure=job.get('last_rejection')
    if failure and (job.get('recent_rejections') or job.get('consecutive_rejections')):
        detail.update(failed_phase=failure.get('failed_phase'),error=(failure.get('error') or '')[:280],
                      rejected_s=failure.get('trial_s'))
        control=failure.get('refinement_failure') or {}
    else:
        control=last.get('time_control') or {}
    attempts=control.get('attempts')
    if attempts:
        comp=attempts[-1].get('comparison') or {}
        index=comp.get('phase_index')
        if type(index) is int and 0<=index<len(phases):
            detail.update(phase=phases[index],metric=comp.get('limiting_metric'),peak=comp.get('peak'))
    return detail

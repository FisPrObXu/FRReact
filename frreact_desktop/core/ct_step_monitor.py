"""Read-only diagnostics from the accepted CT clock. Never promote a trial."""
from collections import deque
from pathlib import Path
import json
import re


def summary(root,accepted):
    if not accepted:
        return {}
    root=Path(root)
    def read(path):
        return json.loads(path.read_bytes())
    # Bound work per refresh even for multi-year histories. A partially
    # written final line belongs to a future refresh.
    with (root/'ledger.jsonl').open('rb') as f:
        f.seek(0,2)
        if f.tell()>256*1024:
            f.seek(-256*1024,2)
            f.readline()
        else:
            f.seek(0)
        rows=deque((json.loads(x) for x in f if x.endswith(b'\n')),maxlen=160)
    steps=[r for r in rows if r['event']=='ACCEPTED' and r['accepted_s']<=accepted]
    if not steps or steps[-1]['accepted_s']!=accepted:
        return {}
    last=steps[-1]
    ref=last['checkpoint']
    if not re.fullmatch('[0-9a-f]{32}',ref):
        raise ValueError('Invalid committed reference')
    data=read(root/'balances'/(ref+'.json'))
    if data['clock_s']!=accepted or data['checkpoint']!=ref:
        raise ValueError('Stale CT clock')
    c=data['reaction_clock']
    recent=steps[-12:]
    start=rows.index(recent[0])
    segment=list(rows)[start:rows.index(last)+1]
    cuts=[r for r in segment if r['event']=='REJECTED']
    span=accepted-recent[0]['accepted_s']
    wall=last['elapsed_s']-recent[0]['elapsed_s']
    dt=c['duration_s']
    return dict(checkpoint=ref,accepted_s=accepted,step_d=dt/86400,
                next_d=c['next_s']/86400,limiter=c.get('limiter'),
                policy=c.get('growth_policy'),quiet=c.get('quiet_commits'),wait=c.get('probe_wait'),
                effluent_change=c.get('effluent_change'),
                flushed_cutback=c.get('flushed_cutback',False),turnover=data['throughflow']['turnover'],
                phase_rate_change=c.get('phase_rate_change'),capacity=max(data['peak_capacity_fraction']),
                storage_residual_mol=max(map(abs,data['storage_residual_mol'])),
                calls=last.get('calls'),intervals=len(recent)-1,rejections=len(cuts),
                last_rejection=cuts[-1].get('error','')[:170] if cuts else None,
                seconds_per_day=wall*86400/span if span and wall>0 and
                    not any(r['event']=='RECOVERED' for r in segment) else None)


def describe(stats,en=False):
    if not stats:
        return ''
    label='Step' if en else '接受步长'
    next_label='Proposed' if en else '建议步长'
    turnover='pore volumes' if en else '个孔隙体积'
    rejects='rejections' if en else '次拒步'
    rate=stats['seconds_per_day']
    cost=(f" · {rate:.3g} s/d" if rate is not None else '')
    reasons={
        'flushed_cutback':('High water turnover','高换水量，限制增步'),
        'rate_probe':('Probing a longer step','试探增步'),
        'rate_sensitive':('Reaction rate sensitive to step size','反应速率对步长敏感'),
        'recover_interval':('Restoring step after a short interval','短步后恢复'),
        'new_feed':('New feed','开始供液或换液'),
        'transient':('Transient reaction','反应过渡期'),
        'varying':('Changing chemistry','化学状态变化'),
        'limited_capacity':('Pore capacity limit','孔容限制')}
    reason=stats['limiter']
    if reason in reasons:
        reason=reasons[reason][0 if en else 1]
    if stats.get('quiet') is not None and stats.get('wait'):
        reason+=(' · Quiet steps ' if en else ' · 连续稳定步数 ')+f"{stats['quiet']}/{stats['wait']}"
    if stats.get('phase_rate_change') is not None:
        reason+=(' · Mineral rate change ' if en else ' · 矿物速率变化 ')+f"{stats['phase_rate_change']:.2%}"
    return (f"{label} {stats['step_d']:.6g} d · {next_label} {stats['next_d']:.6g} d · "
            f"{stats['turnover']:.4g} {turnover} · {reason} · "
            f"{stats['rejections']} {rejects} / {stats['intervals']}"+cost)

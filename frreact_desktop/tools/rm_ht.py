"""Unified PhreeqcRM high-temperature CT entry. A run has its own immutable root."""
import argparse
from contextlib import chdir
from datetime import datetime, timezone
import json
from math import gcd
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from geochemistry.v250.ct_verification_store import load
from geochemistry.v250.ct_verification_store import hashfile
from geochemistry.v250.gem_system import require, fingerprint, canonical
from geochemistry.v250.rm_ht_database import VERSION
from frreact_desktop.core.geo_request import store, encode


def prepare(source,dest,ranks,stage_tp=()):
    from geochemistry.v250.rm_continuous import compile_history
    parent=load(source)
    require(source.stem==fingerprint(parent),'Input revision changed')
    d=compile_history(parent,stage_tp)
    p=d['plan']
    if ranks:
        require(ranks>0,'Invalid rank count')
        p['model']['ranks']=ranks
        resources=p['flow']['resources']
        resources['component_groups']=gcd(ranks,resources['component_groups'])
        d['model_sha256']=fingerprint(p)
        d['revision']='rev_'+d['model_sha256'][:16]
    name=fingerprint(d)
    from geochemistry.v250.rm_ht_plan import verify
    verify(json.loads(canonical(d)))
    root=dest/name
    root.mkdir(parents=True,exist_ok=True)
    path=root/(name+'.json')
    if path.exists():
        require(load(path)==d,'Changed frozen request')
    else:
        with path.open('xb') as f:f.write(canonical(d))
    print(path,flush=True)


def balance(cp, report):
    import numpy as np
    data=dict(report)
    interval=load(cp.directory/'interval.json')
    data.update(clock_s=cp.manifest['clock_s'],checkpoint=cp.manifest['id'],parent=interval['parent'],
                manifest_sha256=hashfile(cp.directory/'manifest.json'),
                advection={k:v for k,v in interval['transport'].items()
                           if k in ('names','inlet_mol','outlet_mol','residual_mol')})
    with np.load(cp.directory/'trial.npz',allow_pickle=False) as z:
        data['solid_mol']=z['solid_mol'].sum((0,1)).tolist()
        stored=z['storage_mol']
        data['mobile_mol']=stored[:cp.cells].sum(0).tolist()
        data['film_mol']=stored[cp.cells:].sum(0).tolist()
        if data['clock_s']:
            data['reaction_delta_mol']=z['reaction_delta_mol'].sum(0).tolist()
            data['max_checks']=np.abs(z['native_residuals']).max(axis=0).tolist()
    return data


def execute(root,until,max_rejections,probe_s=None,renewal=False,step_end=False):
    from mpi4py import MPI
    from geochemistry.v250.rm_ht_ct import HydrothermalWorld
    from geochemistry.v250.gem_production import run
    from project_results.store import _path_lock
    world=HydrothermalWorld(MPI.COMM_WORLD)
    if world.rank:
        world.serve()
        return
    try:
        d=load(root/(root.name+'.json'))
        require(root.name==fingerprint(d) and d['schema']==VERSION
                and d['plan']['model']['ranks']==world.size,'Changed request or wrong rank count')
        timer=monotonic()
        from geochemistry.v250 import (class_material, interface_domains, ct_throats, rm_ht_cell, rm_ht_plan,
                                       gem_coupling_clock, rm_ht_reaction, gem_production,
                                       common_feedback, rm_cycle, rm_cycle_contact, gem_amr)
        numerics={m.__name__:hashfile(Path(m.__file__)) for m in
                  (class_material,interface_domains,ct_throats,rm_ht_cell,rm_ht_plan,gem_coupling_clock,
                   rm_ht_reaction,gem_production,common_feedback,rm_cycle,rm_cycle_contact,gem_amr)}
        rejects=0
        from frreact_desktop.paths import VAR_DIR
        from frreact_desktop.core import ct_snapshots
        cat=None
        if renewal or step_end:
            require(not (renewal and step_end) and probe_s is None and until is not None and root.is_relative_to(
                Path(__file__).resolve().parents[2]/'frreact_core'/'.tmp'),
                'Reaction verification needs an isolated work directory and stop time')
        if probe_s is not None:
            require(until is not None and root.is_relative_to(
                Path(__file__).resolve().parents[2]/'frreact_core'/'.tmp'),
                'A probe needs an isolated work directory and a stop time')
        task='run_'+root.name[:16]
        if root.parent==VAR_DIR.resolve()/'requests/rm-ht':
            from frreact_desktop.core.catalog import Catalog
            from frreact_desktop.core import rm_ht_queue as queue
            from geochemistry.v250.rm_ht_plan import production_policy
            cat=Catalog()
            require(until is None and not max_rejections and queue.registered(cat,task)==d
                    and cat.get_run(task)['status']=='RUNNING','Use the production scheduler')
            policy=production_policy(d)
            renewal=policy==rm_cycle.VERSION
            step_end=policy==rm_cycle.STEP_END
        policy=rm_cycle.STEP_END if step_end else rm_cycle.VERSION if renewal else None
        restored=None
        def publish(cp,event,**detail):
            nonlocal rejects,restored
            clock=cp.manifest['clock_s'] if cp else 0
            ref=cp.manifest['id'] if cp else None
            if event=='RECOVERED' and (root/'ledger.jsonl').exists():
                with (root/'ledger.jsonl').open() as f:
                    for line in f:
                        past=json.loads(line)
                        if past['event']=='ACCEPTED' and past['checkpoint']==ref:
                            restored=ref
                            break
            if event=='ACCEPTED' and ref==restored:
                return
            row=dict(event=event,task=task,checkpoint=ref,accepted_s=clock,elapsed_s=monotonic()-timer,
                     at=datetime.now(timezone.utc).isoformat(),ranks=world.size,
                     step_policy=policy,
                     renewal_enabled=renewal,renewal_policy=rm_cycle.VERSION if renewal else None,
                     renewal_controller=rm_cycle.CONTROL if renewal else None,
                     numerical_sources=numerics,**detail)
            if cp and event in ('ACCEPTED','RECOVERED'):
                report=load(cp.directory/'feedback.json')
                if clock and policy:
                    control=report['reaction_clock']
                    integral=report.get('renewal',{})
                    row.update(duration_s=control['duration_s'],limiter=control['limiter'],
                               committed_policy=control.get('growth_policy'),
                               renewal_window=integral.get('window'),hold=control['hold'],
                               concentration_correction=max(integral.get('correction',[0.])),
                               max_cell_fraction=control['max_cell_reacted_fraction'],
                               max_budget_fraction=integral.get('budget',{}).get('max_budget_fraction'))
                row.update(bath=report['bath'],engine=report['engine'],
                           peak_local_fraction=report['peak_local_fraction'],
                           K_m2=report['after']['effective_K_m2'],next_s=report.get('reaction_clock',{}).get('next_s'),
                           calls=report.get('amr_native_calls',0))
                folder=root/'balances'
                folder.mkdir(exist_ok=True)
                path=folder/(ref+'.json')
                amounts=balance(cp,report)
                if not path.exists():store(path,encode(amounts))
                require(load(path)==amounts,'Changed accepted balance')
            row['elapsed_s']=monotonic()-timer
            with (root/'ledger.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
                f.flush()
                os.fsync(f.fileno())
            store(root/'status.json',encode(dict(row,live_snapshots=1)))
            if cat is not None and event in ('ACCEPTED','RECOVERED'):
                queue.update(cat,task,root,d,row)
                ct_snapshots.on_commit(cat,task,root,cp)
            print('RM_HT',event,clock,detail.get('trial_s'),round(row['elapsed_s'],3),
                  row.get('next_s'),row.get('calls'),str(detail.get('error',''))[:650],flush=True)
            if until is not None and cp and clock>=until and event in ('ACCEPTED','RECOVERED'):
                (root/'pause-after-commit').touch()
            if event=='REJECTED':
                rejects+=1
                if max_rejections and rejects>=max_rejections:
                    raise ValueError('Requested trial limit reached')
        with _path_lock(root/'service',wait_for_slot=False),world.activate():
            run(world,root,d,publish,stop_clock=until,probe_s=probe_s,
                observation=ct_snapshots.boundary(root,live=True),renewal=renewal,
                step_end_reaction=step_end)
    finally:
        world.dispatch('stop')


def serve(cat):
    from project_results.store import _path_lock
    from transport_runtime.slot import SLOT
    from geochemistry.v250.gem_production import check_step_space
    from frreact_desktop.core import rm_ht_queue as q
    from frreact_desktop.core.object_model import utc_now
    from .gem_worker_log import launch
    with _path_lock(q.ROOT/'queue',wait_for_slot=False):
        while True:
            row=q.head(q.rows(cat))
            if row is None:return
            task=row['id']
            root=q.ROOT/row['identity_hash']
            with _path_lock(q.gem_queue.global_pause().parent/'supervisor',wait_for_slot=True), \
                    _path_lock(SLOT,wait_for_slot=True):
                if q.gem_queue.global_pause().exists():return
                try:
                    with cat.transaction():
                        cat.execute('UPDATE runs SET status=status WHERE 0')
                        # The queue may have changed while waiting for the shared compute slot.
                        current=q.head(q.rows(cat))
                        if current is None or current['id']!=task:continue
                        r=cat.get_run(task)
                        if not r or r['status'] not in ('QUEUED','RUNNING'):continue
                        d=q.registered(cat,task)
                        if (root/'pause-after-commit').exists():
                            cat.execute("UPDATE runs SET status='PAUSED',updated=? WHERE id=?",(utc_now(),task))
                            continue
                        check_step_space(root)
                        cat.execute("UPDATE runs SET status='RUNNING',error='',updated=? WHERE id=?",(utc_now(),task))
                    args=['mpiexec','--bind-to','none','--oversubscribe','-n',str(d['plan']['model']['ranks']),
                          str(q.RUNTIME_HOME/'bin/frreact'),'native','rm-ht','run',str(root)]
                    env=dict(os.environ,MPI4PY_RC_INITIALIZE='1',MPI4PY_RC_FINALIZE='1')
                    code=launch(args,root,env)
                    if code:
                        with (root/'worker.log').open('rb') as f:
                            f.seek(max(0,os.fstat(f.fileno()).st_size-4096))
                            raise RuntimeError(f'MPI exit {code} '+f.read().decode(errors='replace'))
                    done=cat.get_run(task)['accepted_s']==d['schedule'][-1]['end_s']
                    require(done or (root/'pause-after-commit').exists(),'Unexpected early exit')
                    status='COMPLETED' if done else 'PAUSED'
                    with cat.transaction():
                        cat.execute("UPDATE runs SET status=?,updated=? WHERE id=?",(status,utc_now(),task))
                        if done:
                            cat.execute("UPDATE runs SET params_json=json_remove(params_json,'$.dispatch.after_success') "
                                        "WHERE solver=? AND json_extract(params_json,'$.dispatch.after_success')=?",
                                        (q.SOLVER,task))
                except Exception as exc:
                    error=q.gem_queue.failed_message(exc)
                    shared=error.startswith(q.gem_queue.COMMON_FAULT)
                    error=error.replace(q.gem_queue.COMMON_FAULT,'PhreeqcRM 共享运行环境故障',1)
                    cat.execute("UPDATE runs SET status='FAILED',updated=?,error=? WHERE id=?",(utc_now(),error,task))
                    print(error,flush=True)
                    if shared:return


def step_summary(root,task):
    """Monitor accepted intervals separately from retries and recovery readback."""
    from geochemistry.v250.rm_cycle import VERSION as renewal_policy
    data=dict(accepted_steps=0,integrated_steps=0,longest_s=0.,rejections=0,
              total_rejections=0,current_policy=None,policy_rejections=0,
              policy_steps=0,half_year_streak=0,
              consecutive_rejections=0,resolved_streak=0,rejected_wall_s=0.,last_accepted=None,last_rejection=None)
    path=root/'ledger.jsonl'
    if not path.exists():
        return data
    with path.open('rb') as lines:
        for line in lines:
            if not line.endswith(b'\n'):
                break
            record=json.loads(line)
            require(record['task']==task,'Unexpected task in CT ledger')
            event=record['event']
            if event=='REJECTED':
                data['total_rejections']+=1
            policy=record.get('step_policy')
            if not policy and record.get('renewal_enabled'):
                policy=record.get('renewal_policy') or renewal_policy
            # The loaded policy on a cold read can differ from the policy
            # that committed its parent. A restart by itself resets nothing.
            if policy!=data['current_policy']:
                data.update(current_policy=policy,policy_rejections=0,policy_steps=0,
                            half_year_streak=0,consecutive_rejections=0,resolved_streak=0)
            if not policy:
                continue
            if event=='REJECTED':
                data['policy_rejections']+=1
                data['half_year_streak']=0
                data['rejections']+=1
                data['consecutive_rejections']+=1
                data['rejected_wall_s']+=record.get('advance_s') or 0.
                data['last_rejection']={k:record.get(k) for k in
                    ('at','accepted_s','trial_s','error','failed_phase','renewal_failure')}
            elif event=='ACCEPTED' and record['accepted_s']>0:
                data['consecutive_rejections']=0
                data['policy_steps']+=1
                data['half_year_streak']=(data['half_year_streak']+1
                                          if record['duration_s']>=182.625*86400.-1.e-6 else 0)
                data['accepted_steps']+=1
                data['integrated_steps']+=int(bool(record['renewal_window']))
                data['resolved_streak']=(data['resolved_streak']+1 if record.get('renewal_enabled')
                                         and not record['renewal_window'] else 0)
                data['longest_s']=max(data['longest_s'],record['duration_s'])
                data['last_accepted']={k:record.get(k) for k in
                    ('at','checkpoint','accepted_s','duration_s','next_s','bath','calls','advance_s',
                     'limiter','hold','committed_policy','renewal_window','concentration_correction','max_cell_fraction',
                     'max_budget_fraction','peak_local_fraction','K_m2')}
    return data


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='action',required=True)
    init=sub.add_parser('prepare')
    init.add_argument('source',type=Path)
    init.add_argument('destination',type=Path)
    init.add_argument('--ranks',type=int)
    init.add_argument('--stage-tp', nargs=3, action='append', default=[],
                      metavar=('FEED','CELSIUS','MPA'),
                      help='SUPCRTBL_HT temperature and absolute pressure for a new stage. Repeat per feed.')
    worker=sub.add_parser('run')
    worker.add_argument('root',type=Path)
    worker.add_argument('--until-days',type=float)
    worker.add_argument('--probe-days',type=float,help='Isolated first-step proposal on restart')
    mode=worker.add_mutually_exclusive_group()
    mode.add_argument('--renewal',action='store_true',help='Test recurring feed quadrature in scratch space')
    mode.add_argument('--step-end',action='store_true',help='Test step-end reaction with numerical step growth in scratch space')
    worker.add_argument('--max-rejections',type=int,default=0)
    submit=sub.add_parser('submit')
    submit.add_argument('files',type=Path,nargs='+')
    submit.add_argument('--snapshots',help='Cumulative times, e.g. 10d,30d,0.5yr')
    schedule=sub.add_parser('schedule')
    schedule.add_argument('task')
    schedule.add_argument('times')
    sub.add_parser('snapshot').add_argument('task')
    sub.add_parser('monitor').add_argument('--hourly',action='store_true',
        help='Read committed histories hourly and update the local report until the queue finishes')
    sub.add_parser('status').add_argument('--steps',action='store_true',
        help='Print per-run adaptive step, cutback and conservation statistics in seconds as JSON lines')
    for name in ('service','start'):
        sub.add_parser(name)
    for name in ('pause','resume'):
        sub.add_parser(name).add_argument('task')
    sub.add_parser('resume-series',help='Resume in order, waiting for the first task to complete').add_argument('tasks',nargs='+')
    args=parser.parse_args()
    if args.action=='monitor':
        from .rm_ht_monitor import monitor
        monitor(step_summary,args.hourly)
        return
    if args.action=='prepare':
        source,dest=args.source.resolve(),args.destination.resolve()
        with TemporaryDirectory() as tmp,chdir(tmp):
            prepare(source,dest,args.ranks,args.stage_tp)
    elif args.action=='run':
        root=args.root.resolve(strict=True)
        with TemporaryDirectory(dir=root) as tmp,chdir(tmp):
            execute(root,None if args.until_days is None else 86400*args.until_days,args.max_rejections,
                    None if args.probe_days is None else args.probe_days*86400,args.renewal,args.step_end)
    else:
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core import rm_ht_queue as q
        cat=Catalog()
        from frreact_desktop.core import ct_snapshots
        if args.action=='submit':
            with cat.transaction():
                ids=[q.submit(cat,path,i) for i,path in enumerate(args.files)]
                if args.snapshots is not None:
                    for task in ids:
                        ct_snapshots.save_schedule(cat,task,args.snapshots)
            print(*ids,sep='\n')
        elif args.action=='snapshot':
            print(ct_snapshots.current(cat,args.task))
        elif args.action=='schedule':
            print(ct_snapshots.save_schedule(cat,args.task,args.times))
        elif args.action=='service':
            serve(cat)
        elif args.action=='start':
            q.wake()
        elif args.action=='resume-series':
            q.resume_series(cat,args.tasks)
        elif args.action=='status':
            jobs=q.rows(cat)
            positions={r['id']:i for i,r in enumerate((v for v in jobs if v['status']=='QUEUED'),1)}
            for r in jobs:
                if args.steps:
                    from geochemistry.v250.rm_ht_plan import production_policy
                    request=q.registered(cat,r['id'])
                    root=Path(r['output_dir'])
                    current=load(root/'status.json') if (root/'status.json').is_file() else {}
                    summary=step_summary(root,r['id'])
                    policy=production_policy(request)
                    print(json.dumps(dict(task=r['id'],sample=request['plan']['model']['sample'],
                        status=r['status'],queue_position=positions.get(r['id']),
                        after_success=cat.run_params(r['id']).get('dispatch',{}).get('after_success'),
                        accepted_s=r['accepted_s'],error=r['error'],
                        configured=bool(policy),configured_policy=policy,
                        loaded=current.get('step_policy',current.get('renewal_policy')),
                        controller=current.get('renewal_controller'),
                        event=current.get('event'),trial_s=current.get('trial_s'),**summary),allow_nan=False))
                    continue
                print(r['id'],r['name'],r['status'],r['accepted_s'],r['identity_hash'])
        else:
            q.control(cat,args.task,args.action)


if __name__=='__main__':
    main()

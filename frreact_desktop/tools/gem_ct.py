"""Native CT manager service and MPI entry point."""
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core import gem_queue as queue
from frreact_desktop.core.geo_request import store,encode,RUNTIME_HOME,VAR_DIR
from frreact_desktop.core.object_model import utc_now
from geochemistry.v250.ct_verification_store import load,hashfile
from geochemistry.v250.gem_system import fingerprint,require

ROOT = queue.ROOT
CONTROL = VAR_DIR/'run/verification-geohistory'


def rows(cat):
    return cat.query('SELECT id,status,name,identity_hash,accepted_s,error,params_json FROM runs WHERE solver=? '
            "ORDER BY json_extract(params_json,'$.dispatch.priority'),created,id",(queue.SOLVER,))


def worker(root):
    from mpi4py import MPI
    from geochemistry.v250.interior_seed import InteriorWorld
    from geochemistry.v250.gem_production import run
    from geochemistry.v250 import gem_numerics as controls
    world = InteriorWorld(MPI.COMM_WORLD)
    if world.rank:
        world.serve()
        return
    try:
        req = load(root/(root.name+'.json'))
        require(fingerprint(req)==root.name and world.size==30,'Wrong CT request')
        cat = Catalog()
        rid = 'run_'+root.name[:16]
        from frreact_desktop.core import ct_snapshots
        print('GEMS affinity acceptance log10 limit',controls.AFFINITY,flush=True)
        from geochemistry.v250.gem_node import ipm_controls
        from geochemistry.v250.petsc_coupling import CoupledWorld
        kinetics=req['plan'].get('mineral_kinetics') or {}
        from geochemistry.v250.gem_amr import VERSION as AMR
        mixed=kinetics.get('integrator')==AMR
        continuous=req['kind']=='history' and ('film_response' in kinetics or mixed)
        profile=dict(port_split=os.getenv("FRREACT_HYDRAULIC_PORT_SPLIT","1")!="0",
                     affinity_search_log10=controls.AFFINITY_SEARCH,
                     ph_export=controls.PH_EXPORT,ksp=CoupledWorld._ksp_tolerances(),
                     ipm={g:ipm_controls(v['binding']['system'],not kinetics)
                          for g,v in req['plan']['systems'].items()})
        if continuous:
            profile.update(integrator=kinetics['integrator'],
                           film_response=kinetics.get('film_response','PETSc + rapid exchange AMR'),
                           initialization=req['plan']['initialization'])
        print('GEMS worker numerical settings',profile,flush=True)
        def publish(cp,event,**detail):
            clock = cp.manifest['clock_s'] if cp else 0
            ref = cp.manifest['id'] if cp else None
            state = dict(at=utc_now(),task=rid,event=event,checkpoint=ref,accepted_s=clock,
                         affinity_limit_log10=controls.AFFINITY,**detail)
            if continuous:
                state['scenario']='持续供水情景'
            if event in ('TRIAL','RECOVERED'):
                state['worker_numerics']=profile
            if cp and event in ('ACCEPTED','RECOVERED'):
                report = load(cp.directory/'feedback.json')
                state.update(bath=report['bath'],K_m2=report['after']['effective_K_m2'],
                             delta_Pa=report['after']['required_pressure_drop_Pa'],
                             peak_local_fraction=report['peak_local_fraction'])
                if continuous and clock:
                    state.update(inlet_water_per_rock=report['cumulative_water_per_rock'],
                                 through_cells=report['throughflow']['through_cells'],
                                 co_located_fraction=report['replacement']['co_located_fraction'],
                                 kinetic_substeps=report['kinetic_substeps'])
                    if mixed:
                        state.update(amr_native_calls=report['amr_native_calls'],
                                     next_s=report['reaction_clock']['next_s'],
                                     limiter=report['reaction_clock']['limiter'])
                with cat.transaction():
                    cat.execute('UPDATE runs SET accepted_s=?,updated=? WHERE id=?',(clock,utc_now(),rid))
                    for i,s in enumerate(req['schedule']):
                        elapsed = min(clock,s['end_s'])-s['start_s']
                        if elapsed>0:
                            cat.execute('UPDATE run_stages SET accepted_s=? WHERE run_id=? AND seq=?',(elapsed,rid,i))
                        if clock==s['end_s']:
                            cat.execute('UPDATE run_stages SET checkpoint=? WHERE run_id=? AND seq=?',(ref,rid,i))
                if event=='ACCEPTED' and (clock==0 or clock in [s['end_s'] for s in req['schedule']]):
                    from frreact_desktop.core.gem_fields import register
                    register(cat,root,'A0' if not clock else report['bath'])
                if event=='ACCEPTED':
                    import numpy as np
                    interval = load(cp.directory/'interval.json')
                    amounts = {k:report[k] for k in ('components','bath_in_mol','bath_out_mol',
                        'storage_residual_mol','solid_phases','pore_after_m3','throat_fill_m3',
                        'throat_capacity_m3','free_water_change_kg','pressure_Pa')}
                    transport = interval['transport']
                    amounts['advection'] = {k:transport[k] for k in
                        ('names','inlet_mol','outlet_mol','residual_mol') if k in transport}
                    with np.load(cp.directory/'trial.npz') as z:
                        n = int(np.prod(cp.manifest['shape_zyx']))
                        amounts.update(solid_mol=z['solid_mol'].sum((0,1)).tolist(),
                            mobile_mol=z['storage_mol'][:n].sum(0).tolist(),
                            film_mol=z['storage_mol'][n:].sum(0).tolist())
                        if continuous:
                            amounts.update(scenario='持续供水情景',replacement=report['replacement'])
                            if clock:
                                amounts.update(reaction_delta_mol=z['reaction_delta_mol'].sum(0).tolist(),
                                        throughflow=report['throughflow'],
                                        cumulative_water_per_rock=report['cumulative_water_per_rock'])
                    amounts.update(clock_s=clock,checkpoint=ref,parent=interval['parent'],
                        manifest_sha256=hashfile(cp.directory/'manifest.json'),bath=report['bath'])
                    budget = root/'balances'/(ref+'.json')
                    if budget.exists():
                        require(load(budget)==amounts,'Changed accepted balance')
                    else:
                        store(budget,encode(amounts))
            with (root/'ledger.jsonl').open('a') as out:
                out.write(json.dumps(state,allow_nan=False)+'\n')
                out.flush()
                os.fsync(out.fileno())
            store(root/'status.json',encode(dict(state,live_snapshots=1)))
            if cp is not None and event=='ACCEPTED':
                ct_snapshots.on_commit(cat,rid,root,cp)
            print(state,flush=True)
        with world.activate():
            run(world,root,req,publish,observation=ct_snapshots.boundary(root,live=True))
    finally:
        world.dispatch('stop')


def serve(cat, retry=()):
    from project_results.store import _path_lock
    from transport_runtime.slot import SLOT
    with _path_lock(ROOT/('retry' if retry else 'queue'),wait_for_slot=False):
        seen = set()
        if retry:
            require(not (CONTROL/'pause-after-commit').exists(),'全局暂停中，禁止重试')
            with cat.transaction():
                hold=queue.held_by(rows(cat))
                require(not hold or tuple(retry)==(hold,), '先恢复共享故障原工单 '+str(hold))
                for rid in retry:
                    changed=cat.execute("UPDATE runs SET status='QUEUED',error='' WHERE solver=? AND id=? AND status='FAILED'",
                                       (queue.SOLVER,rid)).rowcount
                    require(changed==1,'Only failed requests may re-enter the queue')
        while True:
            jobs=rows(cat)
            if queue.held_by(jobs):
                return
            eligible = [r for r in jobs if r['status'] in ('RUNNING','QUEUED') and (not retry or r['id'] in retry and r['id'] not in seen)]
            if not eligible:
                break
            row = min(eligible,key=lambda r:r['status']!='RUNNING')
            rid = row['id']
            seen.add(rid)
            root = ROOT/row['identity_hash']
            with _path_lock(CONTROL/'supervisor',wait_for_slot=True), _path_lock(SLOT,wait_for_slot=True), \
                    _path_lock(root/'service',wait_for_slot=False):
                if cat.scalar('SELECT status FROM runs WHERE id=?',(rid,)) not in ('QUEUED','RUNNING'):
                    continue
                if queue.held_by(rows(cat)):
                    return
                if not retry:
                    pending = [r for r in rows(cat) if r['status'] in ('QUEUED','RUNNING')]
                    if pending and min(pending,key=lambda r:r['status']!='RUNNING')['id']!=rid:
                        continue
                if (CONTROL/'pause-after-commit').exists():
                    return
                if (root/'pause-after-commit').exists():
                    cat.execute("UPDATE runs SET status='PAUSED' WHERE id=?",(rid,))
                    continue
                try:
                    from geochemistry.v250.gem_production import check_step_space
                    check_step_space(root)
                    path = root/(root.name+'.json')
                    req = load(path)
                    require(fingerprint(req)==root.name and hashfile(path)==json.loads(row['params_json'])['input']['sha256']
                            and rid=='run_'+root.name[:16],'Changed frozen request')
                    with cat.transaction():
                        # Serialize the final claim with edits to the waiting order.
                        cat.execute('UPDATE runs SET status=status WHERE 0')
                        ready=[r for r in rows(cat) if r['status'] in ('RUNNING','QUEUED')]
                        if not any(r['id']==rid for r in ready):
                            continue
                        if not retry and min(ready,key=lambda r:r['status']!='RUNNING')['id']!=rid:
                            continue
                        cat.execute("UPDATE runs SET status='RUNNING',updated=?,error='' WHERE id=?",(utc_now(),rid))
                    args = ['mpiexec','--bind-to','none','--oversubscribe','-n','30',
                            str(RUNTIME_HOME/'bin/frreact'),'native','gem-worker',str(root)]
                    from frreact_desktop.tools.gem_worker_log import launch
                    env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                    prior_bytes=(root/'worker.log').stat().st_size if (root/'worker.log').exists() else 0
                    code=launch(args,root,env)
                    if code:
                        with (root/'worker.log').open('rb') as log:
                            log.seek(max(prior_bytes,os.fstat(log.fileno()).st_size-65536))
                            tail=log.read().decode(errors='replace')
                            marker=next((line for line in tail.splitlines() if any(
                                k in line.lower() for k in queue.RUNTIME_ERRORS)), '')
                            raise RuntimeError(f'MPI exit {code}  {marker}\n'+tail[-2400:])
                    done = load(root/'status.json')['accepted_s']==req['schedule'][-1]['end_s']
                    require(done or (root/'pause-after-commit').exists(),'Unexpected early exit')
                    status = 'COMPLETED' if done else 'PAUSED'
                    cat.execute('UPDATE runs SET status=?,updated=? WHERE id=?',(status,utc_now(),rid))
                except Exception as exc:
                    traceback.print_exc()
                    message=queue.failed_message(exc)
                    with cat.transaction():
                        cat.execute("UPDATE runs SET status='FAILED',updated=?,error=? WHERE id=?",(utc_now(),message,rid))
                        cat.audit('failure','run',rid,dict(request=row['identity_hash'],error=message,
                                  shared=message.startswith(queue.COMMON_FAULT)))


def main(action,*args):
    if action=='gem-kinetics':
        from .gem_kinetics import main as kinetics_main
        return kinetics_main(ROOT,args)
    if action=='gem-pressure-check':
        from .gem_pressure import launch
        if len(args)==3 and args[1]=='--storage-readback':
            return launch(args[0], saved=args[2], storage=True)
        if len(args)==3 and args[1]=='--readback':
            return launch(args[0], saved=args[2])
        require(len(args)==1, 'Specify one failed initial request')
        return launch(args[0])
    if action=='gem-pressure-worker':
        from .gem_pressure import worker as pressure_worker
        require(not args, 'Unexpected pressure worker arguments')
        return pressure_worker()
    if action=='gem-worker':
        return worker(Path(args[0]))
    cat = Catalog()
    if action=='gem-retry':
        require(args,'Specify failed tasks')
        return serve(cat,args)
    if action=='gem-service':
        return serve(cat)
    if action=='gem-register':
        samples = args[1:] or list(queue.SAMPLES)
        for sample in samples:
            rid = queue.revision(cat,sample)
            for kind in args[0].split(','):
                print(sample,rid,kind,queue.submit(cat,rid,kind),flush=True)
    elif action=='gem-start-pending':
        if not queue.held_by(rows(cat)) and not (CONTROL/'pause-after-commit').exists() and any(
                row['status'] in ('RUNNING','QUEUED') and
                not (ROOT/row['identity_hash']/'pause-after-commit').exists()
                for row in rows(cat)):
            queue.wake()
        return
    elif action=='gem-start':
        queue.wake()
    elif action=='gem-check-handoff':
        purpose,token,_=queue.handoff(cat,args)
        print(purpose,token,*args)
        return
    elif action=='gem-resume' and args[:1]==('--handoff',):
        require(len(args)>=3,'Specify handoff receipt and original run IDs')
        queue.resume_handoff(cat,args[2:],args[1])
    elif action in ('gem-resume','gem-pause'):
        require(len(args)==1,'Specify exactly one run ID')
        queue.control(cat,args[0],action[4:])
    elif action!='gem-status':
        raise ValueError('Unknown GEMS3K action')
    jobs=rows(cat)
    if queue.held_by(jobs):
        print(queue.COMMON_FAULT,queue.held_by(jobs))
    for row in jobs:
        print(row['id'],row['name'],row['status'],row['accepted_s'],row['identity_hash'])


if __name__=='__main__':
    main(*sys.argv[1:])

"""Execute registered finite chemistry on a measured OpenLB window."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from geochemistry.rc3.fluids import ATM_PA, bind_recipes, database, master_species
from geochemistry.rc3.phases import catalog
from geochemistry.rc3.runtime import engine_sha256
from geochemistry.v200.coupled_advance import ledger_matrix
from geochemistry.v200.simulation import registered_input
from project_results.store import ProjectResultStore, _path_lock, sha256_file
from project_results.workflow import WorkflowRegistry

from . import finite_phase_model, history, mineral_basis, phase_database
from .openlb_transient import advance_measured_frame
from .openlb_window_registry import DIAGNOSTIC, FIELD, GRAPH_FIELDS, SCHEMA, read


MODE = 'measured_openlb_window'
PRE_KINETIC_CONTROLS_MEASURED_SHA256 = '0bf7467451aa90c886acdd73b8f1b75d39ca36d6ac500a9c3cd4c3b46650846c'
PRE_CVODE_MEASURED_SHA256 = '6a8a7cc9a8f014f7f0817bdd1ddeef244d2a619e8c2820c67b85801eaf1aaede'
PLAN_FILE = 'diagnostics/history_plan.json'


def fingerprints(integrator='rk', controls=None, *, basis=mineral_basis.LEGACY):
    base=Path(__file__).parent
    files=(Path(__file__),base/'openlb_transient.py',Path(history.__file__))
    if basis!=mineral_basis.LEGACY:
        files += (Path(mineral_basis.__file__),)
    fingerprints={p.name:sha256_file(p) for p in files}
    if integrator=='cvode' or controls:
        fingerprints.update(history.finite_kernel_fingerprints(bool(controls)))
    return fingerprints


def same_workflow(plan):
    integrator=finite_phase_model.kinetic_integrator(plan)
    controls=finite_phase_model.kinetic_controls(plan)
    basis=mineral_basis.from_metadata(plan)
    current=fingerprints(integrator,controls,basis=basis)
    if plan['code_sha256']==current:
        return True
    before_directed_grid=current|{'openlb_window_run.py':'9929c27427bd02980342a9ae27798e58ef548aaf0c5152c9414243faaf8ba203',
                                  'history.py':history.PRE_DIRECTED_GRID_HISTORY_SHA256}
    if plan['code_sha256']==before_directed_grid:
        return True
    before_regional_axis=current|{'openlb_window_run.py':'bf88b171812d9f02899aa180cc585cf4dac5eebf8020199c5b15400995e694a8',
                                  'history.py':history.PRE_REGIONAL_AXIS_HISTORY_SHA256}
    if plan['code_sha256']==before_regional_axis:
        return True
    before_native_axis=current|{'openlb_window_run.py':'476c5e34cf8bb1d777c9cc9ffe180de64ccd3e962d4ef2b6fec3d80afc57ae6c',
                                'history.py':history.PRE_NATIVE_AXIS_HISTORY_SHA256}
    if plan['code_sha256']==before_native_axis:
        return True
    if basis!=mineral_basis.LEGACY:
        return False
    before_gypsum=current|{'openlb_window_run.py':'3577ac8d40963931a51a5e1edd344eadb7ec420fc5e12ce17c374559c909d7f9',
                           'history.py':history.PRE_GYPSUM_HISTORY_SHA256}
    if plan['code_sha256']==before_gypsum:
        return True
    before_coarse=current|{'openlb_window_run.py':'a7e4c4a847b4c00e05eba52b3be4b2f4c3fb1704b91643af582d5b68fee1d3c7',
                           'history.py':history.PRE_PROJECT_COARSE_HISTORY_SHA256}
    if plan['code_sha256']==before_coarse:
        return True
    if controls:
        return False
    recent=current|{Path(__file__).name:PRE_KINETIC_CONTROLS_MEASURED_SHA256,
                    'history.py':history.PRE_KINETIC_CONTROLS_HISTORY_SHA256}
    if plan['code_sha256']==recent:
        return True
    prior=current|{Path(__file__).name:PRE_CVODE_MEASURED_SHA256,
                   'history.py':history.PRE_CVODE_WORKFLOW_SHA256}
    return integrator=='rk' and plan['code_sha256']==prior


def save_plan(store, project, grid, name, chemistry, events, *, workers=1):
    """Freeze chemistry and integer measured frame boundaries in an ordinary history plan."""
    if not isinstance(name,str) or not name.strip() or len(name)>100:
        raise ValueError('Choose a history name')
    if type(workers) is not int or not 1<=workers<=16:
        raise ValueError('The registered native chemistry runtime uses 1 to 16 workers')
    reg=WorkflowRegistry(store,project)
    field_ref,_=registered_input(reg,grid,FIELD)
    info_ref,p=registered_input(reg,grid,DIAGNOSTIC)
    meta=read(p)
    if meta.get('model_schema')!=SCHEMA:
        raise ValueError('Choose a registered measured OpenLB window')
    basis=mineral_basis.from_metadata(meta)
    db=chemistry['database']
    if db not in phase_database.SUPPORTED:
        raise ValueError('Choose a registered reaction database')
    if meta.get('basis_database',db)!=db:
        raise ValueError('The reaction database must match the registered solid basis')
    fluid=chemistry['fluids']
    initial=chemistry['initial_fluid']
    active=chemistry['equilibrium_phases']
    if (initial not in fluid or not active or len(set(active))!=len(active)
            or not set(active)<=basis.keys()):
        raise ValueError('Declare the initial fluid and finite equilibrium phases')
    kinetics=(finite_phase_model.normalize_kinetics(chemistry['kinetic_phases'],basis,active)
              if chemistry.get('kinetic_phases') else {})
    integrator=finite_phase_model.kinetic_integrator(chemistry)
    controls=finite_phase_model.kinetic_controls(chemistry)
    if not events:
        raise ValueError('Partition the recorded frames into fluid events')
    begin=0
    schedule=[]
    dt=meta['step_duration_s']
    for event in events:
        count=event['frames']
        temperature,pressure=event['temperature_C'],event['absolute_pressure_Pa']
        if (type(count) is not int or count<1 or event['feed'] not in fluid
                or type(temperature) not in (int,float) or not 0<=temperature<=300
                or type(pressure) not in (int,float) or not np.isfinite(pressure) or pressure<=0
                or not isinstance(event['name'],str) or not event['name'].strip()):
            raise ValueError('Provide measured frame count, inlet, temperature and pressure per event')
        end=begin+count
        schedule.append(dict(name=event['name'].strip(),feed=event['feed'],start_frame=begin,end_frame=end,
            temperature_C=float(temperature),absolute_pressure_Pa=float(pressure),duration_s=count*dt,
            driving_Pa=meta['hydraulic']['driving_Pa']))
        begin=end
    if begin!=len(meta['frames']):
        raise ValueError('Event frames must cover the registered measured window exactly once')
    pins={f'results/{grid}/{r["path"]}':r['sha256'] for r in (field_ref,info_ref)}
    plan=store.create_run(project,scenario_id=history.PLAN,run_type='analysis',title=name.strip(),
        parameters={'source_run_id':grid}, input_hashes=pins,status='RUNNING')['run_id']
    doc=dict(run=plan,name=name.strip(),source_run_id=grid,hydraulic_feedback=MODE,
       events=schedule,initial_fluid=initial,fluid_library=fluid,database_id=db,database_sha256=database(db)[1],
       phase_molar_volume_cm3_mol=basis,equilibrium_phases=active,kinetic_phases=kinetics,
       scope='Measured flow replay using stage-prescribed temperature and absolute pressure.',
       workers=workers,kinetic_integrator=integrator,code_sha256=fingerprints(integrator,controls,basis=basis))
    doc.update(mineral_basis.copied_declarations(meta))
    if controls:
        doc['kinetic_controls']=controls
    try:
        store.save_diagnostic(project,plan,'history_plan.json',doc)
        store.update_run(project,plan,status='COMPLETED',scientific_validity={'state':'REGISTERED_SCENARIO'})
    except Exception as error:
        store.update_run(project,plan,status='FAILED',error=str(error))
        raise
    return plan


def queue(store, project, plan):
    reg=WorkflowRegistry(store,project)
    plan_ref,file=registered_input(reg,plan,PLAN_FILE)
    scope=read(file)
    if scope.get('hydraulic_feedback')!=MODE or not same_workflow(scope):
        raise ValueError('Select a measured history registered to the current replay code')
    grid=scope['source_run_id']
    pins={f'results/{plan}/{plan_ref["path"]}':plan_ref['sha256']}
    for path in (FIELD,DIAGNOSTIC):
        ref,_=registered_input(reg,grid,path)
        key=f'results/{grid}/{ref["path"]}'
        if ref['sha256']!=store.read_manifest(project,plan)['input_hashes'][key]:
            raise ValueError('Measured grid changed after history registration')
        pins[key]=ref['sha256']
    return store.create_run(project,scenario_id=history.RUN,run_type='reactive',title=scope['name'],
        status='QUEUED',input_hashes=pins,parameters={'source_run_id':plan,'source_grid_run_id':grid,
            'hydraulic_mode':MODE,'engine_sha256':engine_sha256()})['run_id']


def totals(values, owners, count):
    grouped=np.zeros((count,values.shape[1]))
    np.add.at(grouped,owners,values)
    return grouped


def apply_capacity(engine, volume, bulk):
    if np.any(~np.isfinite(volume)|(volume<=0)|(volume>bulk*(1.+1e-12))):
        raise ValueError('Native reaction state leaves the registered liquid pore domain')
    engine.check(engine.rm.SetPorosity(np.minimum(volume/bulk,1.)),'update measured reaction pore volume')


def execute(store, project, run, *, max_events=None):
    """Run to completion or yield at a committed stage boundary."""
    if max_events is not None and (type(max_events) is not int or max_events < 1):
        raise ValueError('An execution slice must allow at least one event')
    reg=WorkflowRegistry(store,project)
    lock=store.run_dir(project,run)/'execution'
    with _path_lock(lock):
        record=store.read_manifest(project,run)
        param=record['parameters']
        if (record['status'] not in ('QUEUED','INTERRUPTED') or param.get('hydraulic_mode')!=MODE
                or param['engine_sha256']!=engine_sha256()):
            raise ValueError('Select a queued or interrupted measured history using its registered engine')
        store.update_run(project,run,status='RUNNING',error=None,pid=os.getpid())
        try:
            run_checked(reg,run,record,max_events)
        except Exception as error:
            store.update_run(project,run,status='FAILED',error=str(error),pid=None)
            raise


def run_checked(reg, run, record, max_events):
    store,project=reg.store,reg.project_id
    param=record['parameters']
    plan_id,grid=param['source_run_id'],param['source_grid_run_id']
    found={}
    for owner,name in ((plan_id,PLAN_FILE),(grid,DIAGNOSTIC),(grid,FIELD)):
        ref,p=registered_input(reg,owner,name)
        if record['input_hashes'][f'results/{owner}/{ref["path"]}']!=ref['sha256']:
            raise ValueError('Frozen measured execution inputs changed')
        found[name]=p
    plan,meta=read(found[PLAN_FILE]),read(found[DIAGNOSTIC])
    db=plan['database_id']
    if not same_workflow(plan) or plan['database_sha256']!=database(db)[1]:
        raise ValueError('Reaction code or database differs from the frozen plan')
    with np.load(found[FIELD],allow_pickle=False) as packed:
        a={key:packed[key] for key in packed.files}
    basis=mineral_basis.from_source(a)
    phases=tuple(basis)
    if basis!=mineral_basis.from_metadata(plan) or basis!=mineral_basis.from_metadata(meta):
        raise ValueError('Measured input uses a different finite mineral assembly')
    owners=a['regional_components']
    components=meta['water_components']
    stock,bulk,volume=a['stock_mol'],a['bulk_m3'],a['water_m3']
    dry=a['inaccessible_stock_mol']
    vm=mineral_basis.volumes(basis)
    mapped=phase_database.aliases(db,phases)
    native=tuple(mapped[p] for p in phases)
    recipes=list(plan['fluid_library'].values())
    bound=bind_recipes(db,recipes,component_h2o=True,preserve_native=
        db==phase_database.THERMODDEM and all('prepared_solution_raw' in r for r in recipes))
    engine=finite_phase_model.assemble(native,recipes,plan['initial_fluid'],
            [mapped[p] for p in plan['equilibrium_phases']],
            {mapped[k]:v for k,v in plan['kinetic_phases'].items()},None,stock,bulk,volume,
            database_id=db,threads=plan['workers'],integrator=finite_phase_model.kinetic_integrator(plan),
            controls=finite_phase_model.kinetic_controls(plan))
    try:
        integrate(reg,run,record,meta,plan,a,engine,bound,owners,components,stock,bulk,volume,dry,vm,phases,native,
                  max_events=max_events)
    finally:
        engine.close()


def integrate(reg,run,record,meta,plan,a,engine,bound,owners,components,stock,bulk,volume,dry,vm,phases,native,*,max_events):
    store,project=reg.store,reg.project_id
    db=plan['database_id']
    comps=engine.components
    species,aq,rock=ledger_matrix(comps,native,catalog(db))
    atoms=master_species(database(db)[0])|{'H':1.00794,'O':15.9994,'Charge':0.}
    molar_kg=aq@np.array([atoms[key] for key in species])*1e-3
    solid_mass=np.array([atoms[key] for key in species])@rock.T
    h2o=comps.index('H2O')
    mw=float(np.asarray(engine.rm.GetGfw())[h2o])*1e-3
    vectors={k:np.array([v['concentration_mol_L'].get(c,0.) for c in comps]) for k,v in bound['recipes'].items()}
    real=np.array([name!='Charge' for name in species])
    dt,rho=meta['step_duration_s'],meta['density_kg_m3']
    moles=engine.concentration()*(1000.*volume[:,None])
    initial=totals(moles@aq+stock@rock,owners,components)
    water_initial=totals(moles[:,[h2o]]*mw,owners,components).ravel()
    reacted=np.zeros(len(owners))
    incoming=np.zeros((components,len(comps)))
    outgoing=np.zeros_like(incoming)
    rows=[]
    index=record.get('completed_stage_index')
    if index is not None:
        prefix=f'fields/stage-{index:02d}/'
        _,state=registered_input(reg,run,prefix+'state.npz')
        with np.load(state,allow_pickle=False) as packed:
            volume=packed['water_volume_m3'].copy()
        apply_capacity(engine,volume,bulk)
        state,last=history._reopen_snapshot(reg,run,index,engine)
        moles=state['concentration_mol_L']*(1000.*volume[:,None])
        stock=state['stock_mol']
        initial,water_initial,reacted,incoming,outgoing=(state[k] for k in
            ('component_initial_elements_mol','component_initial_water_kg','water_reaction_kg','component_inlet','component_outlet'))
        rows=[history._read(reg,run,f'fields/stage-{i:02d}/ledger.json') for i in range(index+1)]

    def snapshot(n,label,feed,when,end_frame,received_m3,answer,frame_error):
        owned=totals(moles@aq+stock@rock,owners,components)
        residual=owned-initial-(incoming-outgoing)@aq
        scale=np.maximum(np.abs(initial)+np.abs(incoming@aq),1e-12)
        relative=float(np.max(abs(residual[:,real])/scale[:,real]))
        water=totals(moles[:,[h2o]]*mw,owners,components).ravel()
        water_res=water-water_initial-(incoming[:,h2o]-outgoing[:,h2o])*mw-totals(reacted[:,None],owners,components).ravel()
        water_rel=float(np.max(np.abs(water_res)/np.maximum(water_initial,1e-20)))
        if (relative>2e-8 or water_rel>2e-10 or
                np.any(np.abs(residual[:,~real])>1e-12)):
            raise ValueError(f'Measured native water or element ledger failed at {when:g} s')
        sum_stock=stock.sum(axis=0)+dry.sum(axis=0)
        minerals=[dict(phase=p,mol=float(n),mass_g=float(n*g),volume_m3=float(n*v))
                  for p,n,g,v in zip(phases,sum_stock,solid_mass,vm,strict=True)]
        absolute_elements=moles.sum(axis=0)@aq+sum_stock@rock
        elements=[dict(element=e,total_mol=float(value),residual_mol=float(delta))
                  for e,value,delta in zip(species,absolute_elements,residual.sum(axis=0),strict=True)]
        row=dict(stage_index=n,stage=label,feed=feed,time_s=when,end_frame=end_frame,
                 elapsed_s=when,aqueous_water_kg=float(water.sum()),pore_capacity_m3=float(volume.sum()),
                 cumulative_water_in_m3=received_m3,cumulative_PV=received_m3/float(a['water_m3'].sum()),
                 pH_median=float(np.median(answer['pH'])) if answer is not None else None,
                 element_max_relative_residual=relative,water_max_relative_residual=water_rel,
                 measured_storage_max_residual_kg=frame_error,elements=elements,phases=minerals)
        saved=dict(inlet=incoming.sum(axis=0),outlet=outgoing.sum(axis=0),initial_inventory=initial.sum(axis=0),
                   regional_cell=a['regional_cell'],water_volume_m3=volume,water_reaction_kg=reacted,
                   component_initial_elements_mol=initial,component_initial_water_kg=water_initial,
                   component_inlet=incoming,component_outlet=outgoing)
        if answer is not None:
            saved.update({k:answer[k] for k in ('pH','native_extra','native_solution_scalars')})
        history._save_snapshot(store,project,run,n,a,engine,moles/(1000.*volume[:,None]),stock,row,saved)
        rows.append(row)

    def react(when,duration):
        nonlocal moles,stock,volume
        before=moles[:,h2o]*mw
        ans=engine.run(moles/(1000.*volume[:,None]),when,duration)
        stock=ans['stock_mol']
        result=ans['c']*(1000.*volume[:,None])
        native_water=ans['native_solution_scalars'][:,2]/engine.scaling.factor
        np.testing.assert_allclose(result[:,h2o]*mw,native_water,rtol=2e-10,atol=1e-19)
        reacted[:]+=native_water-before
        volume=bulk-stock@vm
        apply_capacity(engine,volume,bulk)
        moles=engine.concentration()*(1000.*volume[:,None])
        np.testing.assert_allclose(moles,result,rtol=2e-9,atol=2e-19)
        return ans

    if index is None:
        snapshot(0,'Before equilibration',None,0.,0,0.,None,0.)
        store.save_diagnostic(project,run,'bound_fluid_endmembers.json',bound)
        index=0
    if index==0:
        ans=react(0.,0.)
        snapshot(1,'After equilibration',None,0.,0,0.,ans,0.)
        index=1
    received=rows[-1]['cumulative_water_in_m3']
    for offset,event in enumerate(plan['events'][index-1:]):
        if offset==max_events or (store.run_dir(project,run)/'stop.request').exists():
            store.update_run(project,run,status='INTERRUPTED',pid=None)
            return
        if event['start_frame']!=rows[-1]['end_frame']:
            raise ValueError('The stored checkpoint no longer matches its frame index')
        feed=event['feed']
        engine.check(engine.rm.SetTemperature(np.full(len(owners),event['temperature_C'])),'stage temperature')
        engine.check(engine.rm.SetPressure(np.full(len(owners),event['absolute_pressure_Pa']/ATM_PA)),'stage pressure')
        frame_error=0.
        for frame in range(event['start_frame'],event['end_frame']):
            prefix=f'frame_{frame:06d}_'
            graph=SimpleNamespace(**{key:a[prefix+key] for key in GRAPH_FIELDS})
            moles,inc,out,error=advance_measured_frame(graph,moles,molar_kg,vectors[feed],dt,rho,
                                                       a[prefix+'storage_kg'],owners=owners)
            incoming+=inc
            outgoing+=out
            received+=meta['frames'][frame]['water_in_m3_s']*dt
            frame_error=max(frame_error,error)
        when=event['end_frame']*dt
        ans=react(when,event['duration_s'])
        snapshot(index+1+offset,event['name'],feed,when,event['end_frame'],received,ans,frame_error)
    publish_result(store,project,run,plan,meta,rows,engine.rm.GetThreadCount())


def publish_result(store,project,run,plan,meta,rows,workers):
    store.save_diagnostic(project,run,'history_result.json',dict(run=run,plan=plan['run'],source_grid=plan['source_run_id'],
        source_openlb_run=meta['source_openlb_run'],completed_time_s=rows[-1]['time_s'],expected_time_s=meta['elapsed_s'],
        stages=rows,element_max_relative_residual=max(r['element_max_relative_residual'] for r in rows),
        water_max_relative_residual=max(r['water_max_relative_residual'] for r in rows),
        measured_storage_max_residual_kg=max(r['measured_storage_max_residual_kg'] for r in rows),
        database_sha256=plan['database_sha256'],kinetic_integrator=finite_phase_model.kinetic_integrator(plan),
        **({'kinetic_controls':plan['kinetic_controls']} if 'kinetic_controls' in plan else {}),
        **mineral_basis.metadata(mineral_basis.from_metadata(plan)),
        **mineral_basis.copied_declarations(plan),
        native_workers=workers,hydraulic_mpi_ranks=meta['hydraulic_mpi_ranks'],
        hydraulic_mode=MODE,water_components=meta['water_components'],reportable_history=False,
        restrictions=['The fixed measured window is replayed at prescribed stage conditions.']))
    store.update_run(project,run,status='COMPLETED',pid=None,error=None,
                     scientific_validity={'state':'MEASURED_WINDOW_REPLAY_VERIFIED'})


def recover_export(store,project,run,original_source):
    """Recover the first release's final-manifest field error using its registered snapshots."""
    reg=WorkflowRegistry(store,project)
    with _path_lock(store.run_dir(project,run)/'execution'):
        record=store.read_manifest(project,run)
        p=record['parameters']
        if (record['status']!='FAILED' or record['error']!="'source_grid_run_id'"
                or p.get('hydraulic_mode')!=MODE or record.get('pid') is not None):
            raise ValueError('Select the stopped measured-window run with the known final-export error')
        plan_id,grid=p['source_run_id'],p['source_grid_run_id']
        inputs={}
        for owner,path in ((plan_id,PLAN_FILE),(grid,DIAGNOSTIC),(grid,FIELD)):
            ref,file=registered_input(reg,owner,path)
            if ref['sha256']!=record['input_hashes'][f'results/{owner}/{path}']:
                raise ValueError('Frozen input no longer matches the original run')
            inputs[path]=file
        plan,meta=read(inputs[PLAN_FILE]),read(inputs[DIAGNOSTIC])
        expected=fingerprints() | {Path(__file__).name:original_source,
                                   'history.py':history.PRE_CVODE_WORKFLOW_SHA256}
        if (plan['code_sha256']!=expected or plan['source_run_id']!=grid or
                plan['database_sha256']!=database(plan['database_id'])[1]):
            raise ValueError('The frozen chemistry or calculation revision differs from the original run')
        end_frames=[0,0,*(event['end_frame'] for event in plan['events'])]
        if record['completed_stage_index']!=len(end_frames)-1 or end_frames[-1]!=len(meta['frames']):
            raise ValueError('A final chemical checkpoint is missing')
        rows=[]
        for index,frame in enumerate(end_frames):
            prefix=f'fields/stage-{index:02d}/'
            for member in ('state.npz','native/checkpoint.json','native/engine.raw'):
                registered_input(reg,run,prefix+member)
            row=history._read(reg,run,prefix+'ledger.json')
            if (row['stage_index']!=index or row['end_frame']!=frame
                    or row['time_s']!=frame*meta['step_duration_s']
                    or not 0<=row['element_max_relative_residual']<=2e-8
                    or not 0<=row['water_max_relative_residual']<=2e-10):
                raise ValueError('Registered output cannot certify the original checkpoint')
            rows.append(row)
        store.save_diagnostic(project,run,'history_export_recovery.json',dict(
            original_error=record['error'],original_workflow_sha256=original_source,
            recovery_workflow_sha256=sha256_file(Path(__file__)),last_checkpoint=record['completed_stage_index'],
            chemistry_reexecuted=False))
        publish_result(store,project,run,plan,meta,rows,plan['workers'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('project')
    cli.add_argument('grid')
    cli.add_argument('plan_input',type=Path)
    cli.add_argument('--projects-root',type=Path)
    args=cli.parse_args()
    store=ProjectResultStore(args.projects_root)
    spec=read(args.plan_input)
    plan=save_plan(store,args.project,args.grid,spec['name'],spec['chemistry'],spec['events'],workers=spec.get('workers',1))
    run=queue(store,args.project,plan)
    print('Measured native history',run,flush=True)
    execute(store,args.project,run)


if __name__=='__main__':
    main()

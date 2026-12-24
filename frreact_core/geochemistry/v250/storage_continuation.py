"""Continue a registered reaction checkpoint using local compressible storage."""
import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from geochemistry.rc3.fluids import ATM_PA
from geochemistry.rc3.phases import catalog
from geochemistry.rc3.reaction import ReactionModule, Scaling
from geochemistry.v200.coupled_advance import ledger_matrix
from geochemistry.v200.frozen_exponential import ExponentialTransport
from geochemistry.v200.simulation import registered_input
from project_results import ProjectResultStore
from project_results.store import _path_lock, sha256_file
from project_results.workflow import WorkflowRegistry

from . import directed_faces, history, project_pipeline, water_capacity

SCENARIO = 'v250_local_dynamic_storage'


def _pore(bulk, stock):
    return bulk-stock @ (np.array(list(history.VM.values()))*1e-6)


def _set_capacity(engine, volume, bulk, pressure):
    phi=volume/bulk
    if not np.all(np.isfinite(phi)&(phi>0)&(phi<=1.+1e-12)):
        raise ValueError('Reaction left the positive saturated pore-volume domain')
    engine.check(engine.rm.SetPorosity(np.minimum(phi,1.)), 'dynamic pore volume')
    engine.check(engine.rm.SetPressure(pressure/ATM_PA), 'single-phase local storage pressure')


def _scaled_concentration(engine, before, previous_volume, volume):
    after=engine.concentration()
    expected=before*previous_volume[:, None]/volume[:, None]
    if not np.allclose(after,expected,rtol=2e-10,atol=1e-11):
        raise ValueError('Changing volume altered native absolute component inventories')
    return after


def _engine(plan, source, workers):
    stock=source['stock_mol']
    bulk,fixed=source['bulk_m3'].ravel(),source['water_m3'].ravel()
    phases=tuple(history.VM)
    active=set(plan['equilibrium_phases'])
    definitions=[{p:{'reaction_mode':'equilibrium' if p in active else 'inert'}
                  for j,p in enumerate(phases) if stock[i,j]>0 or p in active} for i in range(fixed.size)]
    initial=(plan.get('configured') or {}).get('initial_fluid','A')
    return ReactionModule(plan['database_id'],list(plan['fluid_library'].values()),[initial]*fixed.size,
                         Scaling.create(bulk,fixed,bulk/fixed),phases,stock,np.zeros_like(stock),definitions,
                         stock_units=0,component_h2o=True,native_solution_scalars=True,
                         diagnostic_native_extra=('-LA("e-")','TC'),native_threads=workers,
                         component_basis_phases=phases)


def verify_checkpoint(db, project, run):
    reg=WorkflowRegistry(db,project)
    record=db.read_manifest(project,run)
    if record['scenario_id']!=SCENARIO or record['status']!='COMPLETED':
        raise ValueError('Select a completed dynamic storage result')
    stage=record['completed_stage_index']
    parameters=record['parameters']
    parent=db.read_manifest(project,parameters['source_run_id'])['parameters']
    plan=history._read(reg,parent['source_run_id'],'diagnostics/history_plan.json')
    _,grid=registered_input(reg,parent['source_grid_run_id'],'fields/initial_grid.npz')
    with np.load(grid,allow_pickle=False) as packed:
        source={key:packed[key] for key in packed.files}
    _,path=registered_input(reg,run,f'fields/stage-{stage:02d}/state.npz')
    with np.load(path,allow_pickle=False) as arrays:
        volume,pressure,solvent=(arrays[key] for key in ('water_volume_m3','pressure_Pa','water_kg'))
    with closing(_engine(plan,source,parameters['settings']['workers'])) as engine:
        _set_capacity(engine,volume,source['bulk_m3'].ravel(),pressure)
        _,row=history._reopen_snapshot(reg,run,stage,engine)
        clock=engine.time
        if not np.isclose(clock,row['time_s'],rtol=0,atol=1e-12):
            raise ValueError('Fresh native restart did not restore the same clock')
        h2o=engine.components.index('H2O')
        mw=np.asarray(engine.rm.GetGfw())[h2o]*1e-3
        native_water=engine.concentration()[:,h2o]*1000.*volume*mw
        if not np.allclose(native_water,solvent,rtol=2e-10,atol=1e-18):
            raise ValueError('Fresh native restart did not restore the same water mass')
    evidence=dict(stage=stage,independent_native_module=True,checkpoint_time_s=row['time_s'],
        max_cell_water_difference_kg=float(np.max(np.abs(native_water-solvent))),volume_m3=float(volume.sum()),
        pressure_Pa_range=[float(pressure.min()),float(pressure.max())],
        native_time_s=clock,verifier_sha256=sha256_file(Path(__file__)))
    db.save_diagnostic(project,run,'storage_checkpoint_verification.json',evidence)
    return evidence


def _resolved_faces(reg, parent, stage, grid, source, feedback, inputs):
    info_artifact='diagnostics/initial_grid.json'
    if feedback:
        row=reg.store.read_manifest(reg.project_id,feedback)
        parents=row['parameters']
        if (row['scenario_id']!='v250_fine_feedback_projection' or row['status']!='COMPLETED'
                or parents['source']!=parent or parents['stage']!=stage):
            raise ValueError('R1-fine field must come from the exact source reactor checkpoint')
        ref_name='diagnostics/fine_feedback_result.json'
        ref=history._read(reg,feedback,ref_name)
        path,digest=ref['face_array'],ref['face_array_sha256']
        inputs[f'results/{feedback}/{ref_name}']=registered_input(reg,feedback,ref_name)[0]['sha256']
    else:
        info=history._read(reg,grid,info_artifact)['hydraulic']
        path,digest=info['path'],info['sha256']
    native=project_pipeline.ROOT/path
    if sha256_file(native)!=digest:
        raise ValueError('Registered native face-array checksum mismatch')
    grid_info=history._read(reg,grid,info_artifact)
    inputs[f'results/{grid}/{info_artifact}']=registered_input(reg,grid,info_artifact)[0]['sha256']
    with np.load(native,allow_pickle=False) as kernel:
        fields=directed_faces.project(kernel,source['water_m3'].shape,grid_info['factor'])
        _,qin,qout,_=directed_faces.as_graph(source['water_m3'],fields)
        if not np.isclose(qin,float(kernel['qin']),rtol=1e-5,atol=0):
            raise ValueError('Resolved directions disagree with the archived terminal flux')
    spacing=[grid_info['native_coordinates']['spacing'][i]*grid_info['factor'] for i in (2,1,0)]
    return fields,spacing,dict(path=path,sha256=digest,flow_id=feedback,reference_Q_m3_s=qin,
                              aggregate_Q_out_m3_s=qout,faces=directed_faces.diagnostics(fields))


def continue_history(db, project, parent, stage, settings):
    """Use a known fixed-water checkpoint to start a local sealed-storage sensitivity.

    The constitutive storage update communicates directly with native RM.
    Prescribed, balanced advective flux at open events is optional. It does
    not solve pressure redistribution or the hydraulic response to storage.
    """
    reg=WorkflowRegistry(db,project)
    record=db.read_manifest(project,parent)
    if record['scenario_id']!=history.RUN or record['status']!='COMPLETED':
        raise ValueError('Select a completed, registered native history as the starting state')
    params=record['parameters']
    plan_id,grid_id=params['source_run_id'],params['source_grid_run_id']
    start_name=f'fields/stage-{stage:02d}'
    artifacts=(
        (plan_id,'diagnostics/history_plan.json'),
        (grid_id,'fields/initial_grid.npz'),
        *((parent,f'{start_name}/{path}') for path in
          ('state.npz','ledger.json','native/engine.raw','native/checkpoint.json')),
    )
    inputs={f'results/{owner}/{path}':registered_input(reg,owner,path)[0]['sha256']
            for owner,path in artifacts}
    plan=history._read(reg,plan_id,artifacts[0][1])
    prior=[e for e in history._read(reg,parent,'diagnostics/history_result.json')['stages'] if e['stage_index']==stage]
    if len(prior)!=1 or stage<1:
        raise ValueError('Select an equilibrated stage from the archived trajectory')
    reference=prior[0]
    configured=plan.get('configured') or {}
    workers=settings['workers']
    if type(workers) is not int or not 1<=workers<=16:
        raise ValueError('Choose 1 to 16 native reaction workers')
    context=dict(fluid_library=plan['fluid_library'], absolute_pressure_Pa=reference['absolute_pressure_Pa'],
                 driving_Pa=configured.get('driving_Pa',history.FIXED_DP))
    events=history.validate_events(settings['events'],context)
    modulus=float(settings['bulk_modulus_Pa'])
    floor=float(settings['minimum_pressure_Pa'])
    diffusion=float(settings.get('diffusion_m2_s',0.))
    dispersivity=float(settings.get('dispersivity_m',0.))
    resolve_directions=(settings.get('resolve_face_directions') is True or settings.get('r1_flow_run') is not None)
    if not np.isfinite(diffusion) or diffusion<0 or not np.isfinite(dispersivity) or dispersivity<0:
        raise ValueError('Specify finite nonnegative coarse mixing coefficients')
    if dispersivity and not resolve_directions:
        raise ValueError('Velocity-dependent mixing needs resolved native face directions')
    if not 0<floor<reference['absolute_pressure_Pa'] or not np.isfinite(modulus) or modulus<=0:
        raise ValueError('Specify positive, finite pressure-domain and bulk-modulus values')

    physics=plan.get('hydraulic_feedback','native_R0')
    if physics not in ('R0','native_R0','project_RQ'):
        raise ValueError('Use a source with archived native R0 or declared RQ flow')
    _,path=registered_input(reg,grid_id,artifacts[1][1])
    with np.load(path,allow_pickle=False) as data:
        source={key:data[key] for key in data.files}
    bulk,fixed=source['bulk_m3'].ravel(),source['water_m3'].ravel()
    phases=tuple(history.VM)
    face_data=None
    spacing=None
    if resolve_directions or diffusion:
        face_data,spacing,face_record=_resolved_faces(
            reg,parent,stage,grid_id,source,settings.get('r1_flow_run'),inputs)
        if not resolve_directions:
            face_data=None
    else:
        face_record=None
    run=db.create_run(project,scenario_id=SCENARIO,run_type='reactive',title='原生反应局部动态储量',
        status='RUNNING',parameters=dict(source_run_id=parent,source_stage=stage,settings=settings,
            implementation_sha256=sha256_file(Path(__file__))),
        input_hashes=inputs)['run_id']
    print(run,flush=True)
    try:
        db.save_diagnostic(project,run,'storage_workflow_source.py',Path(__file__))
        with closing(_engine(plan,source,workers)) as engine:
            engine.check(engine.rm.RunString(True,False,False,
                'KNOBS\n -iterations 500\n -diagonal_scale true\n -convergence_tolerance 1e-10\nEND\n'),'reaction numerics')
            arrays,_=history._reopen_snapshot(reg,parent,stage,engine)
            old_c=arrays['concentration_mol_L']
            stock=arrays['stock_mol']
            volume=_pore(bulk,stock)
            pressure=np.full(fixed.size,reference['absolute_pressure_Pa'])
            _set_capacity(engine,volume,bulk,pressure)
            c=_scaled_concentration(engine,old_c,fixed,volume)
            h2o=engine.components.index('H2O')
            mw=np.asarray(engine.rm.GetGfw())[h2o]*1e-3
            elements,am,sm=ledger_matrix(engine.components,phases,catalog(plan['database_id']))
            bound=history._read(reg,parent,'diagnostics/bound_fluid_endmembers.json')['recipes']
            inlet={k:np.array([row['concentration_mol_L'].get(name,0.) for name in engine.components])
                   for k,row in bound.items()}
            origin=c.T@(1000.*volume)@am + stock.sum(axis=0)@sm
            initial_water=c[:,h2o]*1000.*volume*mw
            water=initial_water.copy()
            cumulative_in=np.zeros(len(engine.components))
            cumulative_out=np.zeros_like(cumulative_in)
            reaction_water=np.zeros_like(water)
            now=reference['time_s']
            ambient=reference['absolute_pressure_Pa']
            rows=[]
            for i,event in enumerate(events,1):
                duration=event['duration_s']
                feed=event['feed']
                old_volume=volume
                previous_water=water.copy()
                pressure=pressure+(event['absolute_pressure_Pa']-ambient)
                ambient=event['absolute_pressure_Pa']
                if np.any(pressure<floor):
                    raise ValueError('Explicit pressure schedule left the declared single-phase domain')
                inc=np.zeros_like(cumulative_in)
                out=np.zeros_like(cumulative_out)
                qin=qout=0.
                water_grid=volume.reshape(source['water_m3'].shape)
                if feed is None:
                    graph=directed_faces.no_advection(water_grid) if diffusion else None
                elif face_data is not None:
                    graph,qin,qout,_=directed_faces.as_graph(water_grid,face_data)
                else:
                    graph,qin,qout,_=history._flux_graph(water_grid,[source[key] for key in directed_faces.FACE_FIELDS])
                if graph is not None:
                    ratio=configured['rq_factor'] if physics=='project_RQ' and not settings.get('r1_flow_run') else 1.
                    graph.internal_q_m3_s*=ratio
                    graph.boundary_outward_q_m3_s*=ratio
                    qin*=ratio
                    qout*=ratio
                    if diffusion or (feed and dispersivity):
                        directed_faces.add_symmetric_exchange(graph,water_grid,source['bulk_m3'],spacing,
                            diffusion,dispersivity*ratio,face_data if feed is not None else None)
                    schedule={face:[dict(start_s=0.,end_s=duration,recipe_id=feed)]
                              for face in set(graph.boundary_face[graph.boundary_outward_q_m3_s<0])}
                    c,inc,out,_=ExponentialTransport(graph,inlet,schedule,duration).advance(c,0.,duration)
                    cumulative_in+=inc
                    cumulative_out+=out
                transported_water=c[:,h2o]*1000.*volume*mw
                advective_water=(inc[h2o]-out[h2o])*mw
                advection_residual=float((transported_water-previous_water).sum()-advective_water)
                if abs(advection_residual)>2e-10*initial_water.sum():
                    raise ValueError(f'Advective water ledger failed at stage {i}')
                engine.check(engine.rm.SetTemperature(np.full(fixed.size,event['temperature_C'])), 'event temperature')
                engine.check(engine.rm.SetPressure(pressure/ATM_PA), 'event pressure')
                answer=engine.run(c,now+duration,duration)
                now+=duration
                stock=answer['stock_mol']
                absolute=answer['c']*(1000.*volume[:, None])
                reacted=answer['native_solution_scalars'][:,2]/engine.scaling.factor
                if not np.allclose(absolute[:,h2o]*mw,reacted,rtol=1e-10,atol=1e-18):
                    raise ValueError('Native dissolved-water and solvent-mass ledgers disagree')
                source_water=reacted-transported_water
                reaction_water+=source_water
                state=water_capacity.reconcile(volume,_pore(bulk,stock),transported_water,source_water,absolute,
                    mode='closed_compressible',reference_pressure_Pa=pressure,bulk_modulus_Pa=modulus)
                volume,water,pressure=state.volume_m3,state.water_kg,state.pressure_Pa
                if np.any(pressure<floor):
                    raise ValueError(f'Reaction storage left the declared single-phase pressure domain at stage {i}')
                _set_capacity(engine,volume,bulk,pressure)
                c=_scaled_concentration(engine,answer['c'],old_volume,volume)
                final=c.T@(1000.*volume)@am+stock.sum(axis=0)@sm
                transported=(cumulative_in-cumulative_out)@am
                residual=final-origin-transported
                allowed=2e-8*np.maximum.reduce((np.abs(final),np.abs(origin),np.abs(transported),np.full(final.shape,1e-12)))
                allowed[np.array(elements)=='Charge']=1e-12
                water_balance=(water-initial_water-reaction_water).sum()-(cumulative_in[h2o]-cumulative_out[h2o])*mw
                if np.any(np.abs(residual)>allowed) or abs(water_balance)>2e-10*initial_water.sum():
                    raise ValueError(f'Element or water reconciliation failed at stage {i}')
                row=dict(stage=i,event=event,time_s=now,pore_volume_before_m3=float(old_volume.sum()),
                    pore_volume_m3=float(volume.sum()),water_kg=float(water.sum()),
                    advective_in_m3=qin*duration,advective_out_m3=qout*duration,
                    water_changed_by_reaction_kg=float(source_water.sum()), water_storage_boundary_kg=0.,
                    water_advection_residual_kg=advection_residual, water_residual_kg=float(water_balance),
                    transport=dict(gross_internal_advection_m3_s=float(graph.internal_q_m3_s.sum()) if graph else 0.,
                                   symmetric_exchange_m3_s=float(graph.diffusion_m3_s.sum()) if graph else 0.,
                                   symmetric_exchange_edges=int(len(graph.diffusion_m3_s)) if graph else 0,
                                   native_directional_advection=bool(feed and face_data is not None)),
                    pressure_Pa_range=[float(pressure.min()),float(pressure.max())],
                    minimum_phi=float((volume/bulk).min()),native_pH_median=float(np.median(answer['pH'])),
                    element_ledger=[dict(element=element,initial_mol=float(a),final_mol=float(b),
                        boundary_net_mol=float(x),residual_mol=float(y))
                        for element,a,b,x,y in zip(elements,origin,final,transported,residual,strict=True)])
                history._save_snapshot(db,project,run,i,source,engine,c,stock,row,
                    dict(water_volume_m3=volume,water_kg=water,pressure_Pa=pressure,water_reaction_kg=reaction_water,
                         inlet=cumulative_in,outlet=cumulative_out,native_solution_scalars=answer['native_solution_scalars']))
                rows.append(row)
                print(i,event['name'],row['water_residual_kg'],row['pressure_Pa_range'],flush=True)
            _set_capacity(engine,volume,bulk,pressure)
            restored,_=history._reopen_snapshot(reg,run,len(rows),engine)
            if not np.array_equal(restored['water_kg'],water) or not np.array_equal(restored['pressure_Pa'],pressure):
                raise ValueError('Saved liquid mass and pressure could not be restored')
            db.save_diagnostic(project,run,'storage_continuation.json',dict(source_history=parent,source_stage=stage,
                settings=settings, stages=rows, initial_transport_volume_m3=float(fixed.sum()),
                initial_pore_volume_m3=float(_pore(bulk,arrays['stock_mol']).sum()),
                initial_water_kg=float(initial_water.sum()), checkpoint_readback=True,native_flux=face_record,
                mixing_scope='Optional symmetric coarse mixing over harmonic water-filled face area. '
                             'It does not resolve disconnected pore domains.',
                scope='Local saturated compressibility with explicit pressure domain and optional prescribed Darcy '
                      'exchange from the original or one archived R1-fine field. No internal pressure equilibration '
                      'or automatic repeated native solve. Phase volume updates subsequent transport capacity.'))
            db.update_run(project,run,status='COMPLETED',scientific_validity={'state':'DIAGNOSTIC_ONLY'})
    except Exception as error:
        db.update_run(project,run,status='FAILED',error=str(error))
        raise
    return run


def main():
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project')
    parser.add_argument('history')
    parser.add_argument('stage',type=int,nargs='?')
    parser.add_argument('settings',type=Path,nargs='?')
    parser.add_argument('--verify-checkpoint',action='store_true')
    args=parser.parse_args()
    db=ProjectResultStore(software_version='2.5-candidate')
    with _path_lock(db.root/'v250_native_compute'):
        if args.verify_checkpoint:
            print(json.dumps(verify_checkpoint(db,args.project,args.history),indent=2))
        else:
            if args.stage is None or args.settings is None:
                parser.error('A source stage and a settings file are required for continuation')
            settings=json.loads(args.settings.read_text(encoding='utf-8'))
            continue_history(db,args.project,args.history,args.stage,settings)


if __name__=='__main__':
    main()

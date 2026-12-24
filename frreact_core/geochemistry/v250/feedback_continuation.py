"""Compare original and new native flux from one registered reaction state."""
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
from . import history, project_pipeline as pipeline


def from_flow(path, source, factor):
    names=('qz','qy','qx')
    shape=source['water_m3'].shape
    with np.load(path,allow_pickle=False) as data:
        faces=[history._aggregate_face(data[name],shape,axis,factor) for axis,name in enumerate(names)]
    graph,qin,qout,div=history._flux_graph(source['water_m3'],faces)
    return graph,qin,qout,div,faces


def compare(db, project, flow, duration, threads):
    reg=WorkflowRegistry(db,project)
    record=db.read_manifest(project,flow)
    if record['scenario_id']!='v250_fine_feedback_projection' or record['status']!='COMPLETED':
        raise ValueError('Requires verified native PETSc feedback flow')
    ref,_=registered_input(reg,flow,'diagnostics/fine_feedback_result.json')
    hydraulic=history._read(reg,flow,ref['path'])
    updated=pipeline.ROOT/hydraulic['face_array']
    if sha256_file(updated)!=hydraulic['face_array_sha256']:
        raise ValueError('Registered updated face fields no longer match')
    rid=record['parameters']['source']
    stage=record['parameters']['stage']
    old_results=history._read(reg,rid,'diagnostics/history_result.json')
    initial_id=old_results['source_grid']
    initial_info=history._read(reg,initial_id,'diagnostics/initial_grid.json')
    source_grid,grid_path=registered_input(reg,initial_id,'fields/initial_grid.npz')
    with np.load(grid_path,allow_pickle=False) as archive:
        source={k:archive[k] for k in archive.files}
    original=pipeline.ROOT/initial_info['hydraulic']['path']
    if sha256_file(original)!=initial_info['hydraulic']['sha256']:
        raise ValueError('Reference native flux no longer matches')
    base=from_flow(original,source,initial_info['factor'])
    changed=from_flow(updated,source,initial_info['factor'])
    plan=history._read(reg,old_results['plan'],'diagnostics/history_plan.json')
    configured=plan['configured']; recipes=list(plan['fluid_library'].values())
    old_stage=history._read(reg,rid,f'fields/stage-{stage:02d}/ledger.json')
    feed=old_stage['feed']
    if feed is None:
        raise ValueError('The saved reference event must have a registered active fluid')
    bound=history._read(reg,rid,'diagnostics/bound_fluid_endmembers.json')
    water=source['water_m3'].ravel()
    bulk=source['bulk_m3'].ravel()
    phases=tuple(history.VM)
    prior=source['stock_mol']
    active=set(plan['equilibrium_phases'])
    defs=[{p:{'reaction_mode':'equilibrium' if p in active else 'inert'}
           for j,p in enumerate(phases) if prior[i,j]>0 or p in active} for i in range(water.size)]
    scaling=Scaling.create(bulk,water,bulk/water)
    run=db.create_run(project,scenario_id='v250_native_feedback_continuation',run_type='analysis',
        title='同时间与同剂量原生面通量比较',status='RUNNING',
        parameters={'source_run_id':rid,'native_flow_run':flow,'source_stage':stage,'duration_s':duration},
        input_hashes={f'results/{flow}/{ref["path"]}':ref['sha256'],
                      f'results/{initial_id}/{source_grid["path"]}':source_grid['sha256']})['run_id']
    print(run,flush=True)
    rows=[]
    try:
        # Restoring the same checkpoint for each independent branch keeps
        # mineral, solution, and numerical history identical at the split.
        for j,(mode,transport_mode,delta) in enumerate((
            ('R0 time and dose reference',base,duration),('R1-fine same time',changed,duration),
            ('R1-fine same dose',changed,duration*base[1]/changed[1])),1):
            graph,qin,qout,div,faces=transport_mode
            with closing(ReactionModule(plan['database_id'],recipes,[configured['initial_fluid']]*water.size,
                scaling,phases,prior,np.zeros_like(prior),defs,stock_units=0,component_h2o=True,
                native_solution_scalars=True,diagnostic_native_extra=('-LA("e-")','TC'),
                native_threads=threads,component_basis_phases=phases)) as engine:
                engine.check(engine.rm.RunString(True,False,False,
                    'KNOBS\n -iterations 500\n -diagonal_scale true\n -convergence_tolerance 1e-10\nEND\n'),'reaction numerics')
                state,start=history._reopen_snapshot(reg,rid,stage,engine)
                comps=engine.components
                vector={k:np.array([b['concentration_mol_L'].get(c,0.) for c in comps]) for k,b in bound['recipes'].items()}
                schedule={face:[dict(start_s=0.,end_s=delta,recipe_id=feed)]
                          for face in set(graph.boundary_face[graph.boundary_outward_q_m3_s<0])}
                c,inlet,outlet,_=ExponentialTransport(graph,vector,schedule,delta).advance(state['concentration_mol_L'],0.,delta)
                engine.check(engine.rm.SetTemperature(np.full(water.size,start['temperature_C'])),'temperature')
                engine.check(engine.rm.SetPressure(np.full(water.size,start['absolute_pressure_Pa']/ATM_PA)),'pressure')
                out=engine.run(c,start['time_s']+delta,delta)
                species,am,sm=ledger_matrix(comps,phases,catalog(plan['database_id']))
                a0=(state['concentration_mol_L'].T@(water*1000))@am+state['stock_mol'].sum(axis=0)@sm
                a1=(out['c'].T@(water*1000))@am+out['stock_mol'].sum(axis=0)@sm
                transfers=(inlet-outlet)@am
                residual=a1-a0-transfers
                relative=np.abs(residual)/np.maximum.reduce([np.abs(a0),np.abs(a1),np.abs(inlet@am),np.full(a0.shape,1e-12)])
                elemental=np.array([label!='Charge' for label in species])
                worst=int(np.argmax(np.where(elemental,relative,-1.)))
                error=float(relative[worst])
                charge_error=float(np.abs(residual[~elemental]).max(initial=0.))
                charge_tolerance=1e-12  # eq; a near-zero reference charge has no stable relative metric
                porosity=(bulk-out['stock_mol'] @ (np.array(list(history.VM.values()))*1e-6))/bulk
                if error>1e-7 or charge_error>charge_tolerance or np.min(porosity)<-1e-10 or np.max(porosity)>1+1e-10:
                    db.save_diagnostic(project,run,'failed_budget.json',dict(case=mode,worst=species[worst],
                        relative_error=error,charge_residual_eq=charge_error,phi_range=[float(porosity.min()),float(porosity.max())],
                        ledger=[dict(element=e,start=float(x),end=float(y),boundary_change=float(z),residual=float(r),relative=float(er))
                          for e,x,y,z,r,er in zip(species,a0,a1,transfers,residual,relative,strict=True)]))
                    raise ValueError(f'Continuation budget failure: {species[worst]} {error:.4e}; porosity [{porosity.min():.4g}, {porosity.max():.4g}]')
                row=dict(case=mode,time_s=start['time_s']+delta,duration_s=delta,feed=feed,Q_m3_s=qin,
                         cumulative_in_m3=qin*delta,cumulative_out_m3=qout*delta,
                         max_relative_element_residual=error,charge_residual_eq=charge_error,
                         charge_absolute_limit_eq=charge_tolerance,interior_flux_residual_m3_s=div,
                         phi_mean=float(np.mean(porosity)),min_phi=float(np.min(porosity)),
                         native_worker_count=engine.rm.GetThreadCount(),
                         mineral_change_mol=dict(zip(phases,(out['stock_mol']-state['stock_mol']).sum(axis=0).tolist(),strict=True)))
                history._save_snapshot(db,project,run,j,source,engine,out['c'],out['stock_mol'],row,
                    dict(inlet=inlet,outlet=outlet,qx=faces[2],qy=faces[1],qz=faces[0]))
                rows.append(row)
                print(mode,qin,delta,error,flush=True)
        db.save_diagnostic(project,run,'feedback_comparison.json',dict(run=run,reference_reactor=rid,
          feedback_flow=flow,original_stage=stage,comparison=rows,
          scope='Verified native face flux actually used for a downstream prescribed event; fixed water storage.'))
        db.update_run(project,run,status='COMPLETED',scientific_validity={'state':'DIAGNOSTIC_ONLY'})
    except Exception as error:
        db.update_run(project,run,status='FAILED',error=str(error))
        raise
    return run


def main():
    p=argparse.ArgumentParser()
    p.add_argument('project')
    p.add_argument('flow')
    p.add_argument('--duration',type=float,default=.2)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if not 0<args.duration<=3600 or not 1<=args.workers<=16:
        p.error('check duration and native worker count')
    db=ProjectResultStore(software_version='2.5-candidate')
    with _path_lock(db.root/'v250_native_compute'):
        compare(db,args.project,args.flow,args.duration,args.workers)


if __name__=='__main__':
    main()

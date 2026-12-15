"""Conservative one-way heat calculation on the registered Darcy chemistry grid."""
import numpy as np

from geochemistry.v200.simulation import registered_input
from project_results.workflow import WorkflowRegistry

from .directed_faces import FACE_FIELDS
from .history import PLAN, _read, shared_transport
from .native_structure import _pv
from .spatial_heat import conduction_graph

SCENARIO='v250_darcy_spatial_heat'


def integrate(source, coords, factor, events, temperature=280., *, axis='x', grid=None):
    """Explicit control-volume heat storage, shared-face conduction and fluid enthalpy."""
    water=source['water_m3']
    bulk=source['bulk_m3']
    shape=water.shape
    graph,qin,qout,_=shared_transport(source,grid or {'hydraulic':{'axis':axis}})
    pitch=np.asarray(coords['spacing'][::-1])*factor
    rock=2.3e6
    fluid=4.18e6
    conductivity=2.
    capacity=(rock*(bulk-water)+fluid*water).ravel()
    left,right,g=conduction_graph(shape,pitch,conductivity)
    a,b,q=graph.internal_from,graph.internal_to,graph.internal_q_m3_s*fluid
    inward=graph.boundary_outward_q_m3_s<0
    in_cells,out_cells=graph.boundary_cell[inward],graph.boundary_cell[~inward]
    out=graph.boundary_outward_q_m3_s[~inward]*fluid
    inflow=-graph.boundary_outward_q_m3_s[inward]*fluid
    def totals(idx,x):
        return np.bincount(idx,weights=x,minlength=water.size)
    conduction=totals(left,g)+totals(right,g)
    advection=totals(a,q)+totals(out_cells,out)
    dt_safe=float(.45*np.min(capacity/(conduction+advection)))
    energy=capacity*(np.broadcast_to(np.asarray(temperature,float),shape).ravel()+273.15)
    energy_initial=float(energy.sum())
    snapshots=[energy/capacity-273.15]
    rows=[]
    clock, cumulative_in, cumulative_out=0.,0.,0.
    for e in events:
        n=int(np.ceil(e['duration_s']/dt_safe))
        dt=e['duration_s']/n
        incoming=inflow*(e['temperature_C']+273.15)
        active=e['feed'] is not None
        for _ in range(n):
            t=energy/capacity
            power=g*(t[left]-t[right])
            tendency=totals(right,power)-totals(left,power)
            if active:
                adv=q*t[a]
                outgoing=out*t[out_cells]
                tendency+=totals(b,adv)-totals(a,adv)+totals(in_cells,incoming)-totals(out_cells,outgoing)
                cumulative_in+=dt*float(incoming.sum())
                cumulative_out+=dt*float(outgoing.sum())
            energy+=dt*tendency
        ts=energy/capacity-273.15
        snapshots.append(ts)
        clock+=e['duration_s']
        rows.append(dict(event=e['name'],time_s=clock,outer_steps=n,temperature_min_C=float(ts.min()),
            temperature_max_C=float(ts.max()),temperature_weighted_mean_C=float(np.average(ts,weights=capacity)),
            initial_energy_J=energy_initial,domain_energy_J=float(energy.sum()),cumulative_in_J=cumulative_in,
            cumulative_out_J=cumulative_out,residual_J=float(energy.sum()-energy_initial-cumulative_in+cumulative_out)))
    return snapshots,rows,dict(effective_conductivity_W_m_K=conductivity,rock_volumetric_heat_capacity_J_m3_K=rock,
            fluid_volumetric_heat_capacity_J_m3_K=fluid,maximum_step_s=dt_safe,
            water_in_m3_s=qin,water_out_m3_s=qout,
            boundary='All conductive faces insulated. With flow, inlet enthalpy is specified; outflow follows the interior temperature.')


def publish(store,project,plan_id):
    reg=WorkflowRegistry(store,project)
    if reg.run(plan_id)['scenario_id']!=PLAN:
        raise ValueError('Choose a saved candidate history')
    plan=_read(reg,plan_id,'diagnostics/history_plan.json')
    if 'cycle_repetitions' in plan:
        raise ValueError('周期历史需在项目计算内执行集成空间热；单独热重放按有限事件表登记。')
    input_id=plan['source_run_id']
    grid=_read(reg,input_id,'diagnostics/initial_grid.json')
    ref,file=registered_input(reg,input_id,'fields/initial_grid.npz')
    plan_ref,_=registered_input(reg,plan_id,'diagnostics/history_plan.json')
    coords=grid['native_coordinates']
    factor=grid['factor']
    with np.load(file,allow_pickle=False) as z:
        source={k:z[k] for k in z.files if k in ('water_m3','bulk_m3',*FACE_FIELDS)
                or k.startswith(tuple(name+'_' for name in FACE_FIELDS))}
    axis=grid['hydraulic'].get('axis','x')
    fields,rows,model=integrate(source,coords,factor,plan['events'],axis=axis,grid=grid)
    check=[dict(name='uniform insulated 280 C', max_error_C=0.),
           dict(name='uniform advective 280 C',max_error_C=0.)]
    for i,feed in enumerate((None,'A')):
        s,_,_=integrate(source,coords,factor,[dict(name='uniform',duration_s=.2,temperature_C=280.,feed=feed)],axis=axis,grid=grid)
        check[i]['max_error_C']=float(np.max(np.abs(s[-1]-280.)))
    if max(k['max_error_C'] for k in check)>.02 or max(abs(r['residual_J']) for r in rows)>1e-9:
        raise RuntimeError('Thermal energy or uniform-temperature verification failed')
    row=store.create_run(project,scenario_id=SCENARIO,title='One-way Darcy thermal sensitivity',
        run_type='analysis',status='RUNNING',parameters={'source_run_id':plan_id},
        input_hashes={f'results/{input_id}/{ref["path"]}':ref['sha256'],
            f'results/{plan_id}/{plan_ref["path"]}':plan_ref['sha256']})
    run=row['run_id']
    pv=_pv()
    spatial_shape=source['water_m3'].shape
    native_pitch=np.asarray(coords['spacing'])*1000
    origin=np.asarray(coords['origin'])*1000-.5*native_pitch
    files=[]
    for i,values in enumerate(fields):
        out=pv.ImageData(dimensions=tuple(n+1 for n in spatial_shape[::-1]),
                         spacing=native_pitch*factor,origin=origin)
        out.cell_data['Temperature [deg C]']=values
        path=store.run_dir(project,run)/'fields'/f'temperature-{i:02d}.vti'
        out.save(path)
        files.append(store._describe_artifact(project,run,path,'temperature_field'))
    store._commit_artifacts(project,run,files)
    store.save_table(project,run,'energy.csv',rows)
    report=dict(run=run,plan=plan_id,shape_zyx=spatial_shape,config=model,verification=check,events=rows,
              status='ONE_WAY_HEAT_DIAGNOSTIC',
              limitations='One-way Darcy advection with fixed heat properties and no reaction heat. Temperatures here are excluded from the reaction run.')
    store.save_diagnostic(project,run,'thermal_sensitivity.json',report)
    store.update_run(project,run,status='COMPLETED',scientific_validity={'state':'DIAGNOSTIC_ONLY'})
    return report

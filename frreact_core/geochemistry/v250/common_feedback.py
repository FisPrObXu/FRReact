"""Shared physical closure of a pre-equilibration and the first CT interval."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .ct_feedback import chemical_balance
from .ct_inlet import put,hashfile,load
from .gem_ct_feedback import apply_domains
from .gem_system import require,fingerprint
from . import interface_storage


def resource_delta(before,after):
    """Difference cumulative rank counters; keep high-water RSS separate."""
    if not before or not after:
        return None
    prior={row['rank']:row for row in before}
    ranks=[]
    for row in after:
        old=prior.get(row['rank'],{})
        entry=dict(rank=row['rank'])
        for key in ('elapsed_s','cpu_s','batch_wait_s','chemistry_wall_s'):
            if key in row:
                entry[key]=float(row[key])-float(old.get(key,0.))
        if 'peak_rss_KiB' in row:
            entry['peak_rss_KiB']=float(row['peak_rss_KiB'])
            entry['peak_rss_KiB_before']=float(old.get('peak_rss_KiB',0.))
            entry['peak_rss_KiB_delta']=entry['peak_rss_KiB']-entry['peak_rss_KiB_before']
        ranks.append(entry)
    totals={key:sum(row.get(key,0.) for row in ranks)
            for key in ('elapsed_s','cpu_s','batch_wait_s','chemistry_wall_s')}
    peaks=[row.get('peak_rss_KiB',0.) for row in ranks]
    if peaks:
        totals['peak_rss_KiB_max']=max(peaks)
    return dict(ranks=ranks,totals=totals)


def film_change(before,after):
    require(before.n_mobile==after.n_mobile,'Changed mobile cells')
    return dict(version='frreact.ct-film-storage/1',
                closed=np.setdiff1d(before.cells,after.cells).tolist(),
                opened=np.setdiff1d(after.cells,before.cells).tolist())


def reaction_pore_change(before,after):
    """Net volume change at fixed T/P, aligned on persistent CT cell IDs."""
    require(before.n_mobile==after.n_mobile,'Changed mobile cells')
    # A film may appear or disappear in the first reaction after a T/P
    # switch. Film row numbers do not identify the same water in both states.
    return (after.aggregate(after.volume_m3)-before.aggregate(before.volume_m3)).sum()


def close_grid(world,p,state,folder,dest,*,interval=None,lifecycle=None,renewal=None):
    from transport_runtime.storage import boundary_components
    close_start = perf_counter()
    start = close_start
    resources_before = world.dispatch('resources')
    phases={}
    phase_start=close_start
    def mark(name):
        nonlocal phase_start
        now=perf_counter()
        phases[name]=phases.get(name,0.)+now-phase_start
        phase_start=now
    solid,liquid,vs,ph,checks,timing = state
    restore_timing=dict(timing)
    meta = load(folder/'chemical.json')
    engine = meta['controls']['engine']
    require(meta['controls']['parent']==p.parent and meta['controls']['chemical_s']==p.end
            and meta['controls']['accepted_s']==0,'Different chemical stage')
    mark('validate')
    p.prepare(world)
    mark('prepare')
    layout,m = p.layout,p.material
    from . import gem_design as gd
    model = p.model
    generic = gd.generic_model(model)
    if interval:
        bath = interval['bath']
    elif generic:
        waters = p.p.get('waters')
        initial_bath = gd.initial_bath_key(model, waters)
        feed_bath = gd.first_feed_key(model, waters)
        bath = initial_bath if not p.end else feed_bath
    else:
        bath = 'G' if p.end else 'W'
    delta=getattr(p,'reaction_delta',None)
    if renewal is None:
        updated,ratio = apply_domains(m,layout,p.target,solid,delta=delta,dry=getattr(p,'dry_films',None))
    else:
        require(engine=='PhreeqcRM' and 'renewal' in interval and delta is not None,
                'Missing integrated renewal evidence')
        updated,ratio=renewal.updated,renewal.ratio
    after = p.split(updated)
    changed=not np.array_equal(layout.cells,after.cells)
    if changed:
        from .gem_amr import VERSION as AMR
        require(interval and p.end and delta is not None and
                p.p.get('mineral_kinetics',{}).get('integrator')==AMR,'Changed film support')
    mark('domains')
    report = (chemical_balance(SimpleNamespace(parent=p,phases=p.phases,aq=p.aq,dose=p.dose),
                               updated,liquid) if renewal is None else dict(renewal.audit))
    extents={}
    if changed:
        # Aqueous reaction returns and deltas precede storage. The existing
        # solvent closure transfers disappearing films to their owners and
        # fills newly opened ones on the union of both sets of cell ids.
        extents['reaction_film_cells']=layout.cells
        report['film_transition']=film_change(layout,after)
    if delta is not None:
        extents['reaction_delta_mol']=delta
        report.update(solid_extent_basis='direct-v1',
                      precipitated_mol=np.maximum(delta,0.).sum(axis=0).tolist(),
                      dissolved_mol=np.maximum(-delta,0.).sum(axis=0).tolist())
    mark('balance')
    filled = p.placement.advance(m,updated,p.old['throat_mol']) if renewal is None else renewal.filled
    throat = p.placement.volume(filled)
    if getattr(p.placement,'body_first',()):
        columns=[p.phases[i] for i in p.placement.phases]
        extents['throat_phases']=np.asarray(columns)
        report['throat_placement']=dict(version='ct-body-overflow/1',phases=columns,
            body_first=[p.phases[i] for i in p.placement.body_first],mol=filled.sum(axis=0).tolist())
    mark('placement')
    _,before,_,_ = p.hydraulics(m,layout,p.old['throat_mol'])
    mark('hydraulics_before')
    storage_layout = layout
    transition = getattr(p,'transition',None)
    if p.end:
        # Reproduce the parent under its own prescribed flux before checking a rate change.
        previous = before
        if transition is not None:
            storage_layout,previous,account=transition
            require(interval['point_change']==account,'Changed T/P transfer ledger')
        else:
            from transport_runtime.advance import archived_hydraulics
            archived = p.feedback['after']
            same_policy = before.get('hydraulic_port_model') == archived.get('hydraulic_port_model')
            target = p.data['target_inlet_m3_s']
            prior = (p.feedback.get('inlet_flow_m3_s',p.initial['boundary']['inlet_flow_m3_s'])
                     if interval is not None and ('inlet_flow_m3_s' in interval or 'inlet_flow_m3_s' in p.feedback)
                     else target)
            old_linear=archived.get('pressure_linear',{})
            current_linear=before.get('pressure_linear',{})
            changed_ksp=any(k in old_linear and old_linear[k]!=current_linear.get(k)
                            for k in ('rtol','atol','max_it'))
            if not same_policy or target != prior or changed_ksp:
                try:
                    p.data['target_inlet_m3_s'] = prior
                    _,previous,_,_ = archived_hydraulics(p,m,layout,p.old['throat_mol'],archived)
                finally:
                    p.data['target_inlet_m3_s'] = target
                if same_policy and not changed_ksp:
                    require(before['effective_K_m2']==previous['effective_K_m2'],'Changed material at flow switch')
        for k in ('face_array_sha256','effective_K_m2','required_pressure_drop_Pa'):
            require(previous[k]==p.feedback['after'][k],'Changed hydraulic state')
        require(p.feedback['engine']==engine,'Wrong A0 engine')
    mark('hydraulics_parent')
    graph,now,flow,cnd = p.hydraulics(updated,after,filled)
    mark('hydraulics')
    if interval and not p.end and gd.aqueous_initialization(p.p):
        # No time, no reaction and no pressure or volume change. A bath solve here
        # would turn concentration roundoff into fictitious boundary transfers.
        pressure = p.old['pressure_Pa']
        require(meta['controls'].get('initialization') == gd.AQUEOUS_INITIALIZATION
                and interval['duration_s'] == 0 and not interval['transport']
                and np.array_equal(updated.stock, p.reference.stock)
                and np.array_equal(after.volume_m3, layout.volume_m3)
                and np.array_equal(vs, after.volume_m3) and np.array_equal(liquid, p.aq)
                and not filled.any() and (pressure == p.table['P_Pa']).all()
                and p.table['P_Pa'] >= p.inp['config']['feedback']['water_storage']['minimum_pressure_Pa'],
                'Non-static aqueous initialization')
        report.update(initialization=gd.AQUEOUS_INITIALIZATION, mineral_contacts=0)
        stored = liquid
        inc, out = np.zeros((2, liquid.shape[1]))
        water_residual = eos_residual = 0.
    else:
        edges = interface_storage.storage_edges(flow,True,face_conductance=cnd)
        liters = 1000.*storage_layout.volume_m3[:,None]
        closure = interface_storage.close(storage_layout,after,p.aq/liters,liquid/liters,p.old['pressure_Pa'],edges,
            duration_s=(interval['duration_s'] if interval else p.end) or None,settings=p.inp['config']['feedback']['water_storage'],
            bath_pressure_Pa=p.table['P_Pa'],bath_mol_L=p.vectors[bath],h2o=0,water_molar_mass_kg=p.mass)
        inc,out = boundary_components(closure)
        stored = closure.solute_mol
        pressure = closure.pressure_Pa
        water_residual = closure.maximum_water_residual_kg
        eos_residual = closure.maximum_eos_mass_residual_kg
    loss = stored.sum(0)+out-inc-liquid.sum(0)
    require(np.isfinite(stored).all() and (stored>=0.).all()
            and (abs(loss)<=2.e-10*(abs(liquid).sum(0)+inc+1.e-20)).all(),'Storage mass mismatch')
    mark('storage')
    if interval:
        trial,proposal = p.aq,dict(interval)
    else:
        trial,proposal = p.move(graph,after,stored,feed_bath if generic else 'G')
    mark('transport')
    report.update(state='CANDIDATE' if interval else 'DIAGNOSTIC_ONLY',engine=engine,grid=p.model['grid'],
        chemical=hashfile(folder/'chemical.json'),components=p.keys,solid_phases=p.phases,bath=bath,
        chemical_time_s=p.end,physical_parent=p.parent,input=fingerprint(p.p['inputs']),
        initial_mol=m.active_stock().sum(0).tolist(),reacted_mol=updated.active_stock().sum(0).tolist(),
        peak_capacity_fraction=ratio.max(0).tolist(),pore_before_m3=layout.volume_m3.sum(),
        pore_after_m3=after.volume_m3.sum(),liquid_before_storage_m3=vs.sum(),
        free_water_change_kg=p.mass*(liquid[:,0]-p.aq[:,0]).sum(),
        throat_fill_m3=throat.sum(),throat_capacity_m3=p.placement.capacity_m3.sum(),
        before=before,after=now,bath_in_mol=inc.tolist(),bath_out_mol=out.tolist(),
        storage_residual_mol=loss.tolist(),max_water_residual_kg=water_residual,
        max_eos_residual_kg=eos_residual, pressure_Pa=[pressure.min(),pressure.max()])
    if not interval:
        next_bath = feed_bath if generic else 'G'
        inlet_sha = (p.p['waters'][next_bath]['system'] if generic
                     else p.p['inputs'][next_bath]['sha256'])
        proposal.update(trial_s=p.end+p.p['interval_s'],start_s=p.end,inlet_sha256=inlet_sha)
    p.check_head()
    mark('report')
    dest.mkdir()
    if interval and 'inlet_flow_m3_s' in interval:
        report['inlet_flow_m3_s'] = interval['inlet_flow_m3_s']
    if interval and 'mineral_kinetics' in p.p:
        report['mineral_kinetics'] = p.p['mineral_kinetics']
        if 'wetted' in report['mineral_kinetics']:
            from .gem_throughflow import replacement
            report['replacement']=replacement(m,updated)
            if p.end:
                from . import gem_coupling_clock as clock
                from transport_runtime.contract import LIMITS
                last=None if transition is not None else p.feedback.get('reaction_clock')
                step_limits=clock.limits(LIMITS,report['mineral_kinetics'].get('passage'))
                report['reaction_clock']=clock.controller(last,clock.indicators(m,updated,before,now),
                    interval['duration_s'],step_limits,
                    rejected=getattr(p,'kinetic_retry',False))
                proof=interval['transport']['throughflow']
                prior=p.feedback.get('cumulative_water_per_rock',0.)
                report.update(throughflow=proof,
                              cumulative_water_per_rock=prior+proof['inlet_water_per_initial_rock'],
                              wetted_m2=float(p.kinetic_surfaces[1].sum()))
                if 'passage' in report['mineral_kinetics'] or 'amr_native_calls' in meta:
                    clock.check_feedback(interval,report)
                if 'amr_native_calls' in meta:
                    if p.feedback.get('bath')!=bath:
                        last=None
                    requested=getattr(p,'step_end_requested',None)
                    clock.amr_step(report['reaction_clock'],last,interval,report,
                                   diagnostic_only=requested is not None)
                    if renewal is not None and 'repeats' not in report['renewal']['window']:
                        from .rm_cycle import step_end_feedback
                        from .rm_throughflow import VERSION, CONTACT_RULE, recover_growth
                        require(report['renewal']['version']==VERSION and engine=='PhreeqcRM',
                                'Unknown throughflow model')
                        c=report['reaction_clock']
                        step_end_feedback(c,step_limits,requested or interval['duration_s'],
                                          getattr(p,'kinetic_retry',False))
                        c.update(growth_policy=VERSION,reaction_sampling='integrated_throughflow')
                        if interval['renewal'].get('parcel_contact')==CONTACT_RULE:
                            recover_growth(c,last,interval['renewal']['control'],
                                           minimum_s=step_limits['minimum_s'],feedback=report)
                        report['free_water_change_kg']=report['renewal']['integrated_solvent_change_kg']
                    elif requested is not None:
                        from .rm_cycle import step_end_feedback
                        require(renewal is None and engine=='PhreeqcRM','Mixed reaction sampling')
                        step_end_feedback(report['reaction_clock'],step_limits,requested,
                                          getattr(p,'kinetic_retry',False))
                        if 'residence' in p.model:
                            report['reaction_clock'].update(growth_policy=p.model['residence']['version'],
                                                           reaction_sampling='resolved_transition')
                    elif renewal is not None:
                        from .rm_cycle import feedback
                        feedback(report,step_limits)
                    elif last and ('renewal' in p.feedback or 'resume_renewal' in last):
                        from .rm_cycle import after_resolved
                        after_resolved(report,p.feedback)
                    elif getattr(p,'renewal_enabled',False):
                        from .rm_cycle import resolved_feed
                        resolved_feed(report,step_limits)
                    # A terminal snapshot may measure a few clock ULPs below
                    # the minimum. Never carry that rounding into the next step.
                    c=report['reaction_clock']
                    if c['next_s']==c['duration_s']<step_limits['minimum_s']:
                        from .step_clock import restored_request
                        c['next_s']=restored_request(c['next_s'],interval['start_s'],interval['end_s'],
                                                     c['duration_s'],step_limits)
        if p.end:
            require(meta['controls'].get('mineral_kinetics') == report['mineral_kinetics'],
                    'Different mineral kinetics during feedback')
            report.update(kinetic_substeps=meta['substeps'],max_kinetic_substeps=meta['peak_substeps'])
            if 'amr_native_calls' in meta:
                report['amr_native_calls']=meta['amr_native_calls']
    if interval and 'mineral_access' in p.p:
        from .gem_access import exposure
        report['mineral_access'] = exposure(p.p, interval['duration_s'])
        if p.end:
            require(meta['controls'].get('mineral_access') == report['mineral_access'],
                    'Different mineral access during feedback')
    if transition is not None:
        report['point_change'] = account
        report['reaction_pore_change_m3'] = reaction_pore_change(layout,after)
    put(dest/'feedback.json',report)
    with (dest/'trial.npz').open('xb') as stream:
        np.savez_compressed(stream,aqueous_mol=liquid,solution_m3=vs,solid_mol=updated.stock,
            throat_mol=filled,pressure_Pa=pressure,pore_m3=updated.pore(),
            storage_mol=stored,trial_mol=trial,volume_m3=after.volume_m3,film_cells=after.cells,
            components=np.array(p.keys),phase=np.array(p.phases),exchange_m3_s=after.exchange_m3_s,
            native_pH=ph,native_residuals=checks,**extents)
    proposal.update(trial_sha256=hashfile(dest/'trial.npz'),feedback_sha256=hashfile(dest/'feedback.json'))
    put(dest/'transport.json',proposal)
    mark('write_payload')
    resources_after=world.dispatch('resources')
    delta=resource_delta(resources_before,resources_after)
    restore_work_wall=perf_counter()-close_start
    restore_timing.update(close_grid_s=restore_work_wall,close_phase_timing=dict(phases),
                          close_resource_delta=delta['totals'] if delta else None)
    put(dest/'restore.json',restore_timing)
    mark('write_restore')
    close_record_s=perf_counter()-start
    put(dest/'linear.json',dict(size=world.size,method=world.transport_method,
        component_groups=world.component_groups,operators=world.records,resources=resources_after,
        seconds=close_record_s,phase_timing=dict(phases),resource_delta=delta))
    mark('write_linear')
    peak_fraction=report['peak_local_fraction']
    advance_delta=resource_delta((lifecycle or {}).get('resources_before'),resources_after)
    timing_record=dict(schema='frreact.gct-timing/1',chemical_time_s=p.end,bath=bath,
        interval=bool(interval),close_grid_work_s=restore_work_wall,close_grid_s=perf_counter()-close_start,
        close_phase_timing=dict(phases),resources_close_before=resources_before,
        resources_close_after=resources_after,resource_close_delta=delta,
        resource_advance_delta=advance_delta,
        restore_timing=restore_timing,lifecycle=lifecycle or {})
    put(dest/'timing.json',timing_record)
    print('FEEDBACK',p.end,bath,before['effective_K_m2'],now['effective_K_m2'],peak_fraction)
    return timing_record

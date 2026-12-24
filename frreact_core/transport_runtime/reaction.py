"""Transport and native reaction for a two-water layout."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np

from geochemistry.rc3.fluids import ATM_PA, bind_recipes
from geochemistry.rc3.phases import catalog
from geochemistry.v200.coupled_advance import ledger_matrix
from geochemistry.v200.simulation import registered_input
from geochemistry.v250 import class_charge, charge_policy, directed_faces, g1_checkpoint, history, interface_domains, interface_reaction
from geochemistry.v250 import mineral_basis, project_pipeline
from geochemistry.v250.class_hydraulics import ClassFlow
from geochemistry.v250.class_material import MaterialState, restrict_precipitation
from geochemistry.v250.implicit_transport import DIRECT_SOLVER, ImplicitTransport, SYMMETRIC_PATTERN_ORDERING
from geochemistry.v250.interface_routing import SharedReactionOwners
from geochemistry.v250.multisite import ReactionOwners
from geochemistry.v250.mpi_reaction_transport import MpiPartitionedReaction
from project_results.store import ProjectResultStore, _path_lock
from project_results.workflow import WorkflowRegistry

ROOT = Path(__file__).resolve().parents[2]
FILM = dict(thickness_m=1e-6,distance_m=1e-5,max_water_fraction=.25)
G1_LOCAL_ELEMENT = dict(relative=1e-6,floor_mol_per_kgw=1e-9)



def transport(data, layout, substeps, *, concentration=None):
    graph = data['graph'] if layout is None else layout.graph(data['graph'])
    at, until = (data['physical'][k] for k in ('start_s','end_s'))
    schedule = history.inlet_boundary_schedule(graph,data['feed'],until)
    if concentration is None:
        parent = data['parent']['concentration_mol_L']
        concentration = parent if layout is None else layout.expand(parent)
    solver = ImplicitTransport(graph,data['vectors'],schedule,until,substeps=substeps,correct_component_roundoff=False,
                               ordering=SYMMETRIC_PATTERN_ORDERING,solver=data.get('transport_solver',DIRECT_SOLVER),
                               batched_lu=data.get('batched_transport_lu',False))
    result, into, out, _ = solver.advance(concentration,at,until)
    liters = graph.water_m3*1000.
    inventory = liters[:,None]*concentration
    residual = ((result*liters[:,None]).sum(axis=0)-inventory.sum(axis=0))-into+out
    np.testing.assert_array_less(np.abs(residual),2e-10*(np.abs(inventory).sum(axis=0)+np.abs(into)+1e-20))
    return result,into,out,solver.report()


def native_setup(data, layout, *, routing=None):
    material = data['materials']
    water = data['parent']['water_volume_m3']
    pressure = data['parent']['pressure_Pa']
    bulk = data['source']['bulk_m3'].ravel().copy()
    settings = data['config']['chemistry']
    aliases = data['aliases']
    owners = None
    if layout is None:
        if routing is not None:
            raise ValueError('Shared mobile reaction requires explicit fine water domains')
        native_stock, site_mask = material.active_stock(), material.native_masks()
        limits = material.precipitation_limits(water)
    else:
        target = material.ids[data['target']] if 'target' in data else '4'
        owners = (ReactionOwners.from_material(material,layout,target) if routing is None
                  else SharedReactionOwners.from_material(material,layout,target,routing))
        native_stock, site_mask = owners.stock(), owners.masks()
        limits = owners.limits(layout)
        mobile, film = layout.split(layout.volume_m3)
        bulk[layout.cells] -= film
        if routing is None:
            bulk = np.r_[bulk,film]
            water = layout.volume_m3
            pressure = np.r_[pressure,pressure[layout.cells]]
        else:
            water = routing.layout(layout).volume_m3
            bulk = np.r_[routing.sum_nodes(bulk),film]
            pressure = np.r_[routing.sum_nodes(pressure*mobile)/water[:routing.count],pressure[layout.cells]]
    for phase in settings['dissolve_only_phases']:
        site_mask[:,material.phases.index(phase)] = False
    config = dict(phases=tuple(aliases[p] for p in material.phases),recipes=data['recipes'],initial=data['feed'],
        equilibrium=[aliases[p] for p in settings['equilibrium_phases']],kinetics={},gas_screen=None,
        database_id=data['database'],scaling=settings['equilibrium_scaling'],precipitate=site_mask)
    if 'database_override' in data:
        config['database_override'] = data['database_override']
    return config,native_stock,bulk,water,pressure,limits,owners


def native(data, layout, transported, into, out, workspace, *, common=None, seed_mol=None, coupled=False, engine=None,
           newton_sweeps=0, native_mode='regular', parameter_continuation=False, routing=None, fine_layout=None,
           record_full_rate_seeds=None):
    workspace.mkdir()
    material = data['materials']
    settings = data['config']['chemistry']
    aliases = data['aliases']
    at, until = (data['physical'][k] for k in ('start_s','end_s'))
    if routing is not None:
        if common is not None or fine_layout is None:
            raise ValueError('Routed native reaction needs fine supports and a compatible exchange predictor')
        np.testing.assert_array_equal(routing.owners[fine_layout.cells],layout.cells)
    config,native_stock,bulk,water,pressure,limits,owners = native_setup(
        data,layout if routing is None else fine_layout,routing=routing)
    site_mask = config['precipitate']
    if data.get('shared_body_capacity'):
        if coupled or routing is not None or owners is None or limits is None:
            raise ValueError('Shared Class 2/3 capacity needs the registered two-water SNIA reactor layout')
        shared = replace(owners.shared_body_capacity(), price_hint=data.get('shared_capacity_price_hint'))
        limits = replace(limits, shared=shared)
    owned = engine is None
    if owned:
        engine = MpiPartitionedReaction(config,native_stock,bulk,water,workspace/'mpi.log',partitions=30)
    try:
        if engine.components != data['components']:
            raise ValueError('Interfacial and archived water states use different native components')
        active_native_mode = (data.get('exchange_controls') or {}).get('native_mode') or native_mode
        class_charge.knobs(engine,active_native_mode)
        engine.SetTemperature(np.full(len(water),data['temperature']))
        engine.SetPressure(pressure/ATM_PA)
        saturation_names = ('Anhydrite', 'Halite')
        if set(settings['equilibrium_phases']) == set(material.phases):
            saturation_names += tuple(phase for phase in material.phases if phase not in saturation_names)

        def react(feed, release=None, *, advance=engine.advance_partitioned):
            trial = None if release is None or not np.any(release) else (native_stock,release)
            capture = data.get('native_failure_capture')
            if capture is not None:
                capture = capture | {'knobs': charge_policy.knobs_deck(active_native_mode)}
            return advance(feed,water,until,until-at,workspace/'pending.raw','targeted',
                capture=capture,limits=limits,saturation_phases=tuple(aliases[name] for name in saturation_names),
                mineral_trial=trial)

        phase_db = data.get('phase_catalog')
        if phase_db is None:
            phase_db = catalog(data['database'])
        elements, aq, solid = ledger_matrix(engine.components,material.phases,{p:phase_db[aliases[p]] for p in material.phases})
        initial_aqueous = transported * (water[:,None]*1000.)
        exchange_details = None
        if not coupled:
            answer = react(transported)
        else:
            seed = seed_mol
            if seed is None and common is not None:
                expected = (common['class_stock_mol']-material.stock)[layout.cells,data['target']] @ solid
                film_liters = water[layout.n_mobile:,None]*1000.
                seed = common['reacted_mol_L'][layout.cells]*film_liters-initial_aqueous[layout.n_mobile:]
                for j,name in enumerate(engine.components):
                    if name in elements:
                        seed[:,j] += expected[:,elements.index(name)]
            water_basis = tuple(engine.components.index(name) for name in ('H2O','H','O'))
            signed = (engine.components.index('Charge'),)
            reversible = site_mask & np.isin(material.phases,settings['equilibrium_phases'])
            if limits is not None:
                reversible[:,limits.phases] &= limits.capacity[:,limits.sites] > 0.
            atoms = np.zeros((len(material.phases),len(engine.components)))
            for j,name in enumerate(engine.components):
                if name in elements:
                    atoms[:,j] = solid[:,elements.index(name)]
            sources = interface_reaction.EquilibriumSources(native_stock,atoms,reversible)
            try:
                reuse_native = parameter_continuation=='pairwise'
                with engine.reaction_trial(reuse_unchanged=reuse_native) as replay:
                    def trial(feed, release):
                        if reuse_native:
                            return react(feed,release,advance=replay)
                        replay()
                        return react(feed,release)

                    controls = data.get('exchange_controls') or {}
                    options = dict(signed=signed,water_basis=water_basis,sources=sources,
                        newton_sweeps=newton_sweeps+int(controls.get('newton_sweeps',0)),
                        maximum=int(controls.get('maximum_evaluations',35)),
                        minimum_trial_water_fraction=data.get('fast_exchange',{}).get('minimum_trial_water_fraction',0.))
                    if parameter_continuation:
                        progress = workspace/'exchange_progress.json'
                        pending = progress.with_suffix('.tmp')

                        def observe(row):
                            row = dict(scope='exchange trial without accepted clock advancement',
                                       accepted_clock_s=at,candidate_end_s=until) | row
                            pending.write_text(json.dumps(row,allow_nan=False)+'\n')
                            pending.replace(progress)

                        if parameter_continuation=='pairwise':
                            answer,transfer,exchange_details = interface_reaction.equilibrate_pairwise_continued(
                                transported,layout,until-at,trial,seed_mol=seed,observe=observe,
                                record_full_rate_seeds=record_full_rate_seeds,**options)
                        else:
                            answer,transfer,exchange_details = interface_reaction.equilibrate_continued(
                                transported,layout,until-at,trial,observe=observe,**options)
                    else:
                        answer,transfer,exchange_details = interface_reaction.equilibrate(
                            transported,layout,until-at,trial,seed_mol=seed,**options)
            except interface_reaction.ExchangeConvergenceError as error:
                (workspace/'exchange_nonconvergence.json').write_text(json.dumps(error.diagnostics,indent=2)+'\n')
                raise
            np.add.at(initial_aqueous,layout.cells,-transfer)
            initial_aqueous[layout.n_mobile:] += transfer
        if layout is None:
            copy = replace(material)
            copy.apply(answer['stock_mol'])
            final_stock = copy.stock
        else:
            final_stock = owners.redistribute_stock(answer['stock_mol'])

        final_aqueous = answer['c'] * (water[:,None]*1000.)
        old_solid = native_stock @ solid
        original_budget = initial_aqueous @ aq + old_solid
        native_residual = (final_aqueous-initial_aqueous) @ aq + (answer['stock_mol']-native_stock) @ solid
        not_charge = np.asarray(elements)!='Charge'
        h2o = engine.components.index('H2O')
        mw = float(engine.GetGfw()[h2o])*1e-3
        transported_kg = initial_aqueous[:,h2o]*mw
        tolerance = g1_checkpoint.active_element_limits(original_budget,0.,transported_kg[:,None],G1_LOCAL_ELEMENT)
        residual = native_residual[:,not_charge]
        ratios = np.abs(residual)/tolerance[:,not_charge]
        row,column = np.unravel_index(np.argmax(ratios),ratios.shape)
        max_local = float(ratios[row,column])
        global_scale = np.maximum(np.abs(original_budget[:,not_charge].sum(axis=0)),1e-12)
        global_ratio = float(np.max(np.abs(residual.sum(axis=0))/global_scale))
        if max_local > 1. or global_ratio > 2e-8:
            capture_budget = data.get('native_budget_failure_path')
            if capture_budget is not None:
                from project_results.store import _write_json

                basis = engine.components
                _write_json(capture_budget, dict(
                    reactor=int(row), domain='interface' if layout and row >= layout.n_mobile else 'mobile',
                    element=str(np.asarray(elements)[not_charge][column]), residual_mol=residual[row].tolist(),
                    checked_elements=np.asarray(elements)[not_charge].tolist(),
                    water_m3=float(water[row]), temperature_C=data['temperature'],
                    pressure_Pa=float(pressure[row]), components=list(basis),
                    phases=list(material.phases), precipitate=site_mask[row].tolist(),
                    input_solute_mol=initial_aqueous[row].tolist(), output_solute_mol=final_aqueous[row].tolist(),
                    initial_finite_mol=native_stock[row].tolist(), final_finite_mol=answer['stock_mol'][row].tolist(),
                    native_mode=active_native_mode))
            raise ValueError(f'Interface element budget failed at reactor {row}, '
                             f'{np.asarray(elements)[not_charge][column]}: {max_local:g} local; {global_ratio:g} global')
        charge = engine.components.index('Charge')
        prior = data['charges']['updates'][-1]['cumulative']
        proof = class_charge.trial(prior,class_charge.frozen_budget(prior),class_charge.solution(engine),
            1./engine.scaling.factor,float(data['parent']['inlet'][charge]+into[charge]),
            float(data['parent']['outlet'][charge]+out[charge]))
        charge_policy.check_charge(proof)
        returned_water = final_aqueous[:,h2o]*mw
        by_raw = answer['native_solution_scalars'][:,2]/engine.scaling.factor
        np.testing.assert_allclose(returned_water,by_raw,rtol=1e-10,atol=1e-20)
        final_material = replace(material,stock=final_stock)
        phase = material.phases.index('Anhydrite')
        change = final_stock[:,:,phase]-material.stock[:,:,phase]
        grows = np.maximum(change,0.)
        other = np.delete(grows,data['target'],axis=1)
        if np.any(other):
            raise ValueError('Target anhydrite precipitation left the selected class')
        selected = grows[:,data['target']]
        runtime = engine.runtime_report()
        detail = dict(rank_count=runtime['ranks'],threads_per_worker=runtime['threads_per_worker'],
            peak_rank_rss_sum_bytes=sum(worker['process_peak_rss_bytes'] for worker in runtime['workers']),
            maximum_rank_native_advance_s=max(worker['native_update_wall_s'] for worker in runtime['workers']),
            element_max_local_limit_fraction=max_local,element_max_local_mol=float(np.abs(residual).max()),
            element_worst_local_name=str(np.asarray(elements)[not_charge][column]),
            element_max_global_relative_residual=global_ratio,
            charge_threshold_fraction=proof['threshold_fraction'],native_charge_mode=active_native_mode,
            native_charge_controls=dict(zip(charge_policy.KNOB_NAMES,charge_policy.MODES[active_native_mode],strict=True)),
            water_native_max_difference_kg=float(np.max(np.abs(returned_water-by_raw))),
            anhydrite_target_growth_mol=float(selected.sum()),
            anhydrite_target_loss_mol=float(-np.minimum(change[:,data['target']],0.).sum()),
            anhydrite_all_class_loss_mol=float(-np.minimum(change,0.).sum()),
            anhydrite_growth_cells=int(np.count_nonzero(selected)),
            pore_change_m3=float((final_material.pore()-material.pore()).sum()))
        fields=dict(reacted_mol_L=answer['c'],pH=answer['pH'],pe=answer['native_extra'][:,0],saturation_index=answer['saturation_index'],
            saturation_index_valid=answer['saturation_index_valid'],saturation_names=np.asarray(saturation_names),
            anhydrite_target_growth_mol=selected,
            class_stock_mol=final_stock,class_pore_m3=final_material.pore())
        if limits is not None and limits.shared is not None:
            capacity_fields = {key:value for key,value in answer.items() if key.startswith('shared_capacity_')}
            fields.update(capacity_fields)
            price = capacity_fields['shared_capacity_price']
            solves = capacity_fields['shared_capacity_trial_solves']
            detail['shared_body_capacity'] = dict(
                reactors=int(np.count_nonzero(np.any(price > 0., axis=1))),
                maximum_trial_solves=int(solves.max(initial=0)),
                trial_rank_calls=sum(int(solves[first]) for first,_ in engine.ranges))
        if exchange_details is not None:
            detail['reaction_exchange']=exchange_details
            detail['native_trial_reused_rank_calls_cumulative']=sum(
                worker.get('native_trial_reuses',0) for worker in runtime['workers'])
            fields['reaction_exchange_mol']=transfer
        if layout is not None:
            ph_mobile,ph_film = layout.split(fields['pH'])
            difference = ph_mobile[layout.cells]-ph_film
            detail.update(pH_contrast_max=float(np.max(np.abs(difference))),pH_contrast_median=float(np.median(np.abs(difference))))
        if layout is not None and routing is None:
            pore = final_material.pore()
            new = interface_domains.Layout.create(pore.sum(axis=1),pore[:,data['target']],data['area'],
                diffusivity_m2_s=0.,**FILM)
            swept = layout.reassign_inventory(final_aqueous,new)
            before, after = layout.aggregate(final_aqueous),new.aggregate(swept)
            np.testing.assert_allclose(after,before,rtol=2e-13,atol=1e-26)
            detail['volume_remap_max_defect_mol'] = float(np.abs(after-before).max())
            fields.update(geometry_interface_cells=new.cells,geometry_water_volume_m3=new.volume_m3,
                          geometry_remapped_mol=swept)
        return detail,fields
    finally:
        if owned:
            engine.close()


def rapid_predictor(data, layout, transported, reference):
    report = json.loads((reference/'verification.json').read_text())
    interval = data['physical']
    if (report.get('scope') != 'Infinite local exchange limit only, before pressure and volume closure'
            or report.get('parent_state_sha256') != data['parent_ref']
            or report.get('face_sha256') != interval['face_array_sha256']
            or any(report.get(k) != interval[k] for k in ('start_s','end_s'))):
        raise ValueError('Rapid exchange predictor belongs to a different case or interval')
    with np.load(reference/'fields.npz',allow_pickle=False) as archived:
        components = tuple(archived['components'].tolist())
        if (components != data['components'] or not np.array_equal(archived['interface_cells'],layout.cells)
                or not np.array_equal(archived['domain_water_volume_m3'],layout.volume_m3)):
            raise ValueError('Rapid exchange predictor has different aqueous or CT interface axes')
        columns = archived['element_names'].tolist()
        ledger = archived['interface_transfer_element_mol']
        reacted_film = archived['reacted_mol_L'][layout.n_mobile:]
    return limit_transfer_seed(components,layout,transported,reacted_film,columns,ledger)


def limit_transfer_seed(components, layout, transported, reacted_film, columns, ledger):
    film = slice(layout.n_mobile,None)
    seed = (reacted_film-transported[film])*(layout.volume_m3[film,None]*1000.)
    for j,name in enumerate(components):
        if name in columns:
            seed[:,j] = ledger[:,columns.index(name)]
    water_basis = tuple(components.index(name) for name in ('H2O','H','O'))
    return interface_reaction._element_basis(seed,water_basis,-1)




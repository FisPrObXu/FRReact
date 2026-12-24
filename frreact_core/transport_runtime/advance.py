"""Advance and publish a coupled checkpoint."""
import argparse
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from math import fsum
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from transport_runtime.storage import boundary_components, storage_boundary
from transport_runtime.reaction import (
    FILM, ROOT, limit_transfer_seed, native, native_setup, rapid_predictor, transport,
)
from geochemistry.rc3.phases import catalog
from geochemistry.v200.coupled_advance import ledger_matrix
from geochemistry.v200.native_raw_partition import partition_equilibrium_raw
from geochemistry.v250 import (charge_policy, class_charge, directed_faces, interface_checkpoint, interface_storage,
                              reaction_partitions)
from geochemistry.v250.class_hydraulics import ClassFlow
from geochemistry.v250.ct_throats import Aperture, GLOBAL_COMPONENT_POLICY, LOCAL_COMPONENT_POLICY, Placement
from geochemistry.v250.interface_domains import Layout
from geochemistry.v250.interface_routing import FINE_BEFORE_SHARED_CHEMISTRY, require_transport_policy
from geochemistry.v250.mpi_reaction_transport import MpiPartitionedReaction
from geochemistry.v250.pending_feed_state import bind_native_solution
from geochemistry.v250.runtime_checkpoint import RollingStore, _fsync_dir, _write_bytes, json_bytes
from project_results.store import _path_lock, sha256_file


DIFFUSIVITY_M2_S = 1e-14
SUBSTEPS = 16


def layout_for(data, material, water):
    return Layout.create(water, material.pore()[:,data['target']], data['area'],
                         diffusivity_m2_s=data.get('diffusivity_m2_s',DIFFUSIVITY_M2_S), **FILM)


def throat_placement(data, labels, policy, *, record_native_ports=False):
    material = data['materials']
    target = int(material.ids[data['target']])
    geom = data['grid']
    hydraulic = data['config']['hydraulics']
    resolved = tuple(int(cid) for cid,row in data['config']['classes'].items()
                     if row['material']['initial_state'] in ('existing_pore','complete_removal'))
    aperture = Aperture.compile(labels,geom['factor'],tuple(map(int,material.ids)),
                                resolved,target,axis='zyx'.index(hydraulic['axis']),policy=policy,
                                record_native_ports=record_native_ports)
    phases = tuple(phase for phase,site in material.bounded if site == data['target']
                   and material.volume_phases[site,phase])
    if not phases:
        raise ValueError('The selected throat class has no volume-active capacity-limited minerals')
    capacity, _ = aperture.capacities(material,np.prod(geom['native_coordinates']['spacing']))
    return Placement(aperture,capacity,phases,material.vm[list(phases)])



def model_identity(data, engine):
    material = data['materials']
    mw = float(engine.GetGfw()[engine.components.index('H2O')])*1e-3
    identity = dict(components=list(engine.components), classes=list(material.ids), phases=list(material.phases),
        source_parent_sha256=data['parent_ref'], ct_mask_sha256=data['grid']['class_mask_sha256'],
        config_sha256=sha256(json_bytes(data['config'])).hexdigest(),
        native_engine_sha256=engine.engine_sha256, database_sha256=engine.database_sha256,
        charge_policy=charge_policy.VERSION, water_molar_mass_kg=mw,
        schedule=[dict(fluid=data['feed'], start_s=w['start_s'], end_s=w['end_s']) for w in data['stage_windows']],
        interface_settings=FILM | dict(diffusivity_m2_s=data.get('diffusivity_m2_s',DIFFUSIVITY_M2_S)),
        transport_substeps=data.get('transport_substeps',SUBSTEPS))
    if 'matched_grid' in data:
        identity['matched_grid'] = data['matched_grid']
    if 'transport_solver' in data:
        identity['transport_solver'] = data['transport_solver']
    if 'ct_throat' in data:
        identity['ct_throat'] = data['ct_throat'].identity(material)
    if 'fast_exchange' in data:
        identity['fast_exchange'] = data['fast_exchange']
    if 'storage_boundary' in data:
        identity['storage_boundary'] = data['storage_boundary']
    if 'continuation_origin' in data:
        identity['continuation_origin'] = data['continuation_origin']
    if 'mobile_routing' in data:
        identity['mobile_routing'] = data['mobile_routing'].identity()
    if 'mobile_routing_policy' in data:
        identity['mobile_routing_policy'] = data['mobile_routing_policy']
    if 'mobile_transport_policy' in data:
        identity['mobile_transport_policy'] = data['mobile_transport_policy']
    if 'prescribed_coarse_transport' in data:
        identity['prescribed_coarse_transport'] = data['prescribed_coarse_transport']
    return identity



HYDRAULIC_PORT_MODEL = 'disjoint-native-contact-v1'
LEGACY_HYDRAULIC_PORT_MODEL = 'legacy-subtraction'

def archived_hydraulics(parent, material, layout, occupied, after):
    """Reproduce a committed parent without applying the live port algorithm."""
    model = after.get('hydraulic_port_model', LEGACY_HYDRAULIC_PORT_MODEL)
    if model not in (HYDRAULIC_PORT_MODEL, LEGACY_HYDRAULIC_PORT_MODEL):
        raise ValueError('Unknown archived hydraulic port model: '+str(model))
    key = 'hydraulic_port_model_override'
    previous = parent.data.get(key)
    ksp_key = 'hydraulic_ksp_replay'
    old_ksp = parent.data.get(ksp_key)
    previous_linear = after.get('pressure_linear', {})

    try:
        parent.data[key] = model
        if all(i in previous_linear for i in ('rtol','atol','max_it')):
            parent.data[ksp_key] = {i:previous_linear[i] for i in ('rtol','atol','max_it')}
        return parent.hydraulics(material,layout,occupied)
    finally:
        if previous is None:
            parent.data.pop(key,None)
        else:
            parent.data[key] = previous
        if old_ksp is None:
            parent.data.pop(ksp_key,None)
        else:
            parent.data[ksp_key] = old_ksp


def flow_at(data, material, placement, occupied):
    body = material if placement is None else placement.body(material,occupied)
    flow = ClassFlow(data['source'],data['grid'],body,data['config']['hydraulics'])
    # Keep legacy bitwise replay available without changing frozen model inputs.
    from os import getenv
    override = data.get('hydraulic_port_model_override')
    flow.split_native_ports = (getenv('FRREACT_HYDRAULIC_PORT_SPLIT', '1') != '0'
                               if override is None else override == HYDRAULIC_PORT_MODEL)
    flow.pressure_ksp_replay = data.get('hydraulic_ksp_replay')
    return flow, None if occupied is None or not occupied.any() else placement.conductance(flow,occupied)


def transport_field(data, flow, volume, conductance):
    graph, qin, qout, hydraulic, faces, banks = flow.update(volume,False,face_conductance=conductance)
    split = getattr(flow, 'split_native_ports', False)
    reference_q = qin
    target = data.get('target_inlet_m3_s')
    if target is not None:
        if not np.isfinite(target) or target <= 0.:
            raise ValueError('The prescribed advective inlet rate must be finite and positive')
        # At fixed material conductance, the Darcy response is linear in head.
        # The absolute pressure used by chemistry and storage is independent.
        if not qin > 0.:
            raise ValueError('Prescribed inflow is impossible: no boundary-spanning hydraulic path')
        ratio = target/qin
        banks = directed_faces.scale_fields(banks,ratio)
        graph, qin, qout, divergence = directed_faces.as_graph(volume.reshape(flow.shape),banks,axis=flow.axis)
        np.testing.assert_allclose(qin,target,rtol=2e-13,atol=0.)
        digest = sha256()
        for rates in banks[0]:
            digest.update(np.ascontiguousarray(rates,dtype='<f8').tobytes())
        reference = data['config']['hydraulics']['absolute_pressure_Pa']
        pressure = reference + ratio*(faces['coarse_pressure_Pa']-reference)
        faces = dict(zip(directed_faces.FACE_FIELDS,banks[0],strict=True)) | directed_faces.separate_fields(banks)
        faces['coarse_pressure_Pa'] = pressure
        hydraulic = hydraulic | dict(face_array_sha256=digest.hexdigest(),inflow_m3_s=qin,outflow_m3_s=qout,
            interior_abs_divergence_m3_s=divergence,required_pressure_drop_Pa=flow.dp*ratio)
    feedback = data['config']['feedback']
    if split:
        hydraulic |= dict(hydraulic_port_model=HYDRAULIC_PORT_MODEL,
                          reference_head_drop_Pa=flow.dp,
                          equivalent_inflow_at_reference_head_m3_s=reference_q,
                          boundary_control='fixed-inflow' if target is not None else 'fixed-head')
    directed_faces.add_symmetric_exchange(graph, volume.reshape(flow.shape), data['source']['bulk_m3'],
        flow.d, feedback['diffusion_m2_s'], feedback['dispersivity_m'], banks)
    return graph, qin, qout, hydraulic, faces


@dataclass(frozen=True)
class PreparedTransport:
    state: object
    identity: tuple
    case: dict
    fine: Layout
    concentration: np.ndarray
    incoming: np.ndarray
    outgoing: np.ndarray
    faces: dict
    hydraulic: dict
    flow_rates: tuple
    report: dict
    comparison: dict


def transport_identity(data, window, compare_body_only, static_a0):
    return (window['start_s'], window['end_s'], data['feed'], data.get('target_inlet_m3_s'),
            data.get('transport_substeps', SUBSTEPS), data.get('transport_solver'), data.get('batched_transport_lu'),
            data.get('mobile_transport_policy'), id(data['config']), id(data['vectors']),
            id(data['materials']), id(data['source']), id(data.get('ct_throat')),
            id(data.get('coarse_transport_field')), compare_body_only, static_a0)


def prepare_transport(data, state, window, model, *, compare_body_only=True, static_a0=False):
    """Resolve faces and advance the original transport once for one accepted parent and interval."""
    old_material = replace(data['materials'], stock=state.class_stock_mol)
    routing = state.mobile_routing
    policy = data.get('mobile_transport_policy')
    require_transport_policy(policy, routing)
    if model.get('mobile_transport_policy') != policy:
        raise ValueError('The mobile transport domain differs from the accepted model')
    fine_transport = policy == FINE_BEFORE_SHARED_CHEMISTRY
    fine = state.fine_layout()
    volume = fine.aggregate(fine.volume_m3)
    placement = data.get('ct_throat')
    occupied = state.throat_stock_mol
    flow, conductance = flow_at(data,old_material,placement,occupied)
    provided = data.get('coarse_transport_field')
    if (model.get('prescribed_coarse_transport')!=data.get('prescribed_coarse_transport')
            or ('prescribed_coarse_transport' in model)!=(provided is not None)):
        raise ValueError('The accepted model does not attest this prescribed coarse transport field')

    def physical_transport(current_flow, current_conductance):
        if provided is not None:
            return provided(window,current_flow,volume,current_conductance)
        return transport_field(data,current_flow,volume,current_conductance)

    graph, qin, qout, hydraulic, faces = physical_transport(flow,conductance)
    parent = dict(water_volume_m3=volume, pressure_Pa=state.pressure_Pa,
                  inlet=state.inlet_mol, outlet=state.outlet_mol)
    physical_case = dict(materials=old_material, parent=parent, physical=window)
    case = data | physical_case
    substeps = data.get('transport_substeps',SUBSTEPS)
    layout = fine if fine_transport else state.layout
    initial = (routing.expand(state.layout,state.concentration_mol_L) if fine_transport
               else state.concentration_mol_L)

    def solve_transport(physical_graph):
        if routing is not None and not fine_transport:
            physical_graph = routing.transport_graph(physical_graph,layout)
        result, incoming, outgoing, diagnostics = transport(case | dict(graph=physical_graph),layout,substeps,
                                                            concentration=initial)
        if fine_transport:
            # The accepted water is uniform inside its own shared reservoir.
            # After advancing on the fine graph, transfer aqueous inventories
            # by liquid volume and retain each interface row unchanged.
            grouped = routing.concentration(fine,result)
            before = result * (fine.volume_m3[:, None] * 1000.)
            after = grouped * (state.layout.volume_m3[:, None] * 1000.)
            residual = np.abs(before.sum(axis=0) - after.sum(axis=0))
            magnitude = np.abs(before).sum(axis=0)
            if np.any(residual > 2e-10 * (magnitude + 1e-20)):
                raise ValueError('Fine transport projection changed the conserved aqueous inventory')
            diagnostics.update(mobile_transport_policy=policy,transport_domains=len(fine.volume_m3),
                reaction_domains=len(state.layout.volume_m3),projection_max_residual_mol=float(residual.max()))
            result = grouped
        return result, incoming, outgoing, diagnostics, physical_graph

    if static_a0:
        if (window != {'start_s': 0., 'end_s': 0.} or data['feed'] != 'A0'
                or data.get('coupling_strategy') != 'sequential_snia' or routing is not None):
            raise ValueError('Static A0 requires zero clock and independent mobile and interface reactors')
        concentration = initial
        incoming = outgoing = np.zeros(initial.shape[1])
        transport_report = {'substeps': 0, 'static_a0': True}
        transport_graph = graph
    else:
        concentration, incoming, outgoing, transport_report, transport_graph = solve_transport(graph)
    comparison = {}
    if conductance is not None and compare_body_only and not static_a0:
        body_flow, _ = flow_at(data,old_material,None,None)
        body_graph, body_qin, _, body_info, body_faces = physical_transport(body_flow,None)
        body_concentration, _, _, _, _ = solve_transport(body_graph)
        qdiff = {k:faces[k]-body_faces[k] for k in ('qz','qy','qx')}
        ca = data['components'].index('Ca')
        ca_difference = concentration[:state.layout.n_mobile,ca]-body_concentration[:state.layout.n_mobile,ca]
        comparison = dict(body_only_face_sha256=body_info['face_array_sha256'],
                          maximum_face_difference_m3_s=max(float(np.max(np.abs(q))) for q in qdiff.values()),
                          absolute_face_change_sum_m3_s=sum(float(np.abs(q).sum()) for q in qdiff.values()),
                          body_only_inlet_m3_s=body_qin,
                          maximum_transport_calcium_difference_mol_L=float(np.max(np.abs(ca_difference))))
    # A read-only view also protects the static A0 input without changing the inherited arrays.
    concentration, incoming, outgoing = (array.view() for array in (concentration, incoming, outgoing))
    for base in (concentration, incoming, outgoing):
        base.setflags(write=False)
    identity = transport_identity(data, window, compare_body_only, static_a0)
    return PreparedTransport(state, identity, physical_case | {'graph':transport_graph}, fine,
                             concentration, incoming, outgoing, faces, hydraulic, (qin, qout),
                             transport_report, comparison)


def advance(data, engine, state, window, workspace, model, *, seed_override=None, parameter_continuation=False,
            record_full_rate_seeds=None, compare_body_only=True, static_a0=False, prepared_transport=None):
    prepared = prepared_transport
    if prepared is None:
        prepared = prepare_transport(data, state, window, model, compare_body_only=compare_body_only, static_a0=static_a0)
    elif prepared.state is not state or prepared.identity != transport_identity(data, window, compare_body_only, static_a0):
        raise ValueError('Cached transport belongs to a different accepted parent or transport input')
    case = data | prepared.case
    parent, old_material = case['parent'], case['materials']
    fine, routing = prepared.fine, state.mobile_routing
    concentration, incoming, outgoing = prepared.concentration, prepared.incoming, prepared.outgoing
    faces, hydraulic = prepared.faces, prepared.hydraulic
    qin, qout = prepared.flow_rates
    transport_report, comparison = prepared.report, prepared.comparison
    placement, occupied = data.get('ct_throat'), state.throat_stock_mol
    fast = data.get('fast_exchange')
    seed = seed_override
    if fast is not None and not parameter_continuation:
        if seed is None:
            seed = state.reaction_exchange_mol
        if seed is None:
            seed = rapid_predictor(case,state.layout,concentration,data['fast_reference'])
    coupling_strategy = data.get('coupling_strategy') or 'strict_iterative'
    if coupling_strategy not in ('strict_iterative', 'sequential_snia'):
        raise ValueError(f'Unknown coupling strategy {coupling_strategy!r}')
    if coupling_strategy == 'sequential_snia' and fast is not None:
        raise ValueError('The sequential non-iterative strategy does not use the fast-exchange seed policy')
    merged_reaction = (data.get('exchange_limit') == 'equilibrium'
                       and routing is None
                       and state.layout.n_mobile < len(state.layout.volume_m3))
    if merged_reaction:
        # Full-exchange asymptote of the dual-water model: when the relaxation number k*dt is
        # large, the mobile and interfacial water of a wetted cell share one equilibrium
        # composition. Merge the two liquid domains for the reaction update, then split the
        # equilibrium composition back by liquid volume. The native kernel checks the merged
        # element/charge budget; the storage closure below redistributes water and solute again.
        if fast is not None:
            raise ValueError('The equilibrium exchange limit and the fast-exchange seed policy are exclusive')
        mobile_volume, film_volume = state.layout.split(state.layout.volume_m3)
        merged_volume = mobile_volume.copy()
        merged_volume[state.layout.cells] += film_volume
        merged_pressure = state.pressure_Pa.copy()
        merged_pressure[state.layout.cells] = (
            mobile_volume[state.layout.cells]*state.pressure_Pa[state.layout.cells]
            + film_volume*state.pressure_Pa[state.layout.cells])/merged_volume[state.layout.cells]
        amounts = concentration*(state.layout.volume_m3[:,None]*1000.)
        merged_amounts = state.layout.aggregate(amounts)
        merged_concentration = merged_amounts/(merged_volume[:,None]*1000.)
        controls = data.get('exchange_controls') or {}
        merged_case = case | dict(materials=old_material,
            parent=dict(water_volume_m3=merged_volume, pressure_Pa=merged_pressure,
                        inlet=parent['inlet'], outlet=parent['outlet']))
        details, raw = native(merged_case, None, merged_concentration, incoming, outgoing, workspace,
            coupled=False, engine=engine, native_mode=controls.get('native_mode') or 'regular')
        relaxed = raw['reacted_mol_L']
        concentration_end = np.r_[relaxed, relaxed[state.layout.cells]]
        details = dict(details, exchange_limit='equilibrium',
                       merged_reaction_domains=int(len(merged_volume)))
    else:
        # Sequential non-iterative (SNIA) coupling omits the same-step reaction-exchange nonlinear
        # correction. The dual-water exchange is integrated implicitly inside the transport substeps;
        # the native reaction then solves each mobile/interfacial reactor once at the transport end
        # state. This is an explicit operator-splitting approximation and is labelled as such.
        coupled = coupling_strategy == 'strict_iterative'
        details, raw = native(case,state.layout,concentration,incoming,outgoing,workspace,coupled=coupled,engine=engine,
            seed_mol=seed if coupled else None,native_mode=fast['native_mode'] if fast else 'regular',
            newton_sweeps=fast['newton_sweeps'] if coupled and fast else 0,
            parameter_continuation=parameter_continuation,
            routing=routing,fine_layout=fine,record_full_rate_seeds=record_full_rate_seeds)
        details = dict(details, coupling_strategy=coupling_strategy,
                       interface_exchange_correction=('same-step nonlinear correction' if coupled
                                                      else 'omitted; exchange integrated in implicit transport'))
        concentration_end = raw['reacted_mol_L']
    material = replace(old_material, stock=raw['class_stock_mol'])
    pore = material.pore()
    updated_fine = layout_for(data, material, pore.sum(axis=1))
    np.testing.assert_array_equal(updated_fine.cells,fine.cells)
    updated = updated_fine if routing is None else routing.layout(updated_fine)
    end_occupied = None if placement is None else placement.advance(old_material,material,occupied)
    end_flow, end_conductance = flow_at(data,material,placement,end_occupied)
    feedback = data['config']['feedback']
    h2o = engine.components.index('H2O')
    dt = window['end_s']-window['start_s']
    edges, bath, recipe = storage_boundary(data,end_flow,face_conductance=end_conductance)
    if routing is not None:
        routing.require_connected(*edges[:2])
    mapping = None if routing is None else routing.storage_map(
        fine,updated_fine,concentration[:routing.count,h2o],model['water_molar_mass_kg'])
    closed = interface_storage.close(state.layout, updated, concentration, concentration_end, state.pressure_Pa,
        edges,
        duration_s=None if static_a0 else dt, settings=feedback['water_storage'],
        bath_pressure_Pa=bath, bath_mol_L=recipe, h2o=h2o,
        water_molar_mass_kg=model['water_molar_mass_kg'],hydraulic_map=mapping)
    bath_in, bath_out = boundary_components(closed)
    state = interface_checkpoint.State(updated, closed.solute_mol/(1e3*updated.volume_m3[:,None]), closed.water_kg,
        closed.pressure_Pa, material.stock, pore, end_flow.material.permeability(),
        parent['inlet']+incoming+bath_in, parent['outlet']+outgoing+bath_out,
        end_occupied, None if placement is None else placement.capacity_m3,
        raw['reaction_exchange_mol'] if fast is not None else None,mobile_routing=routing)
    charge = engine.components.index('Charge')
    prior = data['charges']['updates'][-1]['cumulative']
    defect = fsum((fsum(closed.solute_mol[:,charge]), -prior['Q_A0_mol_eq'],
                   -state.inlet_mol[charge], state.outlet_mol[charge]))
    threshold = class_charge.frozen_budget(prior)['threshold_mol_eq']
    charge_policy.check_charge(dict(threshold_fraction=abs(defect)/threshold,
                                   signed_residual_mol_eq=defect, threshold_mol_eq=threshold))
    interface_checkpoint.apply_capacity(engine, state, data['temperature'])
    bind_native_solution(engine, state.concentration_mol_L, updated.volume_m3,
                         workspace/'closed.raw', method='targeted')
    receipt = dict(details, charge_after_storage_mol_eq=defect, closure_water_residual_kg=closed.maximum_water_residual_kg,
                   closure_eos_residual_kg=closed.maximum_eos_mass_residual_kg, physical_interval_s=dt,
                   applied_face_sha256=hydraulic['face_array_sha256'], inlet_volume_m3=qin*dt, outlet_volume_m3=qout*dt)
    if static_a0:
        receipt.update(static_a0=True, storage_in_mol=bath_in.tolist(), storage_out_mol=bath_out.tolist(),
                       transport=transport_report)
    if 'required_pressure_drop_Pa' in hydraulic:
        receipt.update(required_pressure_drop_Pa=hydraulic['required_pressure_drop_Pa'],
            advection_in_mol=incoming.tolist(),advection_out_mol=outgoing.tolist(),
            storage_in_mol=bath_in.tolist(),storage_out_mol=bath_out.tolist(),
            hydraulic_wall_s=hydraulic['hydraulic_wall_s'],transport=transport_report)
    if 'coarse_lift' in hydraulic:
        receipt['coarse_lift'] = hydraulic['coarse_lift']
    if 'pressure_linear' in hydraulic:
        receipt['steady_pressure_linear'] = hydraulic['pressure_linear']
    if placement is not None:
        before, after = map(placement.volume,(occupied,end_occupied))
        receipt['ct_throat'] = comparison | dict(occupied_m3_at_start=float(before.sum()),occupied_m3_at_end=float(after.sum()),
                                    occupied_cells_at_end=int(np.count_nonzero(after)))
    return state, faces, receipt, raw



def hydraulic_access(flow, conductance, boundary):
    """Label inlet- and outlet-accessible cells in the modeled conductance graph."""
    pairs = [np.column_stack((left[g>0.],right[g>0.]))
             for (left,right),g in zip(flow.edges,conductance,strict=True)]
    edges = np.concatenate(pairs)
    graph = coo_matrix((np.ones(len(edges),dtype=bool),(edges[:,0],edges[:,1])),
                       shape=(int(np.prod(flow.shape)),)*2).tocsr()
    _, groups = connected_components(graph,directed=False)
    return tuple(np.isin(groups,np.unique(groups[cells[ports>0.]]))
                 for cells,ports in zip(flow.ends,boundary,strict=True))



def reaction_pore_budget(materials, start, end):
    """Resolve the accepted mineral extents into their two pore-volume terms."""
    change = end.class_stock_mol-start.class_stock_mol
    precipitated, dissolved = np.maximum(change,0.),np.maximum(-change,0.)
    delta_pore = end.class_pore_m3-start.class_pore_m3
    pore_per_mole = materials.volume_phases*materials.vm
    pore_loss = np.einsum('cgm,gm->cg',precipitated,pore_per_mole)
    pore_gain = np.einsum('cgm,gm->cg',dissolved,pore_per_mole)
    expected_pore = pore_gain-pore_loss
    pore_defect = float(np.max(np.abs(delta_pore-expected_pore)))
    pore_tolerance = 64.*np.finfo(float).eps*float(materials.volume.max())
    if pore_defect > pore_tolerance:
        raise ValueError('Step inventory change does not close the class pore-volume ledger')
    return precipitated,dissolved,pore_loss,pore_gain,pore_defect


def publish_transition(data, model, start, end, saved_faces, clock, checkpoints, destination,
                       *, reaction_fields=None, rebuild_steady=True):
    """Publish directional extents and pore and flow fields for one accepted step."""
    materials = data['materials']
    end_stock = end.class_stock_mol
    precipitated,dissolved,pore_loss,pore_gain,pore_defect = reaction_pore_budget(materials,start,end)
    delta_pore = end.class_pore_m3-start.class_pore_m3

    target = data['target']
    unsupported = np.ones(len(end_stock),dtype=bool)
    unsupported[start.layout.film_ids] = False
    for phase in ('Anhydrite','Halite'):
        mineral = materials.phases.index(phase)
        growth = precipitated[:,:,mineral]
        if np.any(np.delete(growth,target,axis=1)) or np.any(growth[unsupported,target]):
            raise ValueError(f'{phase} was deposited outside the saved wetted target')

    geometry = data['grid']['native_coordinates']
    bulk = data['source']['bulk_m3']
    shape = bulk.shape
    placement = data.get('ct_throat')
    fields = dict(axis_order='ZYX',shape_zyx=shape,origin_xyz_m=geometry['origin'],
        low_corner_xyz_m=np.asarray(geometry['origin'])-.5*np.asarray(geometry['spacing']),
        spacing_xyz_m=np.asarray(geometry['spacing'])*data['grid']['factor'],direction_xyz=geometry['direction'],
        class_ids=model['classes'],mineral_names=model['phases'],component_names=model['components'],
        class_precipitated_mol=precipitated.reshape(*shape,*end_stock.shape[1:]),
        class_dissolved_mol=dissolved.reshape(*shape,*end_stock.shape[1:]),
        class_pore_loss_precipitation_m3=pore_loss.reshape(*shape,-1),
        class_pore_gain_dissolution_m3=pore_gain.reshape(*shape,-1),
        class_pore_change_m3=delta_pore.reshape(*shape,-1),
        class_K_change_m2=(end.class_permeability_m2-start.class_permeability_m2).reshape(*shape,-1))
    flow_budget = {}
    for when,state in (('applied',start),('end',end)):
        material = replace(materials,stock=state.class_stock_mol)
        flow,local = flow_at(data,material,placement,state.throat_stock_mol)
        reference,boundary = flow.conductance(flow.material.permeability())
        conductance = reference if local is None else local
        fine_layout = state.fine_layout()
        volume = fine_layout.aggregate(fine_layout.volume_m3)
        wall_area = np.zeros(fine_layout.n_mobile)
        wall_area[fine_layout.film_ids] = fine_layout.area_m2
        inlet,outlet = hydraulic_access(flow,conductance,boundary)
        through = inlet & outlet
        fields.update({f'{when}_conductance_{key}_m3_s_Pa':g.reshape(saved_faces[key].shape)
                       for key,g in zip(directed_faces.FACE_FIELDS,conductance,strict=True)})
        fields[f'{when}_porosity_total'] = volume.reshape(shape)/bulk
        fields[f'{when}_porosity_modeled_through_connected'] = (volume*through).reshape(shape)/bulk
        fields[f'{when}_through_connected_cell'] = through.reshape(shape)
        fields[f'{when}_wetted_interface_area_m2'] = wall_area.reshape(shape)
        fields[f'{when}_pore_pressure_Pa'] = state.pressure_Pa.reshape(shape)
        flow_budget[when] = dict(modeled_through_cells=int(through.sum()),
                                 modeled_through_pore_m3=float(volume[through].sum()))
        if rebuild_steady:
            _,qin,qout,hydraulic,faces = transport_field(data,flow,volume,local)
            if when=='applied':
                for key,exact in saved_faces.items():
                    np.testing.assert_array_equal(faces[key],exact,err_msg=key)
            divergence = hydraulic['interior_abs_divergence_m3_s']
        elif when=='applied':
            faces = saved_faces
            banks = tuple([faces[key+suffix] for key in directed_faces.FACE_FIELDS]
                          for suffix in ('','_forward','_backward'))
            _,qin,qout,divergence = directed_faces.as_graph(volume.reshape(shape),banks,axis=flow.axis,
                boundary_outward_m3_s=faces.get('boundary_outward_q_m3_s'))
            digest = sha256()
            for rates in banks[0]:
                digest.update(np.ascontiguousarray(rates,dtype='<f8').tobytes())
            hydraulic = dict(face_array_sha256=digest.hexdigest())
        else:
            continue
        fields.update({f'{when}_{key}':value for key,value in faces.items()})
        flow_budget[when].update(face_sha256=hydraulic['face_array_sha256'],inflow_m3_s=qin,
                                 outflow_m3_s=qout,interior_abs_divergence_m3_s=divergence)
        if 'required_pressure_drop_Pa' in hydraulic:
            flow_budget[when]['required_pressure_drop_Pa'] = hydraulic['required_pressure_drop_Pa']
    fields.update(end_interface_cells=end.layout.film_ids,
                  end_domain_concentration_mol_L=end.concentration_mol_L,
                  end_domain_water_m3=end.layout.volume_m3,end_domain_solvent_kg=end.solvent_kg,
                  end_class_pore_m3=end.class_pore_m3.reshape(*shape,-1),
                  end_class_K_m2=end.class_permeability_m2.reshape(*shape,-1),
                  end_class_stock_mol=end_stock.reshape(*shape,*end_stock.shape[1:]))
    if end.mobile_routing is not None:
        fields['pressure_to_mobile_owner'] = end.mobile_routing.owners.reshape(shape)
    if placement is not None:
        fields['native_ct_reference_through_voxel_count'] = placement.aperture.through_count.reshape(shape)
        fields['throat_volume_change_m3'] = placement.volume(end.throat_stock_mol-start.throat_stock_mol).reshape(shape)
        end_filled = placement.volume(end.throat_stock_mol)
        end_throat_pore = np.maximum(end.throat_capacity_m3-end_filled,0.)
        end_body_pore = np.maximum(end.class_pore_m3[:,target]-end_throat_pore,0.)
        fields['end_throat_filled_m3'] = end_filled.reshape(shape)
        fields['end_throat_capacity_m3'] = end.throat_capacity_m3.reshape(shape)
        fields['end_throat_remaining_pore_m3'] = end_throat_pore.reshape(shape)
        fields['end_target_body_remaining_pore_m3'] = end_body_pore.reshape(shape)
    if reaction_fields is not None:
        selected = ('pH','pe','saturation_index','saturation_index_valid','reaction_exchange_mol')
        fields.update({f'pre_storage_{key}':reaction_fields[key] for key in selected if key in reaction_fields})
        fields['pre_storage_saturation_phases'] = ('Anhydrite','Halite')
        fields['pre_storage_interface_cells'] = start.layout.film_ids
    np.savez_compressed(destination/'fields.npz',**fields)
    receipt = dict(schema='frreact.accepted-interface-step-result/1',checkpoints=checkpoints,
        interval_s=clock,grid_shape_zyx=list(shape),fields_sha256=sha256_file(destination/'fields.npz'),
        scope='Directional changes per cell, class and mineral within one accepted equilibrium update',
        pore_maximum_ledger_defect_m3=pore_defect,flow=flow_budget,
        applied_faces_identical=True,applied_flow_rebuilt=rebuild_steady,end_flow_resolved=rebuild_steady,
        native_saturation_preserved_before_storage=reaction_fields is not None,
        precipitated_mol=dict(zip(materials.phases,precipitated.sum(axis=(0,1)).tolist(),strict=True)),
        dissolved_mol=dict(zip(materials.phases,dissolved.sum(axis=(0,1)).tolist(),strict=True)),
        pore_loss_precipitation_m3=dict(zip(model['classes'],pore_loss.sum(axis=0).tolist(),strict=True)),
        pore_gain_dissolution_m3=dict(zip(model['classes'],pore_gain.sum(axis=0).tolist(),strict=True)),
        target_class=model['classes'][target],target_anhydrite_growth_cells=int(np.count_nonzero(
            precipitated[:,target,materials.phases.index('Anhydrite')])))
    (destination/'result.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    return receipt




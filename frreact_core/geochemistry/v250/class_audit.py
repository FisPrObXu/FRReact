"""Verify a completed class-material history from its CT, native RAW and saved spatial fields."""
from hashlib import sha256
import json
import math

import numpy as np

from geochemistry.v200.simulation import registered_input
from . import class_charge, class_native_readback, connected_storage_evidence, coupling_options
from . import directed_faces, mineral_basis, project_pipeline


def _document(reg, run, name):
    entry, path = registered_input(reg, run, name)
    return entry['sha256'], json.loads(path.read_bytes())


def _same(name, actual, expected, scale=None):
    """Check serialization and floating-point reconstruction on the local physical scale."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f'Invalid shape or nonfinite value in {name}')
    diff = np.abs(actual - expected)
    basis = np.maximum(np.abs(actual), np.abs(expected)) if scale is None else np.abs(scale)
    if np.any(diff > 256 * np.finfo(float).eps * basis):
        raise ValueError(f'{name} differs from independent readback (maximum difference {diff.max():g})')
    return float(diff.max(initial=0.))


def _spatial_reference(reg, config, grid, source):
    ref, labels = project_pipeline.labels(reg, config['layer'])
    ids = [str(int(i)) for i in source['class_ids']]
    phases = list(source['phase_names'].astype(str))
    basis = mineral_basis.for_config(config)
    shape = tuple(grid['shape_zyx'])
    factor = grid['factor']
    if (ref['sha256'] != grid['class_mask_sha256'] or ref['sha256'] != config['classification_version']
            or grid['class_mask_layer'] != config['layer'] or grid['material_rows'] != config['classes']
            or grid['class_model'] != config['class_model'] or ids != sorted(config['classes'], key=int)
            or phases != list(basis) or phases != grid['mineral_order']
            or factor != config['chemistry']['factor'] or tuple(n * factor for n in shape) != labels.shape):
        raise ValueError('The CT identity, material classes, mineral basis or grid differs')
    rows = [config['classes'][g] for g in ids]
    grouped = labels.reshape(shape[0], factor, shape[1], factor, shape[2], factor)
    volume = np.stack([np.count_nonzero(grouped == int(i), axis=(1, 3, 5)).ravel()
                       for i in ids], axis=1) * np.prod(reg.spacing)
    _same('CT class volumes', source['by_class_m3'].reshape(len(ids), -1).T, volume)
    _same('chemical cell volume', source['bulk_m3'].ravel(), volume.sum(axis=1))
    contact = source['class_contact_m3'].reshape(len(ids), -1).T
    if np.any(~np.isfinite(contact) | (contact < 0) | (contact > volume)):
        raise ValueError('A class contact volume falls outside its CT support')
    dry = np.array([(1 - r.get('storage_phi', r['phi'])) * (1 - r['material']['removed_fraction'])
                    for r in rows])
    vm = np.array([basis[p] for p in phases]) * 1e-6
    recipe = np.array([[r['solid_volume_fractions'].get(p, 0.) for p in phases] for r in rows])
    initial = (volume * dry)[:, :, None] * recipe / vm
    initial_pore = volume * (1 - dry)
    water0 = source['water_m3'].ravel()
    _same('initial water volume', water0, initial_pore.sum(axis=1), volume.sum(axis=1))
    _same('initial total mineral inventory', source['stock_mol'], initial.sum(axis=1),
          (volume[:, :, None] * recipe / vm).sum(axis=1))
    wet = np.divide(contact, volume, out=np.zeros_like(volume), where=volume > 0)
    reactive = np.array([[r['material']['accessible'] and p in r['material']['reactive_phases']
                          for p in phases] for r in rows])
    return dict(ids=ids, phases=phases, vm=vm, water0=water0, volume=volume, contact=contact,
        pore=initial_pore, initial=initial, fixed=initial * (1 - wet[:, :, None] * reactive),
        selected=np.array([[p in r['material']['volume_phases'] for p in phases] for r in rows]),
        reactive=reactive, k0=np.array([r['K_m2'] for r in rows]),
        exponent=np.array([r['material'].get('permeability_exponent') or 0. for r in rows]))


def _material(ref, state, physical, active):
    volume, initial, fixed, vm = (ref[k] for k in ('volume', 'initial', 'fixed', 'vm'))
    if ([str(int(i)) for i in state['class_ids']] != ref['ids']
            or not np.array_equal(ref['reactive'], state['class_reactive_mask'])
            or not np.array_equal(ref['selected'], state['class_volume_mask'])):
        raise ValueError('The checkpoint material or phase axes differ from the rock')
    _same('class CT volume', state['class_volume_m3'], volume)
    _same('class water contact', state['class_contact_m3'], ref['contact'])
    _same('initial class pore volume', state['class_initial_pore_m3'], ref['pore'], volume)
    _same('initial class inventory', state['class_initial_stock_mol'], initial, volume[:, :, None] / vm)
    _same('inaccessible initial inventory', state['class_fixed_stock_mol'], fixed, volume[:, :, None] / vm)
    stock = state['class_stock_mol']
    if np.any(~np.isfinite(stock) | (stock < 0)) or np.any(stock < fixed - 256*np.finfo(float).eps*initial):
        raise ValueError('A class has a negative inventory or consumed unavailable minerals')
    total = stock.sum(axis=1)
    aggregation = _same('sum of class stocks', total, state['stock_mol'])
    # Native assemblages carry accessible reactive solids. The remaining minerals
    # live in the physical model and must be added exactly once in this comparison.
    native_total = np.where(active, physical + fixed.sum(axis=1), initial.sum(axis=1))
    native_error = _same('RAW and class mineral inventories (mol)', total, native_total,
                         np.maximum(total, initial.sum(axis=1)))
    change = (stock - initial) * vm
    free = ref['pore'] - change.sum(axis=2)
    pore = ref['pore'] - (change * ref['selected']).sum(axis=2)
    eps = 256 * np.finfo(float).eps * volume
    if np.any((free < -eps) | (free > volume + eps) | (pore < -eps) | (pore > volume + eps)):
        raise ValueError('Precipitated minerals or the selected pore volume exceed local CT capacity')
    _same('physical free volume', state['class_free_capacity_m3'], free, volume)
    _same('unapplied reaction volume', state['class_fixed_geometry_difference_m3'], pore - free, volume)
    pore_error = _same('selected pore volume', state['class_pore_m3'], pore, volume)
    _same('total pore capacity', state['pore_capacity_m3'], pore.sum(axis=1), volume.sum(axis=1))
    ratio = np.divide(np.maximum(pore, 0), ref['pore'], out=np.ones_like(pore), where=ref['pore'] > 0)
    k = ref['k0'] * ratio ** ref['exponent']
    k_error = _same('permeability (m2)', state['class_K_m2'], k,
                    np.maximum(k, ref['k0']))
    return dict(max_class_sum_error_mol=aggregation, max_native_stock_error_mol=native_error,
                max_class_pore_error_m3=pore_error, max_class_permeability_error_m2=k_error,
                unapplied_reaction_volume_m3=float((pore-free).sum()))


def _flow(state, row, start):
    intervals = row.get('hydraulic_intervals', [])
    if not row['feed'] or not row['duration_s']:
        if intervals:
            raise ValueError('Unexpected throughflow interval outside supply')
        return None
    cursor = start
    for step in intervals:
        if step['start_s'] != cursor or step['end_s'] <= cursor:
            raise ValueError('Hydraulic intervals have a gap, overlap or reversal')
        cursor = step['end_s']
    if not intervals or cursor != row['time_s']:
        raise ValueError('Hydraulic intervals do not reach the supplied stage endpoint')
    digest = sha256()
    for key in directed_faces.FACE_FIELDS:
        signed, forward, backward = (state[key + ext] for ext in ('', '_forward', '_backward'))
        if np.any(forward < 0) or np.any(backward < 0):
            raise ValueError('Negative magnitude in a directed transport face')
        _same('signed vs. directed transport faces', signed, forward - backward, np.maximum(forward, backward))
        digest.update(np.ascontiguousarray(signed, dtype='<f8').tobytes())
    if digest.hexdigest() != intervals[-1]['face_array_sha256']:
        raise ValueError('Archived stage faces differ from the last transport interval')
    return dict(last_faces_sha256=digest.hexdigest(), intervals=[s['face_array_sha256'] for s in intervals])


def read(reg, job):
    config, config_digest = project_pipeline.frozen_configuration(reg, job)
    if config.get('class_model', {}).get('schema') != 'frreact.class-material/1':
        raise ValueError('请选择已完成的逐类材料任务')
    parent = reg.store.read_manifest(reg.project_id, job)
    outputs = parent['pipeline_outputs']
    grid, run = (outputs[k]['run'] for k in ('chemgrid', 'reactions'))
    child = reg.store.read_manifest(reg.project_id, run)
    report_digest, report = _document(reg, run, 'diagnostics/history_result.json')
    plan_digest, plan = _document(reg, report['plan'], 'diagnostics/history_plan.json')
    _, grid_model = _document(reg, grid, 'diagnostics/initial_grid.json')
    source_ref, path = registered_input(reg, grid, 'fields/initial_grid.npz')
    if (child['status'] != 'COMPLETED' or report['run'] != run or report['source_grid'] != grid
            or plan['source_run_id'] != grid or report['database_sha256'] != plan['database_sha256']
            or child['input_hashes'].get(f'results/{report["plan"]}/diagnostics/history_plan.json') != plan_digest
            or child['parameters']['stage_identity'] != parent['parameters']['stage_identities']['reactions']
            or grid_model['run'] != grid or report['class_model'] != config['class_model']
            or not math.isclose(report['completed_time_s'], report['expected_time_s'], rel_tol=1e-12, abs_tol=0)):
        raise ValueError('The completed job, native chemistry plan or registered grid identity differs')
    with np.load(path, allow_pickle=False) as source:
        ref = _spatial_reference(reg, config, grid_model, source)
    frozen = config['class_model']['chemistry'] == 'frozen'
    chemistry = config['chemistry']
    eligible = set(chemistry['equilibrium_phases']) | set(chemistry.get('kinetic_phases', {}))
    active = np.array([p in eligible and not frozen for p in ref['phases']])
    if (report['mineral_order'] != ref['phases'] or len(report['stages']) != child['completed_stage_index'] + 1):
        raise ValueError('The checkpoint stage count or mineral axis differs from the report')
    records = []
    start = 0.
    initial_charge = None
    charge_parent = None
    parent_files = None
    declared = config['class_model'].get('charge_policy')
    if 'charge_policy' in config['class_model'] and declared != class_charge.charge_policy.VERSION:
        raise ValueError('Unknown frozen class charge policy')
    for index, row in enumerate(report['stages']):
        prefix = f'fields/stage-{index:02d}'
        ledger_digest, saved = _document(reg, run, prefix + '/ledger.json')
        if saved != row or row['stage_index'] != index:
            raise ValueError('The stage ledger differs from its history entry')
        physical, native = class_native_readback.read(reg, run, prefix + '/native', row['time_s'],
            plan['database_sha256'], ref['water0'], ref['phases'], plan.get('phase_aliases', {}), chemistry, frozen)
        state_ref, path = registered_input(reg, run, prefix + '/state.npz')
        with np.load(path, allow_pickle=False) as state:
            measured = _material(ref, state, physical, active)
            flow = _flow(state, row, start)
            col = native['charge_component']
            if initial_charge is None:
                initial_charge = native['native_mobile_charge_mol_eq']
            volume = state['water_volume_m3'] if 'water_volume_m3' in state else ref['water0']
            mobile = float(np.dot(state['concentration_mol_L'][:, col], 1000 * volume))
            net = math.fsum((state['inlet'][col], -state['outlet'][col]))
            residual = math.fsum((native['native_mobile_charge_mol_eq'], -initial_charge, -net))
            z2 = native['native_Z2_mol']
            measured.update(transport_mobile_charge_mol_eq=mobile, net_boundary_charge_mol_eq=net,
                            cumulative_charge_residual_mol_eq=residual,
                            absolute_residual_over_endpoint_Z2=abs(residual)/z2 if z2 > 0 else None)
            if bool(declared) != ('cumulative_charge' in row):
                raise ValueError('Registered charge policy and recorded admission path disagree')
            if declared:
                doc = row['cumulative_charge']
                _, archive = registered_input(reg, run, prefix + '/charge_inputs.npz')
                if doc.get('parent') != parent_files or doc['start_s'] != start:
                    raise ValueError('Charge source does not inherit its audited parent or clock')
                charge_parent = class_charge.verify(archive.parent, doc, ref['water0']*1000., charge_parent,
                    float(state['inlet'][col]), float(state['outlet'][col]),
                    (row['reaction_updates'] or {'count':1})['count'], row['time_s'])
                measured['charge_admission'] = dict(mode=doc['mode'], policy=declared, checks=len(doc['updates']),
                    max_threshold_fraction=max(u['cumulative']['threshold_fraction'] for u in doc['updates']))
                parent_files = dict(zip(('native/checkpoint.json','state.npz','ledger.json'),
                    (native['checkpoint_sha256'],state_ref['sha256'],ledger_digest),strict=True))
        records.append(dict(stage=index, feed=row['feed'], time_s=row['time_s'], ledger_sha256=ledger_digest,
                            state_sha256=state_ref['sha256'], native=native, flow=flow, **measured))
        start = row['time_s']
    if not records or start != report['completed_time_s']:
        raise ValueError('The last stage differs from the reported endpoint')
    workers = records[-1]['native']['workers']
    runtime = report['parallel_chemistry']
    if runtime['backend'] == 'mpi':
        if (not workers or len(workers) != runtime['ranks']
                or sum(w['cells'] for w in workers) != len(ref['water0'])):
            raise ValueError('Last native checkpoint and MPI cell coverage disagree')
        # Runtime counters belong to the open pool. A resumed process can finish
        # immediately from the final checkpoint without adding chemistry calls.
        current = runtime['workers']
        if len(current) != len(workers) or any(a != b and (a['pid'] == b['pid'] or a['successful_updates'])
                for a, b in zip(current, workers, strict=True)):
            raise ValueError('Reported native MPI work differs from the committed pool')
    water = None
    if report['project_coupling'].get('water_storage', {}).get('mode') == coupling_options.CONNECTED_STORAGE:
        reread = connected_storage_evidence.read(reg, run)
        water = [{k: stage[k] for k in ('stage', 'water_residual_kg', 'max_element_relative_residual')}
                 for stage in reread['stages']]
    return dict(schema='frreact.class-physical-readback/1', job=job, run=run, grid=grid,
        configuration_sha256=config_digest, grid_sha256=source_ref['sha256'], report_sha256=report_digest,
        cells=len(ref['water0']), classes=ref['ids'], phases=ref['phases'], stages=records,
        parallel_chemistry=runtime, connected_water_and_elements=water, recorded_status=report['scientific_status'],
        charge_scope=('Each reaction update was admitted against its frozen start Z2 budget and reconstructed '
                      'from per-cell native source arrays and cumulative signed boundary transfers.'
                      if declared else 'Signed native charge minus the initial state and net recorded boundary charge '
                      'at saved endpoints. Normalization uses endpoint Z2. The original run retains its own admission policy.'))

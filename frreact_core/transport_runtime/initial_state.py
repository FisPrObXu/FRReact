"""Build a static native A0 from the specified labels, model and local database."""
import copy
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from transport_runtime.advance import advance, layout_for, model_identity, throat_placement
from transport_runtime.reaction import native_setup
from geochemistry.rc3.fluids import bind_recipes
from geochemistry.v250 import (class_charge, class_hydraulics, class_material, interface_checkpoint,
                               interface_domains, interface_package, mineral_basis)
from geochemistry.v250.class_hydraulics import ClassFlow
from geochemistry.v250.mpi_reaction_transport import MpiPartitionedReaction
from geochemistry.v250.pending_feed_state import bind_native_solution
from geochemistry.v250.runtime_checkpoint import RollingStore, json_bytes
from project_results.store import _path_lock, _write_json, sha256_file
FACE_KEYS = ("qz", "qy", "qx")


def read_labels(path, shape=(300, 300, 300)):
    labels = np.fromfile(path, dtype=np.uint8)
    if labels.size != int(np.prod(shape)):
        raise ValueError(f'Class labels do not cover the declared ZYX shape {shape}')
    return labels.reshape(shape)


def block_volume(labels, class_id, factor, voxel_m3):
    if factor < 1 or any(n % factor for n in labels.shape):
        raise ValueError('The CT axes must each contain an integral number of chemical cells')
    z, y, x = (n//factor for n in labels.shape)
    selected = (labels == class_id).reshape(z, factor, y, factor, x, factor)
    return selected.sum(axis=(1, 3, 5))*voxel_m3


def _face_sides(axis):
    return (tuple(slice(None, -1) if d == axis else slice(None) for d in range(3)),
            tuple(slice(1, None) if d == axis else slice(None) for d in range(3)))


def reference_field(source, grid, materials, config, water):
    """Solve a class-conductance Darcy field with fixed end pressures and return net faces."""
    hydraulics = config['hydraulics']
    drive = 'zyx'.index(hydraulics['axis'])
    shape = water.shape
    factor = int(grid['factor'])
    mu = hydraulics['viscosity_Pa_s']
    d = factor*np.asarray(grid['native_coordinates']['spacing'][::-1], dtype=float)
    area = np.prod(d)/d
    cells = np.arange(water.size).reshape(shape)
    permeability = materials.permeability()
    groups = len(materials.ids)
    edges, conductance, boundary = [], [], []
    for axis, key in enumerate(FACE_KEYS):
        left_slice, right_slice = _face_sides(axis)
        left, right = cells[left_slice].ravel(), cells[right_slice].ravel()
        face, local = np.divmod(source[key+'_contact_index'], groups*groups)
        group_left, group_right = np.divmod(local, groups)
        left_k, right_k = permeability[left[face], group_left], permeability[right[face], group_right]
        denominator = left_k+right_k
        harmonic = np.divide(2.*left_k*right_k, denominator, out=np.zeros_like(denominator),
                             where=denominator > 0.)
        value = np.bincount(face, weights=source[key+'_contact_count']*harmonic, minlength=len(left))
        edges.append((left, right))
        conductance.append(value*area[axis]/(factor**2*mu*d[axis]))
    ends = [cells.take(index, axis=drive).ravel() for index in (0, -1)]
    scale = 2.*area[drive]/(factor**2*mu*d[drive])
    for end, side in zip(ends, ('low', 'high'), strict=True):
        boundary.append(scale*np.einsum('ig,ig->i', permeability[end], source['contact_'+side]))
    diagonal = np.zeros(cells.size)
    rows, columns, values = [], [], []
    for axis, (left, right) in enumerate(edges):
        g = conductance[axis]
        np.add.at(diagonal, left, g)
        np.add.at(diagonal, right, g)
        rows.extend(left.tolist()); columns.extend(right.tolist()); values.extend((-g).tolist())
        rows.extend(right.tolist()); columns.extend(left.tolist()); values.extend((-g).tolist())
    rhs = np.zeros(cells.size)
    # Positive net faces point towards increasing ZYX index (towards the outlet): the inlet end
    # carries the absolute-pressure-plus-driving head, the outlet end the base head.
    for end, g, bath in zip(ends, boundary, (hydraulics['delta_p_Pa'], 0.), strict=True):
        diagonal[end] += g
        rhs[end] += g*bath
    matrix = csr_matrix((values, (rows, columns)), shape=(cells.size, cells.size))
    matrix.setdiag(diagonal)
    from geochemistry.v250.petsc_coupling import linear_world
    if linear_world() is None:
        pressure = spsolve(matrix.tocsr(), rhs)
    else:
        pressure, _ = linear_world().solve(matrix,rhs,'class_darcy_reference',symmetric=True)
    out = dict(source)
    for axis, (left, right) in enumerate(edges):
        face_shape = tuple(width-(index == axis) for index, width in enumerate(shape))
        net = (conductance[axis]*(pressure[left]-pressure[right])).reshape(face_shape)
        out[FACE_KEYS[axis]] = net
        out[FACE_KEYS[axis]+'_forward'] = np.maximum(net, 0.)
        out[FACE_KEYS[axis]+'_backward'] = np.maximum(-net, 0.)
    out['reference_pressure_Pa'] = (hydraulics['absolute_pressure_Pa']+pressure).reshape(shape)
    return out, pressure.reshape(shape)


def load_parameters(directory):
    """Load an input-only A0 template or a legacy package for static comparisons."""
    directory = Path(directory).resolve()
    path = directory/'a0-input.json'
    if not path.is_file():
        return interface_package.load(directory)
    payload = json.loads(path.read_bytes())
    if payload['schema'] != 'frreact.a0-input/1':
        raise ValueError('Unknown A0 input schema')
    model = payload['model']
    database = directory/'database.dat'
    digest = payload['database_sha256']
    if sha256_file(database) != digest:
        raise ValueError('The A0 input database differs from its declared identity')
    data = payload['parameters']
    data['database_override'] = (database, digest)
    return {'model': model}, data


def require_all_equilibrium(config):
    settings = config['chemistry']
    names = set(mineral_basis.for_config(config))
    if (set(settings['equilibrium_phases']) != names
            or settings.get('dissolve_only_phases') or settings.get('kinetic_phases')):
        raise ValueError('Every declared model phase must be a reversible equilibrium candidate')


def build_data(sem2_package, labels_path, shape=(300, 300, 300), class_ids=None,
               native_coordinates=None):
    index, data2 = load_parameters(sem2_package)
    labels = read_labels(labels_path, shape=shape)
    grid = dict(data2['grid'])
    marker = grid.get('geohistory_input')
    if marker and 'label_mapping' in marker:
        from transport_runtime.labels import label_mapping
        mapping, labels = label_mapping(labels, data2['config']['classes'], marker['source'], apply=True)
        if mapping != marker['label_mapping']:
            raise ValueError('CT mapping changed before A0 assembly')
    if native_coordinates is not None:
        if (tuple(native_coordinates['shape_zyx']) != labels.shape
                or native_coordinates['axis_order'] != 'ZYX'
                or native_coordinates['length_unit'] != 'm'):
            raise ValueError('The observation coordinate frame must match the label volume and use ZYX/metres')
        spacing = np.asarray(native_coordinates['spacing'], dtype=float)
        origin = np.asarray(native_coordinates['origin'], dtype=float)
        direction = np.asarray(native_coordinates['direction'], dtype=float)
        if (spacing.shape != (3,) or origin.shape != (3,) or direction.shape != (3, 3)
                or not np.isfinite(spacing).all() or not np.isfinite(origin).all()
                or np.any(spacing <= 0.) or not np.allclose(direction.T @ direction, np.eye(3))):
            raise ValueError('Invalid observation spacing, origin or direction')
        grid['native_coordinates'] = native_coordinates
    config = data2['config']
    materials2 = data2.get('materials')
    class_axis = materials2.ids if materials2 is not None else config['classes']
    all_ids = [int(cid) for cid in class_axis]
    target_label = all_ids[int(data2['target'])]
    if class_ids is None:
        class_ids = all_ids
    else:
        class_ids = [int(cid) for cid in class_ids]
        if not class_ids or any(cid not in all_ids for cid in class_ids):
            raise ValueError(f'class ids must be a non-empty subset of {all_ids}')
        if len(set(class_ids)) != len(class_ids):
            raise ValueError('class ids must be unique')
        # A 57R-style build must not carry unused template classes into the package
        if class_ids != all_ids:
            config = copy.deepcopy(config)
            config['classes'] = {str(cid): config['classes'][str(cid)] for cid in class_ids}
    factor = int(config['chemistry']['factor'])
    voxel = float(np.prod(np.asarray(grid['native_coordinates']['spacing'], dtype=float)))
    shape = tuple(n//factor for n in labels.shape)
    class_volume = np.stack([block_volume(labels, cid, factor, voxel) for cid in class_ids])
    storage_phi = np.array([class_material.porosities(config['classes'][str(cid)])[1] for cid in class_ids])
    water = np.einsum('cxyz,c->xyz', class_volume, storage_phi)
    bulk = np.full(shape, voxel*factor**3)
    basis = mineral_basis.for_config(config)
    phase_m3 = np.zeros((water.size, len(basis)))
    for row, cid in enumerate(class_ids):
        fractions = config['classes'][str(cid)]['solid_volume_fractions']
        recipe = np.array([fractions.get(name, 0.) for name in basis])
        phase_m3 += (class_volume[row].ravel()*(1.-storage_phi[row]))[:, None]*recipe
    stock = phase_m3/mineral_basis.volumes(basis)
    grid['phase_moles'] = dict(zip(basis, stock.sum(axis=0).tolist(), strict=True))
    source = dict(bulk_m3=bulk, water_m3=water, by_class_m3=class_volume, class_ids=np.array(class_ids),
                  class_contact_m3=class_material.contact_volumes(
                      labels, config['classes'], class_ids, factor, voxel),
                  stock_mol=stock, phase_names=np.array(list(basis)))
    source.update(class_hydraulics.build_grid(labels, class_ids, factor, config['hydraulics']['axis']))
    materials = class_material.MaterialState.create(source, config, basis)
    spacing_zyx = np.asarray(grid['native_coordinates']['spacing'][::-1], dtype=float)
    walls = [int(cid) for cid, row in config['classes'].items()
             if row['material']['initial_state'] == 'retained_rock']
    target = materials.ids.index(str(target_label))
    area = interface_domains.wall_area(labels, factor, spacing_zyx, target_label, walls)
    area[materials.contact[:, target] <= 0.] = 0.
    grid['class_mask_sha256'] = sha256(np.ascontiguousarray(labels).tobytes()).hexdigest()
    grid['class_mask_layer'] = 'phase'
    if 'geohistory_input' not in grid:
        grid['hydraulic'] = dict(grid['hydraulic'], flow_run='sem3-class-darcy-reference')
    data = dict(data2)
    if native_coordinates is not None:
        # The template supplies common parameters, never a checkpoint parent.
        data.pop('continuation_origin', None)
    data.update(config=config, source=source, materials=materials, area=area, grid=grid,
                target=target, target_inlet_m3_s=float(data2['target_inlet_m3_s']))
    source, gauge_pressure = reference_field(source, grid, materials, config, water)
    pressure = float(config['hydraulics']['absolute_pressure_Pa'])+gauge_pressure
    data['source'] = source
    data['ct_throat'] = throat_placement(data, labels, index['model']['ct_throat']['policy'])
    matched = dict(data2['matched_grid'])
    matched.update(class_mask_sha256=grid['class_mask_sha256'],
                   native_parent_time_s=0.0, native_parent_state_sha256=grid['class_mask_sha256'],
                   model=('CT-class-revision' if native_coordinates is not None else 'class-revision'),
                   source_grid='sem3-structure-package')
    data['matched_grid'] = matched
    if 'geohistory_input' in grid:
        matched.update(model='geohistory-class-revision',source_grid='specimen-class-labels')
        source.update(mineral_basis.source_fields(basis,config['chemistry']))
    data['parent_ref'] = sha256(json_bytes(dict(class_mask_sha256=grid['class_mask_sha256'],
                                                class_volumes=class_volume.astype('<f8').tobytes().hex()[:64]))).hexdigest()
    return data, labels, pressure, class_volume, water


def build_charges(engine, data2, clock):
    solution = class_charge.solution(engine)
    baseline = class_charge.initial(solution, 1./engine.scaling.factor)
    cumulative = dict(baseline, Q_expected_mol_eq=baseline['Q_A0_mol_eq'],
                      Q_state_mol_eq=baseline['Q_A0_mol_eq'])
    return dict(mode='regular', policy=data2['charges']['policy'],
                native_knobs=data2['charges']['native_knobs'], parent=data2['charges']['parent'],
                start_s=clock, updates=[dict(start_s=clock, end_s=clock, incoming_mol_eq=0.,
                                             outgoing_mol_eq=0., cumulative=cumulative)])


def prehistory_schedule(data):
    fluids = data['config']['chemistry']['fluids']
    def temperature(name):
        return float(fluids[name]['temperature_C'])
    return [dict(fluid='A0', temperature_C=temperature('A0'), duration_s=0.8),
            dict(fluid='B', temperature_C=temperature('B'), duration_s=0.8),
            dict(fluid='MIX1', temperature_C=temperature('MIX1'), duration_s=28.0)]


def build_static_a0(destination, template, labels_path, shape, coordinate_frame):
    """Initialize the actual mobile/film reactors and commit an unaged common A0."""
    index, input_data = load_parameters(template)
    require_all_equilibrium(input_data['config'])
    if (destination/'package').exists() or (destination/'checkpoints/HEAD.json').exists():
        raise FileExistsError('Use a new attempt directory to preserve the existing A0')
    destination.mkdir(parents=True, exist_ok=True)
    _write_json(destination/'progress.json', dict(state='building-geometry', clock_s=0.))
    data, _, pressure, _, water = build_data(template, labels_path, shape,
                                            native_coordinates=coordinate_frame)
    cfg = data['config']
    chemistry = cfg['chemistry']
    if chemistry['initial_fluid'] != 'A0' or cfg['class_model']['chemistry'] != 'reactive':
        raise ValueError('The declared native initial water and reactive chemistry must be A0')
    recipe_binding = bind_recipes(data['database'], data['recipes'], component_h2o=True,
                                  database_override=data['database_override'], preserve_native=True)
    data['components'] = tuple(data['components'])
    if set(recipe_binding['transport_components']) - set(data['components']):
        raise ValueError('A frozen endmember contains components outside the native reaction basis')
    data['vectors'] = {
        name: np.asarray([record['concentration_mol_L'].get(component, 0.)
                          for component in data['components']])
        for name, record in recipe_binding['recipes'].items()}
    np.testing.assert_allclose(data['vectors']['A0'], input_data['vectors']['A0'], rtol=1e-11, atol=1e-15)
    temperature = float(chemistry['fluids']['A0']['temperature_C'])
    pressure[:] = float(chemistry['fluids']['A0']['absolute_pressure_Pa'])
    zero = np.zeros(len(data['components']))
    data['parent'] = dict(water_volume_m3=water.ravel(), pressure_Pa=pressure.ravel(),
                          concentration_mol_L=np.tile(data['vectors']['A0'], (water.size, 1)),
                          inlet=zero, outlet=zero)
    interval = dict(start_s=0., end_s=0.)
    data.update(feed='A0', temperature=temperature, physical=interval, stage_windows=[interval],
                transport_substeps=16, coupling_strategy='sequential_snia')
    if 'geohistory_input' in data['grid']:
        data.update(shared_body_capacity=True,native_mode_recovery=True)
    layout = layout_for(data, data['materials'], water.ravel())
    config, stock, bulk, native_water, *_ = native_setup(data, layout)
    if not np.asarray(config['precipitate']).any(axis=0).all():
        raise ValueError('At least one declared mineral has no eligible precipitation site on this CT support')
    mw = float(index['model']['water_molar_mass_kg'])
    concentration = layout.expand(data['parent']['concentration_mol_L'])
    h2o = data['components'].index('H2O')
    material = data['materials']
    initial = interface_checkpoint.State(
        layout, concentration, concentration[:, h2o]*1e3*layout.volume_m3*mw,
        pressure.ravel(), material.stock, material.pore(), material.permeability(), zero, zero,
        np.zeros((water.size, len(data['ct_throat'].phases))), data['ct_throat'].capacity_m3)
    store = RollingStore(destination/'checkpoints', maximum_bytes=512*1024**2)
    _write_json(destination/'progress.json', dict(state='initializing-native', clock_s=0.,
        coarse_cells=layout.n_mobile, film_cells=len(layout.cells)))
    with TemporaryDirectory(prefix='.a0-native-', dir=destination) as temp:
        scratch = Path(temp)
        engine = MpiPartitionedReaction(config, stock, bulk, native_water, destination/'mpi.log')
        try:
            if tuple(engine.components) != data['components']:
                raise ValueError('Prepared liquid coordinates differ from the assembled native model')
            bind_native_solution(engine, concentration, layout.volume_m3, scratch/'bind.raw', method='targeted')
            data['charges'] = build_charges(engine, input_data, 0.)
            model = model_identity(data, engine) | {'coupling_strategy': 'sequential_snia'}
            _write_json(destination/'progress.json', dict(state='equilibrating-native', clock_s=0.))
            failures = []
            for mode in ('regular', 'difficult', 'balance'):
                case = data | {'exchange_controls': {'native_mode': mode}}
                case['native_budget_failure_path'] = destination/f'{mode}-budget-failure.json'
                if mode == 'balance':
                    case['native_failure_capture'] = dict(
                        destination=str(destination/'native-failure'), database_id=data['database'],
                        reactor_range=[0, engine.n],
                        context=dict(initialization='static A0', clock_s=0.,
                                     config_sha256=model['config_sha256']))
                try:
                    with engine.coupling_trial():
                        state, faces, checks, raw = advance(case, engine, initial, interval, scratch/mode, model,
                                                           compare_body_only=False, static_a0=True)
                    break
                except ValueError as error:
                    if not any(message in str(error) for message in
                               ('materialized feed native reaction', 'Interface element budget failed',
                                'cumulative defect')):
                        raise
                    failures.append(dict(mode=mode, error=str(error)))
                    _write_json(destination/'native-retries.json', failures)
                    if mode == 'balance':
                        raise
            data['charges'] = build_charges(engine, input_data, 0.)
            state = replace(state, inlet_mol=zero, outlet_mol=zero)
            head = interface_checkpoint.save(store, engine, state, shape=water.shape, model=model,
                fluid='A0', temperature_C=temperature, faces=faces, checks=checks,
                pre_storage_reaction=raw)
        finally:
            engine.close()
    package = destination/'package'
    interface_package.preserve_states(data, [head], package)
    index, reopened_data = interface_package.load(package)
    reopened = interface_package.open_state(package, index, 0.)
    from transport_runtime.adaptive import verify_checkpoint

    cold_path = destination/'reopened-native.json'
    verify_checkpoint(reopened_data, reopened, destination, cold_path)
    packed_cold = json.loads(cold_path.read_bytes())
    if packed_cold['checkpoint'] != head.manifest['id'] or packed_cold['communicator_size'] != 30:
        raise ValueError('Cold ranks did not reopen the admitted A0')
    phases = list(material.phases)
    summary = {}
    for col, name in enumerate(raw['saturation_names']):
        values = raw['saturation_index'][:, col][raw['saturation_index_valid'][:, col]]
        summary[str(name)] = np.percentile(values, [0, 10, 50, 90, 100]).tolist() if values.size else None
    receipt = dict(schema='frreact.all-phase-a0/1', method='native equilibrium with static pressure-bath closure',
        clock_s=0., native_clock_s=0., campaign_elapsed_s=0., checkpoint=head.manifest['id'],
        checkpoint_sha256=sha256(json_bytes(head.manifest)).hexdigest(), package=str(package),
        package_sha256=sha256_file(package/'package.json'), labels=str(labels_path),
        database_sha256=model['database_sha256'],
        labels_sha256=sha256_file(labels_path), input_template=str(template),
        input_sha256=sha256_file(template/'a0-input.json'), coordinate_frame=data['grid']['native_coordinates'],
        temperature_C=temperature, pressure_Pa=float(pressure.flat[0]), mass_balance=checks,
        advective_supply_m3=0., initial_ct_assigned_liquid_m3=float(water.sum()),
        equilibrated_liquid_m3=float(state.layout.volume_m3.sum()),
        initial_water_kg=float(initial.solvent_kg.sum()), equilibrated_water_kg=float(state.solvent_kg.sum()),
        minerals={name: dict(initial_mol=float(initial.class_stock_mol[:,:,col].sum()),
                             final_mol=float(state.class_stock_mol[:,:,col].sum()),
                             delta_mol=float((state.class_stock_mol-initial.class_stock_mol)[:,:,col].sum()),
                             allowed_native_sites=int(config['precipitate'][:,col].sum()),
                             occupied_native_input_sites=int(np.count_nonzero(stock[:,col])),
                             pre_storage_SI_range_and_percentiles=summary[name])
                  for col, name in enumerate(phases)},
        chemistry_percentiles={key: np.percentile(raw[key],[0, 10, 50, 90, 100]).tolist()
                               for key in ('pH','pe')},
        feeds={name: dict(raw_sha256=fluid['prepared_solution_sha256'], source=fluid['source'],
                         temperature_C=fluid['temperature_C'], pressure_Pa=fluid['absolute_pressure_Pa'],
                         component_mol_L=dict(zip(data['components'],data['vectors'][name].tolist(),strict=True)))
               for name, fluid in chemistry['fluids'].items()},
        cold_readback=str(cold_path), cold_readback_sha256=sha256_file(cold_path),
        package_head=index['stages'][-1])
    mapping = data['grid'].get('geohistory_input', {}).get('label_mapping')
    if mapping:
        if (mapping['native_sha256'] != receipt['labels_sha256']
                or mapping['model_sha256'] != model['ct_mask_sha256']):
            raise ValueError('Raw or material CT mask changed during assembly')
        receipt['label_mapping'] = mapping
    _write_json(destination/'build-receipt.json', receipt)
    _write_json(destination/'progress.json', dict(state='cold-verified', clock_s=0., checkpoint=receipt['checkpoint']))
    return receipt



def main():
    """Run the desktop's explicit static A0 build without a sample template fallback."""
    import argparse
    from transport_runtime.contract import ROOT
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('destination', type=Path)
    cli.add_argument('--template', required=True, type=Path)
    cli.add_argument('--labels', required=True, type=Path)
    cli.add_argument('--shape', required=True, nargs=3, type=int)
    cli.add_argument('--coordinate-frame', type=Path)
    args = cli.parse_args()
    dest = args.destination.resolve()
    if not dest.is_relative_to(ROOT/'research/_runtime/a0-builds'):
        cli.error('Use a new desktop A0 workspace')
    if not (args.template/'a0-input.json').is_file() or min(args.shape)<1:
        cli.error('A validated a0-input.json and positive ZYX shape are required')
    frame = json.loads(args.coordinate_frame.read_bytes()) if args.coordinate_frame else None
    try:
        build_static_a0(dest, args.template, args.labels, tuple(args.shape), frame)
    except (ValueError, ArithmeticError, AssertionError, OSError, RuntimeError) as exc:
        progress = dest/'progress.json'
        if progress.is_file() and not isinstance(exc, FileExistsError):
            earlier = json.loads(progress.read_bytes())
            _write_json(progress, earlier | dict(state='failed', failed_at=earlier['state'],
                                                  error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__ == '__main__':
    main()

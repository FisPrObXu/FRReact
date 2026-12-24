"""Export stage compositions from registered history without resampling chemistry."""
import json

import numpy as np

from geochemistry.rc3.fluids import database, master_species
from geochemistry.rc3.phases import catalog
from geochemistry.v200.coupled_advance import ledger_matrix
from geochemistry.v200.simulation import registered_input
from . import history, mineral_basis, phase_database


def account(reg, run, report):
    """Resolve and pin the grid, stage arrays and exact native component order."""
    files = {}

    def resolve(owner, name):
        ref, path = registered_input(reg, owner, name)
        files[f'results/{owner}/{name}'] = ref['sha256']
        return path

    grid_run = report['source_grid']
    grid = resolve(grid_run, 'fields/initial_grid.npz')
    grid_info = json.loads(resolve(grid_run, 'diagnostics/initial_grid.json').read_bytes())
    checkpoints = []
    components = None
    for stage in report['stages']:
        stem = f"fields/stage-{stage['stage_index']:02d}"
        meta = json.loads(resolve(run, stem+'/native/checkpoint.json').read_bytes())
        if meta['database_sha256'] != report['database_sha256']:
            raise ValueError('The stage and history disagree on the thermodynamic database')
        if components is not None and components != meta['components']:
            raise ValueError('The archived component order changes between stages')
        components = meta['components']
        checkpoints.append(resolve(run, stem+'/state.npz'))
    return files, (grid, grid_info, checkpoints, tuple(components))


def _require_balance(spatial, archived, column_name):
    if not np.allclose(spatial, archived, rtol=1e-8, atol=2e-17):
        raise ValueError(f'Spatial {column_name} inventory disagrees with the original ledger')


def write(folder, report, account_data):
    """Write matrices on the original reactors and keep dry regional stocks separate."""
    grid_path, grid_info, checkpoints, components = account_data
    with np.load(grid_path, allow_pickle=False) as src:
        basis = mineral_basis.from_source(src)
        if basis != mineral_basis.from_metadata(grid_info) or basis != mineral_basis.from_metadata(report):
            raise ValueError('The archived grid and history disagree on the mineral basis')
        phases = tuple(basis)
        bulk = src['bulk_m3'].ravel()
        initial_water = src['water_m3'].ravel()
        regional = 'native_region' in src
        layout = {name:src[name] for name in
                  ('native_region','regional_cell','regional_components','inaccessible_stock_mol',
                   'native_unresolved_porosity') if name in src}
    db_id = report.get('database_id', history.DB)
    db_path, db_hash = database(db_id)
    if db_hash != report['database_sha256']:
        raise ValueError('The archived calculation requires its original database for composition export')
    aliases = phase_database.aliases(db_id, phases)
    reference = catalog(db_id)
    stoich = {p:reference[aliases[p]] for p in phases}
    weights = master_species(db_path) | {'H':1.00794, 'O':15.9994}
    masses = np.asarray([sum(weights[e]*n for e,n in stoich[p]['elements'].items()) for p in phases])
    volumes = mineral_basis.volumes(basis)
    elements, aqueous_map, solid_map = ledger_matrix(components, phases, stoich)
    keep = [i for i, element in enumerate(elements) if element != 'Charge']
    names = [elements[i] for i in keep]
    aqueous_map = aqueous_map[:, keep]
    solid_map = solid_map[:, keep]
    element_mass = np.asarray([weights[e] for e in names])
    inaccessible = layout['inaccessible_stock_mol'].sum(axis=0) if regional else np.zeros(len(phases))

    np.savez_compressed(folder/'composition-grid.npz', bulk_volume_m3=bulk,
                        initial_transport_water_m3=initial_water, phase_names=phases, element_names=names,
                        phase_molar_mass_g_mol=masses, phase_molar_volume_m3_mol=volumes,
                        element_molar_mass_g_mol=element_mass, **layout)
    items = []
    for row, path in zip(report['stages'], checkpoints, strict=True):
        with np.load(path, allow_pickle=False) as stage:
            water = stage['water_volume_m3'] if 'water_volume_m3' in stage else initial_water
            stock = stage['stock_mol']
            pore = stage['pore_capacity_m3']
            aqueous = (stage['concentration_mol_L'] * (1000.*water[:, None])) @ aqueous_map
            solid = stock @ solid_map
            mass = stock*masses
            volume = stock*volumes
            dry_mass = mass.sum(axis=1, keepdims=True)
            solid_volume = volume.sum(axis=1, keepdims=True)
            with np.errstate(invalid='ignore', divide='ignore'):
                fields = dict(
                    phase_mol=stock, phase_mass_g=mass, phase_volume_m3=volume,
                    phase_dry_mass_fraction=mass/dry_mass, phase_solid_volume_fraction=volume/solid_volume,
                    solid_element_mol=solid, aqueous_element_mol=aqueous,
                    solid_element_dry_mass_fraction=solid*element_mass/dry_mass,
                    pore_capacity_m3=pore, pore_capacity_fraction=pore/bulk,
                    transport_water_m3=water,
                )
            if 'pH' in stage:
                fields.update(pH=stage['pH'], pe=stage['native_extra'][:, 0],
                              reaction_temperature_C=stage['native_extra'][:, 1])
            fields.update({name:stage[name] for name in (
                'water_kg','pressure_Pa','thermal_temperature_C','thermal_shape_zyx','thermal_spacing_zyx_m',
                'qz','qy','qx') if name in stage})
            cin, cout = stage['inlet'] @ aqueous_map, stage['outlet'] @ aqueous_map
        mineral = {entry['phase']:entry for entry in row['phases']}
        ledger = {entry['element']:entry for entry in row['elements']}
        _require_balance(stock.sum(axis=0)+inaccessible, [mineral[p]['mol'] for p in phases], 'mineral')
        _require_balance((stock.sum(axis=0)+inaccessible)*masses,
                         [mineral[p]['mass_g'] for p in phases], 'mineral mass')
        _require_balance(aqueous.sum(axis=0), [ledger[e]['aqueous_mol'] for e in names], 'aqueous')
        _require_balance(solid.sum(axis=0)+inaccessible @ solid_map,
                         [ledger[e]['solid_mol'] for e in names], 'solid')
        _require_balance(cin, [ledger[e]['cumulative_in_mol'] for e in names], 'inlet')
        _require_balance(cout, [ledger[e]['cumulative_out_mol'] for e in names], 'outlet')
        archive = f"composition-stage-{row['stage_index']:02d}.npz"
        np.savez_compressed(folder/archive, **fields, cumulative_in_element_mol=cin,
                            cumulative_out_element_mol=cout)
        items.append(dict(stage_index=row['stage_index'], stage=row['stage'], time_s=row['time_s'],
                          feed=row['feed'], path=f'fields/{archive}',
                          effective_K_m2=row.get('effective_K_m2'), Q_in_m3_s=row.get('Q_in_m3_s'),
                          Q_out_m3_s=row.get('Q_out_m3_s'), hydraulics=row.get('hydraulics'),
                          archived_internal_faces_m3_s=all(name in fields for name in ('qz','qy','qx'))))
    return dict(
        schema='frlbm.v25.history-composition/1', grid='fields/composition-grid.npz',
        source_history=report['run'], source_grid=report['source_grid'], stages=items,
        phase_order=list(phases), element_order=names, database_sha256=db_hash,
        coarse_shape_zyx=grid_info['shape_zyx'], native_coordinates=grid_info['native_coordinates'],
        association='independent wet reactor' if regional else 'coarse cell in C-order ZYX',
        conventions={
            'composition': 'Matrices are ordered (reactor, phase or element). Fractions are 0–1. An undefined rock fraction is NaN.',
            'pore_capacity_fraction': 'Modeled pore capacity divided by bulk volume belonging to that reactor.',
            'water': 'Local water volume is the transport capacity. Optional water_kg is the archived solvent mass.',
            'dry_rock': ('Regional inaccessible_stock_mol is a separate immobile mineral inventory on coarse ZYX cells. '
                         'Include it once when reconstructing total stock. Reactor fractions describe the supported reactor only.'
                         if regional else 'All coarse rock inventory is included in the reactor matrices.'),
            'flow': ('qz, qy and qx are included only when the original stage saved its active internal face arrays. '
                     'Use source-grid and registered hydraulic dependencies for other intervals and for native fields.'),
            'temperature': ('Reaction temperature is exported where read from native reaction output. A distinct sensible-heat '
                            'array, when present, retains its archived thermal grid.'),
        },
    )

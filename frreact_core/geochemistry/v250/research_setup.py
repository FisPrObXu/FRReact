"""Database-backed choices and reusable recipes for the research workbench."""

from hashlib import sha256
import json
import math

from geochemistry.rc3.fluids import ATM_PA, database, master_species, solution_block
from geochemistry.rc3.phases import catalog
from geochemistry.v200.aqueous_preparation import AqueousEngine, dissolved, raw_state, verify_mix

from . import history, mineral_basis, phase_database, template_library, template_parameters


ROCK_TAG = 'rock-composition'
REFERENCE_VOLUMES = {
    'Aragonite': (34.15, {'Ca':1, 'C':1, 'O':3}, 25),
    'Calcite': (36.93, {'Ca':1, 'C':1, 'O':3}, 25),
    'Dolomite': (64.34, {'Ca':1, 'Mg':1, 'C':2, 'O':6}, 25),
    'Boehmite': (19.54, {'Al':1, 'O':2, 'H':1}, 15),
    'Gibbsite': (31.96, {'Al':1, 'O':3, 'H':3}, 15),
}


def _phases(database_id, profile):
    if profile == 'declared':
        allowed = mineral_basis.SUPPORTED
    elif profile == 'legacy':
        allowed = mineral_basis.LEGACY | mineral_basis.SALTS
    else:
        allowed = mineral_basis.for_config({'chemistry': {'database': database_id, 'phase_profile': profile}})
    native = catalog(database_id)
    names = phase_database.THERMODDEM_NAMES if database_id == phase_database.THERMODDEM else {}
    return {phase: name for phase in sorted(allowed)
            if (name := names.get(phase, phase)) in native
            and (database_id != phase_database.THERMODDEM
                 or native[name]['elements'] == phase_database.PHASE_ELEMENTS[phase])}


def chemistry_choices(database_id, profile):
    path, _ = database(database_id)
    phases=_phases(database_id, profile)
    aliases=phase_database.THERMODDEM_NAMES if database_id==phase_database.THERMODDEM else {}
    reverse={native:name for name,native in aliases.items()}
    solids={}
    for native,row in phase_database.solid_phases(database_id).items():
        name=reverse.get(native,native)
        if name in phase_database.PHASE_ELEMENTS and row['elements']!=phase_database.PHASE_ELEMENTS[name]:
            continue
        volume=source=None
        if name in mineral_basis.SUPPORTED:
            volume=mineral_basis.SUPPORTED[name]
            source='FRReact 已登记的固体摩尔体积'
        elif row.get('molar_volume_cm3_mol'):
            volume=row['molar_volume_cm3_mol']
            source=f'{database_id} · {native} · -Vm'
        elif native in REFERENCE_VOLUMES:
            value,elements,page=REFERENCE_VOLUMES[native]
            if elements==row['elements']:
                volume=value
                source=f'USGS Bulletin 2131，p. {page}，298.15 K，doi:10.3133/b2131'
        solids[name]=dict(native=native,formula=row['formula'],elements=sorted(row['elements']),
                          molar_volume_cm3_mol=volume,source=source)
    return dict(components=sorted(master_species(path)),phases=phases,solids=solids)


def _built_in_rocks():
    path = history.PHASE2 / 'inventory/protolith_inventory.json'
    profiles = json.loads(path.read_bytes())
    for row in profiles:
        label = row['label']
        aliases = {'Microcline': 'K-Feldspar', 'Clinochlore': 'Clinochlore-7A'}
        volumes = {aliases.get(m['mineral'], m['mineral']): m['vol_cm3_per_100g'] for m in row['inventory']}
        total = math.fsum(volumes.values())
        yield dict(id=label.split()[0], name=label, source='IODP Expedition 376 · ' + label,
                   scope='基于全岩化学反演的鲜英安岩等效矿物配方，用作条件原岩类比。',
                   fractions={name: value / total for name, value in volumes.items()})


def _rock_entry(row):
    proto=row['modules']['protolith']
    return dict(id=row['id'], name=row['name'], scope=row['notes'],
                source=proto['inventory_source'],
                fractions=row['modules']['mineral_inventory']['0'],
                **{key:proto[key] for key in ('database',mineral_basis.DATABASE_VOLUMES) if key in proto})


def rock_templates(store):
    library = template_library.Library(store)
    custom = []
    for item in library.list(tag=ROCK_TAG):
        row = library.get(item['id'], item['version'])
        if 'protolith' in row['modules'] and set(row['modules'].get('mineral_inventory', {})) == {'0'}:
            custom.append(_rock_entry(row))
    return [*_built_in_rocks(), *custom]


def save_rock_template(store, data):
    source, scope, fractions = (data[k] for k in ('source','scope','fractions'))
    name = data['name']
    template_parameters.string(name, 80)
    template_parameters.string(source, 600)
    template_parameters.string(scope, 1000)
    if not fractions:
        raise ValueError('岩样模板需要已归一化的固体配方。')
    if any(name.strip().casefold()==item['name'].casefold() for item in _built_in_rocks()):
        raise ValueError('请选择与内置岩样模板不同的名称。')
    extra={p:row for p,row in data.get(mineral_basis.DATABASE_VOLUMES,{}).items() if p in fractions}
    if set(fractions)-(mineral_basis.SUPPORTED|extra).keys():
        raise ValueError('新增数据库矿相须保留摩尔体积及其来源。')
    proto={'inventory_source': source.strip()}
    if extra:
        proto.update(database=data['database'], **{mineral_basis.DATABASE_VOLUMES:extra})
    modules = {'protolith': proto, 'mineral_inventory': {'0': fractions}}
    row = template_library.Library(store).save(
        name=name, modules=modules, purpose='experimental', notes=scope.strip(), tags=[ROCK_TAG])
    return _rock_entry(row)


def mix_fluid(data):
    """Prepare one closed aqueous mixture at the declared temperature and pressure."""
    name, parents = data['name'].strip(), data['parents']
    template_parameters.string(name, 80)
    if name in ('__proto__', 'constructor', 'prototype') or not isinstance(parents, list) or len(parents) != 2:
        raise ValueError('需要一个新名称及两种端元。')
    first, second = parents
    identifiers = [row['recipe_id'] for row in parents]
    for identifier in identifiers:
        template_parameters.string(identifier, 80)
    if len(set(identifiers)) != 2 or name in identifiers or first['database_id'] != second['database_id']:
        raise ValueError('选择同一数据库中的两种不同端元，并为混合流体指定新名称。')
    database_id = first['database_id']
    fraction, temperature, pressure = (data[k] for k in ('first_water_fraction','temperature_C','absolute_pressure_Pa'))
    if (any(type(v) not in (float,int) or not math.isfinite(v) for v in (fraction, temperature, pressure))
            or not 0 < fraction < 1 or not 0 <= temperature <= 300 or pressure <= 0):
        raise ValueError('端元水质量比例须介于 0 和 1，温度须在 0–300 °C，绝对压力须为正。')
    path, _ = database(database_id)
    masters = master_species(path)
    deck = ''.join(solution_block(row, i, masters)[0] for i, row in enumerate(parents, 1))
    with AqueousEngine(database_id) as native:
        native.run('SELECTED_OUTPUT 1\n -high_precision true\n'+deck+'END\n')
        inputs = native.solutions([1,2])
        states = [raw_state(inputs[i]) for i in (1,2)]
        weights = [w / v['mass_water'] for w, v in zip((fraction, 1-fraction), states, strict=True)]
        native.run(f'MIX 3\n 1 {weights[0]:.17g}\n 2 {weights[1]:.17g}\n'
                   f'REACTION_TEMPERATURE 3\n {temperature:.17g}\n'
                   f'REACTION_PRESSURE 3\n {pressure/ATM_PA:.17g}\nSAVE solution 3\nEND\n')
        body = native.solutions([3])[3]
    state = raw_state(body)
    # In this closed aqueous calculation, hydration and redox may redistribute
    # H and O between solvent and solutes. Verify the full element inventory.
    verify_mix(list(zip(weights, states, strict=True)), state, free_solvent_limit_kg=None)
    if not (math.isclose(state['temp'], temperature, abs_tol=1e-8)
            and math.isclose(state['pressure']*ATM_PA, pressure, rel_tol=1e-10)):
        raise ValueError('数据库计算的配液温压与指定条件不一致。')
    totals = {k: v / state['soln_vol'] for k, v in dissolved(state).items() if k not in ('H','O') and v > 0}
    source = f'闭式水相混合 · {identifiers[0]} {fraction:.6g} + {identifiers[1]} {1-fraction:.6g}（按水质量）'
    return dict(recipe_id=name, database_id=database_id, temperature_C=state['temp'],
                absolute_pressure_Pa=state['pressure']*ATM_PA, pH=state['pH'], pe=state['pe'],
                solution_units='mol/L', density_kg_L=state['density'], analytical_component_totals=totals,
                charge_balance_component=None, prepared_solution_raw=body,
                prepared_solution_sha256=sha256(body.encode()).hexdigest(), source=source)

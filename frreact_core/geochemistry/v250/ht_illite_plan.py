"""Opt-in Al-illite in a private, already prepared PhreeqcRM HT plan."""
from copy import deepcopy
from math import fsum, isclose

from . import gem_calibration, gem_conditions, gem_design, gem_rates, rm_ht_plan, rm_precipitation
from .gem_system import fingerprint, require

PHASE = rm_precipitation.ILLITE
SITE_SOURCE = 'Kaolinite'


def _stocks(plan):
    """Project zero new mass onto the same rock owners as the other clays."""
    model = plan['model']
    old = model['phases']
    stock, film = gem_design.film_and_stock_phases(plan)
    rules = plan['physical']['config']['class_model']['precipitation']
    classes = model['class_stock_mol']
    initial = plan['initial_mol']
    require(model['chemistry_engine'] == 'PhreeqcRM' and model['solid_volume_basis'] == 'initial'
            and len(old) == len(set(old)) == 23 and PHASE not in old
            and film == ['Anhydrite', 'Halite'] and SITE_SOURCE in stock
            and set(rules) == set(old) == set(initial)
            and set(model['body_ids']) <= set(rules[SITE_SOURCE])
            and SITE_SOURCE not in plan['initial']['film_phases']
            and PHASE not in plan['initial']['film_phases']
            and all(set(row) == set(old) for row in classes.values())
            and all(isclose(fsum(row[k] for row in classes.values()), initial[k], rel_tol=1.e-13)
                    for k in old), 'Expected a complete 23-phase HT parent')
    gem_design.require_ct_permissions(model)
    gem_calibration.check_profile(plan['mineral_kinetics'], plan)
    parent = plan.get('parent_rock')
    if parent is not None:
        require(parent['stock_sha256'] == fingerprint(classes), 'Stale parent stock receipt')
    model['phases'] = stock + [PHASE] + film
    model['phase_permissions'][PHASE] = 'equilibrium'
    model.setdefault('phase_rule_sources', {})[PHASE] = SITE_SOURCE
    rules[PHASE] = deepcopy(rules[SITE_SOURCE])
    for row in classes.values():
        row[PHASE] = 0.
    initial[PHASE] = 0.
    if parent is not None:
        parent['stock_sha256'] = fingerprint(classes)


def _tables(plan):
    from . import ht_illite
    phases = plan['model']['phases']
    for item in (plan, *plan['points'].values()):
        old = item['table']
        old_id = old['rm_ht']['identity']
        table = item['table'] = ht_illite.extend(old, phases)
        if item is not plan:
            # All staged CT volumes must still refer to the original A0 basis.
            gem_conditions.geometry_volumes(plan, table)
        ht_illite.verify(table, phases)
        meta = table['rm_ht']
        # Feed preparation has no solids. Preserve its original doses and
        # water-only solutions only if the entire aqueous basis is unchanged.
        def aqueous(t):
            return [r for r in t['species'] if r['state'] == 'Aqueous']
        require(meta['identity'] != old_id and PHASE in meta['correction']
                and (table['T_K'], table['P_Pa'], meta['gamma']) ==
                    (old['T_K'], old['P_Pa'], old['rm_ht']['gamma'])
                and aqueous(table) == aqueous(old)
                and all(meta['correction'][k] == v for k, v in old['rm_ht']['correction'].items()),
                'Unexpected alteration of the calibrated HT background')
        for water in item['waters'].values():
            require(water['system'] == fingerprint([old_id, water['inventory']]),
                    'Stale feed inventory')
            water['system'] = fingerprint([meta['identity'], water['inventory']])


def _surface(plan):
    # The extra zero stock changes the inventory and basis fingerprints. Keep
    # the existing rate fits. A fast equilibrium phase has no kinetic seed.
    spec = plan['mineral_kinetics']
    cal = spec['calibration']
    basis = gem_calibration.area_basis(plan)
    require(basis['phase_kg'][PHASE] == 0. and all(PHASE not in spec[k] for k in
            ('area_m2_kg', 'growth', 'seed_m2_kg_water')), 'Unexpected illite mass or rate')
    cal.update(inventory=basis['inventory'], area_basis_sha256=fingerprint(basis))
    cal['surface_sha256'] = fingerprint([spec['area_m2_kg'], spec['growth'], spec['seed_m2_kg_water'],
                                         cal['geometry'], cal['accessibility'], cal['area_basis_sha256'],
                                         spec['wetted']])
    model = plan['model']
    model['precipitation'] = rm_precipitation.policy(model, spec)
    require(model['precipitation']['modes'][PHASE] == 'fast-equilibrium',
            'Illite requires reversible wet-site equilibrium')
    gem_rates.policy(plan)


def add_illite(plan):
    """Atomically extend a private ht_history.prepare result and return it.

    Keep the original point keys until the calling experiment compiler binds
    the new rock receipts and reindexes the schedule. Never alter source files.
    """
    from .ht_history import partitions
    draft = deepcopy(plan)
    draft['model']['rm_implementation'] = rm_ht_plan.implementation()
    _stocks(draft)
    _tables(draft)
    _surface(draft)
    partitions(draft)
    sites = [key for key, phases in draft['permissions'].items() if PHASE in phases]
    require(sites and all(k.startswith('mobile-') for k in sites),
            'Missing wet-rock domains or unintended film permission for illite')
    plan.update(draft)
    return plan

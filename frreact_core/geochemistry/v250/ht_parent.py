"""Finite, CT-volume-preserving dacite norms for the five Brothers HT histories.

The solver sees independent endmembers. Crystal and glass-equivalent budgets
are a partition of those same moles, never extra phases or a glass rate law.
"""
import csv
from math import fsum, isclose
from pathlib import Path

import numpy as np

from .ct_verification_store import hashfile
from .gem_system import fingerprint, require

VERSION = 'frreact.ht-dacite/1'
T5 = Path('unregistered.csv')
T5_SHA = None
DENSE, DEFAULT, RECORDS = {}, {}, {}
# Cations and oxygens per analytical oxide. Fe2O3t is an assay convention.
OXIDES = {'Al': ('Al2O3', 2, 3), 'Ca': ('CaO', 1, 1), 'Fe': ('Fe2O3t', 2, 3),
          'K': ('K2O', 2, 1), 'Mg': ('MgO', 1, 1), 'Na': ('Na2O', 2, 1),
          'P': ('P2O5', 2, 5), 'Si': ('SiO2', 1, 2), 'Ti': ('TiO2', 1, 2)}


def _assay(reference, kg):
    require(reference in RECORDS and hashfile(T5) == T5_SHA, 'Invalid U1527 T5 reference')
    with T5.open(encoding='cp1252', newline='') as stream:
        rows = list(csv.reader(stream))
    selected = [rows[i - 1] for i in RECORDS[reference]]
    def mean(name):
        col = rows[5].index(name + ' (wt%)')
        return fsum(float(r[col]) for r in selected) / len(selected)
    ox = {name: mean(name) for name, _, _ in OXIDES.values()}
    target = {e: ox[name] / (1000 * (kg[e] + kg['O'] * o / n))
              for e, (name, n, o) in OXIDES.items()}
    return ox, target, mean('MnO')


def _norm(a):
    """Cation closure per nominal 100 g assay using the actual solver formulae."""
    # Assign half the Ti to titanomagnetite with 36 mol% ulvospinel.
    # Fe2TiO4 + SiO2 = FeTiO3 + 0.5 Fe2Si2O6 in this endmember basis.
    # The other half of Ti has an ilmenite carrier in the residual norm.
    ulv = .50 * a['Ti']
    mt = ulv * (1 - .36) / .36
    an = (a['Al'] - a['Na'] - a['K']) / 2
    ap = a['P'] / 3
    di = a['Ca'] - an - 5 * ap
    en = (a['Mg'] - di) / 2
    fs = (a['Fe'] - 3 * mt - a['Ti']) / 2
    qz = a['Si'] - 3 * (a['K'] + a['Na']) - 2 * (an + en + fs + di)
    n = dict(Albite=a['Na'], Microcline=a['K'], Anorthite=an, Diopside=di,
             Enstatite=en, Ferrosilite=fs, Quartz=qz, Fluorapatite=ap,
             Ilmenite=a['Ti'], Magnetite=mt)
    # Regional crystal compositions (Brandl et al. 2023, p. 1583).
    # Modal allocation is a test assumption. The Cpx proxy matches Mg# only.
    crystals = {
        'plagioclase': dict(Anorthite=.5 * an, Albite=.5 * an * .54 / .46),
        'orthopyroxene': dict(Enstatite=.5 * en, Ferrosilite=.5 * en * .38 / .62),
        'clinopyroxene_proxy': dict(Diopside=.25 * di, Ferrosilite=.25 * di * .39 / (.61 * 2)),
    }
    groups = {**crystals, 'spinel_proxy': dict(Magnetite=mt, Ilmenite=ulv),
              'spinel_FeO_with_silica': dict(Ferrosilite=.5 * ulv),
              'apatite': dict(Fluorapatite=ap)}
    left = {k: v - fsum(g.get(k, 0.) for g in groups.values()) for k, v in n.items()}
    require(min(n.values()) > 0 and min(left.values()) >= 0, 'Infeasible precursor norm')
    groups['residual_glass_proxy'] = {k: v for k, v in left.items() if v}
    return n, groups


def _capacity(plan):
    grid = plan['inputs']['grid']
    require(hashfile(Path(grid['path'])) == grid['sha256'] == plan['model']['grid'],
            'Changed precursor grid')
    with np.load(grid['path'], allow_pickle=False) as z:
        cap = dict(zip(map(str, z['class_ids']), (z['solid_m3'] * z['rock']).sum(0).tolist(),
                       strict=True))
    slots = plan['initial']['label_to_slot']
    require(set(cap) == set(slots) and {str(slots[i]) for i, v in cap.items() if v > 0}
            == set(plan['model']['body_ids']) and
            isclose(fsum(cap.values()), plan['reference_solid_m3'], rel_tol=1.e-12),
            'Changed precursor support')
    return cap


def _allocate(groups, vm, cap, dense, phases):
    """Allocate only within measured solid space, with no inter-class borrowing."""
    def volume(group):
        return fsum(v * vm[k] for k, v in group.items())
    allocation = {i: dict.fromkeys(phases, 0.) for i in cap}
    free = cap.copy()
    partition = {i: {} for i in cap}
    def assign(i, name, amount):
        if not amount:
            return
        group = groups[name]
        for k, v in group.items():
            allocation[i][k] += v * amount
        part = volume(group) * amount
        partition[i][name] = partition[i].get(name, 0.) + part
        free[i] -= part
    # Prefer the coarse dense class for up to 75% of the oxide proxy.
    # All unresolved oxide remains in the finer component of the rock.
    spinel = 'spinel_proxy'
    coarse = 0. if dense is None else min(.75, cap[dense] / volume(groups[spinel]))
    if coarse:
        assign(dense, spinel, coarse)
        if abs(free[dense]) < 1.e-14 * cap[dense]:
            free[dense] = 0.
    for name, amount in ((spinel, 1. - coarse), ('spinel_FeO_with_silica', 1.),
                         ('apatite', 1.), ('orthopyroxene', 1.), ('clinopyroxene_proxy', 1.),
                         ('plagioclase', 1.), ('residual_glass_proxy', 1.)):
        # Retain a modest Al-rich class 2 vs Si-rich class 3 contrast.
        weight = {i: v * (1.5 if name == 'plagioclase' and i == '2' else 1.)
                  for i, v in free.items()}
        total = fsum(weight.values())
        for i, w in weight.items():
            assign(i, name, amount * w / total)
    for i, row in allocation.items():
        require(min(row.values()) >= 0 and isclose(volume(row), cap[i], rel_tol=2.e-13),
                'Nonconservative precursor allocation in class ' + i)
    return allocation, partition, coarse


def apply_parent(plan, reference=None):
    """Update a draft plan atomically, including the signed CT surface calibration."""
    from . import gem_amr, gem_calibration, gem_wetted
    model = plan['model']
    sample = model['sample']
    require(sample in DEFAULT and sample == plan['initial']['sample'] and
            model['solid_volume_basis'] == 'initial' and
            not plan['initial']['held_isolated_mol'] and not plan['initial']['omitted_accessible_mol'],
            'Unsupported HT precursor')
    if reference is None:
        reference = DEFAULT[sample]
    ox, a, mn = _assay(reference, plan['table']['kg_mol'])
    norm, groups = _norm(a)
    cap = _capacity(plan)
    rows = {r['key']: r for r in plan['table']['species'] if r['state'] == 'Solid'}
    phases = model['phases']
    require(set(norm) <= set(phases) <= set(rows), 'Invalid HT phase list')
    vm = {k: rows[k].get('V_geometry_m3_mol', rows[k]['V_m3_mol']) for k in phases}
    factor = fsum(cap.values()) / fsum(v * vm[k] for k, v in norm.items())
    scaled = {g: {k: v * factor for k, v in row.items()} for g, row in groups.items()}
    stock, partition, coarse = _allocate(scaled, vm, cap, DENSE[sample], phases)
    totals = {k: fsum(r[k] for r in stock.values()) for k in phases}
    atoms = {e: fsum(v * rows[k]['atoms'].get(e, 0.) for k, v in totals.items())
             for e in model['components'][1:]}
    require(all(isclose(totals[k], v * factor, rel_tol=1.e-13) for k, v in norm.items())
            and all(isclose(atoms[e], v * factor, rel_tol=1.e-13) for e, v in a.items())
            and atoms['S'] == 0 and isclose(atoms['F'], atoms['P'] / 3, rel_tol=1.e-13),
            'Nonconservative HT precursor')
    dry = fsum(v * rows[k]['mass_kg_mol'] for k, v in totals.items())
    updated = dict(plan, model=dict(model, class_stock_mol=stock), initial_mol=totals,
                   initial=dict(plan['initial'], dry_kg=dry),
                   inputs=dict(plan['inputs'], parent_T5=dict(path=str(T5), sha256=T5_SHA)))
    old = plan['mineral_kinetics']
    require(old['integrator'] == gem_amr.VERSION, 'Expected wetted HT integrator')
    basis = gem_calibration.area_basis(updated)
    profile = gem_wetted.profile(basis, site_fraction=old['wetted']['site_fraction'],
                                accessibility=old['calibration']['accessibility'],
                                rtol=old['rtol'], atol=old['atol_mol_kg'])
    profile.update(integrator=old['integrator'], max_trials=old['max_trials'])
    updated['mineral_kinetics'] = profile
    gem_calibration.check_profile(profile, updated)
    audit = dict(version=VERSION, sample=sample, reference=reference,
                 records=RECORDS[reference].copy(), source_T5=T5_SHA, oxide_wt=ox,
                 excluded_MnO_wt=mn, scale_per_100g=factor, dry_kg=dry, atoms_mol=atoms,
                 phase_groups_mol=scaled, class_group_m3=partition, class_capacity_m3=cap,
                 dense_label=DENSE[sample], preferential_coarse_fraction=coarse,
                 stock_sha256=fingerprint(stock), method_sha256=hashfile(Path(__file__)),
                 assumptions='Equivalent endmembers. Zero primary S. F from apatite. '
                             '50% Ti assigned to Usp36 spinel. No separate glass kinetics.')
    updated['parent_rock'] = audit
    plan.update(updated)
    return audit


def _receipt(folder, kind, record):
    """Create a new content-addressed receipt. Never overwrite a prior input."""
    from .gem_system import canonical
    sha = fingerprint(record)
    path = folder / f'{kind}-{sha}.json'
    require(not path.is_symlink(), 'Unexpected symlink in HT receipt directory')
    if not path.exists():
        with path.open('xb') as out:
            out.write(canonical(record))
    require(hashfile(path) == sha, 'Changed HT precursor receipt')
    return dict(path=str(path), sha256=sha)


def bind_parent(plan, directory, bath='G', *, point=None):
    """Freeze a revised A0 and rock ledger after choosing the first feed and T/P.

    Supply the first schedule row's bath and point key. An omitted point selects
    the base plan. The solvent here is the nominal pore fill before reaction.
    Actual liquid and transported quantities come only from accepted ledgers.
    """
    from .gem_ledger import inventory
    audit = plan['parent_rock']
    sample = plan['model']['sample']
    stock = plan['model']['class_stock_mol']
    phases = plan['model']['phases']
    totals = plan['initial_mol']
    dry = plan['initial']['dry_kg']
    source = plan['inputs'].copy()
    for kind in ('rock', 'initial'):
        base = source.setdefault('parent_base_' + kind, source[kind])
        require(hashfile(Path(base['path'])) == base['sha256'], 'Changed base ' + kind)
    require(audit['sample'] == sample == plan['initial']['sample']
            and audit['method_sha256'] == hashfile(Path(__file__))
            and audit['stock_sha256'] == fingerprint(stock)
            and audit['dry_kg'] == dry
            and totals == {k: fsum(row[k] for row in stock.values()) for k in phases},
            'Stale HT precursor audit')
    first = plan['points'][point] if point else plan
    feed = first['waters'][bath]
    water = next(row for row in first['table']['species'] if row['key'] == 'H2O(aq)')
    solvent = (plan['volume']['original_pore_m3'] * feed['free_water_mol']
               * water['mass_kg_mol'] / feed['solution_m3'])
    require(solvent > 0 and np.isfinite(solvent), 'Invalid HT pore fill')
    volume = plan['reference_solid_m3']
    atoms = audit['atoms_mol']
    accessible = dict(atoms_mol=atoms, original_mol=totals, volume_m3=volume)
    isolated = dict(atoms_mol={}, original_mol={}, volume_m3=0.)
    rock = dict(sample=sample, dry_kg=dry, solvent_kg=solvent, WR=solvent/dry,
                pools=dict(accessible=accessible, isolated=isolated),
                omitted_mol={}, omitted_atoms_mol={}, mapped_mol=totals,
                mapped_atoms_mol=atoms, contact_mol_per_kgw={k: v/solvent for k, v in totals.items()},
                old_active_m3=volume, new_active_m3=volume, delta_active_pct=0.,
                analogue=source['parent_T5'], records=list(map(str, audit['records'])),
                scale=audit['scale_per_100g'], assumptions=audit['assumptions'],
                parent_rock=audit, base=source['parent_base_rock'],
                nominal_fill=dict(bath=bath, point=point, system=feed['system'],
                                  temperature_K=first['table']['T_K'], pressure_Pa=first['table']['P_Pa']))
    inventory(plan, rock, totals)
    initial = dict(plan['initial'], clock_s=0, precursor_mol=totals, grid_sha256=source['grid']['sha256'],
                   source_geometry_request=source['geometry']['sha256'],
                   ct_array_sha256=source['labels']['sha256'], base=source['parent_base_initial'],
                   source_template_sha256=source['template']['sha256'], rock_sha256=fingerprint(rock))
    folder = Path(directory).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    source['rock'] = _receipt(folder, 'rock', rock)
    source['initial'] = _receipt(folder, 'initial', initial)
    plan['inputs'] = source
    plan['template_totals'] = {k: v + feed['inventory'].get(k, 0.) for k, v in atoms.items()}
    return rock

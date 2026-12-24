"""Finite Fe/S redox with explicit atomic oxygen. No external electron reservoir.

The element *reference* valences are used only to interpret historical feed
assays and audit reducing equivalents. They never constrain the minimizer.
This module also runs in the isolated standard_state.py process.
"""
import math

BASIS = 'finite-H-O-Fe-S/1'
HIGH_T_NOTE = ('本机 SUPCRTBL 在 355 °C 处出现 Na⁺、K⁺ 标准态跳变。'
               '跨越该温度的趋势仅供敏感性分析，五样原压下明矾石绝对溶解度未经验证。')
CARRIERS = ('Fe+3', 'FeOH+2', 'FeCl+2', 'FeO+', 'HFeO2(aq)', 'FeO2-',
            'H2(aq)', 'O2(aq)', 'HS-', 'H2S(aq)', 'SO4-2', 'HSO4-', 'Fe+2')
MINERALS = ('Pyrite', 'Magnetite', 'Ilmenite', 'Rutile')
R = 8.314462618
# Stoffregen & Cygan (1990), Am Mineral 75, 209–220, reaction 1, table 4.
# K volume per single formula unit from USGS Bulletin 1259 (293.6 / 2).
# Gf, Hf in J/mol, S and Cp in J/(mol K), V in m3/mol. Cp = a+bT+c/T².
DATA = {
    'Alunite': ('K', -4659300., -5169800., 328., 146.8e-6, 642.03, 0., -22991000.),
    'Natroalunite': ('Na', -4622400., -5131970., 321.08, 141.15e-6, 641.5, -.00787, -23412000.)
}
EXCHANGE = ((250, 50e6, -2.56, .42), (350, 50e6, -1.73, .26), (450, 100e6, -.99, .05))


def finite(table):
    basis = table.get('balance_basis')
    if basis not in (None, BASIS):
        raise ValueError('Unknown GEMS balance basis')
    return basis == BASIS


def convert_assay(inventory, reference):
    """Convert oxide-basis assay once, before combining Sred with sulfate."""
    if {'O', 'Ti', 'Zz'} & inventory.keys() or not all(
            math.isfinite(x) and x >= 0 for x in inventory.values()):
        raise ValueError('Expected neutral legacy feed without O, Ti or charge')
    out = {k: x for k, x in inventory.items() if x}
    out['O'] = .5 * math.fsum(reference[k]*x for k, x in out.items())
    if out['O'] <= 0:
        raise ValueError('Nonpositive feed oxygen')
    if 'Sred' in out:
        out['S'] = out.get('S', 0.) + out.pop('Sred')
    return out


def standard(name, t, p, shift=0.):
    """Integrate Cp at constant volume approximation for the pressure term."""
    _, gf, _, s, v, a, b, c = DATA[name]
    r = 298.15
    dt = t-r
    g = (gf - s*dt + a*(dt-t*math.log(t/r)) - b*dt**2/2
         - c*dt**2/(2*t*r**2) + v*(p-1e5))
    return g + (shift if name == 'Natroalunite' else 0.), v


def exchange(db):
    """Calibrate one constant Na energy offset at 250 C. Hold out 350/450."""
    results = []
    for tc, p, target, sigma in EXCHANGE:
        t = tc+273.15
        ions = {k: float(db.species(k).props(t, p).G0) for k in ('K+', 'Na+')}
        dg = (standard('Natroalunite', t, p)[0] - standard('Alunite', t, p)[0]
              + ions['K+'] - ions['Na+'])
        if not results:
            shift = -R*t*target - dg
        predicted = -(dg+shift)/(R*t)
        results.append(dict(T_C=tc, P_Pa=p, lnK_obs=target, sigma=sigma,
                            ions_J_mol=ions, raw_lnK=-dg/(R*t), lnK=predicted,
                            residual=predicted-target, within_error=abs(predicted-target)<=sigma))
    if not all(row['within_error'] for row in results[:2]):
        raise ValueError('Na-K exchange calibration or 350 C validation failed')
    return dict(source='Stoffregen & Cygan 1990, reaction 1, table 4',
                volume_basis='single formula, constant V, USGS Bull 1259 K/2',
                parameters={k:list(v) for k,v in DATA.items()}, Na_shift_J_mol=shift,
                calibration_C=250, checks=results, status='research_pure_endmembers')


def mineral(name, masses, t, p, calibration):
    if not 298.15 <= t <= 643.15 or not 1e5 <= p <= 50e6:
        raise ValueError('Outside alunite candidate range')
    atoms = {DATA[name][0]:1, 'Al':3, 'S':2, 'O':14, 'H':6}
    g, v = standard(name, t, p, calibration['Na_shift_J_mol'])
    return dict(key=name, label=name, atoms=atoms, state='Solid', charge=0.,
                model='SC1990-Cp-constant-V/1', G_J_mol=g, V_m3_mol=v,
                mass_kg_mol=math.fsum(masses[k]*x for k,x in atoms.items()))


def upgrade(table, db, records):
    """Rebuild from raw SUPCRTBL formulas; remove the legacy Sred pseudo-element."""
    if finite(table) or 'database_file' in table:
        raise ValueError('Select an unmodified embedded SUPCRTBL template')
    masses = {k:v for k,v in table['kg_mol'].items() if k != 'Sred'}
    masses['Ti'] = float(db.element('Ti').molarMass())
    reference = {k:v for k,v in table['valence'].items() if k != 'Sred'}
    reference.update(O=-2, Ti=4)
    old = {r['key']:r for r in table['species']}
    aq, solids = [], []
    for k in dict.fromkeys([*old, *CARRIERS, *MINERALS]):
        raw = records[k]
        atoms = {}
        for token in raw['Elements'].split():
            n, el = token.split(':')
            atoms[el] = atoms.get(el,0.) + float(n)
        row = dict(key=k, label=old[k]['label'] if k in old else k, atoms=atoms,
                   state=raw['AggregateState'], model=next(iter(raw['StandardThermoModel'])),
                   mass_kg_mol=float(db.species(k).molarMass()), charge=raw.get('Charge',0.))
        (aq if row['state']=='Aqueous' else solids).append(row)
    aq.sort(key=lambda r: {'H+':1,'H2O(aq)':2}.get(r['key'],0))
    calibration = exchange(db)
    return dict(table, balance_basis=BASIS, alunite=calibration, kg_mol=masses,
                valence=reference, species=aq+solids+[
                    mineral(k,masses,table['T_K'],table['P_Pa'],calibration) for k in DATA])


def validate(table):
    """Reject incomplete or mixed-basis derivatives before source registration."""
    if (not finite(table) or table.get('database') != 'databases/reaktoro/supcrtbl.json'
            or 'database_file' in table):
        raise ValueError('Finite redox requires embedded SUPCRTBL')
    rows = {r['key']:r for r in table['species']}
    ref = table['valence']
    if (not set((*CARRIERS,*MINERALS,*DATA)) <= rows.keys()
            or any(rows[k]['state']!='Aqueous' for k in CARRIERS)
            or any(rows[k]['state']!='Solid' for k in MINERALS)
            or 'Sred' in ref or 'Sred' in table['kg_mol']
            or any(not r['atoms'].keys() <= ref.keys() for r in rows.values())
            or any('Ti' in r['atoms'] and r['state']!='Solid' for r in rows.values())
            or any(ref.get(k)!=v for k,v in dict(H=1,O=-2,S=6,Fe=2,Ti=4).items())):
        raise ValueError('Incomplete Fe/S/Ti redox basis')
    calibration = table.get('alunite')
    if (not isinstance(calibration,dict)
            or calibration.get('parameters')!={k:list(v) for k,v in DATA.items()}
            or not isinstance(calibration.get('Na_shift_J_mol'),(int,float))
            or not math.isfinite(calibration['Na_shift_J_mol'])):
        raise ValueError('Missing or changed alunite parameters')
    for k in DATA:
        expected = mineral(k,table['kg_mol'],table['T_K'],table['P_Pa'],calibration)
        if expected != rows[k]:
            raise ValueError('Changed alunite record '+k)

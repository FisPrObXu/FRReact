"""Literature-based surface fluxes. Positive = dissolution, negative = growth.

The optional CT law uses activities and saturation from the current aqueous
equilibrium. No historical run selects these parameters implicitly.
"""
import json
import math
from pathlib import Path

from .gem_system import fingerprint, require

VERSION = 'frreact.ct-mineral-tst/1'
IMPLICIT = 'frreact.ct-ncp-bdf/1'
LIBRARY = json.loads(Path(__file__).with_name('mineral_rates.json').read_bytes())
PHASES = LIBRARY['phases']
R_KJ = 0.00831446261815324
T_REF = LIBRARY['temperature_K']


def _number(value, low=0.):
    return type(value) in (float, int) and math.isfinite(value) and value >= low


def profile(area_m2_kg, *, growth=None, seed_m2_kg_water=None, analogues=False,
            extrapolate=False, theta=1., eta=1., rtol=1.e-3, atol_mol_kg=1.e-10,
            max_trials=512):
    """Specify each reactive area explicitly. Unlisted or zero area means inert."""
    spec = dict(model=VERSION, library_sha256=fingerprint(LIBRARY),
                area_m2_kg=dict(area_m2_kg), growth=dict(growth or {}),
                seed_m2_kg_water=dict(seed_m2_kg_water or {}),
                analogues=analogues, extrapolate=extrapolate, theta=theta, eta=eta,
                rtol=rtol, atol_mol_kg=atol_mol_kg, max_trials=max_trials)
    validate(spec)
    return spec


def validate(spec):
    from . import gem_calibration as calibration
    calibrated=isinstance(spec,dict) and spec.get('model')==calibration.VERSION
    extra={'calibration'} if calibrated else set()
    local=isinstance(spec,dict) and 'wetted' in spec
    if local and 'film_response' in spec:
        from .gem_film_exchange import VERSION as FILM
        require(spec['film_response']==FILM,'Unknown kinetic film model')
        extra.add('film_response')
        if 'passage' in spec:
            from .gem_coupling_clock import check_passage
            check_passage(spec['passage'])
            extra.add('passage')
    if local:
        extra.add('wetted')
    if isinstance(spec,dict) and 'integrator' in spec:
        from .gem_amr import VERSION as AMR
        require(spec['integrator']==IMPLICIT or (spec['integrator']==AMR and local
                and 'film_response' not in spec),'Unknown kinetic integrator')
        extra.add('integrator')
    require(isinstance(spec,dict) and set(spec) == extra | {
        'model','library_sha256','area_m2_kg','growth','seed_m2_kg_water','analogues',
        'extrapolate','theta','eta','rtol','atol_mol_kg','max_trials'}
        and (calibrated or spec['model']==VERSION) and spec['library_sha256'] == fingerprint(LIBRARY),
        'Changed kinetic model or rate library')
    require(all(type(spec[k]) is bool for k in ('analogues','extrapolate'))
            and all(_number(spec[k]) and spec[k]>0 for k in ('theta','eta','rtol','atol_mol_kg'))
            and spec['rtol']<1 and type(spec['max_trials']) is int and spec['max_trials']>0,
            'Invalid kinetic controls')
    for name in ('area_m2_kg','seed_m2_kg_water','growth'):
        values = spec[name]
        require(isinstance(values,dict) and set(values)<=set(PHASES), 'Invalid kinetic phases')
        if name!='growth':
            require(all(_number(v) for v in values.values()), 'Invalid reactive surface area')
    require(set(spec['seed_m2_kg_water'])<=set(spec['growth']), 'Unbound nucleation surface')
    enabled = {k for k,v in spec['area_m2_kg'].items() if v} | set(spec['growth'])
    require(enabled and 'Rutile' not in enabled, 'No rate or independent mobile Ti')
    require(spec['analogues'] or not any('analog' in PHASES[k] for k in enabled),
            'Analogue mineral kinetics require explicit selection')
    for k,mode in spec['growth'].items():
        row = PHASES[k]
        require(local or spec['area_m2_kg'].get(k,0)>0, 'Missing growth surface for '+k)
        require(row.get('law') not in ('replacement','oxidation','immobile')
                and (mode=='mirror' or (mode=='silica' and k=='Quartz')
                     or (calibrated and mode=='thermochimie' and k=='Kaolinite')
                     or (local and mode=='bounded-neutral' and any(t[2]==0 for t in row['terms']))
                     or (mode=='neutral' and any(t[2]==0 for t in row['terms']))),
                'Unsupported growth assumption for '+k)
    if calibrated:
        calibration.check_profile(spec)
    if local:
        from .gem_wetted import check
        check(spec)


def policy(plan):
    """Keep the time-dependent stock cap and mineral kinetics mutually exclusive."""
    if 'mineral_kinetics' not in plan:
        return None
    from .gem_design import aqueous_initialization, require_ct_permissions
    require(aqueous_initialization(plan) and 'mineral_access' not in plan
            and plan['table'].get('balance_basis')=='finite-H-O-Fe-S/1',
            'Mineral kinetics require water-only A0, explicit oxygen and no stock exposure cap')
    spec=plan['mineral_kinetics']
    validate(spec)
    require('passage' not in spec or 'coupling_clock' not in plan,
            'Cannot combine advective control with a fixed interval')
    if 'calibration' in spec:
        from .gem_calibration import check_profile
        check_profile(spec,plan)
    require_ct_permissions(plan['model'])
    keys=set(plan['model']['phases'])
    # The HT adapter handles both directions of this extra phase in the
    # equilibrium solve. Do not invent a rate law or a specific surface area.
    extra=keys-set(PHASES)
    require((not extra or (extra=={'Illite-Al'} and plan['model'].get('chemistry_engine')=='PhreeqcRM'
            and plan['model'].get('precipitation',{}).get('modes',{}).get('Illite-Al')=='fast-equilibrium'
            and plan['model'].get('phase_permissions',{}).get('Illite-Al')=='equilibrium'))
            and (set(spec['growth'])|set(spec['area_m2_kg']))<=keys-extra
            and ('Ilmenite' not in keys or 'Rutile' in keys)
            and not set(spec['growth']).intersection(plan['model']['dissolution_only']),
            'Incompatible kinetic phase permissions')
    if not spec['extrapolate']:
        active={k for k,a in spec['area_m2_kg'].items() if a}
        for item in (plan,*plan.get('points',{}).values()):
            t=item['table']['T_K']
            require(273.15<=t<=573.15
                    and (active.isdisjoint({'Alunite','Natroalunite'}) or t==T_REF),
                    'Stage requires explicit kinetic extrapolation')
    return spec


def forward(phase, temperature_K, pH, activities, *, neutral=False, extrapolate=False):
    """Far-from-equilibrium mol of *model formula* per m² per s.

    All reaction orders are powers of a(H+), including negative alkaline
    orders. The pyrite fit additionally requires the actual aqueous oxidants.
    """
    require(phase in PHASES and math.isfinite(temperature_K) and temperature_K>0
            and math.isfinite(pH), 'Invalid kinetic state')
    row=PHASES[phase]
    require(extrapolate or 273.15<=temperature_K<=573.15, 'Thermal extrapolation requires opt-in')
    law=row.get('law')
    if law=='immobile':
        return 0.
    if law=='piecewise':
        require(extrapolate or (temperature_K==T_REF and 1.<=pH<=8.),
                'Alunite has no measured high-temperature correction')
    gas_constant=.008314 if row['source']=='K3' else R_KJ
    total=0.
    for j,(logk,energy,order) in enumerate(row['terms']):
        if neutral and order!=0:
            continue
        if law=='piecewise' and j!=int(pH>=5.):
            continue
        log_rate=math.log(10.)*(logk-pH*order)
        if energy is not None:
            log_rate += energy/gas_constant*(1./T_REF-1./temperature_K)
        if law=='oxidation':
            name,exponent=row['oxidants'][j]
            a=activities.get(name)
            require(_number(a),'Missing oxidant activity '+name)
            if not a:
                continue
            log_rate += exponent*math.log(a)
        require(log_rate<709., 'Unrepresentable kinetic coefficient')
        total += math.exp(log_rate)
    return total/row.get('formula_units',1)


def flux(phase, temperature_K, pH, si, activities, *, growth=None, theta=1., eta=1.,
         extrapolate=False,calibration=None):
    """Net surface flux from a base-10 SI for the *model* formula unit."""
    require(phase in PHASES and (math.isfinite(si) or si==-math.inf)
            and _number(theta) and theta>0 and _number(eta) and eta>0, 'Invalid saturation state')
    if si==0 or (si>0 and growth is None) or phase=='Rutile':
        return 0.
    use_column=calibration is not None and phase=='Quartz'
    if use_column or growth=='thermochimie':
        from .gem_calibration import quartz,kaolinite
        if si>0 and growth=='thermochimie':
            require(phase=='Kaolinite' and calibration is not None and calibration['kaolinite'],
                    'Missing kaolinite calibration')
            return kaolinite(temperature_K,si,extrapolate)
    x=math.log(10.)*si/PHASES[phase].get('formula_units',1)
    if si>0 and growth=='silica':
        # Rimstidt & Barnes: k- times excess neutral monomer activity.
        require(phase=='Quartz' and _number(activities.get('SiO2(aq)'))
                and (extrapolate or 273.15<=temperature_K<=573.15), 'Silica growth outside fit')
        reverse=(quartz(calibration['quartz'],temperature_K,'reverse') if use_column
                 else 10.**(-.707-2598./temperature_K))
        return reverse*activities['SiO2(aq)']*math.expm1(-x)
    if si>0 and growth=='bounded-neutral':
        # A stated sensitivity law for unmeasured growth: scale the neutral
        # rate by (1 - 1/Omega). This never extrapolates an exponential
        # acceleration into far supersaturation.
        return forward(phase,temperature_K,pH,activities,neutral=True,
                       extrapolate=extrapolate)*math.expm1(-x)
    if si>0:
        require(growth in ('neutral','mirror') and phase not in ('Pyrite','Ilmenite'),
                'No reverse law for '+phase)
    k=(quartz(calibration['quartz'],temperature_K,'forward') if use_column else
       forward(phase,temperature_K,pH,activities,neutral=si>0 and growth=='neutral',
               extrapolate=extrapolate))
    if not k:
        return 0.
    # Evaluate k |1 - Omega**theta|**eta without overflow or a numerical deadband.
    z=x*theta/PHASES[phase].get('sigma',1.)
    if not z:
        return 0.
    log_gap=z+math.log1p(-math.exp(-z)) if z>1 else math.log(abs(math.expm1(z)))
    value=math.log(k)+eta*log_gap
    require(value<709., 'Unrepresentable kinetic flux')
    return math.copysign(math.exp(value),-si)

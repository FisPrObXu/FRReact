"""Versioned cumulative aqueous charge budget in real-cell units."""
from math import fsum, isfinite
import gzip
import json
import re

from project_results.store import sha256_file
from project_results.workflow import local_file

VERSION = 'frreact.charge-z2/1'
POLICY = dict(version=VERSION, water_floor_mol_eq_per_kg=1e-9, relative_to_z2=1e-8,
              reference='max(Z2_A0,Z2_start)', strict_local_floor_mol_eq_per_kg=1e-11)
MODES = {
    'regular': (1e-8, 100, 100, 10, True, 1e-15),
    'difficult': (1e-13, 200, 10, 2, True, 1e-15),
    'balance': (1e-13, 200, 10, 2, True, 1e-14),
}
KNOB_NAMES = ('convergence_tolerance','iterations','step_size','pe_step_size','diagonal_scale','tolerance')
_RAW = re.compile(r'^  -(mu|mass_water|cb)[ \t]+([^\s]+)', re.MULTILINE)


def require_policy(value):
    if value != POLICY:
        raise ValueError(f'Unknown or altered cumulative charge policy: {value}')


def raw_amounts(raw, scale):
    """Return Z2 in mol, solvent in kg, and signed mobile charge in mol equivalents."""
    values = {k:float(v) for k,v in _RAW.findall(raw)}
    if not isfinite(scale) or scale <= 0 or set(values) != {'mu','mass_water','cb'}:
        raise ValueError('Missing native ionic strength, solvent, charge or scale')
    water = values['mass_water']/scale
    z2 = 2*values['mu']*water
    charge = values['cb']/scale
    if not all(map(isfinite,(water,z2,charge))) or water <= 0 or z2 < 0:
        raise ValueError('Invalid native solvent or ionic strength')
    return z2,water,charge


def checkpoint_amounts(folder, stage):
    """Stream verified shards from one endpoint, including legacy checkpoints."""
    seen=set()
    partials=[]
    for member in stage['shards']:
        path=local_file(folder,member['archive'])
        if sha256_file(path)!=member['sha256']:
            raise ValueError('Charge reference checkpoint identity mismatch')
        values=[]
        with gzip.open(path,'rt') as stream:
            for line in stream:
                row=json.loads(line)
                i=row['cell']
                if i in seen or not member['span'][0]<=i<member['span'][1]:
                    raise ValueError('Invalid charge reference grid coverage')
                seen.add(i)
                values.append(raw_amounts(row['raw'],row['scale']))
        partials.append(tuple(map(fsum,zip(*values,strict=True))))
    if seen!=set(range(stage['cells'])):
        raise ValueError('Incomplete charge reference grid coverage')
    return tuple(map(fsum,zip(*partials,strict=True)))


def budget(water0,z2_a0,z2_start):
    if not all(map(isfinite,(water0,z2_a0,z2_start))) or water0<=0 or min(z2_a0,z2_start)<0:
        raise ValueError('Invalid frozen aqueous charge reference')
    reference=max(z2_a0,z2_start)
    floor=POLICY['water_floor_mol_eq_per_kg']*water0
    relative=POLICY['relative_to_z2']*reference
    return dict(policy_version=VERSION,W_A0_kg=water0,Z2_A0=z2_a0,Z2_start=z2_start,
                reference_Z2_mol=reference,water_floor_mol_eq=floor,
                relative_term_mol_eq=relative,threshold_mol_eq=floor+relative)


def diagnostic(frozen, state_charge, expected_charge, previous_residual, z2_end):
    residual=state_charge-expected_charge
    if not all(map(isfinite,(residual,previous_residual,z2_end))) or z2_end<0:
        raise ValueError('Invalid signed charge ledger')
    return dict(frozen,Q_state_mol_eq=state_charge,Q_expected_mol_eq=expected_charge,Z2_end=z2_end,
                signed_residual_mol_eq=residual,increment_mol_eq=residual-previous_residual,
                threshold_fraction=abs(residual)/frozen['threshold_mol_eq'],
                charge_residual_over_Z2=residual/z2_end if z2_end else None)


def check_charge(record):
    if record['threshold_fraction']>1:
        raise ValueError(f"Independent G1 charge_eq cumulative defect {record['signed_residual_mol_eq']:+.17g} mol "
                         f"exceeds {record['threshold_mol_eq']:.17g} mol")


def check_water(residual):
    if not isfinite(residual) or abs(residual)>2e-17:
        raise ValueError(f'Independent solvent-water defect {residual:.17g} kg exceeds 2e-17 kg')


def exchange(stage):
    flow=stage['boundary_transport']
    pressure=stage['connected']
    return fsum((flow['boundary_in'][3], -flow['boundary_out'][3],
                 pressure['connected_boundary_in'][3], -pressure['connected_boundary_out'][3],
                 (pressure.get('closure_bath_in_mol') or {}).get('charge_eq',0.)))


def knobs_deck(mode):
    lines = [f' -{name} {str(value).lower()}' for name, value in zip(KNOB_NAMES, MODES[mode], strict=True)]
    return 'KNOBS\n' + '\n'.join(lines) + '\nEND\n'


def set_knobs(engine, mode):
    control=MODES[mode]
    if getattr(engine,'active_knobs',None)!=control:
        engine.check(engine.rm.RunString(True,False,False,knobs_deck(mode)),
                     'set complete G1 chemical controls')
        engine.active_knobs=control

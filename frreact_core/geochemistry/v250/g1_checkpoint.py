"""Production checkpoint state. All numerical inputs are already resident on the MPI ranks."""
from math import fsum, isfinite
import json
import os
from pathlib import Path
from functools import lru_cache
from time import time_ns

import numpy as np

from project_results.store import sha256_file
from . import charge_policy, inlet_sources

MODE = 'frreact.native-checkpoint/1'
ACCEPTED = 'ACCEPTED_NATIVE_CHECKPOINT'
HISTORICAL = 'AUDITED_EVENT_WINDOW'
SOLVENT_TOTALS = ('cumulative_inlet_kg', 'cumulative_outlet_kg',
                  'cumulative_reaction_solvent_change_kg')
SOLVENT_LOW = 'cumulative_solvent_roundoff_kg'
SOLVENT_RECONCILIATION = 'frreact.solvent-ledger-reconciliation/1'


def file_identity(path):
    stat=path.stat()
    return (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)


@lru_cache(maxsize=512)
def _digest(path, identity):
    value=sha256_file(path)
    if file_identity(path)!=identity:
        raise ValueError('Input changed while being read')
    return value


def digest(path):
    identity=file_identity(path)
    if time_ns()-max(identity[-2:])<=2_000_000_000:
        return sha256_file(path)
    return _digest(path,identity)


def input_receipt(path, prior):
    identity=list(file_identity(path))
    stable=time_ns()-max(identity[-2:])>2_000_000_000
    if stable and prior and prior['file_identity']==identity:
        return prior
    return dict(file_identity=identity,sha256=_digest(path,tuple(identity)) if stable else sha256_file(path))


def initial_budget(water, dry_rock):
    if not all(isfinite(v) and v > 0 for v in (water, dry_rock)):
        raise ValueError('Invalid initial solvent or dry-rock mass')
    return dict(initial_solvent_kg=float(water), initial_dry_rock_kg=float(dry_rock),
                cumulative_inlet_kg=0., cumulative_outlet_kg=0., cumulative_reaction_solvent_change_kg=0.,
                cumulative_nominal_inlet_m3=0., inlet_label_stock_kg=[0.] * len(inlet_sources.LABELS))


def historical_budget(proof, stage):
    last = proof['verified_stages'][-1]
    if last['stage'] != stage:
        raise ValueError('Historical checkpoint is not the registered endpoint')
    keys = ('initial_solvent_kg', 'initial_dry_rock_kg', 'cumulative_inlet_kg', 'cumulative_outlet_kg',
            'cumulative_reaction_solvent_change_kg')
    return {key: proof[key] for key in keys} | dict(cumulative_nominal_inlet_m3=last['cumulative_nominal_inlet_m3'],
        inlet_label_stock_kg=last.get('inlet_label_stock_kg', [0.] * len(inlet_sources.LABELS)))


def advance_budget(previous, flow, exchange, shards, water, label_stock):
    """Carry the original signed water and inlet-label balances across batch boundaries."""
    budget = previous.copy()
    increments = (
        (flow['boundary_in'][0], exchange['connected_boundary_in'][0]),
        (flow['boundary_out'][0], exchange['connected_boundary_out'][0]),
        (exchange['first_equilibrium_solvent_change_kg'],
         *(s['final_equilibrium_solvent_change_kg'] for s in shards)))
    low_parts = []
    for key, low, increments_here in zip(SOLVENT_TOTALS, previous.get(SOLVENT_LOW, (0., 0., 0.)),
                                         increments, strict=True):
        terms = (previous[key], low, *increments_here)
        budget[key] = fsum(terms)
        low_parts.append(fsum((*terms, -budget[key])))
    budget[SOLVENT_LOW] = low_parts
    inlet, outlet, reaction = (budget[key] for key in SOLVENT_TOTALS)
    low_inlet, low_outlet, low_reaction = low_parts
    budget['water_residual_kg'] = fsum((water, -budget['initial_solvent_kg'], -inlet, -low_inlet,
                                       outlet, low_outlet, -reaction, -low_reaction))
    try:
        charge_policy.check_water(budget['water_residual_kg'])
    except ValueError as error:
        raise ValueError(f"Solvent-water balance {budget['water_residual_kg']:.17g} kg exceeds 2e-17 kg") from error
    budget['cumulative_nominal_inlet_m3'] = fsum((previous['cumulative_nominal_inlet_m3'],
                                                  flow.get('imposed_inlet_volume_m3', 0.)))
    if label_stock is not None:
        label = exchange['inlet_sources']
        output = sum(np.asarray(label[k]) for k in ('advective_out_kg', 'pressure_out_kg', 'closure_out_kg'))
        np.testing.assert_allclose(label_stock + output, np.asarray(previous['inlet_label_stock_kg']) +
                                   label['advective_in_kg'], rtol=2e-9, atol=1e-19)
        budget['inlet_label_stock_kg'] = label_stock.tolist()
    return budget


def restart_budget(previous, restart, stage, result_sha256):
    """Apply a registered, parent-bound reconstruction of the same solvent ledger."""
    receipt_path = os.environ.get('FRREACT_SOLVENT_LEDGER_RECEIPT')
    budget = previous['budget']
    if not receipt_path:
        return budget
    path = Path(receipt_path)
    fingerprint = digest(path)
    if fingerprint != os.environ.get('FRREACT_SOLVENT_LEDGER_RECEIPT_SHA256'):
        raise ValueError('Registered solvent reconstruction receipt changed')
    receipt = json.loads(path.read_bytes())
    if receipt['parent_run'] != restart.parent.parent.name:
        return budget
    if (receipt['schema'] != SOLVENT_RECONCILIATION or receipt['parent_stage'] != stage
            or receipt['parent_result_sha256'] != result_sha256 or receipt['accepted_s'] != previous['end_s']
            or receipt['recorded_residual_kg'] != budget['water_residual_kg'] or SOLVENT_LOW in budget):
        raise ValueError('Solvent reconstruction does not match the accepted native parent')
    highs, lows = receipt['totals_kg'], receipt['low_kg']
    if len(highs) != 3 or len(lows) != 3 or not all(isfinite(v) for v in (*highs, *lows)):
        raise ValueError('Invalid reconstructed solvent totals')
    corrections = [fsum((hi, lo, -budget[key])) for key, hi, lo in
                   zip(SOLVENT_TOTALS, highs, lows, strict=True)]
    residual = fsum((budget['water_residual_kg'], -corrections[0], corrections[1], -corrections[2]))
    charge_policy.check_water(residual)
    if abs(residual - receipt['reconstructed_residual_kg']) > 1.e-32:
        raise ValueError('Solvent reconstruction residual cannot be reproduced')
    return budget | dict(zip(SOLVENT_TOTALS, highs, strict=True)) | {
        SOLVENT_LOW: lows, 'water_residual_kg': residual,
        'solvent_reconstruction_sha256': fingerprint}


def active_element_limits(expected, inert_elements, initial_water, policy):
    return policy['floor_mol_per_kgw'] * initial_water + policy['relative'] * np.abs(expected - inert_elements)


def local_fields(cells, inert, bulk, basis, solid_atoms, gas_atoms, tags):
    mobile = np.stack([basis.read(c.raw, c.scale) for c in cells])
    solid = np.stack([c.mineral for c in cells]) + inert
    gas = np.stack([c.gas for c in cells])
    pore = np.array([c.pore for c in cells])
    fields = dict(pH=np.array([c.pH for c in cells]), pe=np.array([c.pe for c in cells]),
                  pressure_Pa=np.array([c.pressure for c in cells]), porosity=pore / bulk,
                  gas_saturation=np.array([c.gas_volume for c in cells]) / pore, gas_mol=gas,
                  liquid_volume_m3=np.array([c.liquid for c in cells]), water_kg=mobile[:, 0],
                  minerals_mol=solid, dissolved_element_mol=basis.elemental(mobile)[:, 1:],
                  solid_element_mol=solid @ solid_atoms, gas_element_mol=gas @ gas_atoms)
    if 'Cl' in basis.names:
        fields['chloride_mol_kgw'] = mobile[:, basis.names.index('Cl')] / mobile[:, 0]
    if tags is not None:
        fields.update({f'inlet_{label}_kg': tags['kg'][:, i] for i, label in enumerate(inlet_sources.LABELS)})
    return fields


def write_fields(path, pieces, shape, temperature, phases, gases, elements, initial_solids):
    fields = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    changes = (fields['minerals_mol'] - initial_solids).sum(axis=0)
    arrays = {key: value.reshape((*shape, *value.shape[1:])) for key, value in fields.items()}
    pending = path.with_suffix('.pending.npz')
    np.savez_compressed(pending, mineral_names=phases, gas_names=gases, element_names=elements,
                        temperature_C=np.full(shape, temperature), **arrays)
    pending.replace(path)
    return dict(field_path=str(path), field_sha256=sha256_file(path),
                cumulative_mineral_changes_mol=dict(zip(phases, changes.tolist(), strict=True)))


def stages(document):
    """Return this window's committed prefix, rejecting a gap or a partially described checkpoint."""
    result = []
    for row in document['stages']:
        if row['state'] != 'ACCEPTED':
            break
        state = row['framework_checkpoint']
        if state['mode'] != MODE or (result and result[-1]['end_s'] != state['start_s']):
            raise ValueError('Discontinuous native checkpoint')
        if (state['stage'] != row['stage'] or state['end_s'] != row['geologic_clock']['end_s']
                or not state['start_s'] < state['end_s'] or Path(state['field_path']).name != row['stage'] + '.npz'):
            raise ValueError('Native checkpoint stage or clock differs')
        result.append(state)
    if any(row['state']=='ACCEPTED' for row in document['stages'][len(result):]):
        raise ValueError('Accepted checkpoint follows a rejected state')
    if not result:
        rejected=next((r for r in document['stages'] if r['state'].startswith('REJECTED')),None)
        if rejected:
            raise ValueError(f"{rejected['state']}: {rejected.get('paired_error') or rejected.get('failed_cells') or ''}")
    if not result or result[-1]['end_s'] != document['accepted_physical_time_s']:
        raise ValueError('Missing accepted native endpoint')
    return result


def progress(results, plan):
    """Read only the small atomically published native result while a batch is in flight."""
    done=plan.get('accepted_s',0.)
    checkpoint=plan.get('last_checkpoint')
    child=plan.get('active_child')
    if child:
        path=results/child/'fields/g1_native/result.json'
        if path.is_file():
            import json
            native=json.loads(path.read_bytes())
            rows=[s for s in native['stages'] if s['state']=='ACCEPTED']
            if rows and 'framework_checkpoint' in rows[-1]:
                saved=stages(native)
                return dict(progress_s=done+saved[-1]['end_s']-saved[0]['start_s'],
                            recovery_run=child,recovery_stage=saved[-1]['stage'])
    return dict(progress_s=done,recovery_run=checkpoint,recovery_stage=None)

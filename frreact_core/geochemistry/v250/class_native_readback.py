"""Read physical mineral and aqueous inventories from archived PhreeqcRM reactor dumps."""
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json

import numpy as np

from geochemistry.v200.simulation import registered_input
from . import reaction_partitions


def _reactors(path, meta, inverse_scale, equilibrium, kinetics, nphases):
    """Stream one owner's RAW once. Missing mineral entities have zero native inventory."""
    cells = len(inverse_scale)
    if meta['n'] != cells:
        raise ValueError('Native RAW owner has different chemistry cell coverage')
    aqueous = np.full((cells, 3), np.nan)
    stock = np.zeros((cells, nphases))
    seen = np.zeros(stock.shape, dtype=bool)
    fields = {b'-mu': 0, b'-mass_water': 1, b'-cb': 2}
    owners = {key: np.zeros(cells, dtype=bool) for key in
              (b'SOLUTION_RAW', b'EQUILIBRIUM_PHASES_RAW', b'KINETICS_RAW')}
    digest = sha256()
    entity = None
    phase = None
    with ExitStack() as files:
        original = files.enter_context(path.open('rb'))
        stream = (files.enter_context(gzip.GzipFile(fileobj=original))
                  if original.peek(2)[:2] == b'\x1f\x8b' else original)
        for line in stream:
            digest.update(line)
            tokens = line.lstrip().split(None, 2)
            if not tokens:
                continue
            key = tokens[0]
            if key.endswith(b'_RAW') or key == b'END':
                if phase is not None:
                    raise ValueError('Finite native phase has no recorded amount')
                entity = key if key in owners else None
                phase = None
                if entity:
                    cell = int(tokens[1])
                    if not 0 <= cell < cells or owners[entity][cell]:
                        raise ValueError('Missing or duplicate native RAW cell ownership')
                    owners[entity][cell] = True
            elif entity == b'SOLUTION_RAW' and key in fields:
                col = fields[key]
                if np.isfinite(aqueous[cell, col]):
                    raise ValueError('Duplicate native aqueous quantity')
                aqueous[cell, col] = float(tokens[1])
            elif entity in (b'EQUILIBRIUM_PHASES_RAW', b'KINETICS_RAW'):
                if key == b'-component':
                    if phase is not None:
                        raise ValueError('Finite native phase has no recorded amount')
                    mapping = equilibrium if entity == b'EQUILIBRIUM_PHASES_RAW' else kinetics
                    name = tokens[1].decode()
                    if name not in mapping:
                        raise ValueError(f'Unexpected native phase or rate {name}')
                    phase = mapping[name]
                elif key == (b'-moles' if entity == b'EQUILIBRIUM_PHASES_RAW' else b'-m'):
                    if phase is None or seen[cell, phase]:
                        raise ValueError('Unidentified or duplicate finite native mineral amount')
                    stock[cell, phase] = float(tokens[1])
                    seen[cell, phase] = True
                    phase = None
    if (phase is not None or digest.hexdigest() != meta['raw_sha256'] or not owners[b'SOLUTION_RAW'].all()
            or not np.isfinite(aqueous).all() or np.any(aqueous[:, 0] < 0) or np.any(aqueous[:, 1] <= 0)
            or not np.isfinite(stock).all() or np.any(stock < 0)):
        raise ValueError('Native chemistry RAW identity, finite phase amount or aqueous state differs')
    return stock * inverse_scale[:, None], aqueous


def read(reg, run, prefix, expected_time, database_sha, initial_water_m3, phases, aliases, chemistry, frozen):
    """The initial one-litre water reactor fixes the scale for its entire history."""
    ref, index_path = registered_input(reg, run, prefix + '/checkpoint.json')
    index = json.loads(index_path.read_bytes())
    n = len(initial_water_m3)
    if (index['n'] != n or index['time_s'] != expected_time or index['database_sha256'] != database_sha
            or np.any(~np.isfinite(initial_water_m3) | (initial_water_m3 <= 0))):
        raise ValueError('Native checkpoint grid, database, time or initial water differs')
    eq = {aliases.get(p, p): i for i, p in enumerate(phases) if not frozen and p in chemistry['equilibrium_phases']}
    kin = {f'RC3_{i}': i for i, p in enumerate(phases) if not frozen and p in chemistry.get('kinetic_phases', {})}
    if 'shards' in index:
        index = reaction_partitions.read_index(index_path.parent)
        ranks = reaction_partitions.worker_ranks(index)
        ranges = [(s['start'], s['stop'], f'/rank-{rank:03d}', s.get('work'))
                  for rank, s in zip(ranks, index['shards'], strict=True)]
    else:
        if 'schema' in index or 'raw_sha256' not in index:
            raise ValueError('Unknown single-module native checkpoint format')
        ranges = [(0, n, '', None)]
    physical = np.empty((n, len(phases)))
    totals = np.zeros(3)
    for start, stop, suffix, _ in ranges:
        owner = (json.loads((index_path.parent / suffix[1:] / 'checkpoint.json').read_bytes())
                 if suffix else index)
        if owner['database_sha256'] != database_sha or owner['time_s'] != expected_time:
            raise ValueError('Native chemistry shard database or clock differs from its parent')
        _, path = registered_input(reg, run, prefix + suffix + '/engine.raw')
        inverse = initial_water_m3[start:stop] * 1000.
        physical[start:stop], sol = _reactors(path, owner, inverse, eq, kin, len(phases))
        water = sol[:, 1] * inverse
        totals += (water.sum(), (2 * sol[:, 0] * water).sum(), np.dot(sol[:, 2], inverse))
    return physical, dict(checkpoint_sha256=ref['sha256'], native_water_kg=totals[0],
        native_Z2_mol=totals[1], native_mobile_charge_mol_eq=totals[2],
        charge_component=index['components'].index('Charge'),
        workers=[work for _, _, _, work in ranges if work is not None])

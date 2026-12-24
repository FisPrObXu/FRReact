"""A zero-duration CT state. Only the registered, solid-free water is speciated."""
from pathlib import Path
from time import perf_counter

import numpy as np

from . import gem_design as gd
from .activity_world import ActivityAudit
from .ct_inlet import put
from .ct_verification_store import load
from .gem_ct_batch import Audit
from .gem_node import GemNode
from .gem_system import fingerprint, register, require, verified


def _binding(plan, key, folder):
    water = plan['waters'][key]
    table = plan['table']
    binding = register(folder/'salts.lst', table['database']+' '+fingerprint(table),
                       mode=plan['model']['mode'])
    require(binding['sha256'] == water['system'], 'Wrong initial water package')
    return binding


def _feed(plan, key):
    require(Path(key).name == key, 'Invalid initial water key')
    package = next(iter(plan['systems'].values()))
    base = Path(package['binding']['entry']).parent.parent
    return _binding(plan, key, base/('feed-'+key))


def _check(plan, key, binding):
    """Check the already solved feed against the native blank and elemental assay."""
    water = plan['waters'][key]
    result = water['native']
    with GemNode(binding) as node:
        template = node.dump()
        audit = Audit(binding, template, plan['table'])
        inventory = water['inventory']
        require(not audit.solids and set(audit.names[:-1]) == set(inventory)
                and np.allclose(template['bIC'], [inventory[k] for k in audit.names[:-1]]+[0.],
                                rtol=1.e-14, atol=0.)
                and (template['TK'],template['P']) == (plan['table']['T_K'],plan['table']['P_Pa']),
                'A0 requires a matching aqueous-only assay')
        checks = audit.check(template, result, 1.)
        require(water['pH'] == result['pH'] and water['ionic_strength'] == result['IS']
                and water['solution_m3'] == result['vPS'][0] > 0.
                and water['free_water_mol'] == result['xPA'][0] > 0.
                and water['charge_mol_eq'] == result['bPS'][-1],
                'Changed initial liquid properties')
        node.load(result)
        require(node.dump() == result, 'Initial aqueous DBR did not round trip')
        ActivityAudit(binding).check(dict(method='AIA', node=node.snapshot(0,'mobile')))
        return checks


class AqueousInitial:
    """Archive one intensive feed state, scaled to the actual water in every domain."""

    def __init__(self, grid, interval):
        self.grid = grid
        self.interval = interval
        self.key = gd.initial_water_key(grid.model, grid.p['waters'])
        water = grid.p['waters'][self.key]
        require(gd.aqueous_initialization(grid.p) and grid.point is None
                and interval['parent'] is None and interval.get('point') is None
                and 'point_change' not in interval
                and interval['start_s'] == interval['duration_s'] == interval['end_s'] == 0
                and interval['bath'] == self.key == gd.initial_bath_key(grid.model, grid.p['waters'])
                and interval['solution'] == water['system'] and interval['transport'] == {},
                'Invalid aqueous-only initial interval')

    def _record(self):
        from .gem_production import _array_digest
        p = self.grid
        volumes = p.layout.volume_m3
        require(np.array_equal(p.material.stock, p.reference.stock)
                and np.array_equal(p.aq, p.vectors[self.key]*(1000*volumes[:,None])),
                'Changed initial solid or water inventory')
        return dict(controls=dict(scope='CT_PRODUCTION', engine='GEMS3K', parent=None,
                    chemical_s=0, accepted_s=0, request=p.model['request'],
                    interval=fingerprint(self.interval), initialization=gd.AQUEOUS_INITIALIZATION),
                    water=p.p['waters'][self.key], domains=len(volumes), mineral_contacts=0,
                    solid_sha256=_array_digest(p.reference.stock),
                    aqueous_sha256=_array_digest(p.aq), volume_sha256=_array_digest(volumes))

    def execute(self, world, folder):
        binding = _feed(self.grid.p, self.key)
        _, files = verified(binding)
        dest = folder/'feed'
        dest.mkdir(parents=True)
        (dest/'salts.lst').write_bytes(Path(binding['entry']).read_bytes())
        for role, blob in files.items():
            (dest/('salts-'+role+'.json')).write_bytes(blob)
        put(folder/'chemical.json', self._record())

    def readback(self, world, folder):
        started = perf_counter()
        p = self.grid
        record = self._record()
        require(load(folder/'chemical.json') == record, 'Changed initial aqueous record')
        binding = _binding(p.p, self.key, folder/'feed')
        checks = _check(p.p, self.key, binding)
        n = record['domains']
        timing = dict(seconds=perf_counter()-started, ranks=world.dispatch('resources'))
        return (p.shared.stock.copy(), p.aq.copy(), p.layout.volume_m3.copy(),
                np.full(n, record['water']['pH']), np.tile(checks,(n,1)), timing)

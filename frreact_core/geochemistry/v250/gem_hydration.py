"""Closed finite-water equilibrium for repeated mobile A0 aqueous-axis failures.

The v1 hypothesis reserves a fraction of *aqueous H atoms*, including solutes.
A positive water-equivalent multiplier must support the active bound. Auxiliary
solid shifts only locate a candidate, never determine its acceptance.
"""
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .gem_ct_batch import Audit, _same_bulk_divergence, initial_stock_candidate, water_failure
from .gem_node import GemNode
from .gem_system import fingerprint, require

MODEL = 'a0-aqueous-h-reserve-v1'
RESERVE = .90
FACTORS = (1., .7, .1, 3., 10.)
SHIFTS = (2., 4., 8.)


def eligible(binding, domain, dissolve, history):
    return (binding.get('initial_equilibrium') is True and binding['mode'] == 'SIA'
            and domain == 'mobile' and not dissolve and _same_bulk_divergence(history))


def _budget(total, remaining, consumed):
    """Independent checks from bPS and the net change of solid H, per fluid unit."""
    floor = RESERVE * total
    require(abs(remaining + consumed - total) <= 1.e-12 + 1.e-11 * total,
            'Aqueous and solid hydrogen imbalance')
    require(all(0. <= slack <= 1.e-11 * total for slack in
                (remaining - floor, total - floor - consumed)), 'Inactive or exceeded water budget')
    return dict(initial_H=total, minimum_H=floor, aqueous_H=remaining, solid_H_gain=consumed)


def _dual(h, pivot, stock, original):
    """Use original chemical potentials for every solid, including absent competitors."""
    multiplier = float(2. * original[pivot] / h[pivot])
    require(np.isfinite(multiplier) and multiplier > 0., 'Inactive hydration constraint')
    effective = original - .5 * multiplier * h
    error = np.where(stock > 0., abs(effective), np.maximum(0., effective))
    return multiplier, effective, float(np.max(error))


class Hydration:
    def __init__(self, contact, history):
        c = self.contact = contact
        require(not c.bounded and eligible(c.binding, c.domain, c.dissolve, history),
                'Not a repeated A0 aqueous-axis failure')
        self.total = c.fluid['H']
        self.h = np.array([c.rows[k]['atoms'].get('H', 0.) for k in c.ledger.phases], dtype=float)
        require(np.isfinite(self.total) and self.total > 0. and np.isfinite(self.h).all()
                and (self.h >= 0.).all() and (self.h > 0.).any(), 'Invalid hydration inventory')
        self.key = fingerprint([c.key, MODEL, RESERVE, history])

    def evaluate(self, pivot, shift, factor, saved=None):
        from .activity_world import ActivityAudit
        c = self.contact
        ledger = c.ledger
        h = self.h
        require(0 <= pivot < len(h) and h[pivot] > 0 and shift in SHIFTS and factor in FACTORS,
                'Unknown hydration trial')
        # One positive hydrous pivot. Stay just inside the H budget at binary64
        # precision. Any uptake by a second phase must pass both balances below.
        name = ledger.phases[pivot]
        amount = float(c.stock[name] + (self.total - RESERVE*self.total - 1.e-13*self.total)/h[pivot])
        offsets = .5 * shift * h
        offsets[pivot] = 0.
        with TemporaryDirectory() as tmp:
            binding, table = c.auxiliary(offsets, Path(tmp))
            with GemNode(binding, native_defaults=saved is None) as node:
                template = node.dump()
                check = Audit(binding, template, table)
                require(initial_stock_candidate(c.binding, check, c.fluid, c.stock)
                        and set(check.solids) == set(ledger.phases)
                        and np.array_equal(check.A[c.ids, check.names.index('H')], h),
                        'Incompatible initial hydrogen basis')
                q = check.trial(template, c.cell, {k:v*factor for k,v in c.fluid.items()},
                                {k:v*factor for k,v in c.stock.items()}, c.dissolve)
                idx = c.ids[pivot]
                bound = amount * factor
                require(q['dll'][idx] <= bound <= q['dul'][idx], 'Invalid hydrous pivot')
                q['dll'] = q['dll'].copy()
                q['dll'][idx] = q['dul'][idx] = bound
                if saved is None:
                    out, _ = node.solve(q)
                    snapshot = node.snapshot(c.cell, c.domain)
                else:
                    snapshot = saved['snapshot']
                    node.restore(snapshot, c.cell, c.domain)
                    out = node.dump()
                require(out == snapshot['payload']['dbr'] and out['xDC'][idx] == bound,
                        'Hydrous pivot or native state changed')
                metrics = check.check(q, out, factor)
                ActivityAudit(c.binding).check(dict(node=snapshot, method='nested'))
                x = np.asarray(out['xDC'])[c.ids] * (c.scale / factor)
                gap, space, used = ledger.balance(x)
                remaining = out['bPS'][check.names.index('H')] / factor
                consumed = fsum((x-ledger.old)*h) / c.scale
                budget = _budget(self.total, remaining, consumed)
                original = c.original_affinity(check, out)
                multiplier, effective, error = _dual(h, pivot, x, original)
                info = dict(budget, model=MODEL, key=self.key, fraction=RESERVE, phase=name,
                            search_shift=shift, multiplier=multiplier, solvent_H2O=out['xPA'][0]/factor)
                report = dict(price=[0., 0.], pivots={name:amount*c.scale}, equal_pivots=True,
                              factor=factor, stock=x.tolist(), free=gap.tolist(),
                              released=(space-ledger.free).tolist(), occupied=used.tolist(),
                              affinity=original.tolist(), effective=effective.tolist(), sign_error=error,
                              audit=metrics, snapshot=snapshot, hydration=info)
                value = x, gap, space, report
                require(c.certify(np.zeros(2), value), 'Uncertified hydration affinity or pore volume')
                return value

    def solve(self):
        # Try high H demand first, with no sample, cell or mineral allowlist.
        last = None
        for pivot in np.argsort(-self.h, kind='stable'):
            if self.h[pivot] <= 0.:
                break
            for shift in SHIFTS:
                for factor in FACTORS:
                    try:
                        return self.evaluate(pivot, shift, factor)
                    except (ValueError, RuntimeError) as exc:
                        last = exc
        raise ValueError(f'No certified finite-water equilibrium ({last})')


def solve(contact, history):
    # Retain the six methods and affected components without six native log messages.
    require(eligible(contact.binding, contact.domain, contact.dissolve, history),
            'Missing initial divergence')
    trace = [[method, factor, water_failure(error)]
             for method, factor, error in history]
    value = Hydration(contact, trace).solve()
    contact.trace = trace
    return contact.pack(value)


def restore(contact, payload):
    result = payload['result']
    info = result['hydration']
    require(isinstance(info, dict) and info.get('model') == MODEL and info.get('fraction') == RESERVE,
            'Unknown initial water model')
    solver = Hydration(contact, payload['trace'])
    pivot = contact.ledger.phases.index(info['phase'])
    value = solver.evaluate(pivot, info['search_shift'], result['factor'], saved=result)
    require(value[3] == result, 'Changed finite-water certificate')
    return value[0]

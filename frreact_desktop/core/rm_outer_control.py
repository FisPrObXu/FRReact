"""Step-doubling experiments on signed HT states. Independent of the worker."""
from dataclasses import dataclass

import numpy as np

from geochemistry.v250 import step_clock
from geochemistry.v250.gem_system import require
from geochemistry.v250.rm_throughflow import HALF_YEAR

MAJOR = ('Albite', 'Anorthite', 'Diopside', 'Enstatite', 'Ferrosilite',
         'Quartz', 'Microcline')
KEY = ('Anhydrite', 'Pyrite', 'Natroalunite', 'Alunite', 'Kaolinite',
       'Montmorillonite-Na', 'Clinochlore,ordered', 'Fluorapatite', 'Ilmenite', 'Rutile')
ELEMENTS = ('Fe', 'S', 'Al', 'Si', 'Mg', 'Ca', 'K', 'Na', 'Ti', 'P', 'F')


@dataclass(frozen=True)
class Limits:
    # Pilot accuracy goals, not physical cutoffs. Never zero physical transfers.
    major: float = .05
    secondary: float = .10
    net: float = .05
    spatial: float = .10
    front_cells: int = 1
    elemental: float = .10
    permeability: float = .05
    porosity: float = .01
    flow: float = .10
    voxel_count: float = 1.
    cadence: int = 24
    rate_event: float = .35
    hold: int = 2


RULES = Limits()


def threshold(name, share):
    if name in MAJOR or share >= .05:
        return RULES.major
    if name in KEY or share >= .01:
        return RULES.secondary
    return None


def opposed(a, b, atol):
    return (a*b < 0) & (np.minimum(abs(a), abs(b)) > atol)


@dataclass(frozen=True)
class Clock:
    seconds: float
    tested: float = 0.
    age: int = 0
    stable: int = 0
    cuts: int = 0
    retry_end: float | None = None

    def __post_init__(self):
        require(0 < self.seconds <= HALF_YEAR, 'Invalid trial duration')

    def reason(self, event=None):
        if event:
            return event
        if self.cuts:
            return 'cutback'
        if not self.tested:
            return 'initial'
        if self.seconds > self.tested:
            return 'growth'
        if self.age+1 >= RULES.cadence:
            return 'periodic'

    def shorter(self, start, end):
        # The existing first half is the new coarse candidate. No advance.
        middle = step_clock.partition(start, end, 2)[1]
        return Clock(middle-start, cuts=self.cuts+1, retry_end=middle)

    def accepted(self, checked, event=False):
        require(checked or self.reason() is None, 'Missing step comparison')
        stable = 0 if event or checked else self.stable+1
        grow = stable >= RULES.hold and self.seconds < HALF_YEAR
        return Clock(min(HALF_YEAR, 2*self.seconds) if grow else self.seconds,
                     self.seconds if checked else self.tested,
                     0 if checked else self.age+1, 0 if grow else stable)


def front(field, shape):
    # Inlet along x. Measure depth containing 90% of the altered volume.
    mass = abs(field).reshape(*shape, -1).sum(axis=(0, 1, 3)).cumsum()
    return int(np.searchsorted(mass, .90*mass[-1])) if mass[-1] else None


def flow_error(a, b):
    # Per-section total variation of the forward discharge distribution.
    def fraction(q):
        pos = np.maximum(q, 0.)
        total = pos.sum(axis=(0, 1))
        require(np.all(total > 0), 'No forward discharge')
        return pos/total
    tv = .5*abs(fraction(a[2])-fraction(b[2])).sum(axis=(0, 1))
    signed = sum(abs(x-y).sum() for x, y in zip(a, b, strict=True))
    return dict(max_section_tv=float(tv.max()), mean_section_tv=float(tv.mean()),
                signed_l1=float(signed/sum(abs(y).sum() for y in b)))


def mineral_error(names, vm, voxel, shape, initial, coarse, mid, fine):
    """Inventory per grid cell, [cell, phase]. Transfer is positive for growth."""
    require(all(np.isfinite(x).all() and (x >= 0).all()
                for x in (initial, coarse, mid, fine)), 'Invalid mineral inventory')
    a, b = coarse-initial, fine-initial
    x, y = a.sum(0), b.sum(0)
    first, last = (mid-initial).sum(0), (fine-mid).sum(0)
    atol = RULES.voxel_count*voxel/vm
    scale = max(abs(y).sum(), atol.min())
    largest = max(abs(x).sum(), abs(y).sum(), atol.min())
    volume = abs(b*vm).sum()
    spatial = abs((a-b)*vm).sum()/max(volume, voxel)
    net = abs(x-y).sum()/scale
    near = max(abs(a*vm).sum(), volume) <= voxel
    positions = [front(v*vm, shape) for v in (a, b)]
    issues, phases = [], {}
    if not near:
        if net > RULES.net:
            issues.append('net')
        if spatial > RULES.spatial:
            issues.append('spatial')
        if None in positions or abs(positions[0]-positions[1]) > RULES.front_cells:
            issues.append('front')
    for k, name in enumerate(names):
        frac = max(abs(x[k]), abs(y[k]), abs(first[k]), abs(last[k]))/largest
        tol = threshold(name, frac)
        flip = bool(opposed(x[k], y[k], atol[k]))
        reversal = bool(opposed(first[k], last[k], atol[k]))
        diff = abs(x[k]-y[k])
        entry = dict(coarse_mol=x[k], fine_mol=y[k], first_mol=first[k], last_mol=last[k],
                     atol_mol=atol[k], rtol=tol, relative=float(diff/abs(y[k])) if y[k] else None,
                     opposed=flip, half_reversal=reversal,
                     coarse_stock_mol=coarse[:, k].sum(), fine_stock_mol=fine[:, k].sum())
        phases[str(name)] = entry
        if tol is None:
            continue
        if flip or reversal:
            issues.append('direction/'+name)
        if diff > atol[k]+tol*abs(y[k]):
            issues.append('extent/'+name)
        if abs(entry['coarse_stock_mol']-entry['fine_stock_mol']) > atol[k]+tol*entry['fine_stock_mol']:
            issues.append('stock/'+name)
    return dict(net_l1=net, spatial_volume_l1=spatial, front_x90=positions, phases=phases), issues


def element_error(names, floors, coarse, fine):
    # Separate prescribed supply from extra exchange with pressure storage.
    # Rows are advective input/output, storage input/output and final water stock.
    require(np.isfinite([coarse, fine]).all() and np.allclose(
        coarse[0], fine[0], rtol=1.e-9, atol=1.e-24), 'Different prescribed feed')
    issues, rows = [], {}
    for k, name in enumerate(names):
        a, b = coarse[:, k], fine[:, k]
        row = dict(atol_mol=floors[k])
        for key, l, r in (('in', a[0]+a[2], b[0]+b[2]), ('out', a[1]+a[3], b[1]+b[3]),
                          ('feed', a[0], b[0]), ('advective_out', a[1], b[1]), ('water_stock', a[4], b[4])):
            row[key] = [l, r]
            if key in ('in', 'out') and name in ELEMENTS and abs(l-r) > floors[k]+RULES.elemental*abs(r):
                issues.append(key+'/'+name)
        rows[str(name)] = row
    return rows, issues


def change_event(previous, current, floor, duration, prior_duration, k_ratio):
    """Recheck unexpected changes before accepting a normally unpaired step."""
    if abs(k_ratio-1.) > RULES.permeability:
        return 'permeability'
    reference = previous*(duration/prior_duration)
    if opposed(reference, current, floor).any():
        return 'reversal'
    if ((abs(current) > floor) & (abs(reference) <= floor)).any():
        return 'appearance'
    if abs(current-reference).sum() > RULES.rate_event*max(abs(reference).sum(), floor.sum()):
        return 'rate'
    return None


def select(clock, parent, time, step, inspect, assess, event=None, *, end=None):
    """Propose without advancing the logical clock. Exactly one branch can win."""
    if clock.retry_end is not None:
        require(end is None or end == clock.retry_end, 'Different cutback endpoint')
        end = clock.retry_end
    if end is None:
        end = step_clock.capped_end(time, clock.seconds, HALF_YEAR)
        if end-time != clock.seconds:
            clock = Clock(end-time, cuts=clock.cuts)
    else:
        require(end-time == clock.seconds and
                end <= step_clock.capped_end(time, HALF_YEAR, HALF_YEAR),
                'Trial clock and endpoint differ')
    coarse = step(parent, end)
    anomaly = event or inspect(parent, coarse)
    reason = clock.reason(anomaly)
    if reason is None:
        return coarse, clock.accepted(False), dict(reason='ordinary', passed=True)
    mid = step(parent, step_clock.partition(time, end, 2)[1])
    fine = step(mid, end)
    report = assess(parent, coarse, mid, fine)
    report['reason'] = reason
    if report['passed']:
        return fine, clock.accepted(True, bool(anomaly)), report
    return None, clock.shorter(time, end), report

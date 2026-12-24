"""Explicit exposure scenario for inherited CT solids. No empirical rate constants."""
from dataclasses import replace
from math import expm1, isfinite

import numpy as np

from .gem_design import aqueous_initialization
from .gem_system import require

VERSION = 'inherited-mineral-access-v1'


def policy(plan):
    if 'mineral_access' not in plan:
        return None
    value = plan['mineral_access']
    require(aqueous_initialization(plan) and isinstance(value, dict)
            and set(value) == {'model','tau_s'} and value['model'] == VERSION
            and type(value['tau_s']) in (int,float)
            and isfinite(value['tau_s']) and value['tau_s'] > 0.,
            'Invalid mineral access scenario')
    return value


def exposure(plan, duration):
    value = policy(plan)
    if value is None:
        return None
    require(type(duration) in (int,float) and isfinite(duration) and duration >= 0.,
            'Invalid mineral contact duration')
    fraction = -expm1(-duration/value['tau_s']) if duration else 0.
    require(duration == 0. or 0. < fraction <= 1., 'Unrepresentable mineral access fraction')
    return dict(value, fraction=fraction)


def limit(shared, fraction):
    """Only dissolution of exposed material can free additional pore volume."""
    require(0. < fraction <= 1., 'Invalid positive-time contact fraction')
    return replace(shared, stock=shared.stock*fraction,
                   dissolution=shared.dissolution*fraction)


def restore(full, exposed, returned):
    """Rejoin the untouched pool once after native audit, before CT allocation."""
    require(full.shape == exposed.shape == returned.shape and np.isfinite(returned).all()
            and (returned >= 0.).all() and (full >= exposed).all() and (exposed >= 0.).all(),
            'Invalid exposed mineral inventory')
    # Accumulate the net change. Preserve every unchanged entry exactly.
    total = full + (returned - exposed)
    require(np.isfinite(total).all() and (total >= full-exposed).all(),
            'Dissolution exceeded exposed stock')
    return total

"""Spatial controls, acceptance modes and step-size policy of the dual-water coupling clock.

The coupled kernel is shared by two acceptance modes:

``research_exploration``
    The default production mode. A step is accepted when the native reaction, transport, hydraulic
    and pressure-storage solves finish, the conserved element/water/charge/pore budgets close, the
    mineral, pore and throat inventories stay physically legal, the accepted feedback re-enters the
    next step and the native checkpoint commits. Time-discretisation differences between a full
    step and its two half steps are *diagnostics*: they are still recorded but never reject a step.
    The coupling step grows geometrically after consecutive accepted steps and shrinks only after a
    real solve, conservation or legality failure.

``precision_verification``
    The opt-in numerical verification mode used for a specific paper conclusion, a time-
    discretisation sensitivity study or an algorithmic comparison. It keeps the historical
    physical-change and embedded half-step temporal-error gates unchanged.
"""

import math
from math import ceil, isfinite, ulp

import numpy as np


RESEARCH = 'research_exploration'
PRECISION = 'precision_verification'
ACCEPTANCE_MODES = (RESEARCH, PRECISION)

# These bounds qualify the time discretization. The native chemistry and
# storage acceptance criteria are evaluated separately in the coupled step.
CHANGE_LIMITS = dict(mineral=0.02, pore=0.015, throat=0.10, conductance=0.25, aqueous=0.30)
ERROR_LIMITS = dict(mineral=5e-4, pore=2e-4, throat=0.01, conductance=0.03,
                    aqueous=0.02, face_flow=2e-3, target_mineral=0.10)

# Internal transport is backward Euler on the wet-cell graph. The implicit scheme is stable for any
# substep, so the substep cap is an accuracy choice rather than a stability limit. Research mode
# therefore advances the flow field with a few substeps per coupling step instead of pinning every
# substep to a fixed short physical duration. Precision mode keeps the historical 0.025 s grid.
TRANSPORT_POLICY = {
    RESEARCH: dict(mode='flow_regime', advance_fraction=0.05, minimum_substeps=2,
                   maximum_substeps=64),
    PRECISION: dict(mode='fixed_substep', maximum_substep_s=0.05, minimum_substeps=16),
}

STEP_CONTROL = {
    RESEARCH: dict(growth_after_accepted=2, growth_factor=2.0, rejection_factor=0.5,
                   maximum_rejections=10),
    PRECISION: dict(growth_after_accepted=None, growth_factor=None, rejection_factor=None,
                    maximum_rejections=6),
}


def acceptance(mode):
    """Return the acceptance policy of a named compute mode."""
    if mode not in ACCEPTANCE_MODES:
        raise ValueError(f'Unknown acceptance mode: {mode!r}')
    return dict(mode=mode, precision=mode == PRECISION,
                temporal_certificate=mode == PRECISION,
                change_gate=mode == PRECISION,
                transport=TRANSPORT_POLICY[mode], control=STEP_CONTROL[mode])


def _ratio(delta, scale):
    return np.divide(delta, scale, out=np.zeros_like(delta), where=scale > 0)


def _maximum(field):
    return float(np.max(np.abs(field), initial=0.))


def _face_difference(first, second):
    change = []
    for a, b in zip(first, second, strict=True):
        scale = np.maximum(np.maximum(a, b), 1e-8 * max(_maximum(a), _maximum(b)))
        change.append(_maximum(_ratio(b - a, scale)))
    return max(change)


def aqueous_change(first, second):
    a, b = first.concentration_mol_L, second.concentration_mol_L
    if a.shape != b.shape:
        raise ValueError('Aqueous time-error controls require matching water domains')
    return _ratio(b - a, np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-4))


def aqueous_driver(first, second, components, shape):
    values = aqueous_change(first, second)
    row, column = np.unravel_index(np.abs(values).argmax(), values.shape)
    mobile = row < first.layout.n_mobile
    cell = row if mobile else first.layout.cells[row - first.layout.n_mobile]
    return dict(domain='mobile' if mobile else 'interface', component=components[column],
                cell_zyx=tuple(int(i) for i in np.unravel_index(cell, shape)),
                start_mol_L=float(first.concentration_mol_L[row, column]),
                end_mol_L=float(second.concentration_mol_L[row, column]),
                start_water_volume_m3=float(first.layout.volume_m3[row]),
                scaled_change=float(abs(values[row, column])))


def changes(first, second, bulk, phase_volume, throat_volume, conductance):
    """Compare states on the same grid in dimensionless spatial units."""
    delta_stock = second.class_stock_mol - first.class_stock_mol
    volume = np.sum(np.abs(delta_stock) * phase_volume[None, None, :], axis=(1, 2))
    pore = np.sum(np.abs(second.class_pore_m3 - first.class_pore_m3), axis=1)
    throat = throat_volume(second.throat_stock_mol) - throat_volume(first.throat_stock_mol)
    return dict(mineral=_maximum(_ratio(volume, bulk)), pore=_maximum(_ratio(pore, bulk)),
                throat=_maximum(_ratio(throat, first.throat_capacity_m3)),
                conductance=_face_difference(*conductance),
                aqueous=_maximum(aqueous_change(first, second)))


def error(reference, candidate, parent, bulk, phase_volume, throat_volume, conductance,
          parent_flow, reference_flow, candidate_flow, target_class, target_phase):
    result = changes(reference, candidate, bulk, phase_volume, throat_volume, conductance)
    face_difference = sum(float(np.sum(np.abs(n - f)))
                          for n, f in zip(candidate_flow, reference_flow, strict=True))
    # Use the original flow as a scale. Tiny changes in stagnant faces must
    # not determine the duration allowed for the whole domain.
    reference_flow_magnitude = sum(float(np.sum(np.abs(f))) for f in parent_flow)
    result['face_flow'] = face_difference / max(reference_flow_magnitude, 1e-30)
    a = parent.class_stock_mol[:, target_class, target_phase]
    b = reference.class_stock_mol[:, target_class, target_phase]
    c = candidate.class_stock_mol[:, target_class, target_phase]
    # Resolve departures above 0.01 pmol of total redistributed target stock
    # without treating a zero-signal window as a relative-error singularity.
    result['target_mineral'] = float(np.sum(np.abs(c-b))) / max(float(np.sum(np.abs(b-a))), 1e-14)
    return result


def utilization(metrics, limits):
    return max(metrics[field] / value for field, value in limits.items())


def transport_counts(duration, maximum_substep, *, match_half_nodes=False, minimum_substeps=16):
    if minimum_substeps < 2:
        raise ValueError('Implicit transport needs at least two substeps')
    if match_half_nodes:
        half = max(minimum_substeps // 2, ceil((duration / 2) / maximum_substep - 1e-12))
        return 2 * half, half
    return (max(minimum_substeps, ceil(duration / maximum_substep - 1e-12)),
            max(minimum_substeps, ceil((duration / 2) / maximum_substep - 1e-12)))


def close(values, other):
    """Compare two coupling durations at clock precision."""
    return abs(values - other) <= 4 * ulp(max(abs(values), abs(other)))


def flow_timescales(initial_liquid_pore_m3, target_inlet_m3_s, *, length_m=None,
                    diffusion_m2_s=None):
    """Dimensionless time scales used for the cross-flow time control.

    ``pore_turnover_s`` is the initial liquid pore volume divided by the prescribed inlet
    discharge; it is the single quantity that maps the five-order-of-magnitude flow range onto
    one dimensionless coupling step (step duration divided by this turnover). The Peclet number
    and diffusive time are reported for regime classification only.
    """
    if not finite_positive(initial_liquid_pore_m3) or not finite_positive(target_inlet_m3_s):
        raise ValueError('Flow time scales require a positive pore volume and inlet discharge')
    turnover = initial_liquid_pore_m3/target_inlet_m3_s
    result = dict(initial_liquid_pore_m3=initial_liquid_pore_m3,
                  target_inlet_m3_s=target_inlet_m3_s, pore_turnover_s=turnover)
    if length_m is not None and diffusion_m2_s is not None:
        if not finite_positive(length_m) or not finite_positive(diffusion_m2_s):
            raise ValueError('Diffusion time scales require positive length and diffusivity')
        velocity = target_inlet_m3_s/(length_m*length_m)
        result.update(darcy_velocity_m_s=velocity, diffusion_time_s=length_m*length_m/diffusion_m2_s,
                      peclet=velocity*length_m/diffusion_m2_s)
    return result


def finite_positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0.


def substeps_for_duration(duration, timescales, policy):
    """Number of implicit transport substeps for one coupling step of any physical duration.

    The control is dimensionless: one substep advances at most ``advance_fraction`` of the
    initial liquid pore volume (i.e. of the domain pore-water turnover). This gives a few
    substeps for both a 3 s step at high discharge and a one-year step at low discharge, instead
    of a fixed number of second-scale substeps that would explode as the coupling step grows.
    """
    if not finite_positive(duration):
        raise ValueError('Transport substeps require a positive coupling duration')
    if policy.get('mode') != 'flow_regime':
        raise ValueError('This helper implements the flow-regime transport policy')
    turnover = float(timescales['pore_turnover_s'])
    fraction = float(policy['advance_fraction'])
    if not math.isfinite(turnover) or turnover <= 0. or not 0. < fraction <= 1.:
        raise ValueError('Invalid flow-regime transport controls')
    need = math.ceil(duration/(fraction*turnover)-1e-12)
    return int(min(policy['maximum_substeps'], max(policy['minimum_substeps'], need)))


def describe_step(duration, timescales, substeps):
    """Dimensionless diagnostics recorded in the scientific ledger for every accepted step."""
    turnover = float(timescales['pore_turnover_s'])
    return dict(step_over_turnover=duration/turnover,
                substep_over_turnover=duration/substeps/turnover,
                transport_substeps=substeps,
                pore_turnover_s=turnover,
                target_inlet_m3_s=timescales['target_inlet_m3_s'])

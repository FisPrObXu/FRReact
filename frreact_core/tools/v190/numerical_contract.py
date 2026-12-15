"""Numerical audit contracts; these do not establish physical or experimental validity."""
import math

import numpy as np


# Only for frozen v1.9.0 summaries without recorded criteria.
LEGACY_CRITERIA = dict(q_floor_m3_s=1e-15, stable_intervals=3,
                       relative_change_max=1e-4, mass_imbalance_limit=1e-3,
                       mach_max=0.05, relative_density_max=0.01)


def convergence_audit(summary, history):
    criteria = summary.get('convergence_criteria')
    source = 'solver_summary' if criteria is not None else 'v1.9.0_source_defaults'
    criteria = dict(LEGACY_CRITERIA if criteria is None else criteria)
    qfloor = criteria['q_floor_m3_s']
    n = criteria['stable_intervals']
    changes = {}
    for key, floor in [('Qmean_m3_s', qfloor), ('k_app_segment_m2', 1e-30)]:
        values = [float(row[key]) for row in history[-(n+1):]]
        changes[key] = [abs(b-a)/max(abs(b), floor) for a, b in zip(values, values[1:])]
    q = summary['Qmean_m3_s']
    k = summary.get('k_app_segment_m2')

    def within(key, maximum, inclusive):
        value = summary.get(key)
        return value is not None and 0 <= value and (value <= maximum if inclusive else value < maximum)

    checks = dict(
        stable_intervals=all(len(xs)==n and all(x <= criteria['relative_change_max'] for x in xs)
                             for xs in changes.values()),
        native_mass_balance=within('mass_imbalance',criteria['mass_imbalance_limit'],False),
        Mach_within_target=within('max_Mach',criteria['mach_max'],True),
        density_within_target=within('relative_density_change',criteria['relative_density_max'],True),
        flow_not_near_zero=q is not None and math.isfinite(q) and abs(q) >= qfloor,
        finite_positive_K=k is not None and math.isfinite(k) and k > 0,
        native_converged=summary['status']=='CONVERGED' and summary.get('converged') is True,
    )
    return checks, changes, criteria, source


def water_fraction_grid(active, value):
    phi = np.broadcast_to(np.asarray(value, float), active.shape)
    if not np.all(np.isfinite(phi[active]) & (phi[active] > 0) & (phi[active] <= 1)):
        raise ValueError('active cells require finite 0 < water fraction <= 1')
    return np.where(active, phi, 0.)


def volume_flux_audit(active, faces_xyz, spacing_xyz, water_fraction):
    """Audit signed face flow in +XYZ. Outer faces are reconstruction/crop planes."""
    active = np.asarray(active, bool)
    phi = water_fraction_grid(active, water_fraction)
    if not active.any():
        raise ValueError('empty active grid')
    spacing = np.asarray(spacing_xyz, float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError('invalid positive XYZ spacing')
    net = np.zeros(active.shape, dtype=float)
    inward = outward = 0.
    totals = {}
    for component, faces in zip('xyz', faces_xyz, strict=True):
        ax = 'zyx'.index(component)
        shape = list(active.shape)
        shape[ax] += 1
        faces = np.asarray(faces)
        if list(faces.shape) != shape or not np.isfinite(faces).all():
            raise ValueError(f'invalid {component} face volume flux')
        net += np.diff(faces, axis=ax)
        for side, name, sign in ((0, 'low', -1), (-1, 'high', 1)):
            boundary = sign*np.take(faces, side, axis=ax)
            totals[f'{component}_{name}'] = float(boundary.sum(dtype=np.float64))
            inward += float(np.maximum(-boundary, 0).sum(dtype=np.float64))
            outward += float(np.maximum(boundary, 0).sum(dtype=np.float64))
    d = net[active]
    rate = np.abs(d)/(float(np.prod(spacing))*phi[active])
    return dict(boundary_outward_m3_s=totals, inflow_m3_s=inward, outflow_m3_s=outward,
                global_relative_imbalance=abs(outward-inward)/max(inward,outward,1e-30),
                max_local_net_m3_s=float(np.max(np.abs(d))),
                active_sum_net_m3_s=float(d.sum()),
                telescoping_error_m3_s=float(net.sum()-(outward-inward)),
                max_inactive_net_m3_s=float(np.max(np.abs(net[~active]), initial=0)),
                uniform_concentration_max_abs_rate_per_s=float(rate.max()))


def validation_levels(completed, numerical_verified):
    return {'numerical_completion':'PASSED' if completed else 'NOT_COMPLETED',
            'numerical_verification':'PASSED' if completed and numerical_verified else 'NOT_PASSED',
            'physical_validation':'NOT_PERFORMED', 'experimental_validation':'NOT_PERFORMED'}

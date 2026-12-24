"""Finite rock Sr inventory and release for passive aqueous tracing."""
import numpy as np

ATOMIC_MASS = {
    'H': 1.008, 'O': 15.999, 'Na': 22.990, 'Mg': 24.305, 'Al': 26.982,
    'Si': 28.085, 'K': 39.098, 'Ca': 40.078, 'Fe': 55.845, 'Mn': 54.938,
    'Ti': 47.867, 'P': 30.974, 'S': 32.06, 'F': 18.998, 'Cl': 35.45,
    'C': 12.011, 'B': 10.81, 'Br': 79.904, 'Sr': 87.62, 'Cr': 52.00,
    'Ni': 58.69, 'Zn': 65.38, 'Ba': 137.33,
}
FELDSPARS = ('Anorthite', 'Albite(low)', 'Microcline')
MODEL = 'passive-feldspar-sites/1'


def feldspar_inventory(phases, formulas, original, inert, initial_active, ug_g):
    """Share whole-rock Sr per feldspar site and expose the accessible Ca host."""
    if not np.isfinite(ug_g) or ug_g <= 0:
        raise ValueError('Reference rock Sr must be positive and finite')
    indices = [phases.index(phase) for phase in FELDSPARS if phase in phases]
    host = phases.index('Anorthite')
    masses = np.array([sum(ATOMIC_MASS[element] * count for element, count in formula.items())
                       for formula in formulas])
    dry_rock_g = original @ masses
    rock_sr = dry_rock_g * (ug_g * 1e-6 / ATOMIC_MASS['Sr'])
    sites = original[:, indices].sum(axis=1)
    ratio = np.divide(rock_sr, sites, out=np.zeros_like(rock_sr), where=sites > 0)
    if np.any(ratio >= 1):
        raise ValueError('Whole-rock Sr exceeds the available feldspar sites')
    accessible_ca = np.minimum(np.maximum(original[:, host] - inert[:, host], 0.),
                               initial_active[:, host])
    inaccessible = np.minimum(inert[:, indices].sum(axis=1) * ratio, rock_sr)
    mobile_host = accessible_ca * ratio
    retained = rock_sr - inaccessible - mobile_host
    if np.any(retained < -1e-22):
        raise ValueError('Sr feldspar allocation exceeds the local rock inventory')
    return host, ratio, mobile_host, inaccessible, np.maximum(retained, 0.)


def release(remaining, site_ratio, before_host, after_host):
    return np.minimum(remaining, site_ratio * np.maximum(before_host - after_host, 0.))

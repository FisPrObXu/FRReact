"""One-sided, wet-site precipitation for hydrothermal PhreeqcRM histories.

Only the positive net extent is opened. The opposite bound remains the
independently calculated kinetic release, including pyrite oxidation. A
zero initial amount is legal in EQUILIBRIUM_PHASES. No seed mass is added.
"""
import numpy as np

from .gem_system import require
from .gem_design import require_ct_permissions

VERSION = 'rm-wet-precipitation/1'
SITE_RULE = 'rm-site-balance/1'
ILLITE = 'Illite-Al'
ILLITE_RULE = 'rm-illite-equilibrium/1'
# These minerals do not have a selected growth law. Treat precipitation
# as a local equilibrium scenario, never as a reversed dissolution rate.
LOCAL = frozenset((
    'Annite', 'Montmorillonite-Na', 'Pyrite', 'Alunite', 'Natroalunite', 'Halite',
    'Albite', 'Microcline', 'Anorthite', 'Enstatite', 'Ferrosilite', 'Diopside',
    'Fluorapatite', 'Magnetite', 'Ilmenite',
))


def policy(model, spec):
    """Freeze exactly one positive-extent treatment for every named phase."""
    permissions = require_ct_permissions(model)
    growth = spec['growth']
    extra = {ILLITE} if ILLITE in permissions else set()
    require(len(model['phases']) == len(permissions) == 23 + len(extra)
            and set(growth).isdisjoint(LOCAL | {'Rutile', ILLITE})
            and set(permissions) == LOCAL | set(growth) | {'Rutile'} | extra
            and (not extra or permissions[ILLITE]=='equilibrium')
            and 'Anhydrite' in growth, 'Incomplete HT precipitation coverage')
    modes = {}
    for k, permission in permissions.items():
        if permission == 'dissolve_only':
            modes[k] = 'disabled'
        elif k in LOCAL:
            modes[k] = 'wet-equilibrium'
        elif k in ('Anhydrite', 'Rutile', ILLITE):
            modes[k] = 'fast-equilibrium'
        else:
            modes[k] = growth[k]
    return dict(version=VERSION, modes=modes)


def indices(phases, policy):
    require(policy['version'] == VERSION and set(policy['modes']) == set(phases),
            'Invalid HT precipitation revision')
    return np.array([i for i,k in enumerate(phases)
                     if k in LOCAL and policy['modes'][k] == 'wet-equilibrium'], dtype=int)


def unsupplied(stoich, aqueous, release):
    present = (aqueous > 0.) | (release > 0.) @ (stoich > 0.)
    return (stoich > 0.) @ ~present


def capacities(job, selected, upper):
    """Cap each eligible deposit by its own wet body's and throat's free volume.

    Quantities are per kg solvent. Shared volume conflicts are then resolved
    by the normal contact iteration and checked again on the CT owner.
    """
    if job['wall'] <= 0. or not len(selected):
        return
    eligible = selected[job['grow'][selected]]
    if not len(eligible):
        return
    mask = job['mask'][:,eligible]
    require(mask[0].all() and not upper[eligible].any(),
            'Invalid or duplicate HT precipitation site')
    space = np.min(np.where(mask,job['available'][:,None],np.inf),axis=0)
    cap = space / job['vm'][eligible]
    require(np.isfinite(cap).all() and (cap >= 0.).all(), 'Invalid HT precipitation volume')
    upper[eligible] = cap


def site_limits(job,release,kinetic,equilibrium):
    """Maximum *trial* deposit for each phase, per owner and site.

    A positive net extent cannot finance itself by dissolving that phase.
    Prefix and suffix sums exclude it even when one credit dominates the
    others by many orders of magnitude. No credit moves between owners.
    The actual signed solution must subsequently fit every shared row.
    """
    stock=job['stock']
    require((release>=0.).all() and (release<=stock).all() and
            np.isfinite(release).all(),'Invalid finite dissolution budget')
    eligible=job['grow'] & job['mask'][0]
    if job['wall']<=0 or not eligible.any():
        return np.zeros_like(kinetic)
    fraction=np.divide(release,stock,out=np.zeros_like(release),where=stock>0.)
    credit=job['release']*fraction
    space=np.broadcast_to(job['available'][:,None],credit.shape).copy()
    space[:,1:]+=np.cumsum(credit[:,:-1],axis=1)
    space[:,:-1]+=np.cumsum(credit[:,:0:-1],axis=1)[:,::-1]
    cap=np.min(np.where(job['mask'],space,np.inf),axis=0)
    upper=np.divide(cap,job['vm'],out=np.zeros_like(kinetic),where=eligible)
    upper=np.where(equilibrium,upper,np.minimum(kinetic,upper))
    require((upper>=0.).all() and np.isfinite(upper).all(),'Invalid site growth budget')
    return upper

"""Same-parent control with the previous inlet. All reaction and storage code is shared."""
from copy import copy
from pathlib import Path
import numpy as np

from .ct_inlet import put
from .ct_verification_store import hashfile, load
from .gem_system import fingerprint,require


def retained_inlet(switched, source, *, create=False):
    """Use the original hydraulic proposal only for its own feed and clock."""
    parent = switched.parent
    bath = parent.p['old_bath']
    meta = parent.proposal
    liquid = parent.old['trial_mol']
    require(bath==parent.model['boundary']==parent.feedback['bath'] and switched.bath!=bath
            and meta['trial_s']==parent.end and meta['accepted_s']==0
            and meta['names']==parent.keys and meta['steps']==parent.p['steps']
            and meta['diagnostics']['maximum_conservation_shift_mol_L']==0
            and meta['diagnostics']['maximum_local_scaled_defect']<=1.e-9
            and liquid.shape==switched.aq.shape and np.isfinite(liquid).all() and (liquid>0.).all(),
            'Invalid retained inlet proposal')
    storage = parent.old['storage_mol']
    residual = liquid.sum(0)-storage.sum(0)-meta['inlet_mol']+meta['outlet_mol']
    require(np.array_equal(residual,meta['residual_mol']) and
            (abs(residual)<=2.e-10*(storage.sum(0)+np.abs(meta['inlet_mol'])+1.e-20)).all(),
            'Retained transport balance')
    cfg = dict(parent.p,new_bath=bath)
    src = Path(source)
    data = src/'transport.npy'
    if create:
        src.mkdir()
        with data.open('xb') as f:
            np.save(f,liquid,allow_pickle=False)
    require(np.array_equal(np.load(data,allow_pickle=False),liquid),'Changed retained transport')
    spec = dict(meta,input=fingerprint(cfg),prior_bath=bath,bath=bath,
                parent=parent.parent,start_s=parent.start,trial_sha256=hashfile(data),
                inlet_sha256=parent.p['inputs'][bath]['sha256'])
    if create:
        put(src/'transport.json',spec)
    require(load(src/'transport.json')==spec,'Control inlet mismatch')
    # Common solid owners and budgets are immutable trial inputs. The two
    # normalized recipes must use their own actual amount of free solvent.
    branch = copy(switched)
    branch.aq = liquid
    branch.bath = bath
    branch.dose = liquid[:,0]*parent.mass
    branch.reference = dict(switched.reference,bath=bath,input_sha256=spec['input'],
        inlet_sha256=spec['inlet_sha256'],transport_sha256=spec['trial_sha256'])
    parent.check_head()
    return branch

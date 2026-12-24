"""Bind a first-interval request to its own native and physical parent."""
from .ct_inlet import hashfile,load
from .gem_system import require,fingerprint


def verify_parent(p,engine,stage):
    previous = p.previous
    if previous is None:
        require(p.end==0,'Unexpected chemistry clock')
        return
    prior = load(previous/'transport.json')
    native = load(stage/'chemical.json')
    from . import gem_design as gd
    flow = p.feedback
    generic = gd.generic_model(p.model)
    expected_bath = (gd.first_feed_key(p.model, p.p.get('waters'))
                     if generic else 'G')
    inlet_sha = (p.p['waters'][expected_bath]['system'] if generic
                 else p.p['inputs'][expected_bath]['sha256'])
    require(flow['engine']==native['controls']['engine']==engine and
            flow['chemical']==hashfile(stage/'chemical.json') and native['controls']['chemical_s']==0
            and native['controls']['accepted_s']==0 and prior['accepted_s']==prior['start_s']==0
            and native['controls']['input']==flow['input']==fingerprint(p.p['inputs'])
            and flow['physical_parent']==native['controls']['parent']
            and prior['bath']==expected_bath and prior['inlet_sha256']==inlet_sha
            and prior['feedback_sha256']==hashfile(previous/'feedback.json')
            and prior['trial_sha256']==p.parent and prior['diagnostics']['maximum_conservation_shift_mol_L']==0
            and prior['diagnostics']['maximum_local_scaled_defect']<=1.e-9,
            'Wrong engine, parent or advective input')
    p.check_head()

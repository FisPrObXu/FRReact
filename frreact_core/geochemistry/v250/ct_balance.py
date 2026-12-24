"""Independent element, pore, and solvent ledgers for a transported CT contact."""
from dataclasses import replace
import numpy as np
from .ct_verification_store import hashfile, load
from .gem_system import require


def audit(contacts, native, current, inlet):
    p = contacts.parent
    flow = load(current/'feedback.json')
    proposal = load(current/'transport.json')
    incoming = load(inlet/'transport.json')
    require(flow['chemical']==hashfile(native/'chemical.json') and
            flow['input']==incoming['input']==contacts.reference['input_sha256']
            and contacts.reference==load(native/'parent.json')
            and incoming['trial_sha256']==hashfile(inlet/'transport.npy')==contacts.reference['transport_sha256']
            and np.array_equal(contacts.aq,np.load(inlet/'transport.npy',allow_pickle=False))
            and flow['physical_parent']==incoming['parent']==p.parent
            and p.end==flow['chemical_time_s']==incoming['trial_s']==proposal['start_s']
            and proposal['trial_s']==p.end+p.p['interval_s'] and proposal['accepted_s']==incoming['accepted_s']==0
            and proposal['inlet_sha256']==incoming['inlet_sha256']==p.p['inputs'][contacts.bath]['sha256']
            and flow['bath']==incoming['bath']==proposal['bath']==contacts.bath, 'Inlet or parent mismatch')
    with np.load(current/'trial.npz',allow_pickle=False) as archive:
        state = dict(archive)
    require(set(state)==set(p.old) and all(a.shape==p.old[k].shape and a.dtype==p.old[k].dtype
            for k,a in state.items()) and all(np.isfinite(a).all() and (a>=0.).all()
            for k,a in state.items() if k not in ('components','phase')), 'Invalid CT field')
    for k in ('film_cells','components','phase'):
        require(np.array_equal(state[k],p.old[k]),'Axis mismatch '+k)
    require(state['components'].tolist()==flow['components']==proposal['names']==p.keys
            and state['phase'].tolist()==flow['solid_phases']==contacts.phases,'Different phase or solute order')
    rows = {r['key']:r for r in p.table['species'] if r['state']=='Solid'}
    vm = np.array([rows[k].get('V_geometry_m3_mol',rows[k]['V_m3_mol']) for k in contacts.phases])
    atom = np.array([[rows[k]['atoms'].get(x,0.) for x in p.keys[1:]] for k in contacts.phases])
    val = np.array([p.table['valence'][x] for x in p.keys[1:]])
    oxygen = np.array([rows[k]['atoms'].get('O',0.) for k in contacts.phases])
    require(np.all(abs(atom@val-2*oxygen)<=1.e-12),'Inconsistent valence and oxygen')
    stock = state['solid_mol']
    parent = p.old['solid_mol']
    eps = 96*np.finfo(float).eps
    for k in contacts.dissolve:
        j = contacts.phases.index(k)
        require((stock[:,:,j]<=parent[:,:,j]*(1+eps)).all(),'Dissolution bound '+k)
    require(not np.any(stock[:,~p.material.reactive.any(axis=1)]),'Unexpected solid')
    pore = state['pore_m3']
    delta = pore-p.g['projected_pore_m3']+(stock-p.reference.initial_stock)@vm
    require((abs(delta)<=eps*p.material.volume.sum(axis=1)[:,None]).all(),'Pore volume mismatch')
    material = replace(p.material,stock=stock)
    layout = p.split(material)
    require(np.array_equal(layout.volume_m3,state['volume_m3'])
            and np.array_equal(layout.cells,state['film_cells'])
            and np.array_equal(layout.exchange_m3_s,state['exchange_m3_s'])
            and np.allclose(layout.aggregate(state['volume_m3']),pore.sum(axis=1),rtol=2.e-14,atol=0.),
            'Domain volume mismatch')
    occupied = state['throat_mol']
    throat = occupied@vm[-2:]
    require((occupied<=stock[:,contacts.site,-2:]).all() and (throat<=p.g['throat_m3']).all()
            and (p.g['throat_m3']-throat<=pore[:,contacts.site]+1.e-27).all(),'Throat overfill')
    minimum = p.inp['config']['feedback']['water_storage']['minimum_pressure_Pa']
    require((state['pressure_Pa']>=minimum).all(),'Pressure floor')
    initial = parent.sum(axis=(0,1))@atom+contacts.aq[:,1:].sum(axis=0)
    solids = stock.sum(axis=(0,1))@atom
    final = solids + state['storage_mol'][:,1:].sum(axis=0)
    forecast = solids + state['trial_mol'][:,1:].sum(axis=0)
    initial += np.array(flow['bath_in_mol'])[1:]
    final += np.array(flow['bath_out_mol'])[1:]
    forecast += np.array(flow['bath_out_mol'])[1:]+np.array(proposal['outlet_mol'])[1:]
    delivered = initial+np.array(proposal['inlet_mol'])[1:]
    for a,b in ((initial,final),(delivered,forecast)):
        require(np.allclose(a,b,rtol=2.e-10,atol=2.e-30)
                and np.isclose(a@val,b@val,rtol=2.e-10,atol=2.e-30),'Element or oxygen balance')
    # Free solvent is reactive. Account for its production separately from
    # conserved H and O, and include both open-boundary contributions.
    water = contacts.aq[:,0].sum()+flow['free_water_change_kg']/p.mass+flow['bath_in_mol'][0]
    water_end = state['storage_mol'][:,0].sum()+flow['bath_out_mol'][0]
    require(np.isclose(water,water_end,rtol=2.e-10,atol=2.e-30),'Solvent balance')
    operators = load(current/'linear.json')['operators']
    require(all(o['ranks']==p.model['ranks'] and o['effective_backend']=='PETSc'
                and o['binary_sha256']==p.model['residual'] and all(int(k)>0 for k in o['convergence_reasons'])
                for o in operators) and operators[-1]['equation']=='mobile_interface_transport'
            and len(operators[-1]['passes'])==p.p['steps'] and
            proposal['diagnostics']['maximum_conservation_shift_mol_L']==0 and
            proposal['diagnostics']['maximum_local_scaled_defect']<=1.e-9,'PETSc verification failed')
    return state, dict(max_pore_m3=float(abs(delta).max()),max_element_mol=float(abs(final-initial).max()),
                max_pending_mol=float(abs(forecast-delivered).max()),water_kg=float((water-water_end)*p.mass),
                operators=[o['solution_sha256'] for o in operators])

"""Physical feedback from cold-read CT contacts. A trial never updates its parent."""
from time import perf_counter
import numpy as np

from . import interface_storage
from .ct_inlet import put
from .ct_verification_store import hashfile
from .gem_ct_feedback import apply_domains
from .gem_system import require


def chemical_balance(contacts, updated, liquid):
    p = contacts.parent
    layout = p.layout
    rows = {r['key']:r for r in p.table['species'] if r['state']=='Solid'}
    amounts = np.array([[rows[k]['atoms'].get(x,0.) for x in p.keys[1:]] for k in contacts.phases])
    def combined(aqueous, material):
        x = aqueous[:layout.n_mobile,1:].copy()
        x[layout.cells] += aqueous[layout.n_mobile:,1:]
        return x + material.active_stock() @ amounts
    before = combined(contacts.aq,p.material)
    delta = combined(liquid,updated)-before
    solvent = contacts.dose[:layout.n_mobile].copy()
    solvent[layout.cells] += contacts.dose[layout.n_mobile:]
    limits = 1.e-11*before + 1.e-12*solvent[:,None]
    require((abs(delta)<=limits).all(),'Combined aqueous and solid inventory mismatch')
    # Dry, idle owners have exactly zero tolerance. They have already
    # passed the componentwise test above, including the zero-limit case.
    fraction=np.divide(abs(delta),limits,out=np.zeros_like(delta),where=limits>0.)
    return dict(peak_local_mol=float(abs(delta).max()),
                peak_local_fraction=float(fraction.max()),
                element_change_mol=delta.sum(axis=0).tolist())


def feedback(world, contacts, folder, dest):
    from transport_runtime.storage import boundary_components
    start = perf_counter()
    p = contacts.parent
    m, layout, bath = p.material, p.layout, contacts.bath
    p.prepare(world)
    solid, liquid, vs, receipts, elapsed = contacts.restore(world,folder)
    updated, ratio = apply_domains(m,layout,p.target,solid)
    after = p.split(updated)
    require(np.array_equal(layout.cells,after.cells),'Changed film coverage')
    report = chemical_balance(contacts,updated,liquid)
    occupied = p.placement.advance(m,updated,p.old['throat_mol'])
    throat = p.placement.volume(occupied)
    _, prior, _, _ = p.hydraulics(m,layout,p.old['throat_mol'])
    for k in ('face_array_sha256','effective_K_m2','required_pressure_drop_Pa'):
        require(prior[k]==p.feedback['after'][k],'Hydraulic parent changed')
    graph, now, flow, cnd = p.hydraulics(updated,after,occupied)
    edges = interface_storage.storage_edges(flow,True,face_conductance=cnd)
    liters = 1000.*layout.volume_m3[:,None]
    result = interface_storage.close(layout,after,contacts.aq/liters,liquid/liters,
        p.old['pressure_Pa'],edges,duration_s=p.p['interval_s'],
        settings=p.inp['config']['feedback']['water_storage'],bath_pressure_Pa=p.table['P_Pa'],
        bath_mol_L=p.vectors[bath],h2o=0,water_molar_mass_kg=p.mass)
    inc,out = boundary_components(result)
    stored = result.solute_mol
    loss = stored.sum(axis=0)+out-inc-liquid.sum(axis=0)
    require(np.isfinite(stored).all() and (stored>=0.).all()
            and (abs(loss)<=2.e-10*(abs(liquid).sum(axis=0)+inc+1.e-20)).all(),
            'Storage mass mismatch')
    report.update(state='DIAGNOSTIC_ONLY',grid=p.model['grid'],chemical=hashfile(folder/'chemical.json'),
        components=p.keys,solid_phases=contacts.phases,bath=bath,chemical_time_s=p.end,
        physical_parent=p.parent,input=contacts.reference['input_sha256'],
        initial_mol=m.active_stock().sum(axis=0).tolist(),
        reacted_mol=updated.active_stock().sum(axis=0).tolist(),peak_capacity_fraction=ratio.max(axis=0).tolist(),
        pore_before_m3=layout.volume_m3.sum(),pore_after_m3=after.volume_m3.sum(),
        liquid_before_storage_m3=vs.sum(),free_water_change_kg=p.mass*(liquid[:,0]-contacts.aq[:,0]).sum(),
        throat_fill_m3=throat.sum(),throat_capacity_m3=p.placement.capacity_m3.sum(),
        throat_occupied_cells=int(np.count_nonzero(throat)),
        body_fill_m3=(p.reference.pore()[:,contacts.site]-updated.pore()[:,contacts.site]-throat).sum(),
        before=prior,after=now,bath_in_mol=inc.tolist(),bath_out_mol=out.tolist(),
        peak_storage_residual_mol=abs(loss).max(),storage_residual_mol=loss.tolist(),
        max_water_residual_kg=result.maximum_water_residual_kg,
        max_eos_residual_kg=result.maximum_eos_mass_residual_kg,
        pressure_Pa=[result.pressure_Pa.min(),result.pressure_Pa.max()])
    trial, transport = p.move(graph,after,stored,bath)
    transport.update(trial_s=p.end+p.p['interval_s'],start_s=p.end,
                     inlet_sha256=contacts.reference['inlet_sha256'])
    p.check_head()
    dest.mkdir()
    put(dest/'transfer.json',receipts)
    put(dest/'restore.json',elapsed)
    put(dest/'feedback.json',report)
    put(dest/'transport.json',transport)
    with (dest/'trial.npz').open('xb') as stream:
        np.savez_compressed(stream,aqueous_mol=liquid,solution_m3=vs,solid_mol=updated.stock,
            throat_mol=occupied,pressure_Pa=result.pressure_Pa,pore_m3=updated.pore(),
            storage_mol=stored,trial_mol=trial,volume_m3=after.volume_m3,film_cells=after.cells,
            components=np.array(p.keys),phase=np.array(contacts.phases),exchange_m3_s=after.exchange_m3_s)
    put(dest/'linear.json',dict(size=world.size,method=world.transport_method,
        component_groups=world.component_groups,operators=world.records,resources=world.dispatch('resources'),
        seconds=perf_counter()-start))
    print('FEEDBACK',p.end,bath,prior['effective_K_m2'],now['effective_K_m2'],report['peak_local_fraction'])

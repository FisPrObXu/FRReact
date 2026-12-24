"""Native weighted contacts on one fixed CT flow graph. Readback reuses no solver state."""
from dataclasses import dataclass, asdict
from math import isclose
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .ct_feedback import chemical_balance
from .ct_inlet import put, load
from .gem_ct_feedback import apply_domains, contact_owners
from .gem_system import fingerprint, require
from .gem_throughflow import delivery
from .rm_cycle import CORRECTION_LIMIT, Integral, RenewalMismatch, VERSION, Window, verify_budget
from .rm_ht_ct import PointContact
from .rm_ht_reaction import Reactor


@dataclass
class Return:
    updated: object
    ratio: np.ndarray
    filled: np.ndarray
    audit: dict
    timings: dict


def integrate(world,g,old,interval,folder,*,window=None,graph=None,layout=None):
    """Use the parent transport graph until storage closes the moving film support.

    Each native node consumes the previous node's actual solid inventory.
    On restart the signed node inputs and native results suffice to replay
    the allocation and combined chemical balance, even after parent rotation.
    """
    from .gem_production import FILM_CLOSURE
    timings=dict(transport=0.,native_execute=0.,native_readback=0.)
    transports=[]
    forward=window is not None
    if forward:
        folder.mkdir()
    else:
        proof=interval['renewal']
        require(proof['version']==VERSION,'Unknown renewal quadrature')
        window=Window(**proof['window'])
    dt=interval['duration_s']
    w=window.repeats
    bath=interval['bath']
    require(interval['parent_support']==FILM_CLOSURE and interval['parent'] and
            isclose(dt,window.seconds,rel_tol=1.e-12) and 'point_change' not in interval,
            'Wrong renewal parent or interval')
    initial=current=old['storage_mol']
    incoming=np.zeros_like(initial)
    products=np.zeros_like(initial)
    feed=np.zeros(initial.shape[1])
    out=feed.copy()
    occupied=old['throat_mol']
    calls=0
    peak=0.
    stages=[]
    for i in range(window.nodes):
        node=folder/f'node-{i}'
        file=folder/f'water-{i}.npz'
        if forward:
            g.p['interval_s']=window.interval
            start=perf_counter()
            try:
                aq,flux=g.move(graph,layout,current,bath)
            finally:
                g.p['interval_s']=dt
            timings['transport']+=perf_counter()-start
            transports.append(dict(steps=flux['steps'],diagnostics=flux['diagnostics']))
            into,away=(np.asarray(flux[k]) for k in ('inlet_mol','outlet_mol'))
            np.savez(file,aq=aq,into=into,away=away)
        else:
            with np.load(file,allow_pickle=False) as data:
                aq,into,away=(data[k] for k in ('aq','into','away'))
        require(current.shape==aq.shape and (into>=0).all() and (away>=0).all() and
                (abs(aq.sum(0)-current.sum(0)-into+away)<=
                 2.e-10*(current.sum(0)+into+1.e-20)).all(),'Renewal node transport mismatch')
        feed+=w*into
        out+=w*away
        delivered=w*aq
        incoming+=delivered
        sub=dict(parent=interval['parent'],parent_support=FILM_CLOSURE,
                 start_s=interval['start_s']+i*w*window.interval,
                 end_s=interval['start_s']+(i+1)*w*window.interval,
                 duration_s=w*window.interval,bath=bath,node=i,window=asdict(window))
        contact=g.contact(old,delivered,sub)
        if not i:
            stoich=Reactor(contact.config).stoich
            extent=np.zeros_like(g.shared.stock)
        else:
            g.material=updated
            g.old=dict(old,solid_mol=updated.stock,throat_mol=occupied,pore_m3=updated.usable_pore())
            g.shared=contact_owners(updated,g.layout,g.target,g.dry_films).shared_body_capacity()
            contact=PointContact(g,sub)
        if forward:
            start=perf_counter()
            contact.execute(world,node)
            timings['native_execute']+=perf_counter()-start
        start=perf_counter()
        solid,product,vs,ph,checks,_=contact.readback(world,node)
        timings['native_readback']+=perf_counter()-start
        calls+=load(node/'chemical.json')['amr_native_calls']
        updated,r=apply_domains(g.material,g.layout,g.target,solid,delta=g.reaction_delta,dry=g.dry_films)
        report=chemical_balance(SimpleNamespace(parent=g,phases=g.phases,aq=delivered,dose=g.dose),
                                updated,product)
        peak=max(peak,report['peak_local_fraction'])
        occupied=g.placement.advance(g.material,updated,occupied)
        current=product/w
        products+=product
        extent+=g.reaction_delta
        if i==0:
            ratio=r.copy()
            worst=checks.copy()
        else:
            np.maximum(ratio,r,out=ratio)
            np.maximum(worst,checks,out=worst)
        stages.append(dict(net=g.reaction_delta.sum(0).tolist(),peak=float(r.max())))
    if forward:
        network=Integral(layout.graph(graph),g.vectors[bath],dt,g.p['steps'])
        integrated=network.close(initial,current,products-incoming,window,feed,out)
        shift=integrated.pop('correction')
        error=integrated.pop('maximum_local_scaled_defect')
        require(np.isfinite(shift).all(),'Nonfinite renewal concentration correction')
        if max(shift)>CORRECTION_LIMIT:
            raise RenewalMismatch(window,g.keys,shift,out,integrated['outlet_mol'])
        flux.pop('accepted_s')
        flux.update(inlet_mol=feed.tolist(),steps=sum(t['steps'] for t in transports),
                    renewal_node_diagnostics=transports,**integrated)
        flux['throughflow']=delivery(g,graph,flux,dt)
        interval.update(transport=flux,renewal=dict(version=VERSION,window=asdict(window),
                correction=shift,transport_error=error))
    flux=interval['transport']
    require(np.array_equal(flux['inlet_mol'],feed) and
            interval['renewal']['transport_error']<=1.e-9 and
            max(interval['renewal']['correction'])<=CORRECTION_LIMIT,'Changed renewal flux')
    budget=verify_budget(initial,current,extent,incoming,flux,stoich,g.mass)
    # Final resident concentrations, pH and volume are the final native node,
    # not the dose that traversed the system during the entire macrostep.
    native=g.contact(old,aq,interval)
    g.reaction_delta=extent
    combined=chemical_balance(SimpleNamespace(parent=g,phases=g.phases,aq=incoming,
                              dose=incoming[:,0]*g.mass),updated,products)
    combined['peak_local_fraction']=max(combined['peak_local_fraction'],peak)
    combined['renewal']=dict(interval['renewal'],budget=budget,nodes=stages,
                   integrated_solvent_change_kg=float(g.mass*(products-incoming)[:,0].sum()))
    meta=dict(controls=native.controls,substeps=0,peak_substeps=0,amr_native_calls=calls,
              renewal=fingerprint(combined['renewal']))
    if forward:
        put(folder/'chemical.json',meta)
    else:
        require(load(folder/'chemical.json')==meta,'Changed renewal chemistry')
    state=(None,current,vs/w,ph,worst,dict(seconds=timings['native_readback']))
    return state,Return(updated,ratio,occupied,combined,timings)

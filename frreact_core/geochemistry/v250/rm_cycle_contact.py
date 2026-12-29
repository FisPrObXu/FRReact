"""Native weighted contacts on one fixed CT flow graph. Readback reuses no solver state."""
from dataclasses import dataclass, asdict, replace
from math import isclose
from time import perf_counter
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from .ct_feedback import chemical_balance
from .ct_inlet import put, load
from .gem_ct_feedback import apply_domains, contact_owners
from .gem_system import fingerprint, require
from .gem_throughflow import delivery
from .rm_cycle import CORRECTION_LIMIT, Integral, RenewalMismatch, VERSION, Window, verify_budget
from .rm_ht_ct import PointContact, TrialProgress
from .rm_ht_reaction import Reactor
from . import rm_throughflow as residence
from . import rm_contact, rm_precipitation, step_clock, rm_resolution


@dataclass
class Return:
    updated: object
    ratio: np.ndarray
    filled: np.ndarray
    audit: dict
    timings: dict


def integrate(world,g,old,interval,folder,*,window=None,graph=None,layout=None):
    rules=g.model.get('residence')
    if not rules or window is None:
        return _integrate(world,g,old,interval,folder,window=window,graph=graph,layout=layout)
    require(isinstance(window,residence.Residence) and rules==residence.policy(),
            'Unexpected residence policy')
    # All candidates start from exactly the same immutable CT state. Only the
    # final candidate reaches changes in storage, feedback or the ledger.
    dt=interval['duration_s']
    prior=g.feedback.get('renewal',{}).get('control',{})
    changed=bool(prior and prior.get('parcel_contact')!=residence.CONTACT_RULE)
    retry=getattr(g,'resolution_retry',None)
    retried=getattr(g,'kinetic_retry',False)
    feed=rm_contact.Feed()
    # One fixed delivery, independent of how the equal parcels are subdivided.
    # Never carry water records across a new outer interval or a cutback.
    feed.water={}
    stock=np.asarray(g.feedback['reacted_mol'])
    seed=residence.predictor({} if changed else prior,retry,rules,feedback=g.feedback)
    nodes=residence.initial_nodes(seed,dt,rules)
    config=rm_resolution.policy(g.model) if g.model.get('phases') else None
    local_ok=config and hasattr(layout,'n_mobile') and hasattr(layout,'cells')
    if (local_ok and nodes==8 and not retried and retry is None and 'local' not in prior
            and seed['age']+1<rules['check_every'] and residence.growth_audit(seed,dt,rules)):
        seed['nested']=True
        nodes=residence.initial_nodes(seed,dt,rules)
    feed.local=None
    previous=None
    attempts=[]
    elapsed={}
    extra=0
    reason=('retry' if retried else 'contact_revision' if changed else
            'growth' if residence.growth_audit(seed,dt,rules) else
            'periodic' if seed['age']+1>=rules['check_every'] else None)

    def assess(delta,calls,turnover):
        nonlocal reason
        net=delta.sum(0)
        if previous is None:
            reason=('retry' if retried else 'contact_revision' if changed else
                    residence.audit_reason(prior,dt,net,stock,rules,turnover))
            if not reason and config:
                if 'local' in prior:
                    reason='local_followup'
                elif max(config['weights'])>1.:
                    reason='priority'
                elif prior and 'error_policy' not in prior:
                    reason='contact_revision'
            comparison=None
        elif config:
            comparison=rm_resolution.compare(previous,delta,stock,rules,config,feed.local)
        else:
            comparison=residence.compare(previous,delta,stock,rules)
        attempts.append(dict(nodes=nodes,calls=calls,comparison=comparison))
        limit=seed['resolution_limit']
        if comparison:
            limit=residence.error_ratio(comparison,rules) if nodes==rules['max_nodes'] else None
        proof=dict(reason=reason,attempts=list(attempts),extra_calls=extra,parcel_contact=residence.CONTACT_RULE,
                    resolution_limit=limit,retry=bool(retried),predictor=seed,
                    pair_ratio=residence.error_ratio(comparison,rules) if comparison else seed['pair_ratio'],
                    duration_s=dt,net_mol=net.tolist(),next_nodes=nodes//2 if comparison else nodes,
                    tested_s=dt if comparison else prior.get('tested_s',0.),
                    age=0 if comparison else prior.get('age',0)+1)

        if config:
            proof['error_policy']=config
        if feed.local is not None:
            proof['local']=feed.local.record
        return proof

    while True:
        trial=dict(interval)
        feed.progress=TrialProgress(folder.parent.parent,g,interval,nodes,attempts,reason)
        state,result=_integrate(world,g,old,trial,folder,window=residence.Residence(dt/nodes,nodes),
                                graph=graph,layout=layout,assess=assess,feed_step=feed)
        for key,value in result.timings.items():
            elapsed[key]=elapsed.get(key,0.)+value
        diff=attempts[-1]['comparison']
        final=not reason or bool(diff and diff['passed'])
        feed.progress.update('closing' if final else 'refining',nodes-1,attempts[-1]['calls'],reason=reason)
        if final:
            interval.update(trial)
            result.timings=elapsed
            return state,result
        if feed.local is not None:
            # A failed mixed candidate never authorizes a step. Retry the
            # complete finest field and charge the discarded pilot exactly once.
            rejected=attempts.pop()
            attempts[-1]['local_retry_calls']=rejected['calls']
            attempts[-1]['local_retry_ratio']=residence.error_ratio(rejected['comparison'],rules)
            attempts[-1]['calls']+=rejected['calls']
            extra+=rejected['calls']
            feed.local=None
        else:
            if nodes*2>rules['max_nodes']:
                raise residence.RefinementFailure(attempts,dt,rules)
            if (local_ok and nodes==8 and previous is not None and reason!='periodic'
                    and not retried and 'local' not in prior):
                feed.local=rm_resolution.select(layout,previous,g.reaction_delta,stock,rules,config,
                                                offset=int(interval.get("start_s",0)))
                if feed.local is not None:
                    feed.local.retain(folder)
            previous=g.reaction_delta.copy()
            extra+=attempts[-1]['calls']
            nodes*=2
        with TemporaryDirectory(dir=folder.parent) as scratch:
            folder.rename(Path(scratch)/'discard')


def _integrate(world,g,old,interval,folder,*,window=None,graph=None,layout=None,assess=None,feed_step=None):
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
        require(proof['version'] in (VERSION,residence.VERSION),'Unknown renewal quadrature')
        scheme=residence.Residence if proof['version']==residence.VERSION else Window
        window=scheme(**proof['window'])
    dt=interval['duration_s']
    flowing=isinstance(window,residence.Residence)
    # The tag is included in each native interval fingerprint. A pre-revision
    # checkpoint must reproduce the exact original pairing on cold read.
    parcel_rule=(residence.CONTACT_RULE if forward else interval['renewal'].get('parcel_contact')) if flowing else None
    planned=parcel_rule==residence.CONTACT_RULE
    if planned and forward:
        interval['clock_rule']=step_clock.VERSION
    points=None
    if 'clock_rule' in interval:
        rm_contact.check(planned and interval['clock_rule']==step_clock.VERSION
                         and dt==window.seconds,'Changed CT parcel clock')
        points=step_clock.partition(interval['start_s'],interval['end_s'],window.nodes)
    plan=None
    w=1 if flowing else window.repeats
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
    if flowing:
        # A single contact budget per macrostep, independent of quadrature
        # order. Each parcel sees the previous parcel's remaining minerals.
        # Re-admitting the entire resident liquid per parcel changes W/R.
        start=perf_counter()
        file=folder/'exchange.npz'
        if forward:
            feed_step=feed_step or rm_contact.Feed()
            plan,network=feed_step.prepare(layout,graph,g.vectors[bath],interval,initial)
            dose,weight=plan.dose,plan.weight
        else:
            with np.load(file,allow_pickle=False) as saved:
                dose,weight,feed,out=(saved[k] for k in ('dose','weight','into','away'))
            if planned:
                parent=replace(g.reference,stock=old['solid_mol'])
                plan=rm_contact.ContactPlan.create(g.split(parent),interval,dose,weight)
                rm_contact.check(plan.digest==proof['contact_plan'] and proof['site_rule']==rm_precipitation.SITE_RULE,
                                 'Changed CT contact plan')
        require(weight.shape==(len(initial),) and np.isfinite(weight).all() and
                (weight>=1).all() and dose.shape==initial.shape,'Wrong residence inputs')
        aq=dose/weight[:,None]
        delivered=dose/window.nodes
        total_vs=np.zeros(len(initial))
        timings['transport']+=perf_counter()-start
    progress=getattr(feed_step,'progress',None) if forward else None
    local=getattr(feed_step,'local',None)
    if not forward and 'local' in proof.get('control',{}):
        local=rm_resolution.Local(g.split(parent),proof['control']['local'])
    if local is not None:
        if progress and progress.path:
            progress.info['local_domains']=local.record['domains']
        rm_contact.check(planned and window.nodes==16,'Unexpected local subdivision')
    for i in range(window.nodes):
        node=folder/f'node-{i}'
        if not flowing:
            file=folder/f'water-{i}.npz'
        if not flowing and forward:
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
        elif not flowing:
            with np.load(file,allow_pickle=False) as data:
                aq,into,away=(data[k] for k in ('aq','into','away'))
        if not flowing:
            require(current.shape==aq.shape and (into>=0).all() and (away>=0).all() and
                    (abs(aq.sum(0)-current.sum(0)-into+away)<=
                     2.e-10*(current.sum(0)+into+1.e-20)).all(),'Renewal node transport mismatch')
            delivered=w*aq
        actual=delivered if local is None else local.dose(i,delivered)
        incoming+=actual
        # Equal-dose kinetics use dt/n throughout. Absolute labels come from
        # the same partition, including the precise registered final time.
        if points is not None:
            left,right=points[i:i+2]
        else:
            left=interval['start_s']+i*w*window.interval
            right=interval['start_s']+(i+1)*w*window.interval
        sub=dict(parent=interval['parent'],parent_support=FILM_CLOSURE,start_s=left,end_s=right,
                 duration_s=w*window.interval,bath=bath,node=i,window=asdict(window))
        if parcel_rule is not None:
            sub['parcel_contact']=parcel_rule
        if planned:
            sub.update(contact_plan=plan.digest,site_rule=rm_precipitation.SITE_RULE)
        if not i or not planned:
            contact=g.contact(old,delivered,sub,plan=plan)
        if not i:
            stoich=Reactor(contact.config).stoich
            extent=np.zeros_like(g.shared.stock)
        else:
            # Keep the parent layout, pairing, permissions and equal dose.
            # Rebuild only the finite owner budgets and wetted surfaces.
            g.end=sub['end_s']
            g.reaction_delta=None
            g.material=updated
            g.old=dict(old,solid_mol=updated.stock,throat_mol=occupied,pore_m3=updated.usable_pore())
            g.shared=contact_owners(updated,g.layout,g.target,g.dry_films).shared_body_capacity()
            contact=PointContact(g,sub,plan=plan)
        if local is not None:
            local.bind(contact,i)
        if forward:
            start=perf_counter()
            if progress:
                contact.execute(world,node,progress=progress,previous_calls=calls,
                                water=getattr(feed_step,'water',None) if planned else None)
            else:
                contact.execute(world,node)
            timings['native_execute']+=perf_counter()-start
        start=perf_counter()
        solid,product,vs,ph,checks,_=contact.readback(world,node)
        timings['native_readback']+=perf_counter()-start
        calls+=load(node/'chemical.json')['amr_native_calls']
        updated,r=apply_domains(g.material,g.layout,g.target,solid,delta=g.reaction_delta,dry=g.dry_films)
        water=g.dose if local is None else actual[:,0]*g.mass
        report=chemical_balance(SimpleNamespace(parent=g,phases=g.phases,aq=actual,dose=water),
                                updated,product)
        peak=max(peak,report['peak_local_fraction'])
        occupied=g.placement.advance(g.material,updated,occupied)
        if flowing:
            total_vs+=vs
        else:
            current=product/w
            feed+=w*into
            out+=w*away
        products+=product
        extent+=g.reaction_delta
        if i==0:
            ratio=r.copy()
            worst=checks.copy()
        else:
            np.maximum(ratio,r,out=ratio)
            np.maximum(worst,checks,out=worst)
        stages.append(dict(net=g.reaction_delta.sum(0).tolist(),peak=float(r.max())))
        if flowing:
            stages[-1].update(precipitated_mol=np.maximum(g.reaction_delta,0.).sum(0).tolist(),
                              dissolved_mol=np.maximum(-g.reaction_delta,0.).sum(0).tolist())
    if progress:
        progress.update('checking',window.nodes-1,calls)
    if flowing:
        start=perf_counter()
        require(np.allclose(incoming,dose,atol=0.,rtol=8.e-15),'Parcel input mismatch')
        if forward:
            current,feed,out,_=network.drain(products)
            transports.append(dict(interval_s=dt,residence_s=network.h,
                maximum_local_scaled_defect=network.error,max_weight=float(weight.max())))
            np.savez(file,dose=dose,weight=weight,into=feed,away=out)
        else:
            current=products/weight[:,None]
        rem=current.sum(0)+out-initial.sum(0)-feed-(products-incoming).sum(0)
        require((feed>=0.).all() and (out>=0.).all() and
                (abs(rem)<=2.e-10*(initial.sum(0)+feed+abs(products-incoming).sum(0)+1.e-20)).all(),
                'Changed residence budget')
        vs=total_vs/weight
        timings['transport']+=perf_counter()-start
    if forward and flowing:
        error=max(t['maximum_local_scaled_defect'] for t in transports)
        flux=dict(bath=bath,names=g.keys,steps=window.nodes,inlet_mol=feed.tolist(),
                  outlet_mol=out.tolist(),residual_mol=(current.sum(0)-initial.sum(0)+out-feed-
                  (products-incoming).sum(0)).tolist(),renewal_node_diagnostics=transports,
                  diagnostics=dict(maximum_local_scaled_defect=error,maximum_conservation_shift_mol_L=0.))
        flux['throughflow']=delivery(g,graph,flux,dt)
        interval.update(transport=flux,renewal=dict(version=residence.VERSION,window=asdict(window),
                        parcel_contact=parcel_rule,contact_plan=plan.digest,site_rule=rm_precipitation.SITE_RULE,
                        exchange_pairs=len(plan.pairs),
                        correction=[0.]*len(feed),transport_error=error,ph_basis='last_parcel',
                        contact_mol=dose.sum(0).tolist()))
        if assess is not None:
            interval['renewal']['control']=assess(extent,calls,flux['throughflow']['turnover'])
    elif forward:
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
    if flowing:
        require(np.array_equal(flux['outlet_mol'],out),'Changed residence outlet')
        if 'residence' in g.model:
            proof=interval['renewal']['control']
            if planned:
                rm_contact.check(interval['renewal']['exchange_pairs']==len(plan.pairs),
                                 'Changed CT exchange pairs')
                # A discarded coarse member is still missing its comparison.
                final=not proof['reason'] or (proof['attempts'][-1]['comparison'] or {}).get('passed')
                if 'outer_trial' not in interval and (not forward or final):
                    rm_contact.check('phase_error_weights' not in g.model or 'error_policy' in proof,
                                     'Missing CT mineral priorities')
                    if 'error_policy' in proof:
                        rm_contact.check(proof['error_policy']==rm_resolution.policy(g.model),
                                         'Changed CT mineral priorities')
                        rm_resolution.verify_field(proof,extent)
                    residence.verify_control(proof,g.model['residence'],window.nodes)
            last=proof['attempts'][-1]
            require(np.array_equal(proof['net_mol'],extent.sum(0)) and proof['duration_s']==dt
                    and last['nodes']==window.nodes and last['calls']==calls
                    and sum(a['calls'] for a in proof['attempts'][:-1])==proof['extra_calls']
                    and (forward or not proof['reason'] or (last['comparison'] and last['comparison']['passed'])),
                    'Changed residence refinement proof')
            calls+=proof['extra_calls']
    budget=verify_budget(initial,current,extent,incoming,flux,stoich,g.mass)
    # pH is a diagnostic at the last native contact. Never average pH.
    # For equal feed parcels, storage and volume use all parcel returns.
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

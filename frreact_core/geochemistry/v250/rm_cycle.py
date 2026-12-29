"""Bounded quadrature over a recurring constant-feed reaction/transport cycle.

A repeat is an assumption about transported concentrations, never a license
to multiply a previously accepted mineral extent. Each node solves with its
whole weighted dose, elapsed time, and remaining finite phase inventory.
A single frozen flow operator defines the step. Rebalance its time-integral
against the actual chemical sources and the last resident water.
"""
from dataclasses import dataclass
from math import isclose
import numpy as np
from scipy.sparse.linalg import splu

from .gem_system import require
from .history import inlet_boundary_schedule
from .implicit_transport import ImplicitTransport

VERSION='rm-renewal/1'
CONTROL='rm-renewal-control/2'
STEP_END='rm-step-end/1'
CORRECTION_LIMIT=.05
MAX_NODES=4


def step_end_proposal(root,cp,stage,prior,limits):
    """Resume the persisted numerical clock, including across a short snapshot.

    A legacy water check can be much shorter than the last accepted step.
    Recover its scale once from committed ancestors of the same feed. Never
    use trial times or a rejected step to seed the new policy.
    """
    from .ct_inlet import load
    from .rm_throughflow import VERSION as RESIDENCE
    if prior.get('growth_policy') in (STEP_END,RESIDENCE):
        return prior['next_s']
    cap=limits['maximum_s']
    longest=prior['duration_s']
    ref=cp.manifest['id']
    for _ in range(32):
        if not isinstance(ref,str) or len(ref)!=32 or any(c not in '0123456789abcdef' for c in ref):
            break
        path=root/'balances'/(ref+'.json')
        if not path.is_file():
            break
        row=load(path)
        if (row.get('checkpoint')!=ref or row.get('bath')!=stage['bath'] or
                row.get('clock_s',0.)<=stage['start_s'] or 'reaction_clock' not in row):
            break
        dt=row['reaction_clock']['duration_s']
        require(np.isfinite(dt) and dt>0,'Invalid committed reaction interval')
        longest=max(longest,dt)
        if 2*longest>=cap or row.get('renewal'):
            break
        ref=row.get('parent')
    return min(cap,2*longest)


def step_end_feedback(clock,limits,requested,retried):
    """Step-end sequential splitting. Keep the accuracy metrics diagnostic."""
    dt=clock['duration_s']
    require(np.isfinite(requested) and requested>0 and np.isfinite(dt) and dt>0,
            'Invalid step-end duration')
    cap=limits['maximum_s']
    # A cutback is a real numerical failure. Grow again as soon as the
    # retry succeeds, without immediately attempting the same failed size.
    next_s=min(cap,1.5*dt if retried else max(2*dt,requested))
    clock.update(next_s=next_s,hold=0,growth_policy=STEP_END,
                 limiter='stage_ceiling' if next_s==cap else 'numerical_growth',
                 requested_s=requested,cutback=bool(retried),
                 reaction_sampling='end_of_transport',change_gate=False)


class RenewalMismatch(ValueError):
    """All chemical nodes solved, but the proposed repeated state did not recur."""
    def __init__(self,window,components,shift,raw_outlet,outlet):
        i=int(np.argmax(shift))
        self.renewal_failure=dict(control=CONTROL,component=components[i],
            correction=float(shift[i]),limit=CORRECTION_LIMIT,
            raw_outlet_mol=float(raw_outlet[i]),balanced_outlet_mol=float(outlet[i]),
            nodes=window.nodes,repeats=window.repeats,interval_s=window.interval)
        super().__init__('Renewal concentrations have not repeated')


@dataclass(frozen=True)
class Window:
    interval: float
    nodes: int
    repeats: int

    def __post_init__(self):
        require(np.isfinite(self.interval) and self.interval>0 and
                type(self.nodes) is int and 1<=self.nodes<=MAX_NODES and
                type(self.repeats) is int and self.repeats>=2,'Invalid renewal quadrature')

    @property
    def seconds(self):
        return self.interval*self.nodes*self.repeats

    def fit(self,remaining,ceiling):
        # Never stretch a representative contact or straddle an event.
        n=min(self.repeats,int(min(remaining,ceiling)/(self.interval*self.nodes)))
        return Window(self.interval,self.nodes,n) if n>=2 else None

    def retry(self,correction=None):
        """Suggest work, never rescale an extent or accept a failed interval.

        A changed period can fail at every repeat count. Use a damped
        first-order estimate of the useful count, bounded above by halving.
        If even two repeats look excessive, remeasure the period directly.
        """
        n=self.repeats//2
        if correction is not None:
            require(np.isfinite(correction) and correction>CORRECTION_LIMIT,
                    'Invalid rejected renewal correction')
            n=min(n,int(.8*CORRECTION_LIMIT*self.repeats/correction))
        return Window(self.interval,self.nodes,n) if n>=2 else None


def recurrence(history):
    """Shortest period seen three times in a contiguous series of accepted balances.

    Check individual outlet species as well as solid phase rates. The norm of
    bulk salt would otherwise conceal intermittent release of trace elements.
    """
    for n in range(1,MAX_NODES+1):
        if len(history)<3*n:
            break
        rows=history[-3*n:]
        if any(x['parent']!=y['checkpoint'] for x,y in zip(rows[1:],rows)):
            break
        if any(x['bath']!=rows[0]['bath'] or x.get('renewal') for x in rows):
            break
        records=[r['reaction_clock'] for r in rows]
        ref=records[-1]
        if any(c.get('hold') or c['load']>=.25 or c.get('limiter') in
               ('new_feed','transient','limited_capacity','rate_probe','rate_sensitive') or
               not isclose(c['duration_s'],ref['duration_s'],rel_tol=1e-9) or
               not isclose(c['discharge_m3_s'],ref['discharge_m3_s'],rel_tol=1e-8)
               for c in records):
            break
        eff=np.array([r['effluent_mol_m3'] for r in records])
        rates=np.array([r['mineral_mol_s'] for r in records])
        if not np.isfinite(eff).all() or not np.isfinite(rates).all() or not rates.any():
            break
        if (abs(eff[n:]-eff[:-n])>.04*np.maximum(abs(eff).max(0),1.e-12)).any():
            continue
        # Check both the aggregate and phases contributing over 0.1% of the peak.
        diff=abs(rates[n:]-rates[:-n])
        if (np.linalg.norm(diff)>.012*np.linalg.norm(rates[n:]) or
                (diff>.10*np.maximum(abs(rates).max(0),abs(rates).max()*.001)).any()):
            continue
        return Window(ref['duration_s'],n,3)


def passage_time(pore,flow,limits):
    """A first feed has no evidence supporting even a single full day."""
    require(np.isfinite(pore) and pore>0 and np.isfinite(flow) and flow>0,
            'Missing renewal pore volume or boundary flow')
    return max(limits['minimum_s'],min(limits['maximum_s'],float(int(pore/flow))))


def resolved_feed(report,limits):
    """Hold a repeatable contact interval before any rejection has occurred."""
    c=report['reaction_clock']
    h=c['duration_s']
    target=passage_time(report['pore_after_m3'],c['discharge_m3_s'],limits)
    if c.get('flushed_cutback') and h<=1.5*target:
        # Retain a validated pre-upgrade contact interval on hot restart.
        return
    if .9*target<=h<=1.05*target:
        target=h
        c['renewal_probe']=True
    if target<c['next_s']:
        c.update(next_s=target,limiter='resolve_feed',growth_policy=VERSION)


def propose(root,cp,stage,end,limits):
    """Only accepted, parent-linked periods may initiate extrapolation in time."""
    from .ct_inlet import load
    report=load(cp.directory/'feedback.json')
    if report['bath']!=stage['bath'] or cp.manifest['clock_s']==stage['start_s']:
        return None
    current=report.get('reaction_clock',{})
    if not (current.get('flushed_cutback') or current.get('renewal_probe')) or current.get('hold'):
        return None
    if 'renewal' in report:
        if current.get('resolve_after') or 'film_transition' in report:
            return None
        old=Window(**report['renewal']['window'])
        repeats=current['renewal_next']
        if repeats<2:
            return None
        candidate=Window(old.interval,old.nodes,repeats)
    elif 'resume_renewal' in current:
        candidate=Window(**current['resume_renewal'])
    else:
        rows=[]
        ref=cp.manifest['id']
        for _ in range(3*MAX_NODES):
            if not isinstance(ref,str) or len(ref)!=32 or any(c not in '0123456789abcdef' for c in ref):
                break
            path=root/'balances'/(ref+'.json')
            if not path.is_file():
                break
            record=load(path)
            if (record.get('checkpoint')!=ref or record.get('clock_s',0.)<=stage['start_s']
                    or 'reaction_clock' not in record or 'renewal' in record):
                break
            rows.append(record)
            ref=record['parent']
        candidate=recurrence(rows[::-1])
    if candidate is None:
        return None
    if candidate.interval*current['discharge_m3_s']>1.5*report['pore_after_m3']:
        return None
    remaining=end-cp.manifest['clock_s']
    # Reserve resolved transport and chemistry before the next stage or field.
    # Never leave a just-closed film as the last reaction in an observation.
    return candidate.fit(remaining-2*candidate.interval+4*np.spacing(end),limits['maximum_s'])


def feedback(report,limit):
    """Return to the resolved interval on instability. Rebuild from accepted work only."""
    clock=report['reaction_clock']
    proof=report['renewal']
    w=Window(**proof['window'])
    shift=max(proof['correction'])
    change=clock.get('phase_rate_change',1.)
    require(clock['permeability_change']<=.05 and clock['max_cell_reacted_fraction']<=.02
            and change<=.10 and clock.get('effluent_change',1.)<=.025,
            'Unresolved physical change during renewal')
    # A small and well resolved correction permits a larger *proposal*
    # inside the existing cell and permeability bounds. A hard event,
    # significant change, or poor capacity margin still resets the cycle.
    quiet=(not clock['hold'] and shift<=.01 and change<=.01
           and clock.get('effluent_change',1.)<=.001
           and clock['permeability_change']<=.01
           and clock.get('peak_capacity',1.)<=.5)
    target=.80 if quiet and .5<=clock['load']<.85 else .65
    if clock['limiter'] in ('limited_capacity','transient'):
        n=1
    elif clock['load']>=.85:
        # Retain a demonstrated period only after a resolved water check.
        # Never grow through the high-load band.
        n=max(1,int(target*w.repeats/clock['load'])) if quiet else 1
    elif clock['hold'] or shift>.03 or change>.04:
        n=w.repeats
    else:
        n=min(w.repeats*2,int(limit['maximum_s']/(w.nodes*w.interval)),
              max(w.repeats,int(target*w.repeats/clock['load'])))
    resolve='film_transition' in report or clock['hold']>0 or n<2 or clock['load']>=.85
    clock.update(flushed_cutback=True,renewal_next=n,
                 renewal_control=CONTROL,renewal_target_load=target,
                 next_s=w.interval if resolve else w.interval*n*w.nodes,resolve_after=resolve,
                 limiter='resolve_feed' if resolve else 'renewal',growth_policy=VERSION)


def after_resolved(report,parent):
    """Reassess the actual post-transition water before another long trial."""
    clock=report['reaction_clock']
    previous=parent['reaction_clock']
    if 'renewal' in parent:
        w=Window(**parent['renewal']['window'])
        n=previous['renewal_next']
    else:
        w=Window(**previous['resume_renewal'])
        n=w.repeats
    if (not isclose(clock['duration_s'],w.interval,rel_tol=1.e-9) or
            not isclose(clock['discharge_m3_s'],previous['discharge_m3_s'],rel_tol=1.e-8)
            or clock['hold']==2 or clock['next_s']<w.interval*(1.-1.e-9)):
        return
    clock.update(next_s=w.interval,limiter='resolve_feed',flushed_cutback=True,
                 growth_policy=VERSION)
    if (n>=2 and clock['load']<.25 and clock.get('phase_rate_change',1.)<.10
            and clock.get('effluent_change',1.)<.01):
        clock['resume_renewal']=dict(interval=w.interval,nodes=w.nodes,repeats=n)
        if not clock['hold']:
            clock.update(next_s=w.interval*w.nodes*n,limiter='renewal')


class Integral:
    """Time-integrated Darcy/advection/diffusion balance in mol and L."""
    def __init__(self,graph,feed,seconds,substeps):
        require(np.isfinite(seconds) and seconds>0,'Invalid mean transport duration')
        schedule=inlet_boundary_schedule(graph,'feed',seconds)
        self.op=op=ImplicitTransport(graph,{'feed':feed},schedule,seconds,substeps=substeps,
                                     correct_component_roundoff=False)
        require((op.component_outflow>0).all(),'Undrained water needs resolved contacts')
        self.dt=seconds
        self.supply=np.zeros((op.volume.size,len(feed)))
        np.add.at(self.supply,op.bins,(1000.*seconds*op.qin[:,None])*feed)

    def close(self,initial,terminal,source,window,inlet,uncorrected_outlet):
        """Solve L Cbar dt = inlet + initial + chemical source - resident.

        Check the candidate against the weighted transport result before
        accepting it. No inventory clipping, artificial pore or outlet sink.
        """
        op=self.op
        require(isclose(self.dt,window.seconds,rel_tol=1e-12) and
                self.supply.shape==initial.shape==terminal.shape==source.shape and
                np.isfinite(source).all() and (terminal>=0).all() and (initial>=0).all()
                and np.allclose(self.supply.sum(0),inlet,rtol=1.e-10,atol=1.e-25),
                'Invalid integrated inlet or aqueous state')
        rhs=self.supply+(initial-terminal)+source
        defect=(window.repeats-1)*(terminal-initial)
        factor=splu(op.operator.tocsc(),permc_spec='MMD_AT_PLUS_A')
        solution=factor.solve(np.column_stack([rhs,defect])/self.dt)
        c,shift=np.split(solution,2,axis=1)
        require(np.isfinite(solution).all() and (c>=0).all(),'Infeasible renewal concentrations')
        discharge=self.dt*op.outflow_rates
        outlet=discharge@c
        require(np.allclose(discharge@(c-shift),uncorrected_outlet,rtol=1.e-8,atol=1.e-20),
                'Mismatch between transported and integrated discharge')
        residual=(op.operator@c)*self.dt-rhs
        scale=(abs(op.operator)@c)*self.dt+abs(rhs)
        error=float(np.max(abs(residual)/np.maximum(scale,1.e-30)))
        require(error<=1.e-9,'Renewal local transport balance')
        drift=np.linalg.norm(shift,axis=0)/np.maximum(np.linalg.norm(c,axis=0),1.e-22)
        total=terminal.sum(0)-initial.sum(0)-inlet+outlet-source.sum(0)
        size=initial.sum(0)+inlet+abs(source).sum(0)
        require((abs(total)<=2.e-10*(size+1.e-20)).all(),'Renewal global transport balance')
        return dict(outlet_mol=outlet.tolist(),residual_mol=total.tolist(),
                    maximum_local_scaled_defect=error,correction=drift.tolist())


def verify_budget(initial, terminal, reacted, delivered, flux, stoich, mass):
    """Check physical input/output totals after cancelling the internal return.

    Water tracer is a diagnostic solvent count. H and O are conserved
    elements, including structural water in the solid phases.
    """
    incoming = np.asarray(flux['inlet_mol'])
    outgoing = np.asarray(flux['outlet_mol'])
    change = terminal.sum(axis=0) - initial.sum(axis=0) - incoming + outgoing
    change[1:] += reacted.sum(axis=0) @ stoich
    scale = initial.sum(axis=0) + incoming + np.abs(outgoing)
    scale[1:] += abs(reacted).sum(axis=0) @ np.abs(stoich)
    tolerance = 2.e-10*scale[1:] + 1.e-12*mass*delivered[:, 0].sum()
    require(np.isfinite(change).all() and (abs(change[1:]) <= tolerance).all(),
            'Renewal element balance does not close')
    return dict(elements_mol=change[1:].tolist(), solvent_change_mol=float(change[0]),
                max_budget_fraction=float(np.max(abs(change[1:])/tolerance)))

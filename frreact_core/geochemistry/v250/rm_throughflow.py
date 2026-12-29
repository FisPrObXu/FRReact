"""Conservative residence-time quadrature for CT PhreeqcRM.

Split a fixed transport graph into pre- and post-contact inventories.  L is
the signed finite-volume advection/diffusion operator (including outflow).
For each external interval d, take a residence scale h <= d and solve

    (L + V/h) U = initial + inlet,   dose = (V/h) U
    L B = product - resident.

U and B are time integrals, not instantaneous concentrations.  Consequently
L(U+B) closes the local balance for the *actual* mineral transfer.  Never
multiply a mineral extent by a turnover count.  Use a conservative unit
tracer to retain one pore volume per site and to route the remaining product
back to the outlet.  The pre-contact path may discharge before it reacts.
This is a residence-time approximation, not a fully resolved pore trajectory.
"""
from dataclasses import dataclass
from math import ulp
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from .gem_system import require
from .rm_contact import check
from . import step_clock
from .implicit_transport import ImplicitTransport
from .history import inlet_boundary_schedule

VERSION='rm-residence/2'
LEGACY_CONTACT='rm-parcel-contact/1'
CONTACT_RULE='rm-parcel-contact/2'
HALF_YEAR=15778800.
CLOCK_RULE='rm-bounded-clock/1'


def aligned_end(clock,boundary,wanted,limits):
    """Keep the historical entry point on the shared CT clock."""
    require(limits['maximum_s']<=HALF_YEAR,'Invalid residence ceiling')
    return step_clock.plan(clock,boundary,wanted,limits).end_s


def policy():
    """Numerical resolution targets. No mineral or chemical cutoffs."""
    return dict(version=VERSION,max_nodes=16,check_every=12,phase_rtol=.05,net_rtol=.03,
                inventory_atol=.0003,trace_atol=1.e-8,rate_change=.35,spatial_rtol=.12,
                check_turnovers=1.5,growth_factor=3.,sampling='equal_feed_parcels')


def exchange_duration(interval):
    """Equal parcels split both the water volume and the contact duration.

    The number of film exchanges q dt / V is consequently invariant.
    Archived contacts with no revision used the node duration instead.
    """
    if 'parcel_contact' not in interval:
        return interval['duration_s']
    window=Residence(**interval['window'])
    check(interval['parcel_contact'] in (LEGACY_CONTACT,CONTACT_RULE)
          and interval['duration_s']==window.interval and type(interval['node']) is int
          and 0<=interval['node']<window.nodes,'Invalid residence contact interval')
    return window.seconds


ADAPTIVE_RULE='rm-residence-predictor/1'
COST_RULE='rm-residence-cost/1'
MAX_HOLDS=2


def pair_ratio(control,rules):
    """Only a measured, accepted pair can seed an estimate across snapshots."""
    rows=control.get('attempts',())
    if rows and rows[-1]['comparison'] is not None:
        return error_ratio(rows[-1]['comparison'],rules)
    # Before the predictor only the finest pair kept its measured margin
    # across single-pass steps. Lower orders have no recoverable estimate.
    if ('pair_ratio' not in control and control.get('parcel_contact')==CONTACT_RULE
            and control.get('next_nodes')==rules['max_nodes']//2 and control.get('tested_s',0.)>0.):
        return control.get('resolution_limit')
    return control.get('pair_ratio')


def guarded(control,rules):
    ratio=pair_ratio(control,rules)
    return (ratio is not None and ratio>=.6 and control.get('next_nodes',1)>=2
            and control.get('tested_s',0.)>0.)


def growth_ceiling(control,minimum_s):
    """After a demanding 2/4 or finer pair, reserve margin for nonlinear growth.

    The estimate restricts proposals only. Every extension of this tested
    scale still needs an actual comparison. A quiet pair releases the cap.
    """
    if not control or not guarded(control,policy()):
        return HALF_YEAR
    return max(minimum_s,control['tested_s']*1.25)


def _phase_floor(stock,rules):
    return rules['inventory_atol']*stock+rules['trace_atol']*stock.sum()+1.e-24


def cancellation_factor(feedback,rules):
    """Estimate how much opposing transfers contract the phase error scale.

    The accepted parent reports positive and negative domain totals separately.
    Compare the scale of their sum to that of the signed change. Keep the
    same absolute terms as compare() so tiny amounts cannot dominate.
    """
    if not feedback or not ('precipitated_mol' in feedback or 'dissolved_mol' in feedback):
        return 1.
    stock,plus,minus=(np.asarray(feedback.get(k,()),dtype=float) for k in
                      ('reacted_mol','precipitated_mol','dissolved_mol'))
    check(stock.ndim==1 and stock.size>0 and stock.shape==plus.shape==minus.shape and
          all(np.isfinite(a).all() and (a>=0.).all() for a in (stock,plus,minus)),
          'Invalid parent CT phase totals')
    floor=_phase_floor(stock,rules)
    gross=floor+rules['phase_rtol']*(plus+minus)
    net=floor+rules['phase_rtol']*abs(plus-minus)
    return float(np.max(gross/net))


def predictor(prior,retry,rules,*,feedback=None):
    # Store just the evidence needed to reproduce the *choice of work*.
    # Past rates or chemical solutions never stand in for current results.
    ratio=pair_ratio(prior,rules)
    return dict(version=ADAPTIVE_RULE,age=prior.get('age',0),
                next_nodes=prior.get('next_nodes',1),tested_s=prior.get('tested_s',0.),
                pair_ratio=ratio,
                cancellation=cancellation_factor(feedback,rules) if ratio is not None else 1.,
                resolution_limit=prior.get('resolution_limit'),
                retry_nodes=retry['start_nodes'] if retry else None)


def initial_nodes(seed,dt,rules):
    n=seed['next_nodes']
    retry=seed['retry_nodes']
    ratio=seed['pair_ratio']
    tested=seed['tested_s']
    # Older predictors recorded only the first-order estimate.
    cancellation=seed.get('cancellation',1.)
    def valid(k):
        return type(k) is int and 1<=k<=rules['max_nodes']//2 and not k&(k-1)
    check(seed['version']==ADAPTIVE_RULE and valid(n) and (retry is None or valid(retry))
          and type(seed['age']) is int and 0<=seed['age']<rules['check_every']
          and 0.<=tested<=HALF_YEAR and 0.<dt<=HALF_YEAR
          and type(cancellation) in (int,float) and np.isfinite(cancellation)
          and cancellation>=1. and (ratio is not None or cancellation==1.)
          and (ratio is None or (0.<=ratio<=1. and tested>0.))
          and (seed['resolution_limit'] is None or
               (n==rules['max_nodes']//2 and 0.<=seed['resolution_limit']<=1.
                and ratio==seed['resolution_limit'])),
          'Invalid CT resolution predictor')
    if 'nested' in seed:
        check(retry is None and seed['age']+1<rules['check_every'],
              'Invalid nested pilot')
    if retry is not None:
        return retry
    if seed['age']+1>=rules['check_every']:
        return max(1,n//2)
    # Only skip *leading* coarse passes of an already mandatory audit.
    # Keep at least one adjacent pair and never infer convergence from a
    # prediction. A first-order estimate is a scheduling hint only.
    if ratio is not None and growth_audit(seed,dt,rules):
        load=ratio*dt/tested
        # Only accelerate an audit already predicted to need finer work.
        # A large gross flux alone cannot promote a quiet step.
        if load>1.25:
            load*=cancellation
        while load>1.25 and n<rules['max_nodes']//2:
            n*=2
            load*=.5
    if 'nested' in seed:
        check(seed['nested'] is True and n==8 and growth_audit(seed,dt,rules),
              'Invalid nested pilot')
        return 4
    return n


def _retry_scale(ratio,rules):
    factor=max(.25,min(.5,.8/ratio))
    nodes=max(1,int(rules['max_nodes']*factor/2))
    # Maintain the accepted dyadic order family on every new candidate.
    return factor,1<<(nodes.bit_length()-1)


def _price_growth(clock,prior,control,feedback,minimum_s):
    """Price one extension of the finest tested scale using native call counts.

    At that scale every extension requires another pair, even a 5% increase.
    Holding can still require an audit (e.g. reversal). The estimates describe
    scheduling scenarios only. Neither a price nor a forecast can pass a step.
    """
    rules=policy()
    n=rules['max_nodes']//2
    if (not control or feedback is None or control.get('parcel_contact')!=CONTACT_RULE
            or control.get('next_nodes')!=n or control.get('resolution_limit') is None
            or not control.get('attempts') or clock['cutback']):
        return
    tested=control['tested_s']
    offer=clock['next_s']
    end=feedback['chemical_time_s']
    # Never turn a shortened observation interval into a new preferred scale.
    # Leave both ends of the legal clock range to the bounded clock itself.
    if (tested<minimum_s or offer<=tested or HALF_YEAR-tested<=4*ulp(end)
            or clock['duration_s']+4*ulp(end)<tested
            or clock['duration_s']+4*ulp(end)<clock.get('requested_s',0.)):
        return
    previous=(prior or {}).get('residence_cost',{})
    holds=previous.get('holds',0) if previous.get('version')==COST_RULE else 0
    check(type(holds) is int and 0<=holds<=MAX_HOLDS,'Invalid residence cost history')
    calls={r['nodes']:r['calls'] for r in control['attempts']}
    coarse=calls[n]
    # A single-pass step has no measured fine cost. Use its own per-node
    # cost, without reading wall clocks, live workers or rejected directories.
    # The step after a partial solve must audit the *whole* field.
    # Do not extrapolate a cheap partial 16 pass to a full 16 pass.
    local=control.get('local')
    pair=coarse+(2*coarse if local is not None else calls.get(2*n,2*coarse))
    weights=control.get('error_policy',{}).get('weights',())
    periodic=control.get('age',0)+1>=rules['check_every']
    mandatory=local is not None or any(w>1. for w in weights) or periodic
    # Price a leading 4-node pilot only where it actually runs. Do not
    # assume spatial savings before the next active set has been observed.
    pilot=(calls.get(n//2,coarse/2) if local is None and (weights or periodic) else 0)
    growth=pair+pilot
    steady=pair+(pilot if periodic else 0) if mandatory else coarse
    ratio=control['resolution_limit']
    cancellation=cancellation_factor(feedback,rules)
    # Stress the first-order estimate by half the fraction of the gross
    # error scale cancelled in the net transfer. This bounded reserve is a
    # heuristic, not an error bound. A one-way transfer has no surcharge.
    stress=1.+.5*(1.-1./cancellation)
    forecast=ratio*(offer/tested)
    stressed=forecast*stress
    factor,start=_retry_scale(max(1.,stressed),rules)
    # If the extension fails, the next trial must include at least a pair.
    # Estimate the cost to its first comparison using measured calls per node.
    retry=3*start*coarse/n
    retry_s=max(minimum_s,factor*offer)
    # Compare calls per simulated second, weighting the retry scenario by
    # the fractional overshoot. This is not a calibrated failure probability.
    risk=1.-1./max(1.,stressed)
    work=(1.-risk)*growth/offer+risk*(growth+retry)/retry_s
    cost=dict(version=COST_RULE,tested_s=tested,offered_s=offer,cancellation=cancellation,
              forecast_ratio=forecast,stress_ratio=stressed,steady_calls=steady,
              growth_calls=growth,retry_calls=retry,retry_s=retry_s,mandatory_pair=mandatory,
              local_domains=local['domains'] if local is not None else None,
              retry_weight=risk,weighted_calls_per_s=work,holds=0,action='grow')
    clock['residence_cost']=cost
    if stressed<=1. or work<=steady/tested:
        return
    # A hold must not round *above* the tested scale after adding an absolute
    # time. The shared planner still owns all mandatory observation endpoints.
    hold=step_clock.capped_end(end,tested,tested)-end
    if holds<MAX_HOLDS and hold>=minimum_s:
        clock.update(next_s=hold,limiter='residence_cost_hold')
        cost.update(holds=holds+1,action='hold')
        return
    # Always resume probing. The existing resolution controller already
    # uses a minimum growth factor of 1.05 on the finest admissible pair.
    probe=min(offer,tested*max(1.05,.9/(ratio*stress)))
    clock.update(next_s=probe,limiter='residence_cost_probe')
    cost.update(action='probe')


def recover_growth(clock,prior,control=None,*,minimum_s=0.,feedback=None):
    """Keep a short, restartable memory of a cutback within this feed."""
    if control and control.get('resolution_limit'):
        # At the last admissible pair, spend measured error margin before
        # doubling again. Never stretch a shortened observation or stage.
        ratio=control['resolution_limit']
        ceiling=control['tested_s']*max(1.05,.9/ratio)
        if clock['next_s']>ceiling:
            clock.update(next_s=ceiling,limiter='residence_resolution')
    ceiling=growth_ceiling(control,minimum_s)
    if clock['next_s']>ceiling:
        clock.update(next_s=ceiling,limiter='residence_margin')
    if clock['cutback']:
        # Confirm the recovered scale before probing again.
        # A registered snapshot can be a clock ULP short of the minimum.
        # Keep its actual duration but recommend a legal next step on restart.
        ceiling=max(minimum_s,clock['duration_s'])
        remaining=3
    elif prior and prior.get('recovery_steps',0)>0:
        # A shortened interval at a snapshot must not reset the scale.
        ceiling=1.25*prior['recovery_ceiling_s']
        remaining=prior['recovery_steps']-1
    else:
        remaining=None
    if remaining is not None:
        clock.update(recovery_steps=remaining,recovery_ceiling_s=ceiling)
        if clock['next_s']>ceiling:
            clock.update(next_s=ceiling,limiter='residence_recovery')
    _price_growth(clock,prior,control,feedback,minimum_s)


def error_ratio(comparison,rules):
    return max(comparison['peak'],comparison['net']/rules['net_rtol'],
               comparison['spatial']/rules['spatial_rtol'])


class RefinementFailure(ValueError):
    """A failed comparison can recommend work, never authorize acceptance."""
    def __init__(self,attempts,dt,rules):
        diff=attempts[-1]['comparison']
        factor,nodes=_retry_scale(error_ratio(diff,rules),rules)
        self.decision=dict(duration_s=dt,factor=factor,start_nodes=nodes,attempts=list(attempts))
        summary={k:v for k,v in diff.items() if k not in ('assessment','phase_ratios')}
        super().__init__(f'Residence refinement not converged: {summary}')


def verify_control(proof,rules,final_nodes):
    """Check the entire decision chain, including on a cold read."""
    rows=proof['attempts']
    check(proof.get('parcel_contact')==CONTACT_RULE and rows and
          rows[-1]['nodes']==final_nodes and len(rows)<=rules['max_nodes'].bit_length(),
          'Changed CT resolution evidence')
    for i,row in enumerate(rows):
        n=row['nodes']
        d=row['comparison']
        check(type(n) is int and 0<n<=rules['max_nodes'] and not n&(n-1)
              and type(row['calls']) is int and row['calls']>=0,'Invalid CT resolution or calls')
        if not i:
            check(d is None,'Changed CT first comparison')
            continue
        check(n==2*rows[i-1]['nodes'] and d is not None and
              all(np.isfinite(d[k]) and d[k]>=0 for k in ('peak','net','spatial'))
              and type(d['phase_index']) is int and 0<=d['phase_index']<len(proof['net_mol'])
              and d['passed']==(error_ratio(d,rules)<=1.) and
              (not d['passed'] or i==len(rows)-1),'Invalid CT refinement comparison')
        if 'phase_ratios' in d:
            ratios=d['phase_ratios']
            check(isinstance(ratios,list) and len(ratios)==len(proof['net_mol']) and
                  all(type(r) in (int,float) and np.isfinite(r) and r>=0. for r in ratios) and
                  max(ratios)==d['peak'] and ratios.index(d['peak'])==d['phase_index'],
                  'Changed CT phase error spectrum')
        if 'assessment' in d:
            from .rm_resolution import verify_assessment
            verify_assessment(d,rules,proof['net_mol'] if i==len(rows)-1 else None)
    checked=bool(proof['reason'])
    check(checked==(len(rows)>1) and proof['next_nodes']==(final_nodes//2 if checked else final_nodes)
          and (not proof.get('retry') or proof['reason']=='retry')
          and (not checked or (rows[-1]['comparison']['passed'] and
                               proof['tested_s']==proof['duration_s'] and proof['age']==0)),
          'Missing CT refinement evidence')
    check(('predictor' in proof)==('pair_ratio' in proof),'Incomplete CT resolution predictor')
    if 'predictor' in proof:
        seed=proof['predictor']
        dt=proof['duration_s']
        ratio=error_ratio(rows[-1]['comparison'],rules) if checked else seed['pair_ratio']
        check(proof['reason'] in (None,'growth','retry','contact_revision','periodic',
                                   'first_long_step','feed_exchange','reversal','rate_change',
                                   'priority','local_followup')
              and proof['retry'] is (proof['reason']=='retry')
              and rows[0]['nodes']==initial_nodes(seed,dt,rules)
              and proof['pair_ratio']==ratio
              and proof['extra_calls']==sum(r['calls'] for r in rows[:-1])
              and (seed['retry_nodes'] is None or proof['retry'])
              and (not growth_audit(seed,dt,rules) or proof['reason'] in ('growth','retry'))
              and (checked or (proof['age']==seed['age']+1<rules['check_every']
                                and proof['tested_s']==seed['tested_s']
                                and proof['resolution_limit']==seed['resolution_limit'])),
              'Changed CT resolution predictor')
    if checked:
        load=error_ratio(rows[-1]['comparison'],rules) if final_nodes==rules['max_nodes'] else None
        check(proof.get('resolution_limit')==load,'Changed CT resolution margin')
    check('error_policy' in proof or ('local' not in proof and not any(
          'assessment' in (r['comparison'] or {}) for r in rows)), 'Missing mineral policy')
    if 'error_policy' in proof:
        from .rm_resolution import verify_policy
        verify_policy(proof)


def compare(coarse,fine,stock,rules):
    """Check signed phase transfers and the full, pre-storage domain field."""
    a,b=coarse.sum(0),fine.sum(0)
    floor=_phase_floor(stock,rules)
    scaled=np.abs(a-b)/(floor+rules['phase_rtol']*np.maximum(abs(a),abs(b)))
    net=float(abs(a-b).sum()/max(abs(b).sum(),floor.min()))
    spatial=float(abs(coarse-fine).sum()/max(abs(fine).sum(),floor.min()))
    peak=float(scaled.max())
    require(np.isfinite([peak,net,spatial]).all(),'Nonfinite temporal error estimate')
    return dict(net=net,spatial=spatial,peak=peak,phase_index=int(np.argmax(scaled)),
                phase_ratios=scaled.tolist(),
                passed=peak<=1 and net<=rules['net_rtol'] and spatial<=rules['spatial_rtol'])


def growth_audit(prior,dt,rules):
    tested=prior.get('tested_s',0.)
    return bool(tested and (((prior.get('resolution_limit') is not None or guarded(prior,rules)) and dt>tested) or
                           dt>rules['growth_factor']*tested or
                           (dt>=HALF_YEAR/2 and dt>1.25*tested)))


def audit_reason(prior,dt,net,stock,rules,turnover):
    """Recheck before reusing the coarser member of a validated pair."""
    if not prior.get('tested_s'):
        if dt>=HALF_YEAR/2:
            return 'first_long_step'
        if turnover>=rules['check_turnovers']:
            return 'feed_exchange'
        if not prior:
            return None
    if growth_audit(prior,dt,rules):
        return 'growth'
    if prior['age']+1>=rules['check_every']:
        return 'periodic'
    if dt<HALF_YEAR/2 and turnover<rules['check_turnovers']:
        return None
    ref=np.array(prior['net_mol'])*(dt/prior['duration_s'])
    floor=_phase_floor(stock,rules)
    if ((net*ref<0)&(abs(net-ref)>floor)).any():
        return 'reversal'
    if abs(net-ref).sum()>rules['rate_change']*max(abs(ref).sum(),floor.sum()):
        return 'rate_change'
    return None


@dataclass(frozen=True)
class Residence:
    interval: float
    nodes: int

    def __post_init__(self):
        require(0<self.interval<=HALF_YEAR and type(self.nodes) is int and
                1<=self.nodes<=16,'Invalid residence interval')

    @property
    def seconds(self):
        return self.interval*self.nodes


def _solve(matrix,rhs):
    factor=splu(matrix.tocsc(),permc_spec='MMD_AT_PLUS_A')
    result=factor.solve(np.asfortranarray(rhs))
    require(np.isfinite(result).all() and (result>=0.).all(),'Nonphysical residence integral')
    residual=matrix@result-rhs
    scale=abs(matrix)@result+abs(rhs)
    error=float((np.abs(residual)/np.maximum(scale,1.e-30)).max())
    require(error<=1.e-9,'Residence linear balance failure')
    return result,error


class Transport:
    """Each inlet amount enters exactly once, even at large throughput."""
    def __init__(self,graph,feed,dt):
        schedule=inlet_boundary_schedule(graph,'feed',dt)
        # Reuse graph assembly only. Time integration is performed by deliver/drain.
        op=ImplicitTransport(graph,{'feed':feed},schedule,dt,substeps=2,correct_component_roundoff=False)
        self.setup(op,feed,dt)

    def setup(self,op,feed,dt):
        self.L=op.operator.tocsr()
        self.outlet=op.outflow_rates
        self.volume=op.volume
        self.inflow=np.bincount(op.bins,weights=op.qin*1000.,minlength=len(op.volume))
        require(np.isfinite(dt) and dt>0 and self.inflow.sum()>0 and (self.volume>0).all() and
                np.isfinite(feed).all() and (feed>=0).all(),'Invalid residence graph')
        self.supply=self.inflow[:,None]*dt*feed
        self.dt=dt
        self.h=min(dt,float(self.volume.sum()/self.inflow.sum()))
        self.active=op.component_outflow[op.component]>0
        require(not self.inflow[~self.active].any(),'Undrained residence inlet')

    def deliver(self,initial):
        require(initial.shape==self.supply.shape and np.isfinite(initial).all() and
                (initial>=0).all(),'Invalid initial residence state')
        rate=self.volume/self.h
        # Excess over one resident pore volume. Solving the excess only
        # ensures exactly one dose for a closed region, without clipping.
        rhs=np.column_stack((initial+self.supply,(self.dt-self.h)*self.inflow))
        u,self.error=_solve(self.L+diags(rate),rhs)
        self.pre=u[:,:-1]
        self.dose=rate[:,None]*self.pre
        self.weight=1.+u[:,-1]/self.h
        self.initial=initial
        require(np.isfinite(self.weight).all() and (self.weight>=1.).all() and
                (self.weight[~self.active]==1.).all(),'Unphysical contact weights')
        return self.dose,self.weight

    def drain(self,product):
        require(product.shape==self.supply.shape and np.isfinite(product).all()
                and (product>=0.).all(),'Invalid resident products')
        resident=product/self.weight[:,None]
        excess=product-resident
        total=self.pre.copy()
        if self.dt>self.h:
            m=self.active
            post,error=_solve(self.L[m][:,m],excess[m])
            total[m]+=post
            self.error=max(self.error,error)
        source=product-self.dose
        rhs=self.initial+self.supply+source-resident
        residual=self.L@total-rhs
        scale=abs(self.L)@total+self.initial+self.supply+product+self.dose+resident
        self.error=max(self.error,float(np.max(abs(residual)/np.maximum(scale,1.e-30))))
        require(self.error<=1.e-9,'Local residence transport balance')
        inlet=self.supply.sum(0)
        outlet=self.outlet@total
        defect=resident.sum(0)+outlet-self.initial.sum(0)-inlet-source.sum(0)
        size=self.initial.sum(0)+inlet+abs(source).sum(0)
        require(np.isfinite(outlet).all() and (outlet>=0.).all() and
                (abs(defect)<=2.e-10*(size+1.e-20)).all(),'Global residence balance')
        return resident,inlet,outlet,defect

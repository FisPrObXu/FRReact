"""One constrained GEM minimization per wetted contact and transport interval.

Amounts in this module are mol per incoming kg of solvent. A lower AMR L is
eliminated algebraically: solve for y=x-L, with the unchanged material L
outside the minimizer. Thus each nonnegative y has a native upper limit U-L.
The omitted linear solid contribution to Gibbs energy is constant. See
Yapparova et al. (2017), doi:10.1007/s11242-017-0839-7, Appendix.
"""
import numpy as np

from . import gem_kinetics as kin, gem_wetted, gem_rates
from .gem_system import fingerprint,require
from .gem_contact_limits import balance,EPS,first_event

VERSION='frreact.ct-wetted-amr/2'
EXCHANGE_TIMES=20.
FAST=('Anhydrite','Halite')


def profile(basis):
    spec=gem_wetted.profile(basis)
    spec.update(integrator=VERSION)
    gem_rates.validate(spec)
    return spec


def limited(stock,amount):
    """Backward Euler for finite accessible inventory at a frozen surface flux."""
    # For nonnegative s and a, s*a/(s+a) cannot exceed either operand.
    # Preserve prior rounding away from depletion. If s is lost in s+a,
    # forming (s/a)*a can overshoot s, or underflow for trace inventories.
    require((stock>=0.).all() and (amount>=0.).all() and np.isfinite(stock).all()
            and np.isfinite(amount).all(),'Invalid finite-release input')
    with np.errstate(over='ignore',under='ignore'):
        total=stock+amount
        value=amount*np.divide(stock,total,out=np.zeros_like(stock),where=stock>0.)
        smaller=np.minimum(stock,amount)
        retry=(smaller>0.) & ((value>smaller)|(value==0.)|(total==amount))
        if retry.any():
            larger=np.maximum(stock,amount)
            ratio=np.divide(smaller,larger,out=np.zeros_like(stock),where=retry)
            value=np.where(retry,smaller/(1.+ratio),value)
    return value


def bounds(c,job,initial,seconds):
    spec=c.config['spec']
    stock=job['stock']
    area=gem_wetted.reactive_area(c,job,initial,stock)
    r=kin.tendency(c,dict(spec,local_area=area),initial,stock,job['allowed'],job['grow'])
    expose=limited(stock,seconds*np.maximum(-r,0.))
    grow=seconds*np.maximum(r,0.)
    sites=[k for i,k in enumerate(c.phases) if k in spec['growth'] and job['grow'][i]]
    seed=job['wall']*spec['wetted']['site_fraction']/max(len(sites),1)
    for i,k in enumerate(c.phases):
        if k=='Rutile' and 'Ilmenite' in c.phases and not getattr(c,'mobile_ti',False):
            grow[i]=expose[c.phases.index('Ilmenite')]
        if k in sites and k not in FAST and k!='Quartz':
            # An element may become available only from dissolution. SI=1
            # specifies a finite site-rate envelope, never the actual SI.
            # GEM decides whether any of that capacity is thermodynamically
            # available. Neither seed matter nor a solute source is added.
            ceiling=-gem_rates.flux(k,c.temperature,initial.ph,1.,initial.activity,
                        growth=spec['growth'][k],extrapolate=spec['extrapolate'],
                        calibration=spec['calibration'])
            grow[i]=max(grow[i],seconds*seed*ceiling)
        if k not in FAST or k not in job['allowed']:
            continue
        # A fast salt may equilibrate with the liquid only on a wet
        # surface and within the current geometric capacity.
        if job['wet'][i]>0.:
            expose[i]=stock[i]
        if job['grow'][i] and job['wall']>0 and k in spec['growth']:
            grow[i]=min(job['available'][job['mask'][:,i]]/job['vm'][i])
    require((0.<=expose).all() and (expose<=stock).all() and
            np.isfinite(grow).all() and (grow>=0.).all(),'Invalid AMR bounds')
    return expose,grow


def system(c,axes,phases,trace):
    key=('amr',axes,phases,trace)
    if key not in c.nodes:
        code,params,bg,mode=c.config['options']
        b=kin.gd.assemble(c.root/str(len(c.nodes)),c.table,{k:c.config['template'][k] for k in axes},
                         phases,bg,mode,code=code,params=params,convergence=c.config['dk'])['binding']
        if trace:
            from .gem_production import trace_binding
            with kin.GemNode(b) as node:
                b=trace_binding(b,c.root/('trace'+str(len(c.nodes))),True,node.identity)
        node=c.stack.enter_context(kin.GemNode(b))
        base=node.dump()
        check=kin.Audit(b,base,c.table)
        ident=fingerprint(node.identity)
        c.nodes[key]=(node,base,check,kin.ActivityAudit(b),ident)
        c.bindings[ident]=b
    return c.nodes[key]


def solve(c,job,expose,grow,saved=None,*,factor=1.,warm=True):
    """Active upper AMRs are eliminated. The full KKT residual is rechecked.

    A free mineral is a native equilibrium phase. At an upper bound it is
    fixed at the cap and its entire inventory is removed from the variable
    part of the objective. A negative final affinity releases that bound.
    """
    from .gem_numerics import AFFINITY
    limit,minimum=c.floors
    parent=job['liquid']+expose@c.stoich
    axes=tuple(sorted(k for k,a in zip(c.keys,parent) if a>=minimum))
    columns=[c.keys.index(k) for k in axes]
    eligible=np.array([set(c.solids[k]['atoms'])<=set(axes) for k in c.phases])
    require(not ((expose>0.)&~eligible).any(),'Unavailable exposed element')
    allowed=eligible & ((expose>0.)|(grow>0.))
    cap=expose+grow
    active=np.zeros(len(cap),bool)
    signature=(allowed.tobytes(),(grow>0.).tobytes())
    if not hasattr(c,'amr_faces'):
        c.amr_faces={}
    hint=c.amr_faces.get(signature) if saved is None and warm else None
    if saved is None and hint is None and warm:
        # Hypothesize binding site limits on trace growing products first.
        # The stock is not changed. A negative driving force releases a
        # guessed face, and all final multipliers are checked below.
        hint=(grow>0.) & np.array([k not in (*FAST,'Rutile','Quartz') for k in c.phases])
    if hint is not None and ((job['liquid']+np.where(hint,-grow,expose)@c.stoich)[columns]>=minimum).all():
        active=hint.copy()
    if saved is not None:
        active[saved['active']]=True
        require(not (active&~allowed).any(),'Inactive AMR phase')
    seen=set()
    feasible=None
    budget=2*np.count_nonzero(allowed)+4
    for attempt in range(3*budget):
        key=active.tobytes()
        if feasible is None and (key in seen or attempt==budget):
            # Simultaneous face changes can undo one another. Restart
            # from the feasible lower inventory and follow the segment
            # to each relaxed minimum only as far as the first bound.
            # Both ends conserve the same bulk including the liquid.
            feasible=np.zeros_like(cap)
            active.fill(False)
            key=active.tobytes()
            seen.clear()
        require(key not in seen,'AMR active set cycle')
        seen.add(key)
        bulk=job['liquid']+np.where(active,-grow,expose)@c.stoich
        require((bulk[columns]>=minimum).all(),'Infeasible active AMR')
        names=tuple(k for j,k in enumerate(c.phases) if allowed[j] and not active[j])
        trace=bulk[columns].min()<limit
        node,base,audit,activity,ident=system(c,axes,names,trace)
        idx=np.array([c.phases.index(k) for k in audit.solids],int)
        q=dict(base,NodeHandle=job['index'],bIC=[float(bulk[c.keys.index(k)])*factor for k in audit.names[:-1]]+[0.])
        if saved is None:
            c.native_calls+=1
            x,_=node.solve(q)
        else:
            require(saved['identity']==ident,'Changed AMR engine')
            x=dict(q,**saved['changes'])
            node.load(x)
            require(node.dump()==x,'Changed AMR state')
        y=np.zeros_like(cap)
        y[active]=cap[active]
        if not hasattr(audit,'amr_map'):
            audit.amr_map=(np.array([[c.solids[k]['atoms'].get(h,0.) for h in audit.names]
                                    for k in c.phases]),
                           np.array([c.solids[k]['G_J_mol'] for k in c.phases])/(kin.GEMS_R*c.temperature))
        A,g=audit.amr_map
        for correction in range(2):
            y[idx]=np.asarray(x['xDC'][audit.n:])/factor
            over=y>cap*(1.+1.e-14)
            si=(A@x['uIC']-g)/np.log(10.)
            release=active & (si<=-AFFINITY)
            if over.any() or release.any():
                break
            try:
                checks=audit.check(q,x,factor)
                activity.check(dict(method='SIA' if x['NodeStatusCH']==6 else 'AIA',
                                    node=dict(payload=dict(identity=node.identity,dbr=x))))
                break
            except ValueError as exc:
                if (saved is not None or correction or not str(exc).startswith(
                        ('Activity or ionic strength','Dissolved activity '))):
                    raise
                # Re-use only this relaxed minimum at exactly the same
                # bulk. SIA can expose another binding mineral, so retest
                # both primal bounds and dual signs before accepting it.
                from .gem_nested import _retry_activity
                c.native_calls+=1
                x,_=_retry_activity(c.bindings[ident],node,audit,q,x,factor)
        if not (over.any() or release.any()):
            break
        require(saved is None,'Changed AMR complementarity')
        if feasible is not None:
            if over.any():
                ids=np.flatnonzero(over)
                fractions=(cap[ids]-feasible[ids])/(y[ids]-feasible[ids])
                j=np.argmin(fractions)
                frac=fractions[j]
                require(0.<=frac<=1.,'Invalid AMR blocking step')
                feasible=np.minimum(cap,feasible+frac*(y-feasible))
                active[ids[j]]=True
                feasible[active]=cap[active]
            else:
                feasible=np.minimum(y,cap)
                active[np.argmin(np.where(release,si,np.inf))]=False
        elif release.any():
            active[release]=False
        else:
            # Do not eliminate a combination that would consume the last
            # carrier of any element. The native bulk must remain feasible.
            remaining=bulk[columns].copy()
            added=False
            for i in sorted(np.flatnonzero(over),key=lambda i:(-y[i]/cap[i],i)):
                rest=remaining-cap[i]*c.stoich[i,columns]
                if (rest>=minimum).all():
                    remaining=rest
                    active[i]=True
                    added=True
            require(added,'AMR blocked all carriers')
    else:
        raise ValueError('AMR active set did not settle')
    gap=np.where(active,np.maximum(-si,0.),np.where(y==0,np.maximum(si,0.),abs(si)))
    checks[-1]=max(checks[-1],float(gap[allowed].max(initial=0.)))
    require(checks[-1]<AFFINITY,'AMR phase stability')
    record=dict(identity=ident,active=np.flatnonzero(active).tolist(),factor=factor,
                changes={k:v for k,v in x.items() if v!=q[k]})
    if saved is not None:
        require(record==saved,'Changed AMR record')
    delta=np.where(np.isclose(y,cap,rtol=1.e-14,atol=0.) & allowed,grow,y-expose)
    if 'Ilmenite' in c.phases:
        i,j=c.phases.index('Ilmenite'),c.phases.index('Rutile')
        require(abs(delta[i]+delta[j])<=1.e-12,'Inconsistent immobile titanium return')
        delta[j]=-delta[i]
    require((delta>=-expose).all() and (delta<=grow+1.e-14*(grow+expose)).all(),
            'Mineral change outside AMR')
    state=kin.State(x['pH'],x['xPA'][0]/factor,x['vPS'][0]/factor,x['IS'],
                    dict(zip(c.phases,np.where(eligible,si,-np.inf))),{},checks,record)
    native=(np.array(x['xDC'][:audit.n])@audit.A[:audit.n])/factor
    state.elements=job['liquid'].copy()
    for j,k in enumerate(audit.names[:-1]):
        state.elements[c.keys.index(k)]=native[j]
    error=state.elements-job['liquid']+delta@c.stoich
    require((abs(error)<=1.e-12+1.e-11*parent).all(),'Native AMR element balance')
    if saved is None:
        c.amr_faces[signature]=active.copy()
    return delta,state


def _endpoint(c,job,expose,grow,saved):
    factors=(1.,3.,.1,10.)
    if saved is not None:
        require(saved['factor'] in factors,'Invalid AMR normalization')
        return solve(c,job,expose,grow,saved,factor=saved['factor'])
    for n,factor in enumerate(factors):
        try:
            return solve(c,job,expose,grow,factor=factor,warm=n==0)
        except (ValueError,RuntimeError):
            if n+1==len(factors):
                raise


def _limit(job,delta,grow):
    """Restrict the offending growth sites and re-minimize, retaining dissolution credits."""
    gap,space=balance(job,delta)
    if (gap>=-EPS*space).all():
        return None
    time,hit=first_event(job,np.zeros_like(delta),delta)
    require(hit and hit[0]=='pore','No AMR capacity event')
    affected=job['mask'][hit[1]] & (delta>0.)
    require(affected.any(),'Empty AMR capacity event')
    grow[affected]=np.minimum(grow[affected],time*delta[affected])
    return [time,hit[1]]


def _interval(c,jobs,seconds,saved):
    require(seconds>0 and np.isfinite(seconds),'Invalid AMR duration')
    start=c.native_calls
    dose=sum(j['dose'] for j in jobs)
    weights=[j['dose']/dose for j in jobs]
    def mix(items):
        return sum(w*x for w,x in zip(weights,items))
    liquid=mix(j['liquid'] for j in jobs)
    proxy=dict(index=jobs[0]['index'],liquid=liquid)
    initial=c.speciate(liquid,saved['initial'] if saved else None)
    limits=[bounds(c,j,initial,seconds) for j in jobs]
    expose=mix(a for a,b in limits)
    events=[]
    for attempt in range(8):
        grow=mix(b for a,b in limits)
        if expose.any() or grow.any():
            witness=None
            if saved:
                witness=(saved['events'][attempt]['witness'] if attempt<len(saved['events'])
                         else saved['endpoint'])
                require(isinstance(witness,dict),'Missing AMR endpoint')
            delta,state=_endpoint(c,proxy,expose,grow,witness)
        else:
            delta,state=np.zeros_like(expose),initial
        # Only the accessible limits enter the joint reaction. Allocate
        # changes back to the same wet owners, including exact exhaustion.
        width=np.where(delta<0.,expose,grow)
        u=np.divide(abs(delta),width,out=np.zeros_like(width),where=width>0)
        require((u<=1.+1.e-13).all(),'Infeasible AMR allocation')
        change=[np.where(delta<0.,-a,b)*u for a,b in limits]
        if 'Ilmenite' in c.phases:
            i,j=c.phases.index('Ilmenite'),c.phases.index('Rutile')
            for d in change:
                d[j]=-d[i]
        require(np.allclose(mix(change),delta,rtol=1.e-13,atol=1.e-15),'AMR ownership mismatch')
        hits=[_limit(j,d,b) for j,d,(a,b) in zip(jobs,change,limits)]
        if not any(hits):
            break
        events.append(dict(hits=hits,witness=state.record))
    else:
        raise ValueError('AMR shared pore did not settle')
    record=dict(initial=initial.record,endpoint=state.record if state is not initial else None,
                events=events,native_calls=c.native_calls-start)
    if saved is not None:
        record['native_calls']=saved['native_calls']
        require(record==saved,'Changed AMR interval')
    return change,state,record


def contact(c,job,seconds,saved=None):
    common=('initial','endpoint','events','native_calls')
    witness={k:saved[k] for k in common} if saved else None
    (delta,),state,result=_interval(c,[job],seconds,witness)
    record=dict(result,delta=delta.tolist(),extent_basis='exact-disappearance/1',
                amr=VERSION,clock=[[seconds,0.]])
    if saved is not None:
        require(record==saved,'Changed AMR extent')
    return delta,state,record


def paired(c,mobile,film,rates,seconds,saved=None):
    """Fast exchange limit of the reaction split after conservative CT transport.

    Solvent masses define the two extensive outputs. The exchange corrects
    the post-reaction concentration difference with equal and opposite moles.
    Both domain records bind the complete pair and its native GEM witness.
    """
    from .gem_kinetic_contact import _identity
    require(min(rates)>0 and sum(rates)*seconds>=EXCHANGE_TIMES,'Slow AMR film')
    jobs=[mobile,film]
    change,state,joint=_interval(c,jobs,seconds,saved['joint'] if saved else None)
    x,y=[j['liquid']-d@c.stoich for j,d in zip(jobs,change)]
    a,b=mobile['dose'],film['dose']
    transfer=(y-x)*(a*b/(a+b))
    ids=[_identity(j,seconds) for j in jobs]
    key=fingerprint([ids,rates,joint])
    records=[dict(input=ids[i],delta=d.tolist(),extent_basis='exact-disappearance/1',
                  amr=VERSION,clock=[[seconds,0.]],trajectory_sha256=key,joint=joint,
                  transfer_mol=shift.tolist(),native_calls=joint['native_calls'] if i==0 else 0)
             for i,(d,shift) in enumerate(zip(change,(transfer,-transfer)))]
    return records,state

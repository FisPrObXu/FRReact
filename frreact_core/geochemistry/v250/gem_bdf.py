"""Partial-equilibrium integration of mineral reaction coordinates.

The implicit method follows Leal et al. (2015), DOI 10.1016/j.apgeochem.2014.09.020.
We use variable-order SciPy BDF, analytic or numerical Jacobians and restart
the history at a site or inventory event. The kinetic capacity projection
uses a min-function complementarity map as in Kräutle (2011), here applied
to admissible *rates*, not to chemical equilibrium of slow minerals.
"""
import math
import numpy as np

from .gem_contact_limits import admissible_rate, balance, first_event, EPS
from .gem_kinetics import _balance, _error, _state
from .gem_system import require


def _links(c):
    if hasattr(c,'links'):
        return c.links
    if 'Ilmenite' in c.phases:
        return ((c.phases.index('Ilmenite'),c.phases.index('Rutile')),)
    return ()


def _line_event(job,old,step,links=()):
    fraction,hit=first_event(job,old,step)
    new=old+fraction*step
    if hit is None:
        return new,1.,None
    if hit[0]=='mineral':
        # Evaluate the limiting coordinate from its root equation. The
        # product (remaining / speed) * speed can leave a phantom crystal
        # which immediately triggers another event below clock precision.
        j=hit[1]
        new[j]=-job['stock'][j]
        for src,sink in links:
            if j==src or j==sink:
                new[sink if j==src else src]=-new[j]
    # Round toward the feasible side of the root, preserving the reaction
    # direction (in particular ilmenite -> rutile) rather than clipping phases.
    for _ in range(12):
        gap,space=balance(job,new)
        if (gap>=-EPS*space).all() and ((job['stock']+new>=0.) |
                np.logical_not(job.get('material',True))).all():
            return new,fraction,hit
        fraction=math.nextafter(fraction,0.)
        new=old+fraction*step
    raise ValueError('Unresolved kinetic event bracket')


def _predict(differences,h):
    # Newton backward interpolation of the pre-step difference array. Used
    # only for an extra error check on the aqueous totals and solid stocks.
    value=differences[0].copy()
    coefficient=1.
    for j,d in enumerate(differences[1:],1):
        coefficient *= (h+j-1.)/j
        value+=coefficient*d
    return value


def _defect(solver,order,differences,h,spacing,quantity,velocity,expand):
    """Check the actual BDF equation independently of the Newton update.

    A previously stiff reaction can switch off while an old factorization
    still makes its Newton update small. A small update alone then says
    nothing about the source term on the new branch.
    """
    from scipy.integrate._ivp.bdf import change_D
    if h!=spacing:
        change_D(differences,order,h/spacing)
    alpha=solver.alpha[order]
    psi=differences[1:].T@solver.gamma[1:order+1]/alpha
    return quantity-expand(differences.sum(0)-psi)-h/alpha*velocity


def _one_way(c,job):
    if hasattr(c,'one_way'):
        return c.one_way
    spec=c.config['spec']
    return np.array([k!='Rutile' and (not job['grow'][j] or k not in spec['growth'])
                     for j,k in enumerate(c.phases)])


def _constrain(c,job,one_way,old,proposed):
    """Project the BDF proposal onto one-way kinetic coordinates.

    Multistep interpolation can overshoot a zero-rate plateau. Account for
    every correction in the local error *before* computing the new fluid
    or checking the capacity event. Never edit a returned chemical state.
    """
    empty=(job['stock']+old==0.) & job.get('material',True)
    invalid=(one_way & (proposed>old)) | (empty & (proposed<old))
    if not invalid.any():
        return proposed,0.
    feasible=np.where(invalid,old,proposed)
    for src,sink in _links(c):
        feasible[sink]=-feasible[src]
    return feasible,_error(c,job,old,feasible,proposed)


def advance(c,job,seconds,saved=None):
    spec=c.config['spec']
    if hasattr(c,'correctors'):
        c.correctors.clear()
    links=_links(c)
    stock=job['stock']
    one_way=_one_way(c,job)
    material=job.get('material',np.ones_like(stock,dtype=bool))
    delta=np.zeros_like(stock)
    state,rate=_state(c,job,delta,None if saved is None else saved['initial'])
    steps=[]
    record=dict(initial=state.record,steps=steps,integrator=spec['integrator'])
    now=0.
    if saved is not None:
        require(saved.get('integrator')==record['integrator'] and
                0<len(saved['steps'])<=spec['max_trials'],'Invalid BDF history')
        for row in saved['steps']:
            h=row['dt_s']
            require(0<h<=seconds-now and 0<=row['error']<=1. and
                    row['order'] in range(1,6),'Invalid implicit step')
            previous=delta
            delta=np.asarray(row['delta'],dtype=float)
            require(delta.shape==stock.shape and np.isfinite(delta).all(),
                    'Invalid implicit extent')
            require((delta[one_way]<=previous[one_way]).all(),'Reversed one-way reaction')
            for src,sink in links:
                require(delta[src]==-delta[sink],'Changed titanium pair')
            state,rate=_state(c,job,delta,row['endpoint'])
            require((delta==previous).all() or row['method']!='stationary',
                    'Changed stationary step')
            now=seconds if h==seconds-now else now+h
            steps.append(dict(row,endpoint=state.record))
        record['delta']=delta.tolist()
        require(now==seconds and record==saved,'Incomplete implicit replay')
        return _balance(c,job,delta,state,record)

    # Coordinates never include the immobile product of a replacement.
    # A molecular reaction changes all of its participating phases together.
    def active(i,k):
        if 'wetted' in spec:
            return job['wet'][i]>0 or (job['wall']>0 and job['grow'][i] and k in spec['growth'])
        return (spec['area_m2_kg'].get(k,0.)>0 and
                (stock[i]>0 or (job['grow'][i] and spec['seed_m2_kg_water'].get(k,0.)>0)))
    idx=c.idx if hasattr(c,'idx') else np.asarray([
        i for i,k in enumerate(c.phases) if k in job['allowed'] and
        k!='Rutile' and active(i,k)],dtype=int)
    # BDF's local error norm must see a disappearing phase and depletion
    # of an aqueous element even when the cumulative extent is large.
    # Integrate these *dependent* coordinates solely as error monitors.
    tracked=np.flatnonzero((c.stoich[idx]!=0).any(axis=0))
    def vector(x,derivative=False):
        solids=x if derivative else stock+x
        fluid=-(x@c.stoich)
        if not derivative:
            fluid+=job['liquid']
        return np.concatenate((x[idx],solids[idx],fluid[tracked]))

    def expand(y):
        out=np.zeros_like(stock)
        out[idx]=y[:len(idx)]
        for src,sink in links:
            out[sink]=-out[src]
        return out

    def accepted(new,state2,rate2,h,error,method,order,hit=None):
        nonlocal delta,now,state,rate
        require(0<h<=seconds-now and now+h>now and 0<=error<=1.,
                'Invalid adaptive kinetic time step')
        steps.append(dict(dt_s=h,error=float(error),method=method,order=int(order),delta=new.tolist(),
                          endpoint=state2.record,event=list(hit) if hit else None))
        now=seconds if h==seconds-now else now+h
        delta,state,rate=new,state2,rate2

    velocity=admissible_rate(job,delta,rate,links)
    if not velocity.any():
        accepted(delta,state,rate,seconds,0.,'stationary',1)
    else:
        # Cheap nonstiff test. A rejected explicit proposal cannot change the
        # starting condition for the stiff solve.
        prediction=seconds*velocity
        if (((stock+prediction>=0) | ~material).all() and
            (job['liquid']-prediction@c.stoich>=0).all() and
            first_event(job,delta,prediction)[1] is None):
            try:
                _,mid=_state(c,job,prediction,None)
                candidate=.5*(prediction+seconds*admissible_rate(job,prediction,mid,links))
                error=_error(c,job,delta,candidate,prediction)
                if error<=1. and first_event(job,delta,candidate)[1] is None:
                    final,rate2=_state(c,job,candidate,None)
                    accepted(candidate,final,rate2,seconds,error,'heun',2)
            except (ValueError,RuntimeError,ArithmeticError):
                pass

    solver=None
    step_limit=seconds
    attempts=0
    last_error=''
    def rhs(t,y):
        x=expand(y)
        # Newton and difference probes can temporarily leave the chemical
        # domain. Evaluate on the segment from the last accepted state.
        step=x-delta
        a=job['liquid']-delta@c.stoich
        b=step@c.stoich
        limit=1.
        losing=material & (step<0)
        if losing.any():
            limit=min(limit,float(np.min(-(stock[losing]+delta[losing])/step[losing])))
        depleted=b>0.
        if depleted.any():
            limit=min(limit,float(np.min(a[depleted]/b[depleted])))
        if limit<1.:
            x=delta+step*(max(0.,limit)*(1-1.e-10))
        if np.array_equal(x,delta):
            f=rate
        elif 'wetted' in spec:
            _,f=_state(c,job,x,None,trial=True,tangent=one_way & (rate<0.))
        else:
            _,f=_state(c,job,x,None,trial=True)
        # Integrate the open side to the first event. After an event impose
        # tangent fluxes until the subsequent dissolution reopens space.
        velocity=admissible_rate(job,delta,f,links)
        if limit<1. and hasattr(c,'paired_state'):
            # The linear transfer operator has a derivative even on an
            # elemental boundary where speciation probes must be damped.
            velocity=velocity.copy()
            velocity[~material]=c.exchange(expand(y))
        return vector(velocity,True)

    def jacobian(t,y):
        # Only independent reaction coordinates influence the aqueous
        # equilibrium. Additional monitor columns have exactly zero derivative.
        J=np.zeros((len(y),len(y)))
        if 'wetted' in spec and not getattr(c,'native_only',False):
            from .gem_rate_jacobian import reaction_jacobian
            try:
                basis=np.eye(len(stock))[:,idx]
                for src,sink in links:
                    basis[sink]=-basis[src]
                direct=reaction_jacobian(c,job,expand(y),basis)
                if np.isfinite(direct).all():
                    J[:,:len(idx)]=np.vstack((direct[idx],direct[idx],(-c.stoich.T@direct)[tracked]))
                    return J
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                pass
        base=rhs(t,y)
        for j,i in enumerate(idx):
            # The generalized derivative of a missing, inactive mineral on
            # the no-nucleation branch is zero. A positive probe would seed
            # a fictitious crystallite, creating a singular area derivative
            # and an unphysical negative step in a zero-stock coordinate.
            if material[i] and stock[i]+y[j]==0. and base[j]==0.:
                continue
            # A perturbation on a newly dissolving phase can introduce an
            # entirely new aqueous component. Keep the *probe* above the
            # native basis floor. Never adjust the actual aqueous inventory.
            step=max(1.e-12,math.sqrt(np.finfo(float).eps)*abs(y[j]))
            if base[j]<0. and y[j]+stock[i]>=step:
                step=-step
            probe=y.copy()
            probe[j]+=step
            right=rhs(t,probe)
            column=(right-base)/step
            # A probe can cross saturation and return zero on the other
            # branch. Use the derivative on the active side for those
            # reactions, including the response to a film-transfer probe.
            crossed=one_way[idx] & (base[:len(idx)]<0.) & (right[:len(idx)]==0.)
            if crossed.any() and (not material[i] or stock[i]+y[j]>=step):
                probe[j]=y[j]-step
                left=rhs(t,probe)
                rows=np.flatnonzero(crossed)
                column[rows]=(base[rows]-left[rows])/step
            J[:,j]=column
        inactive=material[idx] & ((stock[idx]+y[:len(idx)]==0.) | one_way[idx]) & (base[:len(idx)]==0.)
        J[np.flatnonzero(inactive)]=0.
        # Make all monitor rows consistent with the selected branches.
        for j in range(len(idx)):
            J[:,j]=vector(expand(J[:,j]),True)
        return J

    while now<seconds:
        attempts+=1
        if attempts>spec['max_trials']:
            raise ValueError(f'BDF step budget exceeded at {now:g}/{seconds:g} s: {last_error}')
        h0=min(seconds-now,step_limit)
        require(h0>0 and now+h0>now,'Implicit time step underflow '+last_error)
        try:
            if solver is None:
                velocity=admissible_rate(job,delta,rate,links)
                if not velocity.any():
                    accepted(delta,state,rate,seconds-now,0.,'stationary',1)
                    break
                from scipy.integrate import BDF
                require(len(idx)>0,'Missing kinetic degrees of freedom')
                y0=vector(delta)
                factor=math.sqrt(len(y0))
                # On a local retry the rejected step already gives a scale.
                # A new startup estimate from scratch can return to the
                # microsecond transient at every change of active branch.
                solver=BDF(rhs,now,y0,seconds,rtol=spec['rtol']/factor,
                           atol=spec['atol_mol_kg']/factor,max_step=h0,jac=jacobian,
                           first_step=h0 if h0<seconds-now else None)
                # SciPy allocates its difference table with empty() and
                # initializes only rows 0 and 1. Both its first history
                # update and our constraint projection can touch the unused
                # rows before the first order increase.
                solver.D[solver.order+1:].fill(0.)
            order=solver.order
            differences=solver.D[:order+1].copy()
            spacing=solver.h_abs
            message=solver.step()
            require(solver.status!='failed',str(message))
            step=solver.t-now
            proposed=expand(solver.y)
            predicted=expand(_predict(differences,step/spacing))
            # BDF already controls the scaled coordinate norm internally.
            # Independently monitor the same correction in elemental space.
            correction=solver.error_const[order]*(proposed-predicted)
            error=_error(c,job,delta,proposed,proposed-correction)
            unconstrained=proposed
            proposed,projection=_constrain(c,job,one_way,delta,proposed)
            error+=projection
            if error>1.:
                last_error=f'component error {error:g}'
                step_limit=step*max(.1,.75*error**(-1./(order+1)))
                solver=None
                continue
            new,part,hit=_line_event(job,delta,proposed-delta,links)
            if hit is None:
                new=proposed
            require(part>0.,'Zero-length capacity event')
            used=step*part
            end,rate2=_state(c,job,new,None,interior=True)
            if hit is not None and now+used==now:
                # Use the upper representable edge of the event bracket.
                # Bound the possible reaction during the missing fraction
                # on BOTH sides, including all solutes and exchange.
                tick=math.nextafter(now,seconds)-now
                for v in (rate,rate2):
                    error+=_error(c,job,delta,new,new+(tick-used)*v)
                require(error<=1.,'Unresolved event below clock precision')
                used=tick
            if hit is None and 'wetted' in spec:
                flow=admissible_rate(job,delta,rate2,links)
                residual=_defect(solver,order,differences,step,spacing,new,flow,expand)
                defect=_error(c,job,delta,new,new-residual)
                if defect>1.:
                    # A stiff source can change very rapidly over a tiny
                    # concentration error. Test the implied *state* error
                    # with a fresh Jacobian at this endpoint. An inactive
                    # reaction has zero derivative and gets no such discount.
                    size=len(idx)
                    Jend=jacobian(solver.t,vector(new))
                    system=np.eye(size)-(step/solver.alpha[order])*Jend[:size,:size]
                    adjustment=expand(np.linalg.solve(system,residual[idx]))
                    defect=_error(c,job,delta,new,new-adjustment)
                    solver.J=Jend
                    solver.LU=None
                if defect>1.:
                    last_error=f'implicit source residual {defect:g}'
                    step_limit=step*.5
                    solver=None
                    continue
                error=max(error,defect)
            changed=unconstrained[idx]!=proposed[idx]
            if hit is not None or (projection>0. and (rate2[idx][changed]!=0).any()):
                solver=None
            else:
                if projection>0.:
                    # An inactive one-way reaction has reached a plateau.
                    # Remove its extrapolated history without restarting
                    # the unaffected reactions and the stiff exchange.
                    solver.y=vector(new)
                    solver.D[0]=solver.y
                    for row in solver.D[1:solver.order+3]:
                        row[np.flatnonzero(changed)]=0.
                        row[:]=vector(expand(row),True)
                    solver.LU=None
                solver.max_step=seconds
            accepted(new,end,rate2,used,error,'bdf',order,hit)
            step_limit=min(step,seconds-now) if solver is None else seconds-now
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            last_error=str(exc)
            if solver is None:
                # The starting state or its Jacobian is invalid independently
                # of the requested endpoint. Repeating it cannot help.
                raise
            step_limit=min(h0,solver.h_abs if solver is not None else h0)*.25
            solver=None
    if 'interior' in state.record:
        # A corrected internal state may guide Newton. Only an independently
        # minimized terminal DBR is eligible for the dimensional return.
        native,_=_state(c,job,delta,None)
        errors=[float(np.max(np.abs(np.subtract(native.ph,state.ph))))]+[abs(si-native.saturation[k])
                for k,si in state.saturation.items() if np.isfinite(si)]
        if not all(e<.01 for e in errors):
            c.native_only=True
            try:
                return advance(c,job,seconds)
            finally:
                c.native_only=False
        state=native
        steps[-1]['endpoint']=state.record
    record['delta']=delta.tolist()
    return _balance(c,job,delta,state,record)

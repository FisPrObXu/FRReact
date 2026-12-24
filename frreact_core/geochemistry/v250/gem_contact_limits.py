"""Directional mineral volume constraints for kinetic CT reactions.

A positive extent grows a mineral. A negative extent releases only the
originally accessible fraction. Every quantity in a contact uses the same
solvent mass basis. No phase is removed from a computed chemical state.
"""
import numpy as np

from .gem_system import require

EPS = 96*np.finfo(float).eps


def balance(job, delta):
    loss = np.divide(np.maximum(-delta,0.), job['stock'], out=np.zeros_like(delta),
                     where=job['stock']>0)
    space = job['available'] + job['release'] @ loss
    return space - job['mask'] @ (np.maximum(delta,0.) * job['vm']), space


def slopes(job, delta, step):
    """Jacobian on the departing branch of each stock or site boundary."""
    positive = (delta>0) | ((delta==0) & (step>=0))
    release = np.divide(job['release'],job['stock'],out=np.zeros_like(job['release']),
                        where=job['stock']>0)
    return np.where(positive,job['mask']*job['vm'],release)


def first_event(job, delta, step):
    """First inventory/volume hit along a proposed change, in [0,1].

    A sign reversal of the net extent can change the area available for
    dissolution. Check every affine segment, even if both endpoints fit.
    """
    end=delta+step
    gap,space=balance(job,delta)
    material=job.get('material',True)
    require((gap>=-EPS*space).all() and ((job['stock']+delta>=0) | np.logical_not(material)).all(),
            'Invalid parent at volume event')
    hits=np.flatnonzero(material & (step<0) & (job['stock']+end<=0))
    cut,kind=1.,None
    if len(hits):
        t=-(job['stock'][hits]+delta[hits])/step[hits]
        j=int(np.argmin(t))
        cut,kind=min(float(t[j]),1.),('mineral',int(hits[j]))
    reverse=material & (((delta>0)&(end<0)) | ((delta<0)&(end>0)))
    knots=sorted(float(v) for v in -delta[reverse]/step[reverse] if 0<v<cut)
    left=0.
    for right in [*knots,cut]:
        if right<=left:
            continue
        trial=delta+right*step
        new_gap,new_space=balance(job,trial)
        # A tangent at a closed face is admissible. A small positive
        # space must never be discarded just because the rock is large.
        crossing=(new_gap < -EPS*new_space) | ((gap>EPS*space)&(new_gap<=0))
        if crossing.any():
            idx=np.flatnonzero(crossing)
            change=gap[idx]-new_gap[idx]
            distance=np.divide(np.maximum(gap[idx],0.),change,
                               out=np.zeros_like(change),where=change>0)
            j=int(np.argmin(distance))
            hold=left+(right-left)*float(distance[j])
            return min(right,hold),('pore',int(idx[j]))
        left,gap,space=right,new_gap,new_space
    return cut,kind


def project_rates(loads):
    """Solve the active capacity complementarity system by semismooth Newton.

    One column per *reaction*, including any stoichiometrically linked solids.
    Minimize sum_j w_j (1-u_j)^2/2 for 0<=u<=1, loads @ u <= 0.
    Weights are absolute volume fluxes. A negative column is a source of
    space and cannot be accelerated. min(price,slack)=0 is the NCP map.
    """
    A=np.asarray(loads,dtype=float)
    require(A.ndim==2 and np.isfinite(A).all(),'Invalid kinetic capacity rates')
    n,m=A.shape
    u=np.ones(m)
    price=np.zeros(n)
    if not n or (A@u<=0).all():
        return u,price
    w=np.max(abs(A),axis=0)
    B=np.divide(A,w,out=np.zeros_like(A),where=w>0)
    scale=abs(A).sum(axis=1)
    C=np.divide(A,scale[:,None],out=np.zeros_like(A),where=scale[:,None]>0)
    def evaluate(lam):
        raw=1.-lam@B
        keep=np.clip(raw,0.,1.)
        slack=-C@keep
        return np.minimum(lam,slack),slack,raw,keep
    for _ in range(32):
        residual,slack,raw,u=evaluate(price)
        if np.max(abs(residual))<=EPS:
            break
        free=(raw>0)&(raw<=1.)
        jac=C[:,free]@B[:,free].T
        inactive=price<slack
        jac[inactive]=np.eye(n)[inactive]
        direction=np.linalg.lstsq(jac,-residual,rcond=1.e-14)[0]
        norm=np.linalg.norm(residual)
        for backtrack in range(18):
            candidate=np.maximum(0.,price+direction*(.5**backtrack))
            if np.linalg.norm(evaluate(candidate)[0])<norm:
                price=candidate
                break
        else:
            # Degenerate corner: cross a kink by solving one dual coordinate.
            j=int(np.argmin(slack))
            if slack[j]>=0:
                j=int(np.argmax(residual))
            lo,hi=0.,max(1.,price[j])
            p=price.copy()
            for _ in range(64):
                p[j]=hi
                if evaluate(p)[1][j]>=0:
                    break
                hi*=2.
            for _ in range(60):
                p[j]=(lo+hi)*.5
                if evaluate(p)[1][j]<0:
                    lo=p[j]
                else:
                    hi=p[j]
            price[j]=hi
    residual,slack,raw,u=evaluate(price)
    require(np.max(abs(residual))<=EPS and (price>=0.).all(),
            'Kinetic pore complementarity did not converge')
    # An exact zero flux at a corner may round to a positive machine bit.
    # Recheck the actual inflow/consumption scale, not the unconstrained flux.
    u[u<EPS]=0.
    for _ in range(6):
        problem=A@u>EPS*(np.abs(A)@u)
        if not problem.any():
            break
        for j in np.flatnonzero(problem):
            growth=(A[j]>0)&(u>0)
            if growth.any():
                excess=A[j]@u
                if excess>0:
                    u[growth]=np.maximum(0.,u[growth]-excess/A[j,growth].sum())
    require((A@u<=EPS*(np.abs(A)@u)).all() and
            (np.abs(u-np.clip(raw,0.,1.))<=4*EPS).all(),
            'Infeasible kinetic pore rate')
    return u,price


def admissible_rate(job,delta,rate,links=()):
    """Constrain only active sites. Dissolution can immediately reopen a site."""
    gap,space=balance(job,delta)
    active=gap<=EPS*space
    if not active.any() or not (rate>0).any():
        return rate
    loads=slopes(job,delta,rate)[active]*rate
    for source,product in links:
        loads[:,source]+=loads[:,product]
        loads[:,product]=0.
    keep,_=project_rates(loads)
    for source,product in links:
        keep[product]=keep[source]
    return rate*keep

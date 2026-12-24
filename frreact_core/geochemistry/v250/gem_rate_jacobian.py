"""Implicit differentiation of aqueous equilibrium and local mineral rates.

Use the same transformed balance equations as the Helgeson corrector.
At absent elemental axes or a capacity event, leave the branch selection
to the numerical Jacobian. The kinetic integrator owns the error estimates.
"""
import math
import numpy as np

from . import gem_kinetics as kin,gem_rates as rates
from .gem_wetted import GROWTH
from .gem_contact_limits import balance, EPS

L=math.log(10.)


def potentials(model,db):
    """Differentiate the full IC, solvent, ionic strength and molality system."""
    y=model.last
    w=math.exp(y[-3])
    I,S=y[-2:]
    aw,g,gi,gs,ai,as_=model.coefficients(I,S)
    mu=model.base+model.M@y[:-3]
    mol=np.exp(mu[:-1]-model.lp-g)
    x=mol*w
    D=model.D
    mat=np.empty((len(y),len(y)))
    weighted=x[:,None]*D
    mat[:-3,:-3]=D.T@weighted
    mat[:-3,-3]=x@D+w*model.H
    mat[:-3,-2]=-gi@weighted
    mat[:-3,-1]=-gs*(x@D)
    mat[-3,:-3]=model.H
    mat[-3,-3:]=0.,-ai,-as_
    v=mol*model.z2*(.5/model.mw)
    mat[-2,:-3]=v@D
    mat[-2,-3:]=0.,-1.-v@gi,-gs*v.sum()
    mat[-1,:-3]=mol@D
    mat[-1,-3:]=0.,-mol@gi,-1.-gs*mol.sum()
    residual=np.zeros((len(y),db.shape[1]))
    residual[:-3]=model.T.T@db
    dy=np.linalg.solve(mat,residual)
    return model.T@dy[:-3]


def areas(c,job,s,stock,dn,dsi):
    a=job['wet'].copy()
    wall=job['wall']
    da=np.zeros_like(dn)
    if wall==0:
        return a,da
    started=job['stock']>0
    present=stock>0
    a*=np.divide(stock,job['stock'],out=np.zeros_like(a),where=started)**(2./3.)
    da[present]=(2./3.*a[present]/stock[present])[:,None]*dn[present]
    minerals=[j for j,k in enumerate(c.phases) if k in GROWTH and job['grow'][j]]
    if minerals:
        rule=c.config['spec']['wetted']
        pool=wall*rule['site_fraction']/len(minerals)
        bulk=stock@job['vm']+job['available'][0]
        dbulk=job['vm']@dn
        for j in minerals:
            if not started[j] and present[j] and bulk>0:
                footprint=wall*(stock[j]*job['vm'][j]/bulk)**(2./3.)
                a[j]+=footprint
                da[j]+=(2./3.)*footprint*(dn[j]/stock[j]-dbulk/bulk)
            excess=s.saturation[c.phases[j]]-rule['nucleation_si']
            if excess>0:
                a[j]+=pool*(-math.expm1(-L*excess))
                da[j]+=pool*L*math.exp(-L*excess)*dsi[j]
    if a.sum()>wall:
        total=a.sum()
        scale=wall/total
        da=scale*(da-a[:,None]*(da.sum(0)/total))
        a*=scale
    return a,da


def local(c,job,x,dn,db,cache):
    """One mobile or film block. Slopes use the current permitted side."""
    saved=c.correctors
    c.correctors=cache
    try:
        s,_=kin._state(c,job,x,None,trial=True)
    finally:
        c.correctors=saved
    model=cache.get(s.record['identity'])
    if model is None:
        raise ValueError('No derivative on this basis')
    audit=model.audit
    active=[c.keys.index(k) for k in audit.names[:-1]]
    missing=set(range(len(c.keys)))-set(active)
    if missing and db[list(missing)].any():
        raise ValueError('Elemental support changes in this step')
    dc=np.zeros((len(active)+1,db.shape[1]))
    dc[:-1]=db[active]
    du=potentials(model,dc)
    keys,A,_=audit.solid_map
    dsi=np.zeros_like(dn)
    dsi[[c.phases.index(k) for k in keys]]=A@du/L
    dph=-(audit.A[audit.labels.index('H+')]@du)/L
    spec=c.config['spec']
    area,da=areas(c,job,s,job['stock']+x,dn,dsi)
    result=np.zeros_like(dn)
    for i,k in enumerate(c.phases):
        if k not in job['allowed'] or k=='Rutile' or not area[i]:
            continue
        si=s.saturation[k]
        growth=spec['growth'].get(k) if job['grow'][i] else None
        if not si or (si>0 and not growth):
            continue
        def flux(ph):
            return rates.flux(k,c.temperature,ph,si,s.activity,growth=growth,
                              theta=spec['theta'],eta=spec['eta'],extrapolate=spec['extrapolate'],
                              calibration=spec.get('calibration'))
        q=flux(s.ph)
        if q==0.:
            continue
        row=rates.PHASES[k]
        omega=L/row.get('formula_units',1)
        if si>0. and growth in ('bounded-neutral','silica'):
            slope=omega/math.expm1(omega*si) if omega*si<700. else 0.
            dq=q*slope*dsi[i]
            if growth=='silica':
                dq+=q*(audit.A[audit.labels.index('SiO2(aq)')]@du)
        else:
            law=spec['calibration']['kaolinite'] if si>0 and growth=='thermochimie' else spec
            scale=omega*law['theta']/row.get('sigma',1.)
            slope=law['eta']*scale/(-math.expm1(-scale*si)) if scale*si>-700. else 0.
            dq=q*slope*dsi[i]
            if si<0 and any(t[2] for t in row['terms']):
                # Scalar rate-coefficient derivative, no chemistry solve.
                dq+=((flux(s.ph+1.e-6)-flux(s.ph-1.e-6))/2.e-6)*dph
            if row.get('law')=='oxidation':
                raise ValueError('Use numerical oxidant derivatives')
        result[i]=-area[i]*dq-q*da[i]
        if k=='Ilmenite':
            result[c.phases.index('Rutile')]=-result[i]
    return result


def reaction_jacobian(c,job,x,basis):
    gap,space=balance(job,x)
    if ((gap<=EPS*space)&job['mask'].any(1)).any():
        raise ValueError('Constrained kinetic derivative')
    db=-c.stoich.T@basis
    if not hasattr(c,'paired_state'):
        return local(c,job,x,basis,db,c.correctors)
    n=c.n
    m,f,e=x.reshape(3,n)
    shift=(e@c.c.stoich)*c.f['dose']
    dm,df,de=basis.reshape(3,n,-1)
    blocks=[]
    for i,(part,delta,dn,b,d) in enumerate(zip((c.m,c.f),(m,f),(dm,df),np.split(db,2),(-shift,shift))):
        current=dict(part,liquid=part['liquid']+d/part['dose'])
        blocks.append(local(c.c,current,delta,dn,b,c.cache[i]))
    return np.vstack((*blocks,c.kf*(df-de)-c.km*(dm/c.ratio+de)))

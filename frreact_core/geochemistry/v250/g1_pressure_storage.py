"""Mass-conserving connected pressure correction with a retained gas capacity."""
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from .storage_redistribution import Relaxation, advect_mass


def pressure_exchange(liquid, pore, gas, water, solute, pressure, beta_liquid, edges, *,
                      interval, bath_pressure, bath_moles_per_kg, lower_pa, upper_pa, ordered=False):
    """Linearize compressible storage about the native post-reaction trial.

    Local gas volume and dissolved speciation come from the native trial.
    Gas stays in its own cell. The intermediate pressure solve uses the
    isothermal ideal-gas derivative at the native gas volume as a sensitivity.
    A subsequent native closure must verify the resulting pressure and volumes.
    """
    start=perf_counter()
    v, pore, gas, water, p, beta = map(lambda q:np.asarray(q,float),
                                     (liquid,pore,gas,water,pressure,beta_liquid))
    a,b,conductance,boundary,t_boundary=edges
    n=len(water)
    if (not np.isfinite([interval,bath_pressure,lower_pa,upper_pa]).all() or interval<=0.
            or not np.all(np.isfinite(v+pore+gas+water+p+beta)&(v>0.)&(pore>gas)&(gas>=0.)
                          &(water>0.)&(p>=lower_pa)&(p<=upper_pa)&(beta>0.))):
        raise ValueError('Invalid native G1 pressure anchor or inferred fluid capacity')
    rho=water/v
    balance_mass=rho*(pore-gas)
    capacity=beta*balance_mass+rho*gas/p
    face_coeff=interval*conductance*np.sqrt(rho[a]*rho[b])
    bath_coeff=interval*t_boundary*rho[boundary]
    scale=1e6
    p_departure=(p-bath_pressure)/scale
    f=face_coeff*scale
    t=bath_coeff*scale
    c=capacity*scale
    d=np.bincount(np.r_[a,b,boundary],weights=np.r_[f,f,t],minlength=n)
    lap=coo_matrix((np.r_[d,-f,-f],(np.r_[np.arange(n),a,b],np.r_[np.arange(n),b,a])),
                   shape=(n,n)).tocsr()
    rhs=(water-balance_mass)+c*p_departure
    # At a sealed outer boundary the pressure equation's nearly constant
    # mode is anchored by total solvent storage, not by a reference port.
    center=float(rhs.sum()/c.sum()) if not len(boundary) else 0.
    matrix=(lap+diags(c)).tocsc()
    started=perf_counter()
    timing=dict(assembly_s=started-start)
    if ordered:
        centered=spsolve(matrix,rhs-c*center,permc_spec='MMD_AT_PLUS_A',use_umfpack=False)
    else:
        centered=spsolve(matrix,rhs-c*center)
    timing['pressure_s']=perf_counter()-started
    departure=centered+center
    final_pressure=bath_pressure+scale*departure
    if not np.all(np.isfinite(final_pressure)&(final_pressure>=lower_pa)&(final_pressure<=upper_pa)):
        raise ValueError('Connected G1 pressure lies outside the tested liquid EOS range')
    flux=f*(centered[a]-centered[b])
    port_out=t*departure[boundary]
    div=(np.bincount(a,weights=flux,minlength=n)-np.bincount(b,weights=flux,minlength=n)+
         np.bincount(boundary,weights=port_out,minlength=n))
    end_water=water-div
    if np.any(end_water<=0.):
        raise ValueError('G1 pressure correction exhausted liquid solvent')
    residual=balance_mass+c*(departure-p_departure)-end_water
    if np.max(abs(residual)/water)>2e-9:
        raise ValueError('G1 pressure correction failed the linear storage equation')
    endmember=np.broadcast_to(np.asarray(bath_moles_per_kg,float),(len(boundary),solute.shape[1]))
    started=perf_counter()
    # Use the reduced pressure that generated flux. Adding bath pressure can
    # round neighboring pressures to the same value even when their flux is nonzero.
    end_stock,boundary_stock=advect_mass(solute,water,end_water,a,b,flux,boundary,port_out,endmember,
                                       reduced_pressure=centered if ordered else None)
    timing['solute_s']=perf_counter()-started
    return Relaxation(final_pressure,end_water,end_stock,flux,port_out,boundary_stock,
                      float(np.max(abs(residual))),1,timing)

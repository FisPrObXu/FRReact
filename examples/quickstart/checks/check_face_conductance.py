"""Check the production mapping from synthetic voxel labels to face flow.

The two analytical networks each use eight coarse cells. No observation,
database, native chemistry runtime, stored result or MPI launcher is needed.
"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'frreact_core'))

from geochemistry.v250 import class_material as material
from geochemistry.v250.class_hydraulics import build_grid, ClassFlow

FACTOR = 5
SPACING = 1.16e-4  # native cube edge, m
MU = 0.17144699559377  # Pa s
K1, K2 = 1.e-15, 3.e-15
DROP = 2.  # Pa
PHI = .2
FRACTION = .25
SHAPE = (2, 2, 2)
IDS = np.array([2, 7])
RTOL = 1.e-14


def close(actual, expected):
    # The quantities span many orders of magnitude. A default absolute
    # tolerance would accept a closed face for every flow in this example.
    np.testing.assert_allclose(actual,expected,rtol=RTOL,atol=0.,equal_nan=False)


def geometry(mode):
    z,y,x=np.indices(tuple(n*FACTOR for n in SHAPE))
    if mode=='series':
        first=x<FACTOR
    elif mode=='parallel':
        first=(z%FACTOR)*FACTOR+(y%FACTOR)<12
    else:
        raise ValueError(mode)
    return np.where(first,IDS[0],IDS[1]).astype(np.uint8)


def analytical(mode,k2):
    # Per transverse coarse column. Use native face area and path length,
    # independently of the dimensions computed by ClassFlow.
    area=SPACING**2
    d=5*SPACING
    if mode=='series':
        resistance=MU*d/(25*area)
        internal=2/(resistance/K1+resistance/k2)
        inlet=2*K1/resistance
        outlet=2*k2/resistance
    else:
        internal=(12*K1+13*k2)*area/(MU*d)
        inlet=outlet=2*internal
    q=DROP/(1/inlet+1/internal+1/outlet)
    pressures=np.broadcast_to([DROP-q/inlet,q/outlet],SHAPE)
    return internal,inlet,outlet,q,pressures


def setup(mode):
    labels=geometry(mode)
    cells=build_grid(labels,IDS,FACTOR,'x')
    rows={}
    for code,k in zip(IDS,(K1,K2),strict=True):
        rows[str(code)]=dict(phi=PHI,K_m2=k,solid_volume_fractions={'Matrix':1.},
            material=dict(name='Class '+str(code),accessible=True,initial_state='retained_rock',
                          removed_fraction=0.,permeability_exponent=2.,reactive_phases=['Fill'],
                          volume_phases=['Fill','Matrix']))
    config=dict(classes=rows,chemistry=dict(equilibrium_phases=['Fill']),
                class_model=dict(schema=material.SCHEMA,hydraulics='evolving',chemistry='reactive',
                                 precipitation={'Fill':{'7':dict(priority=0,weight=1.)}}))
    basis={'Matrix':50.,'Fill':25.}  # synthetic cm3/mol
    material.validate(config,basis)
    volumes=material.contact_volumes(labels,rows,IDS,FACTOR,SPACING**3)
    bulk=np.full(SHAPE,(FACTOR*SPACING)**3)
    close(volumes.sum(axis=0),bulk)
    _,_,_,q,pressure=analytical(mode,K2)
    cells.update(class_ids=IDS,by_class_m3=volumes,class_contact_m3=volumes,bulk_m3=bulk,water_m3=bulk*PHI,
                 stock_mol=np.column_stack([(1-PHI)*bulk.ravel()/50.e-6,np.zeros(bulk.size)]),
                 reference_pressure_Pa=pressure,qx=np.full((2,2,1),q),qy=np.zeros((2,1,2)),qz=np.zeros((1,2,2)))
    state=material.MaterialState.create(cells,config,basis)
    grid=dict(factor=FACTOR,native_coordinates=dict(spacing=[SPACING]*3),hydraulic=dict(flow_run='analytic'))
    flow=ClassFlow(cells,grid,state,dict(axis='x',delta_p_Pa=DROP,rtol=1.e-12,viscosity_Pa_s=MU))
    return state,flow


def evaluate(mode,state,flow,fraction):
    expected,inlet,outlet,q,pressure=analytical(mode,K2*(1-fraction)**2)
    g,ends=flow.conductance(state.permeability())
    close(g[2],expected)
    close(ends[0],inlet)
    close(ends[1],outlet)
    _,qin,qout,info,fields,_=flow.update(state.pore().sum(axis=1),fixed=False)
    close(fields['qx'],q)
    close(qin,4*q)
    close(qout,4*q)
    close(fields['coarse_pressure_Pa'],pressure)
    close(info['effective_K_m2'],q*MU*10*SPACING/(25*SPACING**2*DROP))
    if fraction and info['source_kind']=='native reference at unchanged permeability':
        raise ValueError('Missing pressure feedback')
    return dict(filled_fraction_in_class_7=fraction,expected_face_m3_s_Pa=expected,
                measured_face_m3_s_Pa=float(g[2][0]),max_relative_error=float(np.max(abs(g[2]-expected))/expected),
                inlet_m3_s=float(qin),outlet_m3_s=float(qout),K_m2=float(info['effective_K_m2']),
                pressures_Pa=fields['coarse_pressure_Pa'][0,0].tolist(),
                class_pore_m3=state.pore().sum(axis=0).tolist(),
                fill_mol=float(state.active_stock()[:,1].sum()))


def exercise(mode):
    state,flow=setup(mode)
    before=evaluate(mode,state,flow,0.)
    parent=state.stock.copy()
    trial=state.active_stock()
    trial[:,1]=state.initial_pore[:,1]/25.e-6
    # Exceed the allowed class volume while neighbouring pore space is present.
    try:
        state.apply(trial*1.25)
    except ValueError:
        np.testing.assert_array_equal(state.stock,parent)
    else:
        raise ValueError('Overfilled class accepted')
    requested=trial*FRACTION
    state.apply(requested)
    close(state.active_stock(),requested)
    close(state.pore(),state.initial_pore*[1.,1.-FRACTION])
    after=evaluate(mode,state,flow,FRACTION)
    # Reverse the imposed transfer through the same finite-stock API.
    state.apply(np.zeros_like(trial))
    np.testing.assert_array_equal(state.stock,parent)
    restored=evaluate(mode,state,flow,0.)
    if restored!=before:
        raise ValueError('Reversing the prescribed stock did not restore the original solution')
    return dict(before=before,after=after,overfill_rejected=True,rollback_unchanged=True,reverse_verified=True)


def verify():
    # Regression for the former false positive, even under python -O.
    for wrong in (0.,analytical('series',K2)[0]/25):
        try:
            close(wrong,analytical('series',K2)[0])
        except AssertionError:
            continue
        raise ValueError('A zero or incorrectly scaled face passed the analytic check')
    return dict(native_edge_m=SPACING,factor=FACTOR,coarse_shape_zyx=SHAPE,k_m2=[K1,K2],mu_Pa_s=MU,
                drop_Pa=DROP,phi=PHI,rtol=RTOL,atol=0.,series=exercise('series'),parallel=exercise('parallel'))


if __name__=='__main__':
    print(json.dumps(verify(),indent=2,allow_nan=False))

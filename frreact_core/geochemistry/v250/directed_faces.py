"""Keep both directed fine-scale fluxes through each shared coarse face."""
from types import SimpleNamespace

import numpy as np

from .history import _flux_graph

FACE_FIELDS = ('qz','qy','qx')
OPTION = 'shared_face_transport'
DIRECTED = 'directed'
NET = 'net'



def project(native, shape, factor):
    """Return the net conservative face field and both oriented magnitudes."""
    net,forward,backward=[],[],[]
    for axis,key in enumerate(FACE_FIELDS):
        q=native[key]
        expected=tuple(n*factor-(axis==d) for d,n in enumerate(shape))
        if q.shape!=expected or not np.isfinite(q).all():
            raise ValueError(f'Incompatible native {key} face array')
        cuts=np.arange(factor-1,q.shape[axis],factor)
        faces=np.take(q,cuts,axis=axis)
        blocks=[(n-1,1) if d==axis else (n,factor) for d,n in enumerate(shape)]
        shaped=faces.reshape(tuple(x for pair in blocks for x in pair))
        axes=(1,3,5)
        pos=np.sum(np.maximum(shaped,0.),axis=axes,dtype=np.float64)
        neg=np.sum(np.maximum(-shaped,0.),axis=axes,dtype=np.float64)
        signed=np.sum(shaped,axis=axes,dtype=np.float64)
        error=np.abs(pos-neg-signed)
        if np.any(error>2e-13*(pos+neg)+1e-27):
            raise ValueError(f'Face direction aggregation did not reproduce the net {key}')
        net.append(signed)
        forward.append(pos)
        backward.append(neg)
    return net,forward,backward


def separate_fields(fields):
    """Serialize the transported magnitudes independently of the net water field."""
    _,forward,backward=fields
    return {key+suffix:rates for suffix,bank in (('_forward',forward),('_backward',backward))
            for key,rates in zip(FACE_FIELDS,bank,strict=True)}


def read_grid(source, description):
    """Verify and read the selected operator on the frozen shared chemical grid."""
    method=description.get(OPTION,NET)
    if method==NET:
        return None
    if method!=DIRECTED:
        raise ValueError('Unknown common-grid shared-face transport method')
    net,forward,backward=[],[],[]
    shape=source['water_m3'].shape
    for axis,key in enumerate(FACE_FIELDS):
        names=(key,key+'_forward',key+'_backward')
        if not all(name in source for name in names):
            raise ValueError(f'Directed shared grid lacks one or both {key} streams')
        q,p,n=(np.asarray(source[name]) for name in names)
        expected=tuple(width-(i==axis) for i,width in enumerate(shape))
        if (any(bank.shape!=expected or not np.isfinite(bank).all() for bank in (q,p,n))
                or np.any(p<0) or np.any(n<0)
                or np.any(np.abs(p-n-q)>2e-13*(p+n)+1e-27)):
            raise ValueError(f'Directed shared grid cannot reconcile the archived {key} rates')
        net.append(q)
        forward.append(p)
        backward.append(n)
    return net,forward,backward


def scale_fields(fields, factor):
    return tuple([q*factor for q in bank] for bank in fields)


def _adjacent(axis):
    return (tuple(slice(None,-1) if axis==d else slice(None) for d in range(3)),
            tuple(slice(1,None) if axis==d else slice(None) for d in range(3)))


def as_graph(water, fields, *, axis="x", boundary_outward_m3_s=None):
    net,forward,backward=fields
    graph,qin,qout,divergence=_flux_graph(water,net,axis=axis)
    if boundary_outward_m3_s is not None:
        prescribed = np.asarray(boundary_outward_m3_s,dtype=float)
        implied = graph.boundary_outward_q_m3_s
        if prescribed.shape != implied.shape or not np.isfinite(prescribed).all():
            raise ValueError('Prescribed exterior port flow has a different boundary grid')
        divergence += float(np.abs(prescribed-implied).sum())
        qin = float(-prescribed[prescribed<0.].sum())
        qout = float(prescribed[prescribed>0.].sum())
        if qin <= 0. or max(abs(qin-qout),divergence)>1e-5*qin:
            raise ValueError('Prescribed exterior ports do not close the Darcy field')
        graph.boundary_outward_q_m3_s = prescribed
    cells=np.arange(water.size).reshape(water.shape)
    tails,heads,rates=[],[],[]
    for axis,(positive,negative) in enumerate(zip(forward,backward,strict=True)):
        a,b=_adjacent(axis)
        for tail,head,q in ((cells[a],cells[b],positive),(cells[b],cells[a],negative)):
            active=q>0
            tails.append(tail[active])
            heads.append(head[active])
            rates.append(q[active])
    graph.internal_from=np.concatenate(tails)
    graph.internal_to=np.concatenate(heads)
    graph.internal_q_m3_s=np.concatenate(rates)
    return graph,qin,qout,divergence


def no_advection(water):
    empty=np.empty(0,dtype=int)
    return SimpleNamespace(water_m3=water.ravel(),internal_from=empty,internal_to=empty,
        internal_q_m3_s=np.empty(0),boundary_cell=empty,boundary_face=np.empty(0,dtype='U2'),
        boundary_outward_q_m3_s=np.empty(0),diffusion_endpoints=np.empty((0,2),int),
        diffusion_m3_s=np.empty(0))


def add_symmetric_exchange(graph, water, bulk, spacing_m, diffusion_m2_s, dispersivity_m, fields=None):
    """Optional coarse mixing closure using harmonic water-filled face area.

    Hydrodynamic dispersion uses the gross face flow so opposing streams
    both contribute locally. A sealed event supplies no advective term.
    """
    if water.shape!=bulk.shape or len(spacing_m)!=3 or np.any(water<=0) or np.any(bulk<water):
        raise ValueError('Invalid geometry or water content for coarse exchange')
    cells=np.arange(water.size).reshape(water.shape)
    phi=water/bulk
    dz,dy,dx=np.asarray(spacing_m,float)
    if not all(np.isfinite(x) and x>0 for x in (dz,dy,dx)):
        raise ValueError("Coarse spacing must be positive and finite")
    axes=(dz,dy,dx)
    endpoints,rates=[],[]
    for axis,length in enumerate(axes):
        a,b=_adjacent(axis)
        contact=2*phi[a]*phi[b]/(phi[a]+phi[b])
        rate=diffusion_m2_s*contact*(dz*dy*dx)/length**2
        if fields is not None and dispersivity_m:
            rate+=dispersivity_m*(fields[1][axis]+fields[2][axis])/length
        active=rate>0
        rates.append(rate[active])
        endpoints.append(np.column_stack((cells[a][active],cells[b][active])))
    graph.diffusion_endpoints=np.concatenate(endpoints)
    graph.diffusion_m3_s=np.concatenate(rates)
    return graph


def diagnostics(fields):
    net,forward,backward=fields
    result={}
    for axis,key in enumerate(FACE_FIELDS):
        p,n=forward[axis],backward[axis]
        result[key]=dict(bidirectional_faces=int(np.sum((p>0)&(n>0))),
                         face_count=int(p.size),gross_m3_s=float((p+n).sum()),
                         net_l1_m3_s=float(np.abs(net[axis]).sum()),
                         paired_counterflow_m3_s=float(np.minimum(p,n).sum()))
    return result

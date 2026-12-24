"""Conservative two-to-one reconstruction of coarse advective face flows."""

import numpy as np

from .directed_faces import FACE_FIELDS, as_graph, project


def _face_blocks(values):
    planes, a, b = values.shape
    return values.reshape(planes,a//2,2,b//2,2).transpose(0,1,3,2,4).reshape(planes,a//2,b//2,4)


def _face_planes(blocks):
    planes,a,b,_ = blocks.shape
    return blocks.reshape(planes,a,b,2,2).transpose(0,1,3,2,4).reshape(planes,2*a,2*b)


def _cell_blocks(values):
    a,b,c = (n//2 for n in values.shape)
    return values.reshape(a,2,b,2,c,2).transpose(0,2,4,1,3,5).reshape(a,b,c,8)


def _distribute(target, conductance, preferred):
    """Give each coarse stream to supported subfaces and preserve its sign."""
    weights = np.where(conductance>0.,preferred,0.)
    weights = np.where(weights.sum(axis=-1,keepdims=True)>0.,weights,conductance)
    total = weights.sum(axis=-1)
    if np.any((target!=0.) & (total<=0.)):
        raise ValueError('A coarse face with flow has no positive-conductance child face')
    shares = np.divide(weights,total[...,None],out=np.zeros_like(weights),where=total[...,None]>0.)
    return target[...,None]*shares


def lift(coarse, reference, conductance, boundary_conductance, *, axis='x'):
    """Keep coarse transport and balance the eight children along allowed contacts.

    Inputs are three net/forward/backward banks ordered Z, Y, X. Reference
    rates are the local fine-flow prior, and every correction uses positive
    class conductance. Each parent solves a weighted Neumann correction.
    """
    shape = tuple(n*2 for n in (coarse[0][0].shape[0]+1,*coarse[0][0].shape[1:]))
    coarse_shape = tuple(n//2 for n in shape)
    drive = 'zyx'.index(axis)
    parent_graph, parent_in, parent_out, _ = as_graph(np.ones(coarse_shape),coarse,axis=axis)
    child_ids = np.arange(8).reshape(2,2,2)
    incidence = np.zeros((8,12))
    directions, internal_g, internal_net = [], [], []
    divergence = np.zeros(shape)
    for i,(gn,fwd,bwd) in enumerate(zip(conductance,reference[1],reference[2],strict=True)):
        wanted_shape = tuple(n-(j==i) for j,n in enumerate(shape))
        if fwd.shape != wanted_shape or bwd.shape!=wanted_shape:
            raise ValueError('Reference face directions differ from the nested geometry')
        g = np.asarray(gn,dtype=float).reshape(wanted_shape)
        if np.any(~np.isfinite(g) | (g<0.)):
            raise ValueError('Nested redistribution needs finite nonnegative conductances')
        weights = np.moveaxis(g,i,0)
        streams = [np.moveaxis(value,i,0) for value in (fwd,bwd)]
        lifted = []
        for source, target in zip(streams,(coarse[1][i],coarse[2][i]),strict=True):
            fine = np.zeros_like(source)
            fine[1::2] = _face_planes(_distribute(np.moveaxis(target,i,0),_face_blocks(weights[1::2]),
                                                 _face_blocks(source[1::2])))
            lifted.append(fine)
        cut_net = np.moveaxis(lifted[0]-lifted[1],0,i)
        left = tuple(slice(None,-1) if i==d else slice(None) for d in range(3))
        right = tuple(slice(1,None) if i==d else slice(None) for d in range(3))
        divergence[left] += cut_net
        divergence[right] -= cut_net
        directions.append((lifted,streams))
        inside = weights[::2]
        internal_g.append(np.moveaxis(_face_blocks(inside),0,i))
        prior = np.where(inside>0.,streams[0][::2]-streams[1][::2],0.)
        internal_net.append(np.moveaxis(_face_blocks(prior),0,i))
        ids = np.arange(4*i,4*i+4)
        incidence[np.take(child_ids,0,axis=i).ravel(),ids] = 1.
        incidence[np.take(child_ids,1,axis=i).ravel(),ids] = -1.

    boundary = []
    surface = tuple(n for i,n in enumerate(shape) if i!=drive)
    macro_surface = tuple(n//2 for n in surface)
    for side, rates, support in zip((0,-1),np.split(parent_graph.boundary_outward_q_m3_s,2),
                                     boundary_conductance,strict=True):
        g = _face_blocks(np.asarray(support,dtype=float).reshape(1,*surface))
        if np.any(~np.isfinite(g) | (g<0.)):
            raise ValueError('Nested redistribution needs finite nonnegative boundary conductance')
        allocated = _face_planes(_distribute(rates.reshape(1,*macro_surface),g,g))[0]
        boundary.append(allocated.ravel())
        np.moveaxis(divergence,drive,0)[side] += allocated

    weights = np.concatenate(internal_g,axis=-1).reshape(-1,12)
    old_rates = np.concatenate(internal_net,axis=-1).reshape(-1,12)
    source = _cell_blocks(divergence).reshape(-1,8)
    imbalance = source+old_rates@incidence.T
    scale = weights.max(axis=-1,keepdims=True)
    relative = np.divide(weights,scale,out=np.zeros_like(weights),where=scale>0.)
    operator = (incidence[None,:,:]*relative[:,None,:])@incidence.T
    eigenvalues, vectors = np.linalg.eigh(operator)
    active = eigenvalues > 64.*np.finfo(float).eps*eigenvalues[:,-1,None]
    def solve(residual):
        components = np.einsum('nci,nc->ni',vectors,residual)
        projected = np.divide(components,eigenvalues,out=np.zeros_like(components),where=active)
        return -relative*(np.einsum('nci,ni->nc',vectors,projected)@incidence)

    correction = solve(imbalance)
    correction += solve(imbalance+correction@incidence.T)
    residue = imbalance+correction@incidence.T
    unresolved_parent = imbalance.sum(axis=1)
    # A residual present in the accepted coarse flow cannot be eliminated while
    # keeping every measured coarse port and internal face fixed.
    tolerance = np.abs(unresolved_parent)+2e-10*np.max(np.abs(imbalance),axis=1)+1e-26
    failure = np.max(np.abs(residue),axis=1)>tolerance
    if np.any(failure):
        cell = int(np.argmax(np.where(failure,np.max(np.abs(residue),axis=1),0.)))
        raise ValueError(f'{int(failure.sum())} coarse blocks cannot balance the imposed streams. '
                         f'Worst block {np.unravel_index(cell,coarse_shape)} has '
                         f'{np.max(np.abs(residue[cell])):.3g} m³/s residual, '
                         f'{int(active[cell].sum())} resolved modes, '
                         f'{int(np.count_nonzero(weights[cell]))} conducting edges, '
                         f'{np.max(np.abs(imbalance[cell])):.3g} m³/s initial imbalance')

    net,forward,backward = [],[],[]
    corrections = correction.reshape(*coarse_shape,12)
    for i,((positive,negative),(ref_p,ref_n)) in enumerate(directions):
        delta = _face_planes(np.moveaxis(corrections[...,4*i:4*i+4],i,0))
        inside = np.moveaxis(np.asarray(conductance[i]).reshape(reference[0][i].shape),i,0)[::2]>0.
        positive[::2] = np.where(inside,ref_p[::2],0.)+np.maximum(delta,0.)
        negative[::2] = np.where(inside,ref_n[::2],0.)+np.maximum(-delta,0.)
        forward.append(np.moveaxis(positive,0,i))
        backward.append(np.moveaxis(negative,0,i))
        net.append(forward[-1]-backward[-1])
    fields = (net,forward,backward)
    # Project positive and negative streams separately. Taking max(net, 0)
    # would erase opposing flow represented on one subface.
    mapped = tuple(project(dict(zip(FACE_FIELDS,bank,strict=True)),coarse_shape,2)[0] for bank in fields)
    for lifted, target in zip(mapped,coarse,strict=True):
        for actual, expected in zip(lifted,target,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=1e-26)
    receipt = dict(coarse_shape_zyx=coarse_shape,maximum_child_imbalance_m3_s=float(np.abs(residue).max()),
        maximum_accepted_parent_imbalance_m3_s=float(np.abs(unresolved_parent).max()),
        maximum_parent_face_error_m3_s=max(float(np.max(np.abs(a-b),initial=0.))
            for lifted,target in zip(mapped,coarse,strict=True) for a,b in zip(lifted,target,strict=True)),
        coarse_inlet_m3_s=parent_in,coarse_outlet_m3_s=parent_out)
    return fields,np.concatenate(boundary),receipt

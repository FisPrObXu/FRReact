"""Pressure correction on the native CT face contacts of a nested Darcy grid.

The signed native reference flux remains the exact zero-change solution. Each
shared face scales its reference flux by its conductance ratio. A single
pressure correction then enforces continuity with fixed exterior heads.
"""
from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, splu, spsolve

from . import directed_faces
from .petsc_coupling import linear_world
from .storage_redistribution import hydraulic_labels

NESTED_PRESSURE = 'nested-cg-2x'
PRESSURE_TOPOLOGY = 'darcy-sealed-components/1'


def pressure_domains(n, edges, conductance, ports, exterior):
    """Identify hydraulic components using only strictly open contacts.

    A fixed head is an anchor only when its port has positive conductance.
    Explicit zeros in the sparse face stencil must not connect components.
    """
    left,right = map(np.concatenate, zip(*edges,strict=True))
    count,group = hydraulic_labels(n,left,right,np.concatenate(conductance))
    access = np.zeros((2,count),dtype=bool)
    for side,(end,g) in enumerate(zip(ports,exterior,strict=True)):
        if not np.all(np.isfinite(g) & (g>=0.)):
            raise ValueError('Invalid exterior hydraulic conductance')
        access[side,group[end[g>0.]]] = True
    if not (access[0] & access[1]).any():
        raise ValueError('No directed path through the CT sample: no boundary-spanning hydraulic path')
    sealed = ~access.any(axis=0)
    return group,sealed[group]


def _nested_preconditioner(matrix, diagonal, shape):
    """Symmetric two-level correction on the existing fine Darcy matrix."""
    parents = tuple(n//2 for n in shape)
    numbers = np.arange(np.prod(parents)).reshape(parents)
    for axis in range(3):
        numbers = np.repeat(numbers,2,axis=axis)
    owner = numbers.ravel()
    p = sparse.csr_matrix((np.ones(owner.size),(np.arange(owner.size),owner)),
                          shape=(owner.size,int(np.prod(parents))))
    coarse = splu((p.T @ matrix @ p).tocsc(),permc_spec='MMD_AT_PLUS_A')
    jacobi = (2./3.)/diagonal

    def sweep(rhs):
        smooth = jacobi*rhs
        residual = rhs-matrix @ smooth
        correction = coarse.solve(np.bincount(owner,weights=residual,minlength=coarse.shape[0]))
        updated = smooth+correction[owner]
        return updated+jacobi*(rhs-matrix @ updated)

    return LinearOperator(matrix.shape,matvec=sweep,dtype=matrix.dtype)


def _sides(axis):
    return directed_faces._adjacent(axis)


def face_contacts(labels, class_ids, factor, axis):
    """Count contacting native label pairs on every coarse interface, in C order."""
    native = np.moveaxis(labels,axis,0)
    shape = tuple(n//factor for n in labels.shape)
    shape_face = list(shape)
    shape_face[axis] -= 1
    face_ids = np.moveaxis(np.arange(np.prod(shape_face)).reshape(shape_face),axis,0)
    groups = len(class_ids)
    keys, counts = [], []
    # Bound memory by one native transverse plane, also for wide sparse IDs.
    for i in range(face_ids.shape[0]):
        edge = (i+1)*factor
        a,b = (np.searchsorted(class_ids, p) for p in (native[edge-1],native[edge]))
        slab = np.repeat(np.repeat(face_ids[i],factor,axis=0),factor,axis=1)
        encoded, n = np.unique((slab*groups+a)*groups+b,return_counts=True)
        keys.append(encoded)
        counts.append(n)
    return np.concatenate(keys), np.concatenate(counts)


def build_grid(labels, ids, factor, axis):
    result = {}
    for i,key in enumerate(directed_faces.FACE_FIELDS):
        pair, counts = face_contacts(labels,ids,factor,i)
        result[key+'_contact_index'], result[key+'_contact_count'] = pair, counts
    d = 'zyx'.index(axis)
    for side,idx in [('low',0),('high',-1)]:
        layer = np.take(labels,idx,axis=d)
        coarse = tuple(n//factor for n in layer.shape)
        groups = [np.count_nonzero((layer==cid).reshape(coarse[0],factor,coarse[1],factor),
                                   axis=(1,3)).ravel() for cid in ids]
        result['contact_'+side] = np.column_stack(groups)
    return result


class ClassFlow:
    def __init__(self, source, grid, material, hydraulics):
        self.source = source
        self.material = material
        self.shape = source['bulk_m3'].shape
        self.axis = hydraulics['axis']
        self.drive = 'zyx'.index(self.axis)
        self.d = grid['factor']*np.asarray(grid['native_coordinates']['spacing'][::-1],float)
        self.dp = hydraulics['delta_p_Pa']
        self.mu = hydraulics['viscosity_Pa_s']
        self.rtol = hydraulics['rtol']
        self.pressure_solver = hydraulics.get('pressure_solver','default')
        if self.pressure_solver not in ('default',NESTED_PRESSURE):
            raise ValueError('Unknown class Darcy pressure solver')
        if self.pressure_solver==NESTED_PRESSURE and any(n<4 or n%2 for n in self.shape):
            raise ValueError('Nested pressure correction needs even axes with at least four fine cells')
        self.factor = grid['factor']
        cells = np.arange(np.prod(self.shape)).reshape(self.shape)
        self.ends = [np.take(cells,i,axis=self.drive).ravel() for i in (0,-1)]
        self.edges = []
        self.contacts = []
        groups = len(material.ids)
        self.area = np.prod(self.d)/self.d
        for i,key in enumerate(directed_faces.FACE_FIELDS):
            lo,hi = _sides(i)
            a,b = cells[lo].ravel(),cells[hi].ravel()
            self.edges.append((a,b))
            pair = source[key+'_contact_index']
            face, local = np.divmod(pair,groups*groups)
            g,h = np.divmod(local,groups)
            self.contacts.append((face,a[face],g,b[face],h,source[key+'_contact_count']))
        self.ref = directed_faces.read_grid(source,grid)
        if self.ref is None:
            net = [source[k] for k in directed_faces.FACE_FIELDS]
            self.ref = net,[np.maximum(x,0) for x in net],[np.maximum(-x,0) for x in net]
        graph,self.q0,_,_ = directed_faces.as_graph(source['water_m3'],self.ref,axis=self.axis)
        self.ports = np.split(graph.boundary_outward_q_m3_s,2)
        self.ref_g, self.ref_boundary = self.conductance(np.broadcast_to(material.k0,material.volume.shape))
        for axis,g in enumerate(self.ref_g):
            closed = g == 0
            if np.any(~np.isfinite(g) | (g<0)) or any(np.any(bank[axis].ravel()[closed]) for bank in self.ref):
                raise ValueError('参考 CT 面的导流能力与实际有向通量不一致')
        for g,port in zip(self.ref_boundary,self.ports,strict=True):
            if np.any(~np.isfinite(g) | (g<0)) or np.any(port[g==0]):
                raise ValueError('参考 CT 边界的导流能力与实际通量不一致')
        self.base_pressure = source['reference_pressure_Pa']
        self.flow_id = grid['hydraulic']['flow_run']

    @staticmethod
    def _ratio(current, reference):
        if np.any((reference==0) & (current!=0)):
            raise ValueError('无原生参考导流能力的新通道须重新求解参考水力')
        return np.divide(current, reference, out=np.zeros_like(current), where=reference>0)

    def conductance(self, permeability):
        conductance = []
        for axis,(face,l,g,r,h,count) in enumerate(self.contacts):
            left,right = permeability[l,g],permeability[r,h]
            denom = left+right
            k = np.divide(2*left*right,denom,out=np.zeros_like(denom),where=denom>0)
            value = np.bincount(face,weights=count*k,minlength=len(self.edges[axis][0]))
            conductance.append(value*self.area[axis]/(self.factor**2*self.mu*self.d[axis]))
        scale = 2*self.area[self.drive]/(self.factor**2*self.mu*self.d[self.drive])
        ext = [scale*np.einsum('ig,ig->i',permeability[end],self.source['contact_'+side])
               for end,side in zip(self.ends,('low','high'),strict=True)]
        return conductance,ext

    def update(self, water, fixed, *, face_conductance=None):
        start = perf_counter()
        if fixed and face_conductance is not None:
            raise ValueError('An applied face-conductance field needs a hydraulic re-solve')
        current = self.material.permeability()
        if np.any(~np.isfinite(current) | (current<0)):
            raise ValueError('类别渗透率不可用于水力重解')
        field = self.ref
        correction = np.zeros(water.size)
        backend = 'frozen native CT face field' if fixed else 'native reference at unchanged permeability'
        linear = None
        isolation = None
        if not fixed and (face_conductance is not None or np.any((current!=self.material.k0) & (self.material.volume>0))):
            g, gb = self.conductance(current)
            if face_conductance is not None:
                replacement = tuple(np.asarray(q, dtype=float) for q in face_conductance)
                if (len(replacement) != len(g) or any(q.shape != prior.shape or not np.all(np.isfinite(q) & (q >= 0.))
                        for q,prior in zip(replacement,g))):
                    raise ValueError('Face conductance does not cover the registered finite nonnegative faces')
                g = replacement
            n = water.size
            group,sealed = pressure_domains(n,self.edges,g,self.ends,gb)
            if sealed.any():
                # The source-free steady Darcy solution on a sealed component
                # is constant head, hence no transport in either direction.
                # Keep the actual internal contacts intact for transient storage.
                # Use new arrays: storage_edges and the next step reuse the inputs.
                ids = np.flatnonzero(sealed)
                isolation = dict(version=PRESSURE_TOPOLOGY,cells=int(ids.size),
                                 components=int(np.unique(group[ids]).size),
                                 first_cells=ids[:16].tolist(),steady_flux_m3_s=0.)
                g = [np.where(sealed[a],0.,c) for (a,_),c in zip(self.edges,g,strict=True)]
            diag = np.zeros(n)
            rhs = np.zeros(n)
            rates = []
            offdiag = []
            rows = []
            cols = []
            scale_factors = []
            for i,(a,b) in enumerate(self.edges):
                scale = self._ratio(g[i],self.ref_g[i])
                scale_factors.append(scale)
                q = self.ref[0][i].ravel()*scale
                rates.append(q)
                np.add.at(rhs,a,-q)
                np.add.at(rhs,b,q)
                np.add.at(diag,a,g[i])
                np.add.at(diag,b,g[i])
                rows.extend((a,b))
                cols.extend((b,a))
                offdiag.extend((-g[i],-g[i]))
            for end,g_new,g_ref,out in zip(self.ends,gb,self.ref_boundary,self.ports,strict=True):
                diag[end] += g_new
                rhs[end] -= out*self._ratio(g_new,g_ref)
            if isolation:
                # Keep distributed row ownership and the nested grid unchanged.
                # These decoupled, zero-RHS rows impose no physical conductance.
                diag[sealed] = np.median(diag[~sealed])
            if np.any(~np.isfinite(diag) | (diag<=0)):
                raise ValueError('Invalid anchored Darcy pressure diagonal')
            idx = np.arange(n)
            matrix = sparse.csr_matrix((np.concatenate([diag,*offdiag]),
                     (np.concatenate([idx,*rows]), np.concatenate([idx,*cols]))),shape=(n,n))
            if linear_world() is not None:
                replay = getattr(self,'pressure_ksp_replay',None)
                override = dict(ksp_tolerances=replay) if replay is not None else {}
                correction,linear = linear_world().solve(matrix,rhs,'class_darcy_pressure',symmetric=True,**override)
                backend = 'PETSc class Darcy pressure correction'
            elif n <= 25**3 and self.pressure_solver=='default':
                correction = spsolve(matrix,rhs)
                backend = 'SciPy sparse direct pressure correction'
            else:
                correction,backend,linear = self._iterative_pressure(matrix,rhs,diag)
            bank = [[],[],[]]
            for i,(a,b) in enumerate(self.edges):
                shape = self.ref[0][i].shape
                scale = scale_factors[i].reshape(shape)
                dq = (g[i]*(correction[a]-correction[b])).reshape(shape)
                bank[0].append(rates[i].reshape(shape)+dq)
                bank[1].append(self.ref[1][i]*scale+np.maximum(dq,0))
                bank[2].append(self.ref[2][i]*scale+np.maximum(-dq,0))
            field = tuple(bank)
        graph,qin,qout,error = directed_faces.as_graph(water.reshape(self.shape),field,axis=self.axis)
        digest = sha256()
        for face in field[0]:
            digest.update(np.ascontiguousarray(face,dtype='<f8').tobytes())
        arrays = dict(zip(directed_faces.FACE_FIELDS,field[0],strict=True))
        arrays.update(directed_faces.separate_fields(field),coarse_pressure_Pa=self.base_pressure+correction.reshape(self.shape))
        if isolation:
            # Visualization gauge only. The conserved solvent EOS, not the
            # steady correction field, supplies absolute pressure to storage.
            labels = group[ids]
            weight = water.ravel()[ids]
            total = np.bincount(labels,weights=weight)
            head = np.bincount(labels,weights=weight*self.base_pressure.ravel()[ids])
            arrays['coarse_pressure_Pa'].flat[ids] = head[labels]/total[labels]
        info = dict(flow_run=self.flow_id,source_kind=backend,face_array_sha256=digest.hexdigest(),
                    inflow_m3_s=qin,outflow_m3_s=qout,interior_abs_divergence_m3_s=error,
                    effective_K_m2=qin*self.mu*(self.d[self.drive]*self.shape[self.drive])/
                    (self.dp*np.prod([self.d[i]*self.shape[i] for i in range(3) if i!=self.drive])),
                    hydraulic_wall_s=perf_counter()-start)
        if linear is not None:
            info['pressure_linear']=linear
        if isolation:
            info['sealed_hydraulics']=isolation
        return graph,qin,qout,info,arrays,field

    def _iterative_pressure(self, matrix, rhs, diagonal):
        methods = (NESTED_PRESSURE,'diagonal') if self.pressure_solver==NESTED_PRESSURE else ('diagonal',)
        attempts = []
        for name in methods:
            started = perf_counter()
            try:
                preconditioner = (_nested_preconditioner(matrix,diagonal,self.shape) if name==NESTED_PRESSURE
                                  else sparse.diags(1./diagonal))
            except RuntimeError as error:
                attempts.append(dict(method=name,setup_error=str(error),wall_s=perf_counter()-started))
                continue
            setup = perf_counter()-started
            iterations = 0

            def count(_):
                nonlocal iterations
                iterations += 1

            correction,info = cg(matrix,rhs,rtol=self.rtol,atol=0.,M=preconditioner,callback=count)
            residual = matrix @ correction-rhs
            attempts.append(dict(method=name,iterations=iterations,solver_status=int(info),setup_s=setup,
                wall_s=perf_counter()-started,maximum_residual_m3_s=float(np.max(np.abs(residual))),
                residual_l2_relative=float(np.linalg.norm(residual)/max(np.linalg.norm(rhs),np.finfo(float).tiny))))
            if info==0:
                backend = 'SciPy CG with nested two-level preconditioner' if name==NESTED_PRESSURE else 'SciPy CG with diagonal preconditioner'
                return correction,backend,dict(attempts=attempts,rtol=self.rtol)
        raise ValueError('细化网格水力压力校正未收敛')

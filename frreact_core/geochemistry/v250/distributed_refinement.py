"""Mixed precision refinement of the unscaled CT pressure and storage systems."""
from ctypes import CDLL,c_int,c_int64
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import numpy as np

from .gem_nested_batch import NestedWorld
from .petsc_coupling import LinearDivergence, DarcyDivergence  # Archived pressure comparisons import both here.
from .gem_system import require
from . import gem_numerics as controls


def digest(*arrays):
    h=sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


class Residual:
    """One immutable canonical CSR matrix, physical RHS and high/low solution."""

    def __init__(self,matrix,rhs):
        path=Path(os.environ['FRREACT_RESIDUAL']).resolve(strict=True)
        self.binary=sha256(path.read_bytes()).hexdigest()
        self.apply=CDLL(str(path)).fr_correct_v1
        integer=np.ctypeslib.ndpointer(dtype=np.int64,ndim=1,flags='C_CONTIGUOUS')
        real=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.apply.argtypes=[c_int64,c_int64,integer,integer]+[real]*6
        self.apply.restype=c_int
        a=matrix.tocsr(copy=True)
        a.sum_duplicates()
        a.sort_indices()
        a.check_format(full_check=True)
        self.ptr,self.idx=(np.ascontiguousarray(x,dtype=np.int64) for x in (a.indptr,a.indices))
        self.a=np.ascontiguousarray(a.data,dtype=np.float64)
        self.b=np.array(rhs,dtype=np.float64,order='C',copy=True)
        self.n=a.shape[0]
        require(self.n>0 and a.shape==(self.n,self.n) and self.b.ndim in (1,2) and
                self.b.shape[0]==self.n and self.b.size>0 and np.isfinite(self.a).all()
                and np.isfinite(self.b).all(),'Invalid refinement system')
        self.cols=self.b.size//self.n
        self.high=np.zeros_like(self.b)
        self.low=np.zeros_like(self.b)
        self.r=self.b.copy()
        self.matrix_hash=digest(self.ptr,self.idx,self.a)

    def add(self,step):
        step=np.ascontiguousarray(step,dtype=np.float64)
        require(step.shape==self.b.shape and np.isfinite(step).all(),'Invalid correction')
        rc=self.apply(self.n,self.cols,self.ptr,self.idx,self.a,self.b,step,self.high,self.low,self.r)
        require(rc==0,'Nonfinite high precision residual')

    def relative(self):
        norm=lambda a:np.linalg.norm(a.reshape(self.n,-1),axis=0)
        return float(np.max(norm(self.r)/np.maximum(norm(self.b),1.e-300)))


class PressureResidual:
    """Re-evaluate a stalled storage residual using the exact binary64 inputs.

    Cancellation in a CSR row may leave the binary128 residual alternating in
    sign. Extend arithmetic only for residuals and accumulated increments.
    Every correction still comes from the original distributed PETSc operator.
    """
    def __init__(self,work):
        require(work.b.ndim==1,'Expected a single storage pressure RHS')
        self.work=work
        self.x=list(map(Decimal.from_float,work.high))
        self.a=list(map(Decimal.from_float,work.a))
        self.b=list(map(Decimal.from_float,work.b))
        self.add(work.low)

    def add(self,step):
        w=self.work
        step=np.asarray(step,dtype=np.float64)
        require(step.shape==w.b.shape and np.isfinite(step).all(),'Invalid storage correction')
        with localcontext() as ctx:
            ctx.prec=100
            self.x=[x+Decimal.from_float(y) for x,y in zip(self.x,step,strict=True)]
            for i,v in enumerate(self.b):
                for j in range(w.ptr[i],w.ptr[i+1]):
                    v-=self.a[j]*self.x[w.idx[j]]
                w.r[i]=float(v)
                w.high[i]=float(self.x[i])
        require(np.isfinite(w.high).all() and np.isfinite(w.r).all(),'Nonfinite storage residual')


def local_diagnostics(matrix,rhs,after,before,update):
    """Exact local equation backward error and correction evidence per column."""
    n=after.shape[0]
    residual=np.abs(matrix@after-rhs)
    scale=abs(matrix)@np.abs(after)+np.abs(rhs)
    ratio=residual/np.maximum(scale,1e-300)
    r=residual.reshape(n,-1)
    s=scale.reshape(n,-1)
    q=ratio.reshape(n,-1)
    delta=(after-before).reshape(n,-1)
    denom=np.maximum(np.abs(before).reshape(n,-1),np.abs(after).reshape(n,-1))
    relative_delta=np.divide(np.abs(delta),denom,out=np.zeros_like(delta),where=denom>0)
    return dict(local_backward_scaled=[float(v) for v in q.max(axis=0)],
                local_backward_max=float(q.max(initial=0.)),
                local_backward_ok=bool(np.isfinite(scale).all() and
                                       np.isfinite(residual).all() and
                                       (r<=controls.BACKWARD*s).all()),
                absolute_residual_max=float(r.max(initial=0.)),
                correction_abs=[float(v) for v in np.max(np.abs(delta),axis=0)],
                correction_relative=[float(v) for v in relative_delta.max(axis=0)],
                max_relative_correction=float(relative_delta.max(initial=0.)),
                small_update=bool(controls.small_update(before,after)))


def refine(matrix,rhs,solve,record,*,bounded=False):
    """Use the same distributed factors or preconditioner for every correction."""
    start=perf_counter()
    work=Residual(matrix,rhs)
    trace=[]
    record.update(refinement='binary128-csr-v1',binary_sha256=work.binary,
                  unscaled_csr=work.matrix_hash,rhs_sha256=digest(work.b),trace=trace)
    if bounded:
        record.update(numerics=controls.BOUNDED,relative_limit=controls.LINEAR)
    # The pressure increment can be close to a binary64 rounding boundary in
    # a few cells even after the unscaled residual is small. Allow one more
    # block of corrections only in that case. Never accept a changing vector.
    accumulator=work
    for iteration in range(14):
        if iteration==7:
            if record['equation']!='storage_pressure_increment' or not trace[-1]['relative']<1.e-24:
                break
            accumulator=PressureResidual(work)
            record.update(extended_residual='decimal100-csr-v1',extended_from=iteration,
                          extended_initial_relative=work.relative())
        before=work.high.copy()
        try:
            update=solve(work.r)
        except LinearDivergence as exc:
            # A later KSP call solves for a correction, not the original pressure.
            exc.original_rhs=work.b
            raise
        accumulator.add(update)
        error=work.relative()
        changed=int(np.count_nonzero(work.high!=before))
        norm=lambda a:np.linalg.norm(a.reshape(work.n,-1),axis=0)
        components=norm(work.r)/np.maximum(norm(work.b),1.e-300)
        local=local_diagnostics(matrix,work.b,work.high,before,update)
        entry=dict(relative=error,changed=changed,solution=digest(work.high),
                   max_correction=float(np.max(abs(update))),
                   relative_components=[float(v) for v in components],**local)
        trace.append(entry)
        # Recheck the actual returned doubles, not only the high/low expansion.
        relaxed=False
        if bounded and iteration>=1 and error<controls.LINEAR and local['small_update']:
            scale=abs(matrix)@np.abs(work.high)+np.abs(work.b)
            residual=np.abs(matrix@work.high-work.b)
            relaxed=bool(np.isfinite(scale).all() and
                         (residual<=controls.BACKWARD*scale).all())
        zero=not np.any(work.r)
        stable=iteration>=1 and changed==0 and error<1.e-24
        if relaxed or zero or stable:
            reason=('bounded-local-backward' if relaxed else
                    'zero-binary128-residual' if zero else 'stable-binary64')
            record['diagnostics']=dict(
                mode=controls.BOUNDED if bounded else 'strict',
                relative_limit=controls.LINEAR if bounded else 1.e-24,
                backward_limit=controls.BACKWARD,update_limit=controls.LINEAR,
                iterations=len(trace),stopping_reason=reason,
                final_relative=entry['relative'],
                final_relative_components=entry['relative_components'],
                final_local_backward_scaled=entry['local_backward_scaled'],
                final_local_backward_max=entry['local_backward_max'],
                final_local_backward_ok=entry['local_backward_ok'],
                max_local_backward_max=max(t['local_backward_max'] for t in trace),
                max_correction=max(t['max_correction'] for t in trace),
                max_relative_correction=max(t['max_relative_correction'] for t in trace),
                final_correction_abs=entry['correction_abs'],
                final_correction_relative=entry['correction_relative'],
                final_small_update=entry['small_update'],
                extended_residual=record.get('extended_residual'))
            record.update(solution_sha256=digest(work.high),refinement_wall_s=perf_counter()-start)
            return work.high
    raise ValueError('Unstable distributed refinement '+record['equation']+' '+str(trace))

class RefinedWorld(NestedWorld):
    bounded_ct=False

    def _local(self,command,option,part):
        if command=='gem_ct_numerics':
            self.bounded_ct=controls.bounded(option)
            return self.bounded_ct
        return super()._local(command,option,part)

    equations=frozenset(('class_darcy_reference','class_darcy_pressure','storage_pressure_increment',
                        'static_storage_bath','storage_solute_redistribution'))

    def solve(self,matrix,rhs,name,*,symmetric=False,ksp_tolerances=None):
        override={} if ksp_tolerances is None else dict(ksp_tolerances=ksp_tolerances)
        if name not in self.equations:
            return super().solve(matrix,rhs,name,symmetric=symmetric,**override)
        solve,record=self.operator(matrix,name,symmetric=symmetric,**override)
        return refine(matrix,rhs,solve,record,bounded=self.bounded_ct),record

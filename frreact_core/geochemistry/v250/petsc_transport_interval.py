"""Keep fixed-operator transport substeps on their PETSc row owners."""
from time import perf_counter

import numpy as np
from mpi4py import MPI
from scipy.sparse import csr_matrix


class NeighborRows:
    """Exchange the remote concentration rows needed for the local residual."""
    def __init__(self, comm, boundaries, required, columns):
        self.comm = comm
        rank = comm.Get_rank()
        begin, end = boundaries[rank:rank+2]
        remote = required[(required < begin) | (required >= end)]
        counts = np.searchsorted(remote, boundaries)
        requests = [remote[a:b] for a, b in zip(counts[:-1], counts[1:])]
        send = comm.alltoall(requests)
        self.send_indices = np.concatenate(send)-begin
        self.send_counts = [len(rows)*columns for rows in send]
        self.recv_counts = [len(rows)*columns for rows in requests]
        self.recv = np.empty((len(remote), columns))
        self.values = np.empty((len(required), columns))
        owned = required[(required >= begin) & (required < end)]
        self.owned_positions = np.searchsorted(required, owned)
        self.own_indices = owned-begin
        self.remote_positions = np.searchsorted(required, remote)

    def exchange(self, local):
        send = np.ascontiguousarray(local[self.send_indices])
        self.comm.Alltoallv([send, self.send_counts, MPI.DOUBLE],
                            [self.recv, self.recv_counts, MPI.DOUBLE])
        self.values[self.owned_positions] = local[self.own_indices]
        self.values[self.remote_positions] = self.recv
        return self.values


def integrate(world, option, parts):
    boundaries, steps, h = option
    x, volume, addition, discharge, ptr, cols, coefficients, diagonal = parts
    comm = world.comm
    nlocal, count = x.shape
    required, indices = np.unique(cols, return_inverse=True)
    halo = NeighborRows(comm, boundaries, required, count)
    operator = csr_matrix((coefficients,indices,ptr), shape=(nlocal,len(required)))
    absolute = abs(operator)
    left = 1./diagonal
    size = ((nlocal,boundaries[-1]),(None,count))
    b = world.petsc.Mat().createDense(size,comm=comm)
    solution = world.petsc.Mat().createDense(size,comm=comm)
    try:
        b.assemble()
        solution.assemble()
        amplitudes = np.empty(count)
        totals = np.empty((2,count))
        exported = np.zeros(count)
        maxima = np.zeros(2)
        global_max = np.empty(2)
        worst_ratio = 0.
        worst_inf = 0.
        worst_norm = 0.
        reasons = {}
        iterations = 0
        rhs_time = solve_time = check_time = 0.
        for _ in range(steps):
            start = perf_counter()
            rhs = volume[:,None]*x+addition
            scaled = left[:,None]*rhs
            comm.Allreduce(np.max(np.abs(scaled),axis=0),amplitudes,op=MPI.MAX)
            amplitudes[amplitudes==0.] = 1.
            b.getDenseArray()[:,:] = scaled/amplitudes
            rhs_time += perf_counter()-start
            start = perf_counter()
            world.ksp.matSolve(b,solution)
            reason = int(world.ksp.getConvergedReason())
            x = solution.getDenseArray()*amplitudes
            iterations = max(iterations,world.ksp.getIterationNumber())
            reasons[str(reason)] = reasons.get(str(reason),0)+count
            solve_time += perf_counter()-start
            start = perf_counter()
            neighbors = halo.exchange(x)
            residual = operator @ neighbors-rhs
            scale = absolute @ np.abs(neighbors)+np.abs(rhs)
            ratio = np.abs(residual)/np.maximum(scale,1e-300)
            valid = reason>0 and np.isfinite(x).all() and np.isfinite(ratio).all()
            maxima[:] = (float(ratio.max()) if valid else np.inf, np.max(np.abs(residual)))
            comm.Allreduce(maxima,global_max,op=MPI.MAX)
            if global_max[0]>1e-9:
                row,col = np.unravel_index(np.argmax(ratio),ratio.shape)
                local = (maxima[0],boundaries[world.rank]+int(row),int(col),reason)
                defect,index,component,why = max(comm.allgather(local))
                raise ValueError(f'Implicit transport residual {defect:.3g} at row {index}, component {component}, KSP {why}')
            local_norms = np.stack((np.sum(residual*residual,axis=0),np.sum(rhs*rhs,axis=0)))
            comm.Allreduce(local_norms,totals,op=MPI.SUM)
            norm = np.sqrt(totals[0])/np.maximum(np.sqrt(totals[1]),1e-300)
            worst_ratio=max(worst_ratio,global_max[0])
            worst_inf=max(worst_inf,global_max[1])
            worst_norm=max(worst_norm,norm.max())
            exported += h*(discharge @ x)
            check_time += perf_counter()-start
        return dict(x=x,exported=exported,scaled_defect=worst_ratio,inf=worst_inf,
                    norm=worst_norm,reasons=reasons,iterations=iterations,
                    rhs_s=rhs_time,solve_s=solve_time,check_s=check_time)
    finally:
        solution.destroy()
        b.destroy()

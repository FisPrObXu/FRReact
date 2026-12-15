"""A persistent MPI communicator for class flow, aqueous transport and native chemistry.

Physical ranks own contiguous linear-system rows. Native checkpoint shard IDs retain
their original reactor intervals, even when a rank hosts several logical shards.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from time import perf_counter, process_time, sleep
import os
import resource

import numpy as np

_active = ContextVar('frreact_petsc_world', default=None)


def current_world():
    return _active.get()


def linear_world():
    world = current_world()
    return world if world is not None and world.fluid_backend == 'PETSc' else None


class SharedChemistry:
    def __init__(self, world):
        self.world = world
        self.child = None

    def start(self):
        self.child = self.world

    def stop(self, *, require_clean=False):
        if self.child is not None:
            self.world.dispatch('release_chemistry')
            self.child = None

    def __call__(self, operation, requests):
        count = len(requests)
        first = 30 - count
        if first not in (0, 1):
            raise ValueError('Unexpected native checkpoint layout')
        parts = [[] for _ in range(self.world.size)]
        for shard, args in enumerate(requests, first):
            parts[shard % self.world.size].append((shard, args))
        result = self.world.dispatch('chemistry', operation, parts)
        by_shard = dict(item for rank in result for item in rank)
        return [by_shard[i] for i in range(first, 30)]


class CoupledWorld:
    def __init__(self, comm):
        from petsc4py import PETSc
        self.petsc = PETSc
        self.fluid_backend = 'PETSc'
        self.compare_linear = False
        self.transport_method = 'gmres-asm'
        self.comm = comm
        self.size = comm.size
        self.rank = comm.rank
        self.workers = {}
        self.matrix = self.ksp = None
        self.records = []
        self.current = None
        self.start_cpu = process_time()
        self.start_wall = perf_counter()
        self.chemistry_s = 0.

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    def dispatch(self, command, option=None, parts=None):
        self.comm.Ibarrier().Wait()
        self.comm.bcast((command, option, parts is not None), root=0)
        return self._execute(command, option, parts, parts is not None)

    def serve(self):
        while True:
            ready = self.comm.Ibarrier()
            while not ready.Test():
                sleep(.0005)
            command, option, scattered = self.comm.bcast(None, root=0)
            self._execute(command, option, None, scattered)
            if command == 'stop':
                return

    def _execute(self, command, option, parts, scattered):
        part = self.comm.scatter(parts, root=0) if scattered else None
        try:
            result = self._local(command, option, part)
            item = (None, result)
        except Exception as error:
            item = (f'{type(error).__name__}: {error}', None)
        if command == 'chemistry' and option in ('run','advance','replay_advance'):
            ready = self.comm.Ibarrier()
            while not ready.Test():
                sleep(.002)
        rows = self.comm.gather(item, root=0)
        if self.rank == 0:
            errors = [f'rank {rank}: {msg}' for rank, (msg, _) in enumerate(rows) if msg]
            if errors:
                raise ValueError(f'{command} failed: ' + ' | '.join(errors))
            return [result for _, result in rows]

    def _local(self, command, option, part):
        if command == 'chemistry':
            from .partitioned_reaction import CALLS, ReactionWorker
            started = perf_counter()
            try:
                out = []
                for shard, args in part:
                    if shard not in self.workers:
                        self.workers[shard] = ReactionWorker(shard, 30)
                    out.append((shard, CALLS[option](self.workers[shard], *args)))
                return out
            finally:
                self.chemistry_s += perf_counter() - started
        if command in ('release_chemistry', 'stop'):
            for worker in self.workers.values():
                worker.close()
            self.workers.clear()
            if command == 'stop':
                self._release_linear()
            return
        if command == 'matrix':
            return self._assemble(option, part)
        if command == 'solve':
            return self._solve_local(part)
        if command == 'transport_interval':
            from .petsc_transport_interval import integrate
            return integrate(self, option, part)
        if command == 'begin_measurement':
            self.start_cpu=process_time()
            self.start_wall=perf_counter()
            self.chemistry_s=0.
            return
        if command == 'resources':
            return dict(rank=self.rank, pid=os.getpid(), cpu_s=process_time()-self.start_cpu,
                        elapsed_s=perf_counter()-self.start_wall, peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        chemistry_wall_s=self.chemistry_s)
        raise ValueError(f'Unknown MPI phase {command}')

    def _release_linear(self):
        if self.ksp is not None:
            self.ksp.destroy()
            self.matrix.destroy()
            self.ksp = self.matrix = None

    def _assemble(self, option, part):
        n, symmetric, parallel_lu = option
        indptr, columns, values = part
        p = self.petsc
        nlocal = len(indptr)-1
        self._release_linear()
        index = p.IntType
        self.matrix = p.Mat().createAIJ(size=((nlocal,n),(nlocal,n)),
            csr=(indptr.astype(index), columns.astype(index), values), comm=self.comm)
        self.matrix.assemble()
        self.ksp = p.KSP().create(comm=self.comm)
        self.ksp.setOperators(self.matrix)
        self.ksp.setType('preonly' if parallel_lu else 'cg' if symmetric else 'gmres')
        self.ksp.getPC().setType('lu' if parallel_lu else 'gamg' if symmetric else 'asm')
        self.block_lu=parallel_lu
        if parallel_lu:
            self.ksp.getPC().setFactorSolverType('superlu_dist')
            self.ksp.setOptionsPrefix('frreact_direct_')
            p.Options()['frreact_direct_mat_superlu_dist_rowperm']='NOROWPERM'
            p.Options()['frreact_direct_mat_superlu_dist_colperm']='MMD_AT_PLUS_A'
            self.ksp.setFromOptions()
        elif not symmetric:
            self.ksp.getPC().setASMOverlap(2)
            self.ksp.setGMRESRestart(100)
            self.ksp.setOptionsPrefix('frreact_transport_')
            p.Options()['frreact_transport_sub_pc_type'] = 'lu'
            self.ksp.setFromOptions()
        self.ksp.setTolerances(rtol=2e-14, atol=0., max_it=1200)
        self.ksp.setUp()
        return list(self.matrix.getOwnershipRange())

    def _solve_local(self, part):
        local, amplitudes = part
        if self.block_lu:
            nr,nc=local.shape
            size=((nr,self.matrix.getSize()[0]),(None,nc))
            b=self.petsc.Mat().createDense(size, array=np.asfortranarray(local/amplitudes),comm=self.comm)
            x=self.petsc.Mat().createDense(size,comm=self.comm)
            try:
                b.assemble()
                x.assemble()
                self.ksp.matSolve(b,x)
                result=x.getDenseArray().copy()*amplitudes
                return result,[int(self.ksp.getConvergedReason())]*nc,[self.ksp.getIterationNumber()]*nc
            finally:
                b.destroy()
                x.destroy()
        b, x = self.matrix.createVecs()
        values = np.empty_like(local)
        reasons, iterations = [], []
        try:
            for j, amplitude in enumerate(amplitudes):
                b.array[:] = local[:,j]/amplitude
                self.ksp.solve(b, x)
                reasons.append(int(self.ksp.getConvergedReason()))
                iterations.append(self.ksp.getIterationNumber())
                values[:,j] = x.array_r * amplitude
        finally:
            b.destroy()
            x.destroy()
        return values, reasons, iterations

    def operator(self, matrix, name, *, symmetric=False):
        matrix = matrix.tocsr(copy=True)
        matrix.sum_duplicates()
        matrix.sort_indices()
        n = matrix.shape[0]
        if n < self.size or matrix.shape != (n,n):
            raise ValueError('The coupled operator needs at least one row per rank')
        # Symmetric diagonal scaling preserves SPD. Nonsymmetric systems use
        # row scaling so KSP works in concentration units instead of tiny moles.
        diagonal = matrix.diagonal()
        if not np.all(np.isfinite(diagonal) & (diagonal > 0)):
            raise ValueError(f'{name} has invalid diagonal coefficients')
        right = 1./np.sqrt(diagonal) if symmetric else np.ones(n)
        left = right if symmetric else 1./diagonal
        scaled = matrix.copy()
        scaled.data *= np.repeat(left, np.diff(scaled.indptr)) * right[scaled.indices]
        cuts = [i*n//self.size for i in range(self.size+1)]
        parts = []
        for a,b in zip(cuts[:-1], cuts[1:], strict=True):
            start, stop = scaled.indptr[[a,b]]
            parts.append((scaled.indptr[a:b+1]-start, scaled.indices[start:stop], scaled.data[start:stop]))
        start = perf_counter()
        parallel_lu = not symmetric and self.transport_method in ('superlu-dist','superlu-dist-local')
        ranges = self.dispatch('matrix', (n,symmetric,parallel_lu), parts)
        if ranges != [[a,b] for a,b in zip(cuts[:-1],cuts[1:],strict=True)]:
            raise RuntimeError('PETSc ownership differs from registered row intervals')
        record = dict(equation=name, effective_backend='PETSc', ksp='preonly' if parallel_lu else 'cg' if symmetric else 'gmres',
                      pc='lu/superlu_dist' if parallel_lu else 'gamg' if symmetric else 'asm/local-lu/overlap-2', rtol=2e-14, atol=0., max_it=1200,
                      rows=n, matrix_nonzeros=matrix.nnz, ranks=self.size, ownership=ranges,
                      setup_and_scatter_s=perf_counter()-start, solve_and_exchange_s=0., rhs_count=0,
                      max_iterations=0, convergence_reasons={}, max_true_residual_inf=0.,
                      max_true_relative_l2=0.)
        if self.compare_linear:
            h = sha256()
            for a in (matrix.indptr, matrix.indices, matrix.data):
                h.update(a.tobytes())
            record['csr_sha256'] = h.hexdigest()
        self.records.append(record)
        self.current = record

        def solve(rhs, initial=None):
            if self.current is not record:
                raise RuntimeError('Attempt to use a replaced PETSc operator')
            start = perf_counter()
            rhs = np.asarray(rhs, dtype=float)
            block = rhs.reshape(n,-1)
            scaled_rhs = left[:,None]*block
            amplitudes = np.max(np.abs(scaled_rhs), axis=0)
            amplitudes[amplitudes==0.] = 1.
            answer = self.dispatch('solve', parts=[(scaled_rhs[a:b],amplitudes) for a,b in ranges])
            _, reasons, iters = answer[0]

            result = right[:,None]*np.concatenate([row[0] for row in answer], axis=0)
            residual = matrix @ result - block
            norm = np.linalg.norm(residual,axis=0)/np.maximum(np.linalg.norm(block,axis=0),1e-300)
            record['max_true_residual_inf'] = max(record['max_true_residual_inf'],float(np.abs(residual).max()))
            record['max_true_relative_l2'] = max(record['max_true_relative_l2'],float(norm.max()))
            for reason in reasons:
                key = str(reason)
                record['convergence_reasons'][key] = record['convergence_reasons'].get(key,0)+1
            record['rhs_count'] += len(reasons)
            record['max_iterations'] = max(record['max_iterations'],max(iters))
            record['solve_and_exchange_s'] += perf_counter()-start
            if self.compare_linear and 'same_system_reference' not in record:
                from scipy.sparse.linalg import splu
                before = perf_counter()
                reference = splu(matrix.tocsc()).solve(block)
                delta = result-reference
                record['same_system_reference'] = dict(
                    solver='SciPy SuperLU', rhs_sha256=sha256(block.tobytes()).hexdigest(),
                    reference_relative_l2=float(np.max(np.linalg.norm(matrix@reference-block,axis=0)/
                                                np.maximum(np.linalg.norm(block,axis=0),1e-300))),
                    max_solution_abs=float(np.max(np.abs(delta))),
                    max_solution_relative_l2=float(np.max(np.linalg.norm(delta,axis=0)/
                                                  np.maximum(np.linalg.norm(reference,axis=0),1e-300))),
                    reference_wall_s=perf_counter()-before)
            if any(reason<=0 for reason in reasons):
                raise ValueError(f'{name} PETSc KSP divergence {reasons}, iterations {iters}')
            return result.reshape(rhs.shape)
        return solve, record

    def transport_interval(self, matrix, x, volume, inlet, discharge, h, steps, record):
        if self.current is not record or record['equation']!='mobile_interface_transport':
            raise ValueError('Distributed transport operator has changed')
        started = perf_counter()
        csr = matrix.tocsr()
        csr.sum_duplicates()
        csr.sort_indices()
        diagonal = csr.diagonal()
        parts=[]
        for a,b in record['ownership']:
            start,end=csr.indptr[[a,b]]
            parts.append((x[a:b],volume[a:b],inlet[a:b],discharge[a:b],
                          csr.indptr[a:b+1]-start,csr.indices[start:end],csr.data[start:end],diagonal[a:b]))
        cuts=[a for a,b in record['ownership']]+[len(x)]
        result=self.dispatch('transport_interval',(cuts,steps,h),parts)
        first=result[0]
        record.update(substeps_on_row_owners=steps, rhs_count=steps*x.shape[1],
                      max_iterations=first['iterations'],convergence_reasons=first['reasons'],
                      max_true_residual_inf=first['inf'],max_true_relative_l2=first['norm'],
                      max_local_scaled_defect=first['scaled_defect'],
                      solve_and_exchange_s=perf_counter()-started)
        timings={key:max(row[key] for row in result) for key in ('rhs_s','solve_s','check_s')}
        return np.concatenate([r['x'] for r in result]),np.sum([r['exported'] for r in result],axis=0),timings

    def solve(self, matrix, rhs, name, *, symmetric=False):
        solve, record = self.operator(matrix, name, symmetric=symmetric)
        return solve(rhs), record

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

def dispatch_gem_jobs(world, command, options, jobs):
    """Independent GEMS jobs only; never move stateful chemistry shards."""
    dynamic = getattr(world, 'dispatch_gem_jobs', None)
    if callable(dynamic):
        return dynamic(command, options, jobs)
    return world.dispatch(command, options, [jobs[j::world.size] for j in range(world.size)])



class LinearDivergence(ValueError):
    """Unscaled failed correction, kept only until the rejected trial is archived."""
    def __init__(self, message, matrix, rhs, estimate, reasons, iterations, record):
        super().__init__(message)
        self.matrix = matrix
        self.original_rhs = self.rhs = rhs
        self.estimate = estimate
        self.reasons = reasons
        self.iterations = iterations
        self.record = record


class DarcyDivergence(LinearDivergence):
    archive_key = 'darcy'


class StorageDivergence(LinearDivergence):
    archive_key = 'storage'


def current_world():
    return _active.get()


def linear_world():
    world = current_world()
    return world if world is not None and world.fluid_backend == 'PETSc' else None


def _darcy_threshold(petsc, pc, threshold):
    """Filter weak edges only for aggregation. Do not read options into KSP."""
    prefix = 'frreact_darcy_'
    options = petsc.Options()
    key = prefix+'pc_gamg_threshold'
    if any(k.lstrip('-').startswith(prefix) for k in options.getAll()):
        raise ValueError('Reserved Darcy PETSc options prefix is in use')
    pc.setOptionsPrefix(prefix)
    options[key] = str(threshold)
    try:
        pc.setFromOptions()
        if pc.getType() != 'gamg' or not options.used(key):
            raise RuntimeError('Darcy GAMG threshold was not applied')
    finally:
        del options[key]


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
    # Independent opt-ins. A Darcy-only request keeps its original storage PC.
    darcy_gamg = None
    reference_gamg = None
    static_bath_gamg = None
    transient_storage_gamg = None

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
        self.gem_worker = self.gem_owner = None
        self.exchange = None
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

    def dispatch_gem_jobs(self, command, option, jobs):
        if command not in ('gem_native_rows', 'gem_nested', 'gem_cold_audit','gem_kinetic_rows'):
            raise ValueError('Dynamic batch requires independent GEMS contacts')
        if self.size < 2 or not jobs or os.environ.get('FRREACT_GEMS_STATIC_BATCH') == '1':
            return self.dispatch(command, option, [jobs[j::self.size] for j in range(self.size)])
        self.comm.Ibarrier().Wait()
        self.comm.bcast(('_gem_dynamic', (command, option), False), root=0)
        return self._run_gem_dynamic(command, option, jobs)

    def _run_gem_dynamic(self, command, option, jobs=None):
        # Control messages are scoped to a single collectively entered batch.
        # No worker calls a collective while it is processing a chunk.
        task_tag, result_tag = 29181, 29182
        start = perf_counter()
        done, chunks = {}, 0
        self._gem_dynamic_active = True
        try:
            if self.rank == 0:
                from mpi4py import MPI
                workers = self.size - 1
                n = len(jobs)
                next_id = 0
                pending = {}
                errors = []
                def send(rank):
                    nonlocal next_id, chunks
                    if next_id < n and not errors:
                        i = next_id
                        block = min(256, max(min(32, max(1, (n + 8*workers - 1)//(8*workers))),
                                             (n-i + 2*workers - 1)//(2*workers)))
                        if command=='gem_kinetic_rows' and not option[-1]:
                            block=min(6,max(1,(n-i)//(12*workers)))
                        work = jobs[i:i + block]
                        next_id += len(work)
                        chunks += 1
                        pending[rank] = i
                        self.comm.send((i, work), dest=rank, tag=task_tag)
                    else:
                        self.comm.send(None, dest=rank, tag=task_tag)
                for rank in range(1, self.size):
                    send(rank)
                status = MPI.Status()
                notice=start+120.
                kinetic=command=='gem_kinetic_rows' and not option[-1]
                while pending:
                    if kinetic:
                        # Long reactive contacts should not tie up a logical
                        # core spinning inside a blocking MPI receive.
                        while not self.comm.Iprobe(source=MPI.ANY_SOURCE,tag=result_tag):
                            sleep(.0005)
                        now=perf_counter()
                        if now>=notice:
                            print('CT_KINETIC_TRIAL',sum(map(len,done.values())),
                                  'domains returned in batch',len(pending),'ranks active',
                                  round(now-start,1),'s',flush=True)
                            notice=now+120.
                    block_id, error, result = self.comm.recv(
                        source=MPI.ANY_SOURCE, tag=result_tag, status=status)
                    rank = status.Get_source()
                    expected = pending.pop(rank)
                    if block_id != expected:
                        errors.append(f'rank {rank}: unexpected chunk {block_id}, expected {expected}')
                    elif error:
                        errors.append(f'rank {rank}: {error}')
                    else:
                        done[block_id] = result
                    send(rank)
            else:
                while True:
                    task = self.comm.recv(source=0, tag=task_tag)
                    if task is None:
                        break
                    block_id, part = task
                    try:
                        result = self._local(command, option, part)
                        item = (block_id, None, result)
                    except Exception as error:
                        item = (block_id, f'{type(error).__name__}: {error}', None)
                    self.comm.send(item, dest=0, tag=result_tag)
                    chunks += 1
            sync = perf_counter()
            ready = self.comm.Ibarrier()
            while not ready.Test():
                sleep(.0005)
            self.wait_s = getattr(self, 'wait_s', 0.) + perf_counter() - sync
            self.gem_dynamic_stats = dict(chunks=chunks, seconds=perf_counter()-start)
            if self.rank == 0:
                if errors:
                    raise ValueError(f'{command} failed: ' + ' | '.join(errors))
                return [done[i] for i in sorted(done)]
        finally:
            self._gem_dynamic_active = False
            context=vars(self).pop('_kinetic_context',None)
            if context is not None:
                context.__exit__(None,None,None)

    def serve(self):
        while True:
            ready = self.comm.Ibarrier()
            while not ready.Test():
                sleep(.0005)
            command, option, scattered = self.comm.bcast(None, root=0)
            if command == "_gem_dynamic":
                self._run_gem_dynamic(*option)
                continue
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
        if command == 'gem_ct_batch' or (command == 'chemistry' and option in ('run','advance','replay_advance')):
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
        if command == "gem_ct_batch":
            from .gem_ct_batch import rank_batch
            if self.exchange is not None or self.workers or self.gem_worker is not None:
                raise ValueError("Rank already has chemistry")
            started = perf_counter()
            try:
                return rank_batch(option, part)
            finally:
                self.chemistry_s += perf_counter() - started
        if command == "exchange_open":
            from .exchange_reaction import ExchangeRank
            if self.exchange is not None or self.workers or self.gem_worker is not None:
                raise ValueError("Rank already has chemistry")
            self.exchange = ExchangeRank(self.rank, self.size, option, part)
            return self.exchange.report
        if command == "exchange_trial":
            started = perf_counter()
            try:
                return self.exchange.trial(option, part)
            finally:
                self.chemistry_s += perf_counter() - started
        if command in ("exchange_close","stop") and self.exchange is not None:
            self.exchange.close()
            self.exchange = None
        if command == "exchange_close":
            return
        if self.exchange is not None and command in ("chemistry","gem_open"):
            raise ValueError("Batch chemistry already bound")
        if command == 'gem_open':
            from .partitioned_reaction import ReactionWorker
            if self.workers or self.gem_worker is not None:
                raise ValueError("Chemistry already bound on this rank")
            token, config = option
            self.gem_owner = token
            self.gem_worker = ReactionWorker(self.rank, self.size)
            return self.gem_worker.load_system(config)
        if command in ('gem_close', 'stop') and self.gem_worker is not None:
            if command == 'stop' or self.gem_owner == option:
                self.gem_worker.close()
                self.gem_worker = self.gem_owner = None
        if command == 'gem_close':
            return
        if command == 'chemistry':
            if self.gem_worker is not None:
                raise ValueError("Legacy chemistry operation on a GEMS3K rank")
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
        n, symmetric, parallel_lu, *profile = option
        indptr, columns, values, *aggregation = part
        p = self.petsc
        nlocal = len(indptr)-1
        self._release_linear()
        index = p.IntType
        self.matrix = p.Mat().createAIJ(size=((nlocal,n),(nlocal,n)),
            csr=(indptr.astype(index), columns.astype(index), values), comm=self.comm)
        self.matrix.assemble()
        if aggregation:
            threshold, mode = aggregation
            if mode is not None:
                # With S = diag(A)^(-1/2), a constant physical pressure
                # corresponds to S^(-1) 1 in S A S. Boundary anchors stay in A.
                vector = self.matrix.createVecRight()
                try:
                    vector.array[:] = mode
                    vector.normalize()
                    space = p.NullSpace().create(vectors=[vector], comm=self.comm)
                    try:
                        self.matrix.setNearNullSpace(space)
                    finally:
                        space.destroy()
                finally:
                    vector.destroy()
        self.ksp = p.KSP().create(comm=self.comm)
        self.ksp.setOperators(self.matrix)
        self.ksp.setType('preonly' if parallel_lu else 'cg' if symmetric else 'gmres')
        self.ksp.getPC().setType('lu' if parallel_lu else 'gamg' if symmetric else 'asm')
        if aggregation and threshold is not None:
            _darcy_threshold(p, self.ksp.getPC(), threshold)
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
        self.ksp.setTolerances(**(profile[0] if profile else self._ksp_tolerances()))
        self.ksp.setUp()
        return list(self.matrix.getOwnershipRange())

    @staticmethod
    def _ksp_tolerances():
        import os
        if os.getenv("FRREACT_PETSC_TOLERANCE") == "historical":
            return dict(rtol=2e-14, atol=0., max_it=1200)
        return dict(rtol=1e-5, atol=1e-50, max_it=10000)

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

    def operator(self, matrix, name, *, symmetric=False, ksp_tolerances=None):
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
        pack_started = perf_counter()
        scaled = matrix.copy()
        scaled.data *= np.repeat(left, np.diff(scaled.indptr)) * right[scaled.indices]
        cuts = [i*n//self.size for i in range(self.size+1)]
        parts = []
        profile = {'class_darcy_reference':'reference_gamg',
                   'class_darcy_pressure':'darcy_gamg',
                   'static_storage_bath':'static_bath_gamg',
                   'storage_pressure_increment':'transient_storage_gamg'}.get(name)
        gamg = getattr(self,profile) if profile else None
        if gamg is not None:
            threshold, physical = gamg
            if not symmetric or type(physical) is not bool or (threshold is not None and
                    (type(threshold) is not float or not 0. <= threshold < 1.)):
                raise ValueError('Invalid GAMG controls for '+name)
            mode = np.sqrt(diagonal) if physical else None
        for a,b in zip(cuts[:-1], cuts[1:], strict=True):
            start, stop = scaled.indptr[[a,b]]
            part = (scaled.indptr[a:b+1]-start, scaled.indices[start:stop], scaled.data[start:stop])
            if gamg is not None:
                part += (threshold, mode[a:b] if physical else None)
            parts.append(part)
        operator_pack_s = perf_counter()-pack_started
        start = perf_counter()
        parallel_lu = not symmetric and self.transport_method in ('superlu-dist','superlu-dist-local')
        chosen = self._ksp_tolerances() if ksp_tolerances is None else ksp_tolerances
        if chosen not in (dict(rtol=2e-14,atol=0.,max_it=1200),dict(rtol=1e-5,atol=1e-50,max_it=10000)):
            raise ValueError('Unknown archived PETSc pressure profile')
        ranges = self.dispatch('matrix', (n,symmetric,parallel_lu,chosen), parts)
        if ranges != [[a,b] for a,b in zip(cuts[:-1],cuts[1:],strict=True)]:
            raise RuntimeError('PETSc ownership differs from registered row intervals')
        record = dict(equation=name, effective_backend='PETSc', ksp='preonly' if parallel_lu else 'cg' if symmetric else 'gmres',
                      pc='lu/superlu_dist' if parallel_lu else 'gamg' if symmetric else 'asm/local-lu/overlap-2', **chosen,
                      rows=n, matrix_nonzeros=matrix.nnz, ranks=self.size, ownership=ranges,
                      setup_and_scatter_s=perf_counter()-start, operator_pack_s=operator_pack_s,
                      solve_and_exchange_s=0., solve_dispatch_s=0., rhs_count=0,
                      max_iterations=0, convergence_reasons={}, max_true_residual_inf=0.,
                      max_true_relative_l2=0., residual_correction_solves=0)
        if gamg is not None:
            record[profile] = dict(threshold=threshold, physical_constant=physical)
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
            dispatch_start = perf_counter()
            answer = self.dispatch('solve', parts=[(scaled_rhs[a:b],amplitudes) for a,b in ranges])
            record['solve_dispatch_s'] += perf_counter()-dispatch_start
            _, reasons, iters = answer[0]

            result = right[:,None]*np.concatenate([row[0] for row in answer], axis=0)
            residual = matrix @ result - block
            norm = np.linalg.norm(residual,axis=0)/np.maximum(np.linalg.norm(block,axis=0),1e-300)
            # Refine only columns failing an independent unscaled equation check.
            # PETSc starts each correction at native defaults as well.
            if not parallel_lu and record['rtol'] == 1e-5 and all(r > 0 for r in reasons):
                for _ in range(2):
                    active = np.flatnonzero(norm > 1.e-10)
                    if not active.size:
                        break
                    correction = -left[:,None]*residual[:,active]
                    scale = np.max(np.abs(correction),axis=0)
                    scale[scale==0.] = 1.
                    before = perf_counter()
                    repair = self.dispatch('solve',parts=[(correction[a:b],scale) for a,b in ranges])
                    record['solve_dispatch_s'] += perf_counter()-before
                    record['residual_correction_solves'] += int(active.size)
                    _, repair_reasons, repair_iters = repair[0]
                    reasons = [*reasons,*repair_reasons]
                    iters = [*iters,*repair_iters]
                    if any(r <= 0 for r in repair_reasons):
                        break
                    result[:,active] += right[:,None]*np.concatenate([row[0] for row in repair],axis=0)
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
                message = f'{name} PETSc KSP divergence {reasons}, iterations {iters}'
                failure = {'class_darcy_pressure': DarcyDivergence,
                           'static_storage_bath': StorageDivergence,
                           'storage_pressure_increment': StorageDivergence}.get(name)
                if failure:
                    raise failure(message, matrix, rhs, result.reshape(rhs.shape),
                                  reasons, iters, record)
                raise ValueError(message)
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
        packed = perf_counter()
        result=self.dispatch('transport_interval',(cuts,steps,h),parts)
        dispatched = perf_counter()
        first=result[0]
        record.update(substeps_on_row_owners=steps, rhs_count=steps*x.shape[1],
                      max_iterations=first['iterations'],convergence_reasons=first['reasons'],
                      max_true_residual_inf=first['inf'],max_true_relative_l2=first['norm'],
                      max_local_scaled_defect=first['scaled_defect'],
                      transport_pack_s=packed-started,
                      transport_dispatch_s=dispatched-packed,
                      solve_and_exchange_s=perf_counter()-started)
        for key in ('component_relative_residual','component_final_relative_residual',
                    'component_local_scaled_defect','component_final_local_scaled_defect',
                    'component_correction_magnitude','component_relative_correction',
                    'component_final_correction','component_final_relative_correction',
                    'flux','backward_limit','update_limit','diagnostic_s'):
            if key in first:
                record[key]=first[key]
        timings={key:max(row[key] for row in result) for key in ('rhs_s','solve_s','check_s')}
        return np.concatenate([r['x'] for r in result]),np.sum([r['exported'] for r in result],axis=0),timings

    def solve(self, matrix, rhs, name, *, symmetric=False, ksp_tolerances=None):
        solve, record = self.operator(matrix, name, symmetric=symmetric,ksp_tolerances=ksp_tolerances)
        return solve(rhs), record

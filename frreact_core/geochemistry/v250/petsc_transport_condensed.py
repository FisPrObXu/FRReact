"""Eliminate diagonal film rows locally and check every original water balance."""
from time import perf_counter

import numpy as np
from mpi4py import MPI
from scipy import sparse

from .petsc_coupling import CoupledWorld
from .petsc_transport_groups import ComponentGroupWorld
from .petsc_transport_interval import NeighborRows
from .transport_diagnostics import ComponentDiagnostics, copy_to_record, merge_component_results


def partitions(matrix, x, volume, addition, discharge, mobile, ranks, condensed):
    """Assign each film and its entire original balance to its mobile row owner."""
    n = len(volume)
    size = mobile if condensed else n
    cuts = [i*size//ranks for i in range(ranks+1)]
    reduced = matrix
    if condensed:
        film_mobile = matrix[mobile:, :mobile]
        mobile_film = matrix[:mobile, mobile:].T.tocsr()
        film_diagonal = matrix[mobile:, mobile:]
        if (film_diagonal.nnz != n-mobile or not np.all(film_diagonal.diagonal() > 0)
                or not np.all(np.diff(film_mobile.indptr) == 1)
                or not np.array_equal(mobile_film.indptr, film_mobile.indptr)
                or not np.array_equal(mobile_film.indices, film_mobile.indices)):
            raise ValueError('Expected positive diagonal film block and one paired mobile contact per film')
        parent = film_mobile.indices
        diagonal = film_diagonal.diagonal()
        reduced = matrix[:mobile, :mobile].copy()
        correction = np.bincount(parent, weights=mobile_film.data*(film_mobile.data/diagonal), minlength=mobile)
        reduced.setdiag(reduced.diagonal()-correction)
        reduced.sort_indices()
    pieces = []
    for first, last in zip(cuts[:-1], cuts[1:]):
        body = np.arange(first, last)
        block = reduced[first:last]
        diag = reduced.diagonal()[first:last]
        if not np.all(diag > 0):
            raise ValueError('Nonpositive PETSc row scaling')
        scaled = block.data*np.repeat(1./diag, np.diff(block.indptr))
        factor = (block.indptr, block.indices, scaled)
        if not condensed:
            data = (x[first:last], volume[first:last], addition[first:last], discharge[first:last],
                    block.indptr, block.indices, block.data, diag)
        else:
            film = np.flatnonzero((parent >= first) & (parent < last))
            ids = np.r_[body, film+mobile]
            original = matrix[ids]
            required = np.unique(original.indices[original.indices < mobile])
            film_cols = original.indices >= mobile
            indices = np.empty_like(original.indices)
            indices[~film_cols] = np.searchsorted(required, original.indices[~film_cols])
            indices[film_cols] = len(required)+np.searchsorted(film, original.indices[film_cols]-mobile)
            mapped = sparse.csr_matrix((original.data, indices, original.indptr), shape=(len(ids),len(required)+len(film)))
            data = (x[ids],volume[ids],addition[ids],discharge[ids],diag,parent[film]-first,
                    film_mobile.data[film],mobile_film.data[film]/diagonal[film],diagonal[film],required,mapped)
        pieces.append((body if not condensed else ids, factor, data))
    return cuts, pieces


def advance_condensed(world, cuts, steps, h, data, *, track_diagnostics=True):
    x, volume, addition, discharge, diag, parent, film_mobile, mobile_ratio, film_diag, required, equation = data
    count = x.shape[1]
    mobile = len(diag)
    absolute = abs(equation)
    halo = NeighborRows(world.comm, cuts, required, count)
    neighbors = np.empty((equation.shape[1], count))
    size = ((mobile, cuts[-1]), (None, count))
    rhs_mat = world.petsc.Mat().createDense(size, comm=world.comm)
    sol = world.petsc.Mat().createDense(size, comm=world.comm)
    peak = 0.
    exported = np.zeros(count)
    amplitudes = np.empty(count)
    rhs_s = solve_s = check_s = inf_norm = 0.
    reasons = {}
    iterations = 0
    relative_l2 = 0.
    totals = np.empty((2,count))
    diagnostics = (ComponentDiagnostics(world.comm, x, volume, addition, discharge, steps)
                   if track_diagnostics else None)
    try:
        rhs_mat.assemble()
        sol.assemble()
        for _ in range(steps):
            start = perf_counter()
            rhs = volume[:,None]*x+addition
            reduced = rhs[:mobile].copy()
            np.add.at(reduced,parent,-mobile_ratio[:,None]*rhs[mobile:])
            scaled = reduced/diag[:,None]
            world.comm.Allreduce(np.max(np.abs(scaled),axis=0), amplitudes, op=MPI.MAX)
            amplitudes[amplitudes==0.] = 1.
            rhs_mat.getDenseArray()[:] = scaled/amplitudes
            rhs_s += perf_counter()-start
            start = perf_counter()
            world.ksp.matSolve(rhs_mat,sol)
            reason = int(world.ksp.getConvergedReason())
            reasons[str(reason)] = reasons.get(str(reason),0)+count
            iterations = max(iterations,world.ksp.getIterationNumber())
            solve_s += perf_counter()-start
            start = perf_counter()
            previous = x.copy()
            x[:mobile] = sol.getDenseArray()*amplitudes
            x[mobile:] = (rhs[mobile:]-film_mobile[:,None]*x[parent])/film_diag[:,None]
            neighbors[:len(required)] = halo.exchange(x[:mobile])
            neighbors[len(required):] = x[mobile:]
            defect = equation @ neighbors-rhs
            scale = absolute @ np.abs(neighbors)+np.abs(rhs)
            ratio = np.abs(defect)/np.maximum(scale,1e-300)
            valid = reason>0 and np.isfinite(ratio).all() and np.isfinite(x).all()
            if diagnostics is not None:
                step_diag = diagnostics.update(previous, x, rhs, defect, ratio, addition, h, valid=valid)
                step_peak = float(np.max(step_diag['scaled_defect']))
                peak = max(peak,step_peak)
                if step_peak > 1e-9:
                    raise ValueError(f'Uncondensed finite-volume residual {step_peak}')
                relative_l2 = max(relative_l2,float(np.max(step_diag['residual_relative'])))
                inf_norm = max(inf_norm,float(np.max(step_diag['residual_abs_max'])))
            else:
                step_peak = world.comm.allreduce(float(np.max(ratio)) if valid else np.inf, op=MPI.MAX)
                peak = max(peak,step_peak)
                if step_peak > 1e-9:
                    raise ValueError(f'Uncondensed finite-volume residual {step_peak}')
                world.comm.Allreduce(np.stack(((defect*defect).sum(axis=0),(rhs*rhs).sum(axis=0))),totals,op=MPI.SUM)
                relative_l2 = max(relative_l2,float((np.sqrt(totals[0])/np.maximum(np.sqrt(totals[1]),1.e-300)).max()))
                inf_norm = max(inf_norm,float(np.abs(defect).max()))
            exported += h*(discharge @ x)
            check_s += perf_counter()-start
        result = dict(x=x,exported=exported,scaled_defect=peak,norm=relative_l2,inf=inf_norm,reasons=reasons,iterations=iterations,
                    rhs_s=rhs_s,solve_s=solve_s,check_s=check_s)
        if diagnostics is not None:
            result.update(diagnostics.finish(x))
        return result
    finally:
        sol.destroy()
        rhs_mat.destroy()


class CondensedTransportWorld(ComponentGroupWorld):
    """Use the reduced PETSc system while retaining the original phase and row IDs."""
    def _local(self, command, option, part):
        if command != 'condensed_transport':
            return super()._local(command,option,part)
        cuts,steps,h,ranks_per_group = option
        comm = self.comm.Split(self.rank//ranks_per_group,self.rank)
        local = CoupledWorld(comm)
        try:
            ids,factor,data = part
            start = perf_counter()
            owned = local._assemble((cuts[-1],False,True),factor)
            if owned != cuts[local.rank:local.rank+2]:
                raise ValueError('PETSc mobile row ownership differs from the film partition')
            setup = perf_counter()-start
            result = advance_condensed(local,cuts,steps,h,data)
            return result | dict(ids=ids,setup_s=setup)
        finally:
            local._release_linear()
            comm.Free()

    def transport_interval(self,matrix,x,volume,inlet,discharge,h,steps,record):
        if self.current is not record or record['equation'] != 'mobile_interface_transport':
            raise ValueError('The active transport matrix has changed')
        start = perf_counter()
        groups = self.component_groups
        width = self.size//groups
        count = x.shape[1]
        columns = [i*count//groups for i in range(groups+1)]
        original = matrix.tocsr()
        original.sum_duplicates()
        original.sort_indices()
        parts = []
        try:
            for lo,hi in zip(columns[:-1],columns[1:]):
                cuts,members = partitions(original,x[:,lo:hi],volume,inlet[:,lo:hi],discharge,
                                          self.mobile_rows,width,True)
                parts.extend(members)
        except ValueError as error:
            # A changed water layout can still use the certified full PETSc equations.
            record.update(film_condensation=False,full_matrix_reason=str(error))
            return super().transport_interval(matrix,x,volume,inlet,discharge,h,steps,record)
        results = self.dispatch('condensed_transport',(cuts,steps,h,width),parts)
        final = np.empty_like(x)
        exported = np.zeros(count)
        reasons = {}
        for group,(lo,hi) in enumerate(zip(columns[:-1],columns[1:])):
            members = results[group*width:(group+1)*width]
            for result in members:
                final[result['ids'],lo:hi] = result['x']
                exported[lo:hi] += result['exported']
            for reason,calls in members[0]['reasons'].items():
                reasons[reason] = reasons.get(reason,0)+calls
        merged = merge_component_results(
            [results[group*width] for group in range(groups)], columns, steps)
        merged['diagnostic_s'] = max(r.get('diagnostic_s', 0.) for r in results)
        record.update(film_condensation=True,mobile_rows=cuts[-1],eliminated_film_rows=len(x)-cuts[-1],
                      verified_original_rows=len(x),component_groups=groups,ranks_per_component_group=width,
                      component_column_boundaries=columns,subgroup_row_boundaries=cuts,
                      subgroup_setup_s=max(r['setup_s'] for r in results),substeps_on_row_owners=steps,
                      rhs_count=steps*count,convergence_reasons=reasons,max_iterations=max(r['iterations'] for r in results),
                      max_true_residual_inf=max(r['inf'] for r in results),max_true_relative_l2=max(r['norm'] for r in results),
                      max_local_scaled_defect=max(r['scaled_defect'] for r in results),solve_and_exchange_s=perf_counter()-start)
        copy_to_record(record, merged)
        return final,exported,{name:max(r[name] for r in results) for name in ('rhs_s','solve_s','check_s')}

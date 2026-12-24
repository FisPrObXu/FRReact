"""Evaluate backward Euler about a PETSc stationary solution and reuse exact fixed points."""
from time import perf_counter

import numpy as np
from mpi4py import MPI
from scipy import sparse

from .petsc_coupling import CoupledWorld
from .petsc_transport_condensed import CondensedTransportWorld, advance_condensed, partitions
from .petsc_transport_interval import NeighborRows
from .transport_diagnostics import ComponentDiagnostics


def centered_tail(world,cuts,steps,h,data,center,rebuild_factor):
    x,volume,source,discharge,diag,parent,film_mobile,mobile_ratio,film_diag,required,A=data
    comm=world.comm
    mobile=len(diag)
    columns=x.shape[1]
    halo=NeighborRows(comm,cuts,required,columns)
    adjacent=np.empty((A.shape[1],columns))
    profile_times=dict(halo_exchange_s=0., rhs_allreduce_s=0., direct_solve_s=0., row_residual_collectives_s=0., repeat_collective_s=0.)
    exact_checks=[]
    profile_times["width_change_factor_s"]=0.
    def fill(field):
        started=perf_counter()
        adjacent[:len(required)]=halo.exchange(field[:mobile])
        profile_times['halo_exchange_s']+=perf_counter()-started
        adjacent[len(required):]=field[mobile:]
        return adjacent
    wide=np.longdouble
    if np.finfo(wide).nmant<=np.finfo(float).nmant:
        raise ValueError('Extended precision is required for the stationary residual')
    offset=np.asarray(source.astype(wide)+volume.astype(wide)[:,None]*center-A.astype(wide)@fill(center).astype(wide),dtype=float)
    chosen=None
    exported=np.zeros(columns)
    peak=worst_norm=0.
    totals=np.empty((2,columns))
    size=((mobile,cuts[-1]),(None,columns))
    rhs_mat=world.petsc.Mat().createDense(size,comm=comm)
    sol=world.petsc.Mat().createDense(size,comm=comm)
    active=np.arange(columns)
    selected=slice(None)
    maxvec=np.empty(columns)
    executed_rhs=0
    absmatrix=abs(A)
    repeats=iterations=0
    reasons={}
    rhs_s=solve_s=check_s=worst_inf=0.
    diagnostics=ComponentDiagnostics(comm,x,volume,source,discharge,steps)
    try:
        rhs_mat.assemble()
        sol.assemble()
        for step in range(steps):
            started=perf_counter()
            if chosen is None and step%128==0:
                nonzero_center=center!=0.
                safe=np.all(np.abs((x-center)[nonzero_center])<=.25*np.abs(center[nonzero_center]))
                if comm.allreduce(bool(safe),op=MPI.LAND):
                    chosen=step
            before=x.view(np.uint64).copy() if chosen is not None and (step+1)%64==0 else None
            original_rhs=volume[:,None]*x+source
            delta_rhs=original_rhs[:,selected] if chosen is None else (
                volume[:,None]*(x[:,selected]-center[:,selected])+offset[:,selected])
            reduced=delta_rhs[:mobile].copy()
            np.add.at(reduced,parent,-mobile_ratio[:,None]*delta_rhs[mobile:])
            scaled=reduced/diag[:,None]
            measured=perf_counter()
            comm.Allreduce(np.max(np.abs(scaled),axis=0),maxvec,op=MPI.MAX)
            profile_times['rhs_allreduce_s']+=perf_counter()-measured
            maxvec[maxvec==0.]=1.
            rhs_mat.getDenseArray()[:]=scaled/maxvec
            rhs_s+=perf_counter()-started
            started=perf_counter()
            world.ksp.matSolve(rhs_mat,sol)
            profile_times['direct_solve_s']+=perf_counter()-started
            reason=int(world.ksp.getConvergedReason())
            executed_rhs+=len(active)
            reasons[str(reason)]=reasons.get(str(reason),0)+len(active)
            iterations=max(iterations,world.ksp.getIterationNumber())
            previous=x.copy()
            body=sol.getDenseArray()*maxvec
            x[:mobile,selected]=body if chosen is None else center[:mobile,selected]+body
            film=(delta_rhs[mobile:]-film_mobile[:,None]*body[parent])/film_diag[:,None]
            x[mobile:,selected]=film if chosen is None else center[mobile:,selected]+film
            solve_s+=perf_counter()-started
            started=perf_counter()
            near=fill(x)
            residual=A@near-original_rhs
            scale=absmatrix@np.abs(near)+np.abs(original_rhs)
            ratio=np.abs(residual)/np.maximum(scale,1e-300)
            valid=reason>0 and np.isfinite(x).all() and np.isfinite(ratio).all()
            measured=perf_counter()
            step_diag=diagnostics.update(previous,x,original_rhs,residual,ratio,source,h,valid=valid)
            profile_times['row_residual_collectives_s']+=perf_counter()-measured
            peak=max(peak,float(np.max(step_diag['scaled_defect'])))
            if peak>1e-9:raise ValueError(f'Original finite-volume row residual {peak}')
            worst_norm=max(worst_norm,float(np.max(step_diag['residual_relative'])))
            worst_inf=max(worst_inf,float(np.max(step_diag['residual_abs_max'])))
            outlet=h*(discharge@x)
            exported+=outlet
            same_columns=None
            if before is not None:
                measured=perf_counter()
                same_columns=np.all(before==x.view(np.uint64),axis=0).astype(np.uint8)
                comm.Allreduce(MPI.IN_PLACE,same_columns,op=MPI.MIN)
                profile_times['repeat_collective_s']+=perf_counter()-measured
                exact_checks.append(dict(step=step+1,exact=same_columns.tolist()))
            if same_columns is not None and same_columns.any():
                # The factor, operator, substep, source and stationary state are fixed for this call.
                # Only retire columns that reproduce every mobile and film row on every owner.
                remaining=active[~same_columns[active].astype(bool)]
                if not len(remaining):
                    repeats=steps-step-1
                    diagnostics.repeat(repeats)
                    for _ in range(repeats):
                        exported+=outlet
                    check_s+=perf_counter()-started
                    break
                if len(remaining)!=len(active) and step+1<steps:
                    active=remaining
                    selected=active
                    measured=perf_counter()
                    # This SuperLU_DIST solve object is tied to the first dense RHS width.
                    rebuild_factor()
                    profile_times['width_change_factor_s']+=perf_counter()-measured
                    rhs_mat.destroy()
                    sol.destroy()
                    size=((mobile,cuts[-1]),(None,len(active)))
                    rhs_mat=world.petsc.Mat().createDense(size,comm=comm)
                    sol=world.petsc.Mat().createDense(size,comm=comm)
                    rhs_mat.assemble()
                    sol.assemble()
                    maxvec=np.empty(len(active))
            check_s+=perf_counter()-started
        profile_times.update(rhs_total_s=rhs_s, solve_and_reconstruct_s=solve_s, row_checks_s=check_s)
        chosen=steps if chosen is None else chosen
        result=dict(x=x,exported=exported,scaled_defect=peak,norm=worst_norm,inf=worst_inf,iterations=iterations,reasons=reasons,
                    profile_times=profile_times,exact_checks=exact_checks,executed_rhs=executed_rhs,
                    rhs_s=rhs_s,solve_s=solve_s,check_s=check_s,ordinary_steps=chosen,centered_solves=steps-chosen-repeats,repeated=repeats)
        result.update(diagnostics.finish(x))
        return result
    finally:
        sol.destroy()
        rhs_mat.destroy()


class CenteredTransportWorld(CondensedTransportWorld):
    """Build the stationary and transient PETSc systems on the same row owners."""
    minimum_centered_substeps=8192

    def transport_interval(self,matrix,x,volume,inlet,discharge,h,steps,record):
        self._centered_inputs=(matrix,x,volume,inlet,discharge) if steps>=self.minimum_centered_substeps else None
        record.update(centered_transport=False,minimum_centered_substeps=self.minimum_centered_substeps)
        self._group_work=[]
        try:
            result=super().transport_interval(matrix,x,volume,inlet,discharge,h,steps,record)
            if self._group_work:
                executed=sum(g['executed_rhs'] for g in self._group_work)
                record.update(centered_transport=True,centered_groups=self._group_work,logical_substep_rhs=record['rhs_count'],
                              executed_substep_rhs=executed,reused_substep_rhs=record['rhs_count']-executed,
                              stationary_rhs=x.shape[1])
            return result
        finally:
            self._centered_inputs=None

    def dispatch(self,command,option=None,parts=None):
        if command!='condensed_transport' or self._centered_inputs is None:
            return super().dispatch(command,option,parts)
        try:
            return self._dispatch_centered(option,parts)
        except (ValueError,ArithmeticError) as error:
            # The immutable original partitions are still available on the coordinator.
            self.current['ordinary_transport_reason']=str(error)
            return super().dispatch(command,option,parts)

    def _dispatch_centered(self,option,parts):
        original,x,volume,inlet,discharge=self._centered_inputs
        stationary=original.tocsr()-sparse.diags(volume)
        cuts,steps,h,width=option
        groups=self.component_groups
        joined=[]
        for group in range(groups):
            lo,hi=group*x.shape[1]//groups,(group+1)*x.shape[1]//groups
            boundary,seed=partitions(stationary,x[:,lo:hi],np.zeros_like(volume),inlet[:,lo:hi],discharge,
                                     self.mobile_rows,width,True)
            if boundary!=cuts:
                raise ValueError('Stationary and transient factors have different row partitions')
            joined.extend(zip(seed,parts[group*width:(group+1)*width],strict=True))
        results=super().dispatch('centered_transport',option,joined)
        self._group_work=[r['work'] for r in results[::width]]
        for group, work in enumerate(self._group_work):
            ranks=results[group*width:(group+1)*width]
            work['max_rank_timing_s']={key:max(r['profile_times'][key] for r in ranks)
                                       for key in ranks[0]['profile_times']}
            work['exact_column_checks']=ranks[0]['exact_checks']
        return results

    def _local(self,command,option,part):
        if command!='centered_transport':
            return super()._local(command,option,part)
        cuts,steps,h,width=option
        comm=self.comm.Split(self.rank//width,self.rank)
        local=CoupledWorld(comm)
        try:
            seed,transient=part
            ids,factor,data=transient
            if not np.array_equal(ids,seed[0]):
                raise ValueError('Stationary and transient water IDs differ')
            start=perf_counter()
            for item in (seed,transient):
                owned=local._assemble((cuts[-1],False,True),item[1])
                if owned!=cuts[local.rank:local.rank+2]:
                    raise ValueError('PETSc ownership changed in centered transport')
                if item is seed:
                    stationary=advance_condensed(local,cuts,1,h,item[2],track_diagnostics=False)
            setup=perf_counter()-start
            def rebuild_factor():
                owned=local._assemble((cuts[-1],False,True),factor)
                if owned!=cuts[local.rank:local.rank+2]:
                    raise ValueError('PETSc ownership changed after narrowing the dense solve')

            result=centered_tail(local,cuts,steps,h,data,stationary['x'],rebuild_factor)
            work={key:result[key] for key in ('ordinary_steps','centered_solves','repeated','executed_rhs')}
            work.update(columns=data[0].shape[1],stationary_defect=stationary['scaled_defect'],
                        stationary_convergence_reasons=stationary['reasons'])
            return result | dict(ids=ids,setup_s=setup,work=work)
        finally:
            local._release_linear()
            comm.Free()

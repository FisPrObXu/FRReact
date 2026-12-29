"""Iterative refinement on PETSc transport row owners, including halo corrections."""
from time import perf_counter
import numpy as np
from scipy.sparse import csr_matrix

from .distributed_refinement import Residual,RefinedWorld,digest
from .gem_system import require
from . import gem_numerics as controls


class ConservativeWorld(RefinedWorld):
    def transport_interval(self,matrix,x,volume,inlet,discharge,h,steps,record):
        final,out,timing=super().transport_interval(matrix,x,volume,inlet,discharge,h,steps,record)
        if record.get('trace_scaling'):
            # Sum the tiny exports across owners before rounding to mol.
            mask=np.asarray(record['trace_scaling'][-1]['powers'])>0
            out[mask]=np.asarray(record['flux']['exported_mol'])[mask]
        return final,out,timing

    def _local(self,command,option,part):
        if command=='transport_interval':
            if len(option)==4:
                require(option[3]==controls.TRACE_TRANSPORT and not self.bounded_ct,
                        'Invalid trace transport controls')
                return integrate(self,option[:3],part,scale_trace=True)
            return integrate(self,option,part)
        return super()._local(command,option,part)

    def dispatch(self,command,option=None,parts=None):
        trace=command=='transport_interval' and getattr(self,'trace_transport',False)
        if trace:
            option=(*option,controls.TRACE_TRANSPORT)
        results=super().dispatch(command,option,parts)
        if command=='transport_interval':
            first=results[0]
            require(all(r['binary']==first['binary'] and r['passes']==first['passes'] for r in results),
                    'Different residual library or iteration count')
            if trace:
                require(all(r['trace_scaling']==first['trace_scaling'] for r in results),
                        'Inconsistent transport column scales')
                self.current.update(trace_transport=controls.TRACE_TRANSPORT,trace_scaling=first['trace_scaling'])
            if self.bounded_ct:
                self.current.update(numerics=controls.BOUNDED,relative_limit=controls.LINEAR)
            self.current.update(refinement='binary128-halo-v1',passes=first['passes'],
                                binary_sha256=first['binary'],
                                solution_sha256=digest(np.concatenate([r['x'] for r in results])))
            for key in ('component_relative_residual','component_final_relative_residual',
                        'component_local_scaled_defect','component_final_local_scaled_defect',
                        'component_correction_magnitude','component_relative_correction',
                        'component_final_correction','component_final_relative_correction',
                        'flux','backward_limit','update_limit'):
                if key in first:
                    self.current[key]=first[key]
        return results


def _trace_shifts(peak, powers):
    """Keep small columns in range before volume products and squared norms.

    Powers accumulate during an interval. Reserve 64 exponent bits at the top
    and leave ordinary columns and exact zeros alone.
    """
    exponent=np.frexp(peak)[1]
    return np.where((peak>0) & (exponent < -256),np.minimum(-exponent,960-powers),0)


def integrate(world, option, parts, *, scale_trace=False):
    # Importing thermodynamic tables and reviewing plans does not require
    # MPI. Load it only when a worker begins distributed transport.
    from mpi4py import MPI
    from .petsc_transport_interval import NeighborRows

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
    def allsum(values):
        out=np.empty_like(values,dtype=float)
        comm.Allreduce(np.ascontiguousarray(values,dtype=float),out,op=MPI.SUM)
        return out
    def allmax(values):
        out=np.empty_like(values,dtype=float)
        comm.Allreduce(np.ascontiguousarray(values,dtype=float),out,op=MPI.MAX)
        return out
    try:
        b.assemble()
        solution.assemble()
        amplitudes = np.empty(count)
        totals = np.empty((2,count))
        exported = np.zeros(count)
        exported_abs = np.zeros(count)
        maxima = np.zeros(2)
        global_max = np.empty(2)
        worst_ratio = 0.
        worst_inf = 0.
        worst_norm = 0.
        reasons = {}
        iterations = 0
        rhs_time = solve_time = check_time = 0.
        # Keep the original unscaled CSR on the owning ranks. Extra rows
        # in this local residual workspace are zero rows for ghost unknowns.
        own=halo.owned_positions
        padded=np.zeros(len(required)+1,dtype=ptr.dtype)
        padded[own+1]=np.diff(ptr)
        csr=csr_matrix((coefficients,indices,np.cumsum(padded)),shape=(len(required),)*2)
        error=None
        try:
            work=Residual(csr,np.zeros_like(halo.values))
        except Exception as exc:
            error=str(exc)
        failed=comm.allgather(error)
        require(not any(e is not None for e in failed),'Residual setup failed '+str(failed))
        passes=[]
        initial_inventory=allsum(volume@x)
        initial_abs=allsum(np.sum(np.abs(volume[:,None]*x),axis=0))
        addition_sum=addition.sum(axis=0)
        addition_abs=allsum(np.sum(np.abs(addition),axis=0))
        component_relative_max=np.zeros(count)
        component_scaled_max=np.zeros(count)
        component_final_relative=np.zeros(count)
        component_final_scaled=np.zeros(count)
        component_correction_max=np.zeros(count)
        component_relative_correction_max=np.zeros(count)
        component_final_correction=np.zeros(count)
        component_final_relative_correction=np.zeros(count)
        cumulative_flux_error=np.zeros(count)
        max_substep_flux_error=np.zeros(count)
        max_substep_flux_relative=np.zeros(count)
        substep_flux_errors=[]
        powers=np.zeros(count,dtype=np.int32)
        scaling=[]
        for substep in range(steps):
            start=perf_counter()
            if scale_trace:
                # The same scale applies to all owners, including the inlet
                # and remote rows exchanged during every refinement pass.
                peak=allmax(np.maximum(np.max(np.abs(x),axis=0),
                                       np.max(np.abs(addition)/volume[:,None],axis=0)))
                shifts=_trace_shifts(peak,powers)
                if shifts.any():
                    powers+=shifts
                    x=np.ldexp(x,shifts)
                    addition=np.ldexp(addition,shifts)
                    addition_sum=addition.sum(axis=0)
                    addition_abs=allsum(np.sum(np.abs(addition),axis=0))
                    # Keep the entire mass ledger in the same coordinates as
                    # the field. Rebuild first-step products before underflow.
                    if substep==0:
                        initial_inventory=allsum(volume@x)
                        initial_abs=allsum(np.sum(np.abs(volume[:,None]*x),axis=0))
                    else:
                        for total in (initial_inventory,initial_abs,cumulative_flux_error,
                                      max_substep_flux_error,exported,exported_abs):
                            np.ldexp(total,shifts,out=total)
                    scaling.append(dict(substep=substep+1,powers=powers.tolist()))
            x_before=x.copy()
            rhs=volume[:,None]*x+addition
            work.b[own]=rhs
            work.high.fill(0.)
            work.low.fill(0.)
            work.r[:]=work.b
            rhs_time+=perf_counter()-start
            start=perf_counter()
            attempt_abs_local=np.zeros(count)
            attempt_rel_local=np.zeros(count)
            final_abs_local=np.zeros(count)
            final_rel_local=np.zeros(count)
            last_component_relative=np.zeros(count)
            for attempt in range(7):
                scaled=left[:,None]*work.r[own]
                comm.Allreduce(np.max(np.abs(scaled),axis=0),amplitudes,op=MPI.MAX)
                amplitudes[amplitudes==0.]=1.
                b.getDenseArray()[:,:]=scaled/amplitudes
                world.ksp.matSolve(b,solution)
                reason=int(world.ksp.getConvergedReason())
                step=solution.getDenseArray()*amplitudes
                iterations=max(iterations,world.ksp.getIterationNumber())
                reasons[str(reason)]=reasons.get(str(reason),0)+count
                update=halo.exchange(step)
                previous=work.high[own]
                error=None
                try:
                    require(reason>0,'PETSc failed during transport refinement')
                    work.add(update)
                except Exception as exc:
                    error=str(exc)
                failed=comm.allgather(error)
                require(not any(e is not None for e in failed),'Transport correction failed '+str(failed))
                changed=not np.array_equal(previous,work.high[own])
                delta=work.high[own]-previous
                abs_delta=np.abs(delta)
                local_abs=np.max(abs_delta,axis=0)
                denom=np.maximum(np.abs(previous),np.abs(work.high[own]))
                local_rel=np.max(np.divide(abs_delta,denom,out=np.zeros_like(abs_delta),where=denom>0),axis=0)
                attempt_abs_local=np.maximum(attempt_abs_local,local_abs)
                attempt_rel_local=np.maximum(attempt_rel_local,local_rel)
                final_abs_local=local_abs
                final_rel_local=local_rel
                comm.Allreduce(np.stack((np.sum(work.r**2,axis=0),np.sum(rhs**2,axis=0))),
                               totals,op=MPI.SUM)
                last_component_relative=np.sqrt(totals[0])/np.maximum(np.sqrt(totals[1]),1.e-300)
                worst=float(np.max(last_component_relative))
                if world.bounded_ct:
                    changed=not controls.small_update(previous,work.high[own])
                limit=controls.LINEAR if world.bounded_ct else 1.e-24
                if attempt>=1 and not comm.allreduce(changed,op=MPI.LOR) and worst<limit:
                    passes.append(attempt+1)
                    x=work.high[own]
                    break
            else:
                raise ValueError('No stable binary64 transport return')
            solve_time += perf_counter()-start
            component_relative_max=np.maximum(component_relative_max,last_component_relative)
            component_final_relative=last_component_relative
            correction_local=np.stack((attempt_abs_local,attempt_rel_local,
                                       final_abs_local,final_rel_local))
            correction_global=allmax(correction_local)
            if scaling:
                correction_global[[0,2]]=np.ldexp(correction_global[[0,2]],-powers)
            component_correction_max=np.maximum(component_correction_max,correction_global[0])
            component_relative_correction_max=np.maximum(component_relative_correction_max,correction_global[1])
            component_final_correction=correction_global[2]
            component_final_relative_correction=correction_global[3]
            start = perf_counter()
            neighbors = halo.exchange(x)
            residual = operator @ neighbors-rhs
            scale = absolute @ np.abs(neighbors)+np.abs(rhs)
            ratio = np.abs(residual)/np.maximum(scale,1e-300)
            valid = reason>0 and np.isfinite(x).all() and np.isfinite(ratio).all()
            physical_residual=np.ldexp(residual,-powers) if scaling else residual
            maxima[:] = (float(ratio.max()) if valid else np.inf, np.max(np.abs(physical_residual)))
            comm.Allreduce(maxima,global_max,op=MPI.MAX)
            if global_max[0]>1e-9:
                row,col = np.unravel_index(np.argmax(ratio),ratio.shape)
                local = (maxima[0],boundaries[world.rank]+int(row),int(col),reason)
                defect,index,component,why = max(comm.allgather(local))
                raise ValueError(f'Implicit transport residual {defect:.3g} at row {index}, component {component}, KSP {why}')
            component_scaled=allmax(np.max(ratio,axis=0))
            component_scaled_max=np.maximum(component_scaled_max,component_scaled)
            component_final_scaled=component_scaled
            local_norms = np.stack((np.sum(residual*residual,axis=0),np.sum(rhs*rhs,axis=0)))
            comm.Allreduce(local_norms,totals,op=MPI.SUM)
            norm = np.sqrt(totals[0])/np.maximum(np.sqrt(totals[1]),1.e-300)
            worst_ratio=max(worst_ratio,global_max[0])
            worst_inf=max(worst_inf,global_max[1])
            worst_norm=max(worst_norm,norm.max())
            export_local=h*(discharge @ x)
            delta_inventory_local=volume@(x-x_before)
            scale_local=(np.sum(np.abs(volume[:,None]*(x-x_before)),axis=0)+
                         np.sum(np.abs(addition),axis=0)+np.abs(export_local))
            step_totals=allsum(np.stack((delta_inventory_local,export_local,
                                         addition_sum,scale_local)))
            step_error=step_totals[0]+step_totals[1]-step_totals[2]
            step_scale=step_totals[3]
            step_relative=np.abs(step_error)/np.maximum(step_scale,1.e-300)
            cumulative_flux_error+=step_error
            max_substep_flux_error=np.maximum(max_substep_flux_error,np.abs(step_error))
            max_substep_flux_relative=np.maximum(max_substep_flux_relative,step_relative)
            substep_flux_errors.append(np.ldexp(step_error,-powers).tolist() if scaling else step_error.tolist())
            exported += export_local
            exported_abs += np.abs(export_local)
            check_time += perf_counter()-start
        final_inventory=allsum(volume@x)
        final_abs=allsum(np.sum(np.abs(volume[:,None]*x),axis=0))
        inlet_total=allsum(steps*addition_sum)
        exported_total=allsum(exported)
        exported_abs_total=allsum(exported_abs)
        full_error=final_inventory-initial_inventory+exported_total-inlet_total
        full_scale=initial_abs+final_abs+steps*addition_abs+exported_abs_total
        full_relative=np.abs(full_error)/np.maximum(full_scale,1.e-300)
        cumulative_relative=np.abs(cumulative_flux_error)/np.maximum(full_scale,1.e-300)
        if scaling:
            x=np.ldexp(x,-powers)
            for total in (initial_inventory,final_inventory,inlet_total,exported_total,exported,
                          full_error,cumulative_flux_error,max_substep_flux_error,full_scale):
                np.ldexp(total,-powers,out=total)
        flux=dict(initial_inventory_mol=[float(v) for v in initial_inventory],
                  final_inventory_mol=[float(v) for v in final_inventory],
                  inlet_mol=[float(v) for v in inlet_total],
                  exported_mol=[float(v) for v in exported_total],
                  full_step_error_mol=[float(v) for v in full_error],
                  full_step_relative_error=[float(v) for v in full_relative],
                  cumulative_error_mol=[float(v) for v in cumulative_flux_error],
                  cumulative_relative_error=[float(v) for v in cumulative_relative],
                  cumulative_vs_full_error_mol=[float(v) for v in cumulative_flux_error-full_error],
                  max_substep_error_mol=[float(v) for v in max_substep_flux_error],
                  max_substep_relative_error=[float(v) for v in max_substep_flux_relative],
                  substep_error_mol=substep_flux_errors,
                  scale_mol=[float(v) for v in full_scale])
        return dict(x=x,passes=passes,binary=work.binary,exported=exported,scaled_defect=worst_ratio,inf=worst_inf,
                    **({'trace_scaling':scaling} if scale_trace else {}),
                    norm=worst_norm,reasons=reasons,iterations=iterations,
                    rhs_s=rhs_time,solve_s=solve_time,check_s=check_time,
                    component_relative_residual=[float(v) for v in component_relative_max],
                    component_final_relative_residual=[float(v) for v in component_final_relative],
                    component_local_scaled_defect=[float(v) for v in component_scaled_max],
                    component_final_local_scaled_defect=[float(v) for v in component_final_scaled],
                    component_correction_magnitude=[float(v) for v in component_correction_max],
                    component_relative_correction=[float(v) for v in component_relative_correction_max],
                    component_final_correction=[float(v) for v in component_final_correction],
                    component_final_relative_correction=[float(v) for v in component_final_relative_correction],
                    flux=flux,backward_limit=controls.BACKWARD,update_limit=controls.LINEAR)
    finally:
        solution.destroy()
        b.destroy()


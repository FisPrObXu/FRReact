"""Solve disjoint sets of transport components on PETSc subcommunicators."""
from time import perf_counter

import numpy as np

from .petsc_coupling import CoupledWorld
from .petsc_transport_interval import integrate
from .transport_diagnostics import copy_to_record, merge_component_results


class ComponentGroupWorld(CoupledWorld):
    component_groups = 1

    def _local(self, command, option, part):
        if command != 'component_group_interval':
            return super()._local(command, option, part)
        cuts, steps, h, ranks_per_group = option
        group = self.rank // ranks_per_group
        comm = self.comm.Split(group, self.rank)
        local = CoupledWorld(comm)
        try:
            ptr, cols, coeff, diagonal = part[-4:]
            scaled = coeff*np.repeat(1./diagonal, np.diff(ptr))
            started = perf_counter()
            owned = local._assemble((cuts[-1], False, True), (ptr, cols, scaled))
            if owned != cuts[local.rank:local.rank+2]:
                raise ValueError('PETSc ownership differs from its component-group row partition')
            setup = perf_counter()-started
            result = integrate(local, (cuts, steps, h), part)
            result['group_setup_s'] = setup
            return result
        finally:
            local._release_linear()
            comm.Free()

    def transport_interval(self, matrix, x, volume, inlet, discharge, h, steps, record):
        groups = self.component_groups
        if groups == 1:
            return super().transport_interval(matrix, x, volume, inlet, discharge, h, steps, record)
        if self.current is not record or record['equation'] != 'mobile_interface_transport':
            raise ValueError('Distributed component transport operator has changed')
        n, columns = x.shape
        if not 1 < groups <= columns or self.size % groups:
            raise ValueError('MPI groups must divide the communicator and own at least one component')
        started = perf_counter()
        ranks_per_group = self.size//groups
        cuts = [i*n//ranks_per_group for i in range(ranks_per_group+1)]
        components = [i*columns//groups for i in range(groups+1)]
        csr = matrix.tocsr()
        csr.sum_duplicates()
        csr.sort_indices()
        diagonal = csr.diagonal()
        parts = []
        for first,last in zip(components[:-1],components[1:]):
            for a,b in zip(cuts[:-1],cuts[1:]):
                begin,end = csr.indptr[[a,b]]
                parts.append((x[a:b,first:last],volume[a:b],inlet[a:b,first:last],discharge[a:b],
                              csr.indptr[a:b+1]-begin,csr.indices[begin:end],csr.data[begin:end],diagonal[a:b]))
        results = self.dispatch('component_group_interval',(cuts,steps,h,ranks_per_group),parts)
        final = np.empty_like(x)
        exported = np.empty(columns)
        reasons = {}
        for group,(first,last) in enumerate(zip(components[:-1],components[1:])):
            members = results[group*ranks_per_group:(group+1)*ranks_per_group]
            final[:,first:last] = np.concatenate([r['x'] for r in members])
            exported[first:last] = np.sum([r['exported'] for r in members],axis=0)
            for value,frequency in members[0]['reasons'].items():
                reasons[value] = reasons.get(value,0)+frequency
        merged = merge_component_results(
            [results[group*ranks_per_group] for group in range(groups)], components, steps)
        merged['diagnostic_s'] = max(r.get('diagnostic_s', 0.) for r in results)
        record.update(component_groups=groups,ranks_per_component_group=ranks_per_group,
                      component_column_boundaries=components,subgroup_row_boundaries=cuts,
                      subgroup_setup_s=max(r['group_setup_s'] for r in results),
                      substeps_on_row_owners=steps,rhs_count=steps*columns,
                      max_iterations=max(r['iterations'] for r in results),convergence_reasons=reasons,
                      max_true_residual_inf=max(r['inf'] for r in results),
                      max_true_relative_l2=max(r['norm'] for r in results),
                      max_local_scaled_defect=max(r['scaled_defect'] for r in results),
                      solve_and_exchange_s=perf_counter()-started)
        copy_to_record(record, merged)
        return final,exported,{name:max(r[name] for r in results) for name in ('rhs_s','solve_s','check_s')}

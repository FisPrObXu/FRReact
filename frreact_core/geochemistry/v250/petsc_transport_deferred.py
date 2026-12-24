"""Build the full transport KSP only if a caller actually solves on all ranks."""
from time import perf_counter

from .petsc_transport_condensed import CondensedTransportWorld


class DeferredTransportFactor:
    """Keep the ordinary full-solve fallback bound to its original scaled CSR."""

    _matrix_request = None

    def dispatch(self, command, option=None, parts=None):
        if command == 'matrix' and self._matrix_request is not None:
            # The common operator prepares its row slices before it requests PETSc setup.
            ranges = []
            begin = 0
            for indptr, _, _ in parts:
                end = begin + len(indptr) - 1
                ranges.append([begin, end])
                begin = end
            self._matrix_request.append((option, parts))
            return ranges
        return super().dispatch(command, option, parts)

    def operator(self, matrix, name, *, symmetric=False):
        if (name != 'mobile_interface_transport' or symmetric or self.compare_linear
                or self.component_groups < 2 or self.transport_method != 'superlu-dist-local'):
            return super().operator(matrix, name, symmetric=symmetric)

        request = []
        self._matrix_request = request
        try:
            solve, record = super().operator(matrix, name, symmetric=symmetric)
        finally:
            self._matrix_request = None
        if len(request) != 1:
            raise RuntimeError('Expected one full transport assembly request')
        planned = record.pop('ownership')
        record.update(ownership=[], full_row_partition=planned, full_communicator_factorizations=0)

        def full_solve(rhs, initial=None):
            if self.current is not record:
                raise RuntimeError('Attempt to use a replaced PETSc transport operator')
            if request:
                started = perf_counter()
                option, parts = request[0]
                owned = self.dispatch('matrix', option, parts)
                if owned != planned:
                    raise RuntimeError('Full transport fallback has different PETSc row ownership')
                record['setup_and_scatter_s'] += perf_counter() - started
                record.update(ownership=owned, full_communicator_factorizations=1)
                request.clear()
            return solve(rhs, initial)

        return full_solve, record


class DeferredGroupedTransportWorld(DeferredTransportFactor, CondensedTransportWorld):
    """Use the qualified group factors for both paired-film and full-row partitions."""

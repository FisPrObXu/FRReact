"""Opt-in PETSc reference for resolving distributed roundoff in CT replay tests."""
from hashlib import sha256
from mpi4py import MPI
import numpy as np
from .gem_nested_batch import NestedWorld
from .petsc_coupling import CoupledWorld
from .gem_system import require


class PressureReferenceWorld(NestedWorld):
    """Keep chemistry and transport distributed, fix pressure factorization order.

    Use a one-rank PETSc direct solve only for the Darcy and storage systems
    in paired verification. No auxiliary MPI job, no production registration.
    """
    pressure=frozenset(('class_darcy_reference','class_darcy_pressure','storage_pressure_increment',
                        'static_storage_bath','storage_solute_redistribution'))

    def solve(self,matrix,rhs,name,*,symmetric=False):
        if name not in self.pressure:
            return super().solve(matrix,rhs,name,symmetric=symmetric)
        require(self.rank==0,'Verification systems are assembled on rank zero')
        local=CoupledWorld(MPI.COMM_SELF)
        local.transport_method='superlu-dist-local'
        try:
            result,record=local.solve(matrix,rhs,name,symmetric=False)
        finally:
            local._release_linear()
        record.update(reference_mode='PETSc COMM_SELF pressure and storage',symmetric_input=symmetric,
                      solution_sha256=sha256(np.ascontiguousarray(result).tobytes()).hexdigest())
        self.records.append(record)
        return result,record

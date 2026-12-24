"""Conservative implicit transport for windows much longer than a diffusion time."""
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from .petsc_coupling import linear_world
from . import gem_numerics as controls

from geochemistry.rc3.transport import GraphTransport

OPTION = 'implicit_transport_substeps'
DEFAULT_ORDERING = 'COLAMD'
SYMMETRIC_PATTERN_ORDERING = 'MMD_AT_PLUS_A'
DIRECT_SOLVER = 'sparse-lu'
JACOBI_SOLVER = 'positive-jacobi'


def _triangular_rows(lp, li, lv, up, ui, uv, rows):
    for row in range(rows.shape[0]):
        for item in range(lp[row], lp[row+1]-1):
            source = li[item]
            for field in range(rows.shape[1]):
                rows[row,field] -= lv[item]*rows[source,field]
    for row in range(rows.shape[0]-1, -1, -1):
        for item in range(up[row]+1, up[row+1]):
            source = ui[item]
            for field in range(rows.shape[1]):
                rows[row,field] -= uv[item]*rows[source,field]
        for field in range(rows.shape[1]):
            rows[row,field] /= uv[up[row]]


@lru_cache(maxsize=1)
def _compiled_triangular_rows():
    try:
        from numba import njit
    except ImportError:
        return None
    return njit(cache=False, fastmath=False)(_triangular_rows)


def _packed_triangular_row(width):
    """Apply one CSR row in factor order with independent SIMD lanes for the RHS."""
    from llvmlite import ir
    from numba import types
    from numba.extending import intrinsic

    vector = ir.VectorType(ir.DoubleType(), width)
    integer = ir.IntType(32)
    zero = ir.Constant(integer, 0)
    broadcast_mask = ir.Constant(ir.VectorType(integer, width), [0] * width)
    undefined = ir.Constant(vector, ir.Undefined)

    @intrinsic
    def solve_row(typingctx, block, columns, coefficients, row, first, stop, divisor):
        def codegen(context, builder, signature, args):
            group, indices, weights, row, first, stop, divisor = args
            first = context.cast(builder, first, signature.args[4], types.intp)
            stop = context.cast(builder, stop, signature.args[5], types.intp)
            storage, index, value = (
                context.make_array(array_type)(context, builder, value=array).data
                for array_type, array in zip(signature.args[:3], (group, indices, weights))
            )

            def row_pointer(row_index):
                offset = builder.mul(row_index, ir.Constant(row_index.type, width))
                return builder.bitcast(builder.gep(storage, [offset]), vector.as_pointer())

            def broadcast(scalar):
                first_lane = builder.insert_element(undefined, scalar, zero)
                return builder.shuffle_vector(first_lane, first_lane, broadcast_mask)

            location = row_pointer(row)
            incoming = builder.load(location, align=8)
            entry = builder.block
            loop = builder.append_basic_block('triangular_row_loop')
            item = builder.append_basic_block('triangular_row_item')
            done = builder.append_basic_block('triangular_row_done')
            builder.branch(loop)
            builder.position_at_end(loop)
            position = builder.phi(first.type)
            position.add_incoming(first, entry)
            total = builder.phi(vector)
            total.add_incoming(incoming, entry)
            builder.cbranch(builder.icmp_signed('<', position, stop), item, done)
            builder.position_at_end(item)
            column = builder.load(builder.gep(index, [position]))
            column = context.cast(builder, column, signature.args[1].dtype, types.intp)
            coefficient = builder.load(builder.gep(value, [position]))
            product = builder.fmul(broadcast(coefficient), builder.load(row_pointer(column), align=8))
            total.add_incoming(builder.fsub(total, product), item)
            position.add_incoming(builder.add(position, ir.Constant(position.type, 1)), item)
            builder.branch(loop)
            builder.position_at_end(done)
            builder.store(builder.fdiv(total, broadcast(divisor)), location, align=8)
            return context.get_dummy_value()

        return types.none(block, columns, coefficients, row, first, stop, divisor), codegen

    return solve_row


def _packed_lower_column(width):
    """Update each destination with the current solved column of a unit lower factor."""
    from llvmlite import ir
    from numba import types
    from numba.extending import intrinsic

    vector = ir.VectorType(ir.DoubleType(), width)
    zero = ir.Constant(ir.IntType(32), 0)
    broadcast_mask = ir.Constant(ir.VectorType(ir.IntType(32), width), [0] * width)
    undefined = ir.Constant(vector, ir.Undefined)

    @intrinsic
    def scatter_column(typingctx, block, columns, coefficients, column, first, stop):
        def codegen(context, builder, signature, args):
            group, indices, weights, column, first, stop = args
            storage, index, value = (
                context.make_array(arg_type)(context, builder, value=arg).data
                for arg_type, arg in zip(signature.args[:3], (group, indices, weights))
            )

            def vector_at(row):
                offset = builder.mul(row, ir.Constant(row.type, width))
                return builder.bitcast(builder.gep(storage, [offset]), vector.as_pointer())

            source = builder.load(vector_at(column), align=8)
            first = context.cast(builder, first, signature.args[4], types.intp)
            stop = context.cast(builder, stop, signature.args[5], types.intp)
            with builder.if_then(builder.icmp_signed('<', first, stop)):
                entry = builder.block
                loop = builder.append_basic_block('lower_column_item')
                done = builder.append_basic_block('lower_column_done')
                builder.branch(loop)
                builder.position_at_end(loop)
                position = builder.phi(first.type)
                position.add_incoming(first, entry)
                row = builder.load(builder.gep(index, [position]))
                row = context.cast(builder, row, signature.args[1].dtype, types.intp)
                address = vector_at(row)
                destination = builder.load(address, align=8)
                weight = builder.load(builder.gep(value, [position]))
                lane = builder.insert_element(undefined, weight, zero)
                broadcast = builder.shuffle_vector(lane, lane, broadcast_mask)
                builder.store(builder.fsub(destination, builder.fmul(broadcast, source)), address, align=8)
                following = builder.add(position, ir.Constant(position.type, 1))
                position.add_incoming(following, loop)
                builder.cbranch(builder.icmp_signed('<', following, stop), loop, done)
                builder.position_at_end(done)
            return context.get_dummy_value()

        return types.none(block, columns, coefficients, column, first, stop), codegen

    return scatter_column


@lru_cache(maxsize=5)
def _compiled_rhs_groups(width=8, *, packed_rows=False, permute=False, prepacked=False, lower_columns=False):
    from numba import get_num_threads, njit, prange, set_num_threads

    solve_row = _packed_triangular_row(width) if packed_rows else None
    scatter_column = _packed_lower_column(width) if lower_columns else None

    @njit(cache=False, fastmath=False, parallel=True)
    def solve(lp, li, lv, up, ui, uv, rows, groups, row_order=None, column_order=None, output=None):
        # Component columns are independent once they share the same LU
        # factors. Each worker owns its padded rows, avoiding shared writes
        # throughout the sparse triangular loops.
        for group in prange(len(groups)):
            block = groups[group]
            first = group*width
            used = min(width, rows.shape[1]-first)
            if not prepacked:
                for row in range(len(rows)):
                    source = row_order[row] if permute else row
                    for field in range(used):
                        block[row,field] = rows[source,first+field]
            if packed_rows:
                if lower_columns:
                    # Ascending columns apply the same subtraction order to each destination row.
                    for column in range(len(rows)):
                        scatter_column(block, li, lv, column, lp[column]+1, lp[column+1])
                else:
                    for row in range(len(rows)):
                        solve_row(block, li, lv, row, lp[row], lp[row+1]-1, 1.)
                for row in range(len(rows)-1, -1, -1):
                    solve_row(block, ui, uv, row, up[row]+1, up[row+1], uv[up[row]])
            else:
                accumulator = np.empty(width, np.float64)
                for row in range(len(rows)):
                    for field in range(width):
                        accumulator[field] = block[row,field]
                    for item in range(lp[row],lp[row+1]-1):
                        source, coefficient = li[item], lv[item]
                        for field in range(width):
                            accumulator[field] -= coefficient*block[source,field]
                    for field in range(width):
                        block[row,field] = accumulator[field]
                for row in range(len(rows)-1,-1,-1):
                    for field in range(width):
                        accumulator[field] = block[row,field]
                    for item in range(up[row]+1,up[row+1]):
                        source, coefficient = ui[item], uv[item]
                        for field in range(width):
                            accumulator[field] -= coefficient*block[source,field]
                    for field in range(width):
                        block[row,field] = accumulator[field]/uv[up[row]]
            if permute:
                for row in range(len(rows)):
                    source = column_order[row]
                    for field in range(used):
                        output[row,first+field] = block[source,field]
            else:
                for row in range(len(rows)):
                    for field in range(used):
                        rows[row,first+field] = block[row,field]

    return solve, get_num_threads, set_num_threads


@lru_cache(maxsize=1)
def _compiled_residual_check():
    from numba import get_num_threads, njit, prange, set_num_threads

    @njit(cache=False, fastmath=False, parallel=True)
    def check(ptr, columns, values, rhs, candidate, worst):
        rows, fields = rhs.shape
        for block in prange(len(worst)):
            mass = np.empty(fields)
            scale = np.empty(fields)
            defect = 0.
            for row in range(block*rows//len(worst), (block+1)*rows//len(worst)):
                mass[:] = 0.
                scale[:] = 0.
                for i in range(ptr[row],ptr[row+1]):
                    value, source = values[i], columns[i]
                    for field in range(fields):
                        concentration = candidate[source,field]
                        mass[field] += value*concentration
                        scale[field] += abs(value)*abs(concentration)
                for field in range(fields):
                    expected = rhs[row,field]
                    defect = max(defect,abs(mass[field]-expected)/max(scale[field]+abs(expected),1e-300))
            worst[block] = defect

    return check, get_num_threads, set_num_threads


@lru_cache(maxsize=1)
def _compiled_rhs_assembly():
    from numba import njit

    @njit(cache=False, fastmath=False)
    def assemble(volume, concentration, inlet, rhs):
        for row in range(rhs.shape[0]):
            for field in range(rhs.shape[1]):
                amount = volume[row] * concentration[row,field]
                rhs[row,field] = amount + inlet[row,field]

    return assemble


@lru_cache(maxsize=4)
def _compiled_packed_rhs_assembly(width):
    from numba import njit, prange

    @njit(cache=False, fastmath=False, parallel=True)
    def assemble(volume, concentration, inlet, rhs, groups, factor_rows):
        # Assemble both layouts from the same rounded values in one pass.
        for cell in prange(rhs.shape[0]):
            row = factor_rows[cell]
            for group in range(len(groups)):
                first = group*width
                used = min(width, rhs.shape[1]-first)
                for field in range(used):
                    column = first+field
                    amount = volume[cell]*concentration[cell,column]
                    value = amount+inlet[cell,column]
                    rhs[cell,column] = value
                    groups[group,row,field] = value

    return assemble


class _CSRResidualCheck:
    """Evaluate the existing finite-volume defect in the same column order."""

    def __init__(self, matrix, compiled):
        row_matrix = matrix.tocsr()
        row_matrix.sort_indices()
        self.rows = row_matrix.indptr, row_matrix.indices, row_matrix.data
        self.check, self.get_threads, self.set_threads = compiled
        self.worst = np.empty(min(6,self.get_threads()))

    def __call__(self, rhs, candidate):
        threads = self.get_threads()
        self.set_threads(len(self.worst))
        try:
            self.check(*self.rows,rhs,candidate,self.worst)
        finally:
            self.set_threads(threads)
        return float(self.worst.max())


class _BatchedLU:
    """Traverse the same SuperLU factors once for all component columns."""

    def __init__(self, factor, shape, kernel):
        self.factor_lower = factor.L
        lower, upper = self.factor_lower.tocsr(), factor.U.tocsr()
        lower.sort_indices()
        upper.sort_indices()
        diagonal = np.arange(shape[0])
        if (not np.array_equal(lower.indices[lower.indptr[1:]-1], diagonal)
                or not np.array_equal(upper.indices[upper.indptr[:-1]], diagonal)
                or not np.all(lower.data[lower.indptr[1:]-1] == 1.)):
            raise ValueError('SuperLU factors do not have the expected triangular layout')
        self.coefficients = (lower.indptr, lower.indices, lower.data, upper.indptr, upper.indices, upper.data)
        self.row_order = np.argsort(factor.perm_r)
        self.column_order = factor.perm_c.astype(np.intp)
        self.output = np.empty(shape, dtype=np.float64)
        self.kernel = kernel
        self.rhs_groups = None
        self.rhs_threads = 1
        self.packed_rows = False
        if shape[1] == 21:
            from llvmlite.binding import get_host_cpu_features

            _, get_threads, _ = _compiled_rhs_groups()
            available = get_threads()
            if available >= 3:
                # A group of four doubles balances SIMD and parallel RHS work
                # in this transport. Smaller slots retain their scalar grouping.
                self.packed_rows = available >= 6 and get_host_cpu_features().get('avx512f', False)
                width = 8 if available < 6 else 4
                self.rhs_threads = (shape[1]+width-1)//width
                self.rhs_groups = np.zeros((self.rhs_threads,shape[0],width))
                self.factor_rows = factor.perm_r
                self.parallel, self.get_threads, self.set_threads = _compiled_rhs_groups(
                    width, packed_rows=self.packed_rows, permute=self.packed_rows)
                self._packing_kernel = self.parallel
        self.work = None if self.packed_rows else np.empty_like(self.output)
        if self.packed_rows and shape[0] <= 1 << 16:
            lp, li, lv, up, ui, uv = self.coefficients
            self.coefficients = (lp,li.astype(np.uint16),lv,up,ui.astype(np.uint16),uv)
        self.copy_s = self.solve_s = 0.

    def enable_packed_rhs_assembly(self):
        if self.parallel is not self._packing_kernel:
            return None
        width = self.rhs_groups.shape[-1]
        lower = self.factor_lower.tocsc()
        lower.sort_indices()
        diagonal = np.arange(self.output.shape[0])
        if (not np.array_equal(lower.indices[lower.indptr[:-1]], diagonal)
                or not np.all(lower.data[lower.indptr[:-1]] == 1.)):
            raise ValueError('SuperLU lower factor does not have the expected unit diagonal')
        _, indices, _, up, ui, uv = self.coefficients
        self.coefficients = (lower.indptr, lower.indices.astype(indices.dtype, copy=False), lower.data,
                             up, ui, uv)
        self.factor_lower = None
        self.parallel, _, _ = _compiled_rhs_groups(
            width, packed_rows=True, permute=True, prepacked=True, lower_columns=True)
        self.assemble = _compiled_packed_rhs_assembly(width)
        return self.assemble_rhs

    def assemble_rhs(self, volume, concentration, inlet, rhs):
        threads = self.get_threads()
        self.set_threads(self.rhs_threads)
        try:
            self.assemble(volume,concentration,inlet,rhs,self.rhs_groups,self.factor_rows)
        finally:
            self.set_threads(threads)

    def solve(self, rhs, _):
        if self.packed_rows:
            # Gather and scatter directly between cell order and padded RHS groups.
            start = perf_counter()
            threads = self.get_threads()
            self.set_threads(self.rhs_threads)
            try:
                self.parallel(*self.coefficients, rhs, self.rhs_groups,
                              self.row_order, self.column_order, self.output)
            finally:
                self.set_threads(threads)
            self.solve_s += perf_counter()-start
            return self.output
        start = perf_counter()
        np.take(rhs, self.row_order, axis=0, out=self.work, mode='clip')
        self.copy_s += perf_counter()-start
        start = perf_counter()
        if self.rhs_groups is None:
            self.kernel(*self.coefficients, self.work)
        else:
            threads = self.get_threads()
            self.set_threads(self.rhs_threads)
            try:
                self.parallel(*self.coefficients, self.work, self.rhs_groups)
            finally:
                self.set_threads(threads)
        self.solve_s += perf_counter()-start
        start = perf_counter()
        np.take(self.work, self.column_order, axis=0, out=self.output, mode='clip')
        self.copy_s += perf_counter()-start
        return self.output


class _PositiveJacobi:
    """An opt-in transport solve using the monotone finite-volume splitting."""

    def __init__(self, matrix):
        self.diagonal = matrix.diagonal()[:, None]
        self.coupling = -matrix.tocsr()
        self.coupling.setdiag(0.)
        self.coupling.eliminate_zeros()
        if (not np.all(np.isfinite(self.diagonal) & (self.diagonal > 0.))
                or not np.all(np.isfinite(self.coupling.data) & (self.coupling.data >= 0.))):
            raise ValueError('Positive Jacobi requires a finite transport M-matrix')
        self.iterations = []

    def solve(self, rhs, initial):
        # Starting from the previous substep, all iterates for nonnegative
        # components stay nonnegative. Signed components use the same equation.
        candidate = initial
        for iteration in range(257):
            incoming = self.coupling @ candidate
            if iteration % 4 == 0:
                lhs = self.diagonal*candidate
                residual = lhs-incoming-rhs
                scale = np.abs(lhs)+self.coupling @ np.abs(candidate)+np.abs(rhs)
                relative = np.max(np.abs(residual)/np.maximum(scale,1e-300))
                if np.isfinite(relative) and relative <= 1e-13:
                    self.iterations.append(iteration)
                    return candidate
            candidate = (rhs+incoming)/self.diagonal
        raise ValueError(f'Positive Jacobi transport did not converge in 256 sweeps ({relative:.3g})')


def normalize(value):
    if type(value) is not int or not 2 <= value < 2**31:
        raise ValueError('长期隐式输运至少需要 2 个子步，子步数须为 32 位整数')
    return value


class ImplicitTransport(GraphTransport):
    """Backward Euler on the original wet-cell graph, including outlet flux."""

    def __init__(self, grid, recipes, schedule, duration_s, *, substeps,
                 correct_component_roundoff=True, roundoff_columns=None, ordering=DEFAULT_ORDERING,
                 solver=DIRECT_SOLVER, batched_lu=False):
        started = perf_counter()
        super().__init__(grid, recipes, schedule, duration_s)
        self.substeps = normalize(substeps)
        if ordering not in (DEFAULT_ORDERING, SYMMETRIC_PATTERN_ORDERING):
            raise ValueError('Unknown implicit transport factorization ordering')
        if solver not in (DIRECT_SOLVER,JACOBI_SOLVER):
            raise ValueError('Unknown implicit transport linear solver')
        self.solver = solver
        self.batched_lu = batched_lu
        self.ordering = ordering
        self.correct_component_roundoff = correct_component_roundoff
        if roundoff_columns is not None and (
                not roundoff_columns or len(set(roundoff_columns))!=len(roundoff_columns)
                or any(type(column) is not int or not 0<=column<self.size for column in roundoff_columns)):
            raise ValueError('Invalid implicit transport roundoff columns')
        self.roundoff_columns = slice(None) if roundoff_columns is None else list(roundoff_columns)
        self.stable_dt = float('inf')
        self.volume = np.asarray(grid.water_m3) * 1000.
        a, b = grid.diffusion_endpoints.T
        self.donors = np.r_[grid.internal_from, a, b]
        self.receivers = np.r_[grid.internal_to, b, a]
        self.rates = 1000. * np.r_[grid.internal_q_m3_s, grid.diffusion_m3_s, grid.diffusion_m3_s]
        n = self.volume.size
        connected = sparse.coo_matrix((self.rates, (self.donors, self.receivers)), shape=(n,n)).tocsr()
        connected.eliminate_zeros()
        self.groups, self.component = connected_components(connected, directed=False)
        self.components = sparse.csr_matrix((np.ones(n), (self.component, np.arange(n))), shape=(self.groups,n))
        self.outflow_rates = np.bincount(self.bouts, weights=1000.*self.qout, minlength=n)
        self.component_volume = self.components @ self.volume
        self.component_outflow = self.components @ self.outflow_rates
        self.loss = np.bincount(self.donors, weights=self.rates, minlength=n) + self.outflow_rates
        self.operator = sparse.diags(self.loss) - connected.T
        self.max_local_scaled_defect = 0.
        self.max_conservation_shift_mol_L = 0.
        self.setup_s = perf_counter()-started
        self.matrix_s = self.factor_s = self.substep_s = self.solve_s = 0.
        self.format_s = self.rhs_s = self.copy_s = self.validation_s = 0.
        self.petsc_transport_call_s = 0.
        self.factors = []
        self.diag_mode = 'strict'
        self.component_relative_max = np.zeros(self.size)
        self.component_final_relative = np.zeros(self.size)
        self.component_scaled_max = np.zeros(self.size)
        self.component_scaled_final = np.zeros(self.size)
        self.component_correction_max = np.zeros(self.size)
        self.component_relative_correction_max = np.zeros(self.size)
        self.component_final_correction = np.zeros(self.size)
        self.component_final_relative_correction = np.zeros(self.size)
        self.flux_records = []

    def _update_diagnostics(self,values):
        if not isinstance(values,dict):
            return
        if 'numerics' in values:
            self.diag_mode=values['numerics']
        for key,attr in (('component_relative_residual','component_relative_max'),
                         ('component_local_scaled_defect','component_scaled_max'),
                         ('component_correction_magnitude','component_correction_max'),
                         ('component_relative_correction','component_relative_correction_max')):
            value=values.get(key)
            if value is not None:
                setattr(self,attr,np.maximum(getattr(self,attr),np.asarray(value,dtype=float)))
        for final_key,attr,fallback in (
                ('component_final_relative_residual','component_final_relative','component_relative_residual'),
                ('component_final_local_scaled_defect','component_scaled_final','component_local_scaled_defect'),
                ('component_final_correction','component_final_correction','component_correction_magnitude'),
                ('component_final_relative_correction','component_final_relative_correction','component_relative_correction')):
            value=values.get(final_key)
            if value is None:
                value=values.get(fallback)
            if value is not None:
                setattr(self,attr,np.asarray(value,dtype=float))
        if isinstance(values.get('flux'),dict):
            self.flux_records.append(values['flux'])

    def _merged_flux(self):
        if not self.flux_records:
            return None
        if len(self.flux_records)==1:
            return self.flux_records[0]
        records=self.flux_records
        def add(key):
            arrays=[np.asarray(r[key],dtype=float) for r in records if key in r]
            return np.sum(arrays,axis=0) if arrays else None
        initial=np.asarray(records[0]['initial_inventory_mol'],dtype=float)
        final=np.asarray(records[-1]['final_inventory_mol'],dtype=float)
        inlet=add('inlet_mol'); exported=add('exported_mol')
        full=add('full_step_error_mol'); cumulative=add('cumulative_error_mol')
        scale=add('scale_mol')
        max_sub=np.max(np.asarray([r['max_substep_error_mol'] for r in records],dtype=float),axis=0)
        max_rel=np.max(np.asarray([r.get('max_substep_relative_error',[0.]*len(initial)) for r in records],dtype=float),axis=0)
        substeps=[row for r in records for row in r.get('substep_error_mol',[])]
        full_rel=np.abs(full)/np.maximum(scale,1.e-300)
        cumulative_rel=np.abs(cumulative)/np.maximum(scale,1.e-300)
        return dict(initial_inventory_mol=initial.tolist(),
                    final_inventory_mol=final.tolist(),
                    inlet_mol=inlet.tolist(),exported_mol=exported.tolist(),
                    full_step_error_mol=full.tolist(),
                    full_step_relative_error=full_rel.tolist(),
                    cumulative_error_mol=cumulative.tolist(),
                    cumulative_relative_error=cumulative_rel.tolist(),
                    cumulative_vs_full_error_mol=(cumulative-full).tolist(),
                    max_substep_error_mol=max_sub.tolist(),
                    max_substep_relative_error=max_rel.tolist(),
                    substep_error_mol=substeps,scale_mol=scale.tolist())

    def step(self, c, t, dt):
        x = np.asarray(c, float)
        if x.shape != (self.volume.size,self.size) or not np.isfinite(x).all():
            raise ValueError('Invalid implicit transport concentrations')
        end = min((r for r in self.events if r > t), default=self.duration)
        if not np.isfinite(dt) or dt <= 0. or dt > (end-t)*(1.+1e-12):
            raise ValueError('Implicit transport interval crosses an inlet change')
        inlet = np.zeros_like(x)
        for label in self.inlet_faces:
            use = self.fins == label
            recipe = next(r['recipe_id'] for r in self.schedule[label] if r['start_s'] <= t < r['end_s'])
            np.add.at(inlet, self.bins[use], (1000.*self.qin[use,None])*self.recipes[recipe])
        h = dt/self.substeps
        started = perf_counter()
        matrix = sparse.diags(self.volume) + self.operator * h
        self.matrix_s += perf_counter()-started
        started = perf_counter()
        matrix = matrix.tocsc()
        self.format_s += perf_counter()-started
        started = perf_counter()
        batched = None
        world = linear_world()
        if world is not None:
            solve, record = world.operator(matrix,'mobile_interface_transport')
        elif self.solver == JACOBI_SOLVER:
            factor = _PositiveJacobi(matrix)
            record = dict(algorithm=JACOBI_SOLVER,matrix_nonzeros=matrix.nnz,iterations=factor.iterations)
            solve = factor.solve
        else:
            used = self.ordering
            try:
                factor = splu(matrix, permc_spec=used)
            except RuntimeError:
                if used == DEFAULT_ORDERING:
                    raise
                used = DEFAULT_ORDERING
                factor = splu(matrix, permc_spec=used)
            record = dict(ordering=used,matrix_nonzeros=matrix.nnz,factor_nonzeros=factor.nnz)
            solve = lambda rhs, initial: factor.solve(rhs)
        self.factor_s += perf_counter()-started
        if world is None and self.batched_lu and self.solver == DIRECT_SOLVER:
            compiled = _compiled_triangular_rows()
            if compiled is not None:
                started = perf_counter()
                batched = _BatchedLU(factor, x.shape, compiled)
                self.format_s += perf_counter()-started
                solve = batched.solve
                record['triangular_backend'] = 'batched-superlu-factors'
                record['rhs_threads'] = batched.rhs_threads
                if batched.rhs_groups is not None:
                    record['rhs_group_width'] = batched.rhs_groups.shape[-1]
                    record['rhs_packed_rows'] = batched.packed_rows
                if batched.packed_rows:
                    record['triangular_index_dtype'] = str(batched.coefficients[1].dtype)
        self.factors.append(record)
        if world is not None and world.transport_method=='superlu-dist-local' and not self.correct_component_roundoff:
            started=perf_counter()
            final,outflow,timing=world.transport_interval(matrix,x,self.volume,h*inlet,self.outflow_rates,h,self.substeps,record)
            elapsed=perf_counter()-started
            self.substep_s += elapsed
            self.petsc_transport_call_s += elapsed
            self.rhs_s += timing['rhs_s']
            self.solve_s += timing['solve_s']
            self.validation_s += timing['check_s']
            self.max_local_scaled_defect=max(self.max_local_scaled_defect,record['max_local_scaled_defect'])
            self._update_diagnostics(record)
            return final,dt*inlet.sum(axis=0),outflow
        check_residual = None
        assemble_rhs = None
        if batched is not None and batched.packed_rows:
            assemble_rhs = batched.enable_packed_rhs_assembly() or _compiled_rhs_assembly()
            compiled_check = _compiled_residual_check()
            if compiled_check is not None:
                started = perf_counter()
                check_residual = _CSRResidualCheck(matrix,compiled_check)
                self.format_s += perf_counter()-started
        absolute_matrix = np.abs(matrix) if check_residual is None else None
        diagnostic_absolute = np.abs(matrix) if check_residual is not None else None
        cell_capacity = self.volume + h*self.outflow_rates
        component_capacity = self.component_volume + h*self.component_outflow
        outflow = np.zeros(self.size)
        # The inlet and the matrix are fixed throughout this fluid interval.
        rhs = np.empty(x.shape, dtype=float)
        substep_inlet = h*inlet
        diagnostic_initial_x = x.copy()
        diagnostic_initial_inventory = self.volume @ diagnostic_initial_x
        diagnostic_initial_abs = np.sum(np.abs(self.volume[:,None]*diagnostic_initial_x),axis=0)
        diagnostic_addition_abs = self.substeps*np.sum(np.abs(substep_inlet),axis=0)
        diagnostic_exported = np.zeros(self.size)
        diagnostic_exported_abs = np.zeros(self.size)
        diagnostic_cumulative = np.zeros(self.size)
        diagnostic_max_sub = np.zeros(self.size)
        diagnostic_max_sub_relative = np.zeros(self.size)
        diagnostic_substep_errors = []
        diagnostic_component_relative_max = np.zeros(self.size)
        diagnostic_component_scaled_max = np.zeros(self.size)
        diagnostic_component_correction_max = np.zeros(self.size)
        diagnostic_component_relative_correction_max = np.zeros(self.size)
        diagnostic_component_final_relative = np.zeros(self.size)
        diagnostic_component_final_scaled = np.zeros(self.size)
        diagnostic_component_final_correction = np.zeros(self.size)
        diagnostic_component_final_relative_correction = np.zeros(self.size)
        substep_start = perf_counter()
        for _ in range(self.substeps):
            started = perf_counter()
            if assemble_rhs is None:
                np.multiply(self.volume[:,None], x, out=rhs)
                np.add(rhs, substep_inlet, out=rhs)
            else:
                assemble_rhs(self.volume,x,substep_inlet,rhs)
            self.rhs_s += perf_counter()-started
            previous = x.copy()
            started = perf_counter()
            candidate = solve(rhs,x)
            if batched is None:
                self.solve_s += perf_counter()-started
            if self.correct_component_roundoff:
                # Remove roundoff in the nearly constant, stiff diffusion mode.
                # The correction is a component-wise mass residual divided by
                # the exact inventory-plus-outflow capacity for that same mode.
                columns=self.roundoff_columns
                defect = self.components @ (rhs[:,columns]-cell_capacity[:,None]*candidate[:,columns])
                delta = defect/component_capacity[:,None]
                candidate[:,columns] += delta[self.component]
                self.max_conservation_shift_mol_L = max(self.max_conservation_shift_mol_L,float(np.abs(delta).max()))
            started = perf_counter()
            if check_residual is None:
                residual = matrix @ candidate - rhs
                scale = absolute_matrix @ np.abs(candidate) + np.abs(rhs)
                diagnostic_residual = residual
                diagnostic_scale = scale
                ratio = np.abs(residual)/np.maximum(scale,1e-300)
                scaled_defect = float(np.max(ratio))
            else:
                scaled_defect = check_residual(rhs,candidate)
                diagnostic_residual = matrix @ candidate - rhs
                diagnostic_scale = diagnostic_absolute @ np.abs(candidate) + np.abs(rhs)
                ratio = np.abs(diagnostic_residual)/np.maximum(diagnostic_scale,1e-300)
            self.max_local_scaled_defect = max(self.max_local_scaled_defect,scaled_defect)
            if not np.isfinite(candidate).all() or scaled_defect > 1e-9:
                row,column = np.unravel_index(np.argmax(ratio),ratio.shape)
                raise ValueError(f'Implicit transport finite-volume residual {scaled_defect:.3g} '
                                 f'at row {row}, component {column}')
            self.validation_s += perf_counter()-started
            component_scaled = np.max(ratio,axis=0)
            diagnostic_component_scaled_max = np.maximum(diagnostic_component_scaled_max,component_scaled)
            diagnostic_component_final_scaled = component_scaled
            delta_correction = candidate-previous
            abs_correction = np.abs(delta_correction)
            denom = np.maximum(np.abs(previous),np.abs(candidate))
            correction_relative = np.max(np.divide(abs_correction,denom,
                out=np.zeros_like(abs_correction),where=denom>0),axis=0)
            correction_abs = np.max(abs_correction,axis=0)
            diagnostic_component_correction_max = np.maximum(diagnostic_component_correction_max,correction_abs)
            diagnostic_component_relative_correction_max = np.maximum(
                diagnostic_component_relative_correction_max,correction_relative)
            diagnostic_component_final_correction = correction_abs
            diagnostic_component_final_relative_correction = correction_relative
            residual_norm = np.sqrt(np.sum(diagnostic_residual**2,axis=0))
            rhs_norm = np.sqrt(np.sum(rhs**2,axis=0))
            component_relative = residual_norm/np.maximum(rhs_norm,1.e-300)
            diagnostic_component_relative_max = np.maximum(
                diagnostic_component_relative_max,component_relative)
            diagnostic_component_final_relative = component_relative
            substep_out = h*(self.outflow_rates @ candidate)
            outflow += substep_out
            diagnostic_exported += substep_out
            diagnostic_exported_abs += np.abs(substep_out)
            delta_inventory = self.volume @ (candidate-previous)
            step_error = delta_inventory + substep_out - substep_inlet.sum(axis=0)
            step_scale = (np.sum(np.abs(self.volume[:,None]*(candidate-previous)),axis=0)+
                          np.sum(np.abs(substep_inlet),axis=0)+np.abs(substep_out))
            step_relative = np.abs(step_error)/np.maximum(step_scale,1.e-300)
            diagnostic_cumulative += step_error
            diagnostic_max_sub = np.maximum(diagnostic_max_sub,np.abs(step_error))
            diagnostic_max_sub_relative = np.maximum(diagnostic_max_sub_relative,step_relative)
            diagnostic_substep_errors.append([float(v) for v in step_error])
            x = candidate
        self.substep_s += perf_counter()-substep_start
        if batched is not None:
            self.copy_s += batched.copy_s
            self.solve_s += batched.solve_s
        diagnostic_final_x = x
        diagnostic_final_inventory = self.volume @ diagnostic_final_x
        diagnostic_final_abs = np.sum(np.abs(self.volume[:,None]*diagnostic_final_x),axis=0)
        diagnostic_inlet = dt*inlet.sum(axis=0)
        full_error = (diagnostic_final_inventory-diagnostic_initial_inventory+
                      diagnostic_exported-diagnostic_inlet)
        full_scale = (diagnostic_initial_abs+diagnostic_final_abs+
                      diagnostic_addition_abs+diagnostic_exported_abs)
        cumulative_relative = np.abs(diagnostic_cumulative)/np.maximum(full_scale,1.e-300)
        full_relative = np.abs(full_error)/np.maximum(full_scale,1.e-300)
        flux = dict(
            initial_inventory_mol=[float(v) for v in diagnostic_initial_inventory],
            final_inventory_mol=[float(v) for v in diagnostic_final_inventory],
            inlet_mol=[float(v) for v in diagnostic_inlet],
            exported_mol=[float(v) for v in diagnostic_exported],
            full_step_error_mol=[float(v) for v in full_error],
            full_step_relative_error=[float(v) for v in full_relative],
            cumulative_error_mol=[float(v) for v in diagnostic_cumulative],
            cumulative_relative_error=[float(v) for v in cumulative_relative],
            cumulative_vs_full_error_mol=[float(v) for v in diagnostic_cumulative-full_error],
            max_substep_error_mol=[float(v) for v in diagnostic_max_sub],
            max_substep_relative_error=[float(v) for v in diagnostic_max_sub_relative],
            substep_error_mol=diagnostic_substep_errors,
            scale_mol=[float(v) for v in full_scale])
        self._update_diagnostics(dict(
            numerics=controls.BOUNDED if world is not None and getattr(world,'bounded_ct',False) else 'strict',
            backward_limit=controls.BACKWARD,update_limit=controls.LINEAR,
            component_relative_residual=[float(v) for v in diagnostic_component_relative_max],
            component_final_relative_residual=[float(v) for v in diagnostic_component_final_relative],
            component_local_scaled_defect=[float(v) for v in diagnostic_component_scaled_max],
            component_final_local_scaled_defect=[float(v) for v in diagnostic_component_final_scaled],
            component_correction_magnitude=[float(v) for v in diagnostic_component_correction_max],
            component_relative_correction=[float(v) for v in diagnostic_component_relative_correction_max],
            component_final_correction=[float(v) for v in diagnostic_component_final_correction],
            component_final_relative_correction=[float(v) for v in diagnostic_component_final_relative_correction],
            flux=flux))
        return x, dt*inlet.sum(axis=0), outflow

    def report(self):
        timing = dict(graph_operator=self.setup_s,matrix=self.matrix_s,format_conversion=self.format_s,
                      rhs_assembly=self.rhs_s,array_copy=self.copy_s,validation=self.validation_s,substeps=self.substep_s)
        if linear_world() is not None:
            def total(key):
                return sum(float(row.get(key,0.)) for row in self.factors if isinstance(row,dict))
            timing.update(petsc_setup=self.factor_s,petsc_solve=self.solve_s,
                          petsc_transport_interval=self.petsc_transport_call_s,
                          petsc_operator_pack_s=total('operator_pack_s'),
                          petsc_solve_dispatch_s=total('solve_dispatch_s'),
                          petsc_transport_pack_s=total('transport_pack_s'),
                          petsc_transport_dispatch_s=total('transport_dispatch_s'))
        elif self.solver == JACOBI_SOLVER:
            timing.update(diagonal_setup=self.factor_s,jacobi_sweeps=self.solve_s)
        else:
            timing.update(lu=self.factor_s,triangular_solves=self.solve_s)
        return dict(substeps=self.substeps, components=self.groups,
                    maximum_local_scaled_defect=self.max_local_scaled_defect,
                    maximum_conservation_shift_mol_L=self.max_conservation_shift_mol_L,
                    factorization=dict(requested_ordering=self.ordering if linear_world() is None else None, factors=self.factors),
                    linear_timing_s=timing,
                    numerics=self.diag_mode,
                    backward_limit=controls.BACKWARD,relative_limit=controls.LINEAR,update_limit=controls.LINEAR,
                    component_relative_residual=[float(v) for v in self.component_relative_max],
                    component_final_relative_residual=[float(v) for v in self.component_final_relative],
                    component_local_scaled_defect=[float(v) for v in self.component_scaled_max],
                    component_final_local_scaled_defect=[float(v) for v in self.component_scaled_final],
                    component_correction_magnitude=[float(v) for v in self.component_correction_max],
                    component_relative_correction=[float(v) for v in self.component_relative_correction_max],
                    component_final_correction=[float(v) for v in self.component_final_correction],
                    component_final_relative_correction=[float(v) for v in self.component_final_relative_correction],
                    flux=self._merged_flux())

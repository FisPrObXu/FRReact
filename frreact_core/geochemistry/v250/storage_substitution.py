"""Conservative substitution for pressure-ordered upwind storage transfers.

Every active transfer goes to a strictly lower pressure rank. The coordinator
already owns the full sparse system. Neither solve requires symbolic fill,
an MPI factorization or a modified coefficient.
"""
from time import perf_counter

import numpy as np
from scipy.sparse import tril

from .distributed_refinement import refine

VERSION = 'ordered-storage/1'
EQUATION = 'storage_solute_redistribution'


def _levels(a, diagonal):
    """Batch independent rows, reusing the same sparse blocks for refinement."""
    lower = tril(a, k=-1, format='csr')
    depth = np.zeros(a.shape[0], dtype=np.intp)
    for i in np.flatnonzero(np.diff(lower.indptr)):
        parents = lower.indices[lower.indptr[i]:lower.indptr[i+1]]
        depth[i] = 1 + depth[parents].max()
    ids = np.argsort(depth, kind='stable')
    groups = np.split(ids, np.cumsum(np.bincount(depth))[:-1])
    # Avoid keeping thousands of tiny sparse blocks on a long, thin domain.
    if len(groups) > 512:
        raise ValueError('Deep transfer chain, use the streaming sweep')
    blocks = [(rows, lower[rows]) for rows in groups]

    def step(rhs):
        out = np.zeros_like(rhs)
        for rows, block in blocks:
            out[rows] = (rhs[rows] - block @ out) / diagonal[rows, None]
        return out

    return step, len(blocks)


def _stream(a, diagonal):
    """Independent row-at-a-time substitution with wide accumulators."""
    data = a.data.astype(np.longdouble)
    def step(rhs):
        out = rhs.astype(np.longdouble)
        for i in range(len(diagonal)):
            start, stop = a.indptr[i:i+2]
            # Canonical lower CSR ends each row with its positive diagonal.
            for j in range(start, stop-1):
                out[i] -= data[j]*out[a.indices[j]]
            out[i] /= data[stop-1]
        return out.astype(float)
    return step, None


def solve(world, matrix, rhs, *, backup=False):
    """Apply the unchanged binary128 residual and local error checks to both paths."""
    started = perf_counter()
    a = matrix.tocsr(copy=True)
    a.check_format(full_check=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    n = a.shape[0]
    diagonal = a.diagonal()
    if (not n or a.shape != (n,n) or rhs.ndim != 2 or rhs.shape[0] != n or not rhs.shape[1]
            or not np.isfinite(rhs).all() or not np.isfinite(a.data).all()
            or not np.all(diagonal > 0.) or not np.array_equal(a.indices[a.indptr[1:]-1], np.arange(n))
            or np.count_nonzero(a.data > 0.) != n):
        raise ValueError('Invalid pressure-ordered storage system')
    failure = None
    for streaming in ([True] if backup else [False, True]):
        record = dict(equation=EQUATION, version=VERSION, rows=n, nnz=a.nnz,
                      ranks=1, mpi_world_size=world.size, effective_backend='ordered substitution',
                      method='row-sweep' if streaming else 'level-sweep',
                      fallback_reason=failure, forced_backup=backup)
        try:
            with np.errstate(over='raise', divide='raise', invalid='raise'):
                step, record['levels'] = (_stream if streaming else _levels)(a, diagonal)
                result = refine(a, rhs, step, record, bounded=world.bounded_ct)
                if not record['diagnostics']['final_local_backward_ok']:
                    raise ValueError('Storage substitution failed the local residual check')
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            if streaming:
                raise ValueError('Storage row sweep failed verification: '+str(exc)[:300]) from exc
            failure = str(exc)[:300] or type(exc).__name__
            continue
        record.update(wall_s=perf_counter()-started, rhs_count=rhs.shape[1])
        world.records.append(record)
        return result

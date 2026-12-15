"""Experimental CPU acceleration for the pinned SciPy exponential action."""

import numpy as np
import scipy
from scipy.sparse.linalg import expm_multiply

BACKEND = 'cpu_scipy_fused_scan_experimental/1'
SUPPORTED = ('1.18.1', '2.5.4', '0.68.1')


def _scan(field, product, coeff):
    """Fuse the scans without contracting the multiply/add or moving a sum."""
    estimate_b = 0.
    estimate_f = 0.
    for row in range(field.shape[0]):
        row_b = 0.
        row_f = 0.
        for column in range(field.shape[1]):
            value = coeff * product[row, column]
            updated = field[row, column] + value
            product[row, column] = value
            field[row, column] = updated
            row_b += abs(value)
            row_f += abs(updated)
        estimate_b = max(estimate_b, row_b)
        estimate_f = max(estimate_f, row_f)
    return estimate_b, estimate_f


class FusedCPUExponential:
    def __init__(self):
        self._compiled = None
        self._errors = ()
        self.calls = 0
        self.accelerated_calls = 0
        self.exact_norm_decisions = 0
        numba_version = None
        if (scipy.__version__, np.__version__) == SUPPORTED[:2]:
            try:
                import numba
                from numba.core.errors import NumbaError
            except ImportError:
                pass
            else:
                numba_version = numba.__version__
                if numba_version == SUPPORTED[2]:
                    self._compiled = numba.njit(cache=False, fastmath=False)(_scan)
                    self._errors = (NumbaError, OSError)
        self.identity = dict(backend=BACKEND, scipy=scipy.__version__, numpy=np.__version__,
                             numba=numba_version, binary64_scan_available=self._compiled is not None)

    def __call__(self, operator, state, *, traceA):
        self.calls += 1
        if (self._compiled is not None and scipy.sparse.issparse(operator)
                and operator.dtype==np.float64 and state.ndim==2 and state.dtype==np.float64
                and state.flags.c_contiguous and state.shape[0]==operator.shape[0]):
            try:
                output = self._apply(operator, state, traceA)
            except self._errors:
                self._compiled = None
            else:
                self.accelerated_calls += 1
                return output
        return expm_multiply(operator, state, traceA=traceA)

    def _apply(self, operator, state, trace):
        # Planning follows the pinned SciPy implementation. No norm or
        # Taylor parameter is reused across different steps or operators.
        from scipy.sparse.linalg import _expm_multiply as scipy_core

        tol = 2**-53
        mu = trace / float(operator.shape[0])
        shifted = operator - mu * scipy_core._ident_like(operator)
        norm = scipy_core._exact_1_norm(shifted)
        if norm == 0:
            degree, scale = 0, 1
        else:
            info = scipy_core.LazyOperatorNormInfo(1.*shifted, A_1_norm=norm, ell=2)
            degree, scale = scipy_core._fragment_3_1(info, state.shape[1], tol, ell=2)

        eta = np.exp(mu / float(scale))
        # With normal nonnegative row sums, addition-order roundoff is
        # bounded by the number of columns times machine precision. Route
        # decisions inside a conservative error interval to exact SciPy.
        guard = 32*np.finfo(float).eps*(state.shape[1]+4)
        tiny = 8192*np.finfo(float).tiny
        for segment in range(scale):
            total = state.copy()
            preceding_norm = scipy_core._exact_inf_norm(state)
            for term in range(degree):
                preceding = state
                state = shifted.dot(state)
                row_norm, total_norm = self._compiled(total, state, 1./float(scale*(term+1)))
                lhs, rhs = preceding_norm + row_norm, tol * total_norm
                if (not np.isfinite(lhs+rhs) or min(lhs,rhs)<=tiny
                        or abs(lhs-rhs)<=guard*max(lhs,rhs)):
                    self.exact_norm_decisions += 1
                    lhs = scipy_core._exact_inf_norm(preceding) + scipy_core._exact_inf_norm(state)
                    rhs = tol * scipy_core._exact_inf_norm(total)
                if lhs <= rhs:
                    break
                preceding_norm = row_norm
            state = eta * total
        return state

/* Correction accumulation and unscaled residual. No linear solve here. */
#include <stdint.h>
#include <math.h>

#if !defined(__FLT128_MANT_DIG__) || __FLT128_MANT_DIG__ != 113
#error A binary128 type with 113 bits of precision is required
#endif

typedef __float128 wide;

int fr_correct_v1(int64_t n, int64_t m, const int64_t *ptr, const int64_t *idx,
                  const double *a, const double *b, const double *update,
                  double *hi, double *lo, double *residual) {
    for (int64_t k=0; k<n*m; ++k) {
        wide next=((wide)hi[k]+lo[k])+update[k];
        hi[k]=(double)next;
        lo[k]=(double)(next-hi[k]);
        if (!isfinite(hi[k]) || !isfinite(lo[k])) return 1;
    }
    for (int64_t row=0; row<n; ++row) {
        for (int64_t j=0; j<m; ++j) {
            wide r=b[row*m+j];
            for (int64_t e=ptr[row]; e<ptr[row+1]; ++e) {
                int64_t k=idx[e]*m+j;
                r-=(wide)a[e]*((wide)hi[k]+lo[k]);
            }
            residual[row*m+j]=(double)r;
            if (!isfinite(residual[row*m+j])) return 2;
        }
    }
    return 0;
}

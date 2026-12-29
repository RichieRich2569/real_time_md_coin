"""Study scripts of December 2026 (not part of the installed library). Caps BLAS/numba threads before NumPy is loaded."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

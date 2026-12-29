"""One thread per test process: the matrices are small, and extra BLAS threads only compete with each other. Runs before NumPy loads."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

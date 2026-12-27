"""GP-COIN workspace: COIN contextual inference over Gaussian-process dynamics memories. Caps BLAS/numba threads."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

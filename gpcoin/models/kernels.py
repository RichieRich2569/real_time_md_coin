"""Kernels as small parameter objects plus numba kernel matrices.

    k(x,x') = v0 + sum_d v_d x_d x'_d + sf2 exp(-1/2 sum_d (x_d - x'_d)^2 / ls_d^2)      (Rasmussen & Williams 2006, ch. 2, 4)

'lin' = first two terms (Bayesian linear regression with bias), 'rbf' = last term (ARD), 'add' = the sum.
Numba code only sees the flat vector h = [v0, v_1..v_d, sf2, 1/ls_1..1/ls_d] (length 2d+2); all zeros = no kernel.
"""
import numpy as np
from numba import njit

LOG2E, LN2HI, LN2LO, MAGIC = 1.4426950408889634, 6.93147180369123816490e-01, 1.90821492927058770002e-10, 6755399441055744.0


class Kernel:
    """Covariance function on R^d. kind: 'lin', 'rbf' or 'add' (sum). v0: bias variance; v: variance of each linear weight;
    sf2: RBF variance; ls: RBF length scale of each input. Scalars are used for every input. k(A, B) gives the matrix."""
    def __init__(self, kind, d, v0=1.0, v=1.0, sf2=1.0, ls=1.0):
        self.kind, self.d = kind, d
        self.v0, self.v = (0.0, np.zeros(d)) if kind == "rbf" else (float(v0), np.broadcast_to(np.asarray(v, float), (d,)).copy())
        self.sf2 = 0.0 if kind == "lin" else float(sf2)
        self.ls = np.broadcast_to(np.asarray(ls, float), (d,)).copy()

    @property
    def h(self):
        """Flat parameter vector used by the compiled code."""
        return np.concatenate([[self.v0], self.v, [self.sf2], 1 / self.ls])

    def scaled(self, c):
        """The same kernel with its variance multiplied by c."""
        return Kernel(self.kind, self.d, self.v0 * c, self.v * c, self.sf2 * c, self.ls)

    def __call__(self, A, B):
        return kmat(np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float)), self.h)

    def __repr__(self):
        return f"Kernel({self.kind}, v0={self.v0:.3g}, v={np.round(self.v, 3)}, sf2={self.sf2:.3g}, ls={np.round(self.ls, 3)})"


def zero_kernel(d):
    """The kernel of a function that is always zero."""
    return Kernel("lin", d, v0=0.0, v=0.0)


@njit(cache=True, fastmath={"contract", "nnan", "ninf"}, error_model="numpy")
def vexp(z, n, t, ti, out, c):
    """Vectorised out[j] += c exp(z[j]) for z <= 0."""
    # out[j] += c exp(z[j]), z <= 0; argument reduction + degree-11 polynomial (rel. error ~1e-15), written so LLVM vectorises it.
    # t is a float64 scratch buffer and ti its int64 view.
    for j in range(n):
        t[j] = max(z[j], -700.0) * LOG2E + MAGIC
    for j in range(n):
        k = t[j] - MAGIC
        r = (max(z[j], -700.0) - k * LN2HI) - k * LN2LO
        z[j] = 1 + r * (1 + r * (1 / 2 + r * (1 / 6 + r * (1 / 24 + r * (1 / 120 + r * (1 / 720 + r * (1 / 5040 + r * (
            1 / 40320 + r * (1 / 362880 + r * (1 / 3628800 + r / 39916800))))))))))
    for j in range(n):
        ti[j] = (ti[j] + 1023) << 52
    for j in range(n):
        out[j] += c * z[j] * t[j]


@njit(cache=True, fastmath=True, error_model="numpy")
def kmat(A, B, h):
    """Kernel matrix (m, n) between rows of A and B for parameters h."""
    m, n, d = A.shape[0], B.shape[0], A.shape[1]
    K = np.zeros((m, n))
    v0, sf2, lin = h[0], h[d + 1], False
    for k in range(d + 1):
        lin = lin or h[k] != 0
    BT = np.empty((d, n))
    for j in range(n):
        for k in range(d):
            BT[k, j] = B[j, k]
    z, t = np.empty(n), np.empty(n)
    ti = t.view(np.int64)
    for i in range(m):
        Ki = K[i]
        if lin:
            for j in range(n):
                Ki[j] = v0
            for k in range(d):
                c, b = h[1 + k] * A[i, k], BT[k]
                for j in range(n):
                    Ki[j] += c * b[j]
        if sf2 != 0:
            for j in range(n):
                z[j] = 0.0
            for k in range(d):
                a, il, b = A[i, k], h[d + 2 + k], BT[k]
                for j in range(n):
                    q = (a - b[j]) * il
                    z[j] -= 0.5 * q * q
            vexp(z, n, t, ti, Ki, sf2)
    return K


@njit(cache=True, fastmath=True, error_model="numpy")
def kdiag(A, h):
    """k(a, a) for every row of A."""
    d = A.shape[1]
    o = np.empty(A.shape[0])
    for i in range(A.shape[0]):
        s = h[0] + h[d + 1]
        for k in range(d):
            s += h[1 + k] * A[i, k] * A[i, k]
        o[i] = s
    return o

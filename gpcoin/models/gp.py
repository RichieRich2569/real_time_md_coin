"""Exact online GP memories (contract: predict / logpdf / update / clone / propagate / compress / fast).

Model, output o = 1..p, all outputs share the input kernel and are independent a priori:
    y_o = g_o(xi) + w_o,  g_o ~ GP(0, scale_o k),  w_o ~ N(0, noise_o)
    k((xi,i,t),(xi',j,t')) = aS^|t-t'| kS(xi,xi') + delta_ij aH^|t-t'| kH(xi,xi')       i,j = context (head), t = trial
kH = None gives a single-function memory. With both parts it is the BODY-HEAD multi-task GP, conditioned JOINTLY
(additive / intercept-type co-regionalisation; Bonilla, Chai & Williams 2007; Duvenaud et al. 2011).

Per-output scales are exact: dividing by scale_o leaves K + lam_o I, lam_o = noise_o / scale_o; one factor is kept per distinct
lam_o (a single one when all ratios agree).

Drift: g_n = a g_{n-1} + eta_n, eta_n ~ GP(0, (1 - a^2) k) (evolution mean m_j = 0, the nominal model) is equivalent to the time kernel
a^|n-n'| k (Hartikainen & Sarkka 2010). propagate(dn) only advances the clock: training covariances depend on |t-t'| and stay the
same, cross covariances shrink by a^(clock - t_i). a = 1 is the identity.

Numerics: the inverse Cholesky factor J = chol(K + lam I)^-1 is stored. One observation appends one row to J (O(n^2)) and never changes
old rows, so there is no accumulating downdate error, no periodic refactorisation, latent variance = k** - |J k*|^2 (clipped at 0), and
clones share the buffer copy-on-write (clone O(n); the first append of a second clone copies it, O(n^2)).
Jitter policy: none is added to predictions; lam_o is floored at 1e-8 * mean prior variance (kernel units), which acts as noise.

A purely linear prior uses LinearMemory: the same posterior in weight space (O(d^2), never needs a cap). Use make_memory(prior).
"""
import copy
import numpy as np
from numba import njit
from scipy.linalg.lapack import dpotrf, dtrtri
from .kernels import kmat, kdiag, vexp

LOG2PI = np.log(2 * np.pi)
FM = dict(cache=True, fastmath=True, error_model="numpy")


class Prior:
    """noise (p,) known process-noise VARIANCE; scale (p,) prior variance multiplier; aS, aH per-trial retention in [0, 1]."""

    def __init__(self, kS, noise, scale=1.0, kH=None, aS=1.0, aH=1.0):
        self.kS, self.kH, self.aS, self.aH = kS, kH, float(aS), float(aH)
        self.noise = np.atleast_1d(np.asarray(noise, float)).copy()
        self.p, self.d = len(self.noise), kS.d
        self.scale = np.broadcast_to(np.asarray(scale, float), (self.p,)).copy()
        self.hS = kS.h
        self.hH = np.zeros(2 * self.d + 2) if kH is None else kH.h
        typical = max(self.hS[:self.d + 2].sum() + self.hH[:self.d + 2].sum(), 1e-12)
        lam = np.maximum(self.noise / np.maximum(self.scale, 1e-300), 1e-8 * typical)
        if np.ptp(lam) <= 1e-12 * lam.max():
            self.lam, self.q = lam[:1].copy(), np.zeros(self.p, np.int64)       # q: output -> factor index
        else:
            self.lam, self.q = lam, np.arange(self.p)

    def replace(self, **kw):
        """Copy with some arguments changed."""
        a = dict(kS=self.kS, noise=self.noise, scale=self.scale, kH=self.kH, aS=self.aS, aH=self.aH)
        a.update(kw)
        return Prior(**a)

    def cov(self, X, t, h, X2=None, t2=None, h2=None):
        """Prior covariance (kernel units, no noise) between points at inputs X, trials t, contexts h and a second such set."""
        # full prior covariance (kernel units, no noise)
        X2, t2, h2 = (X, t, h) if X2 is None else (X2, t2, h2)
        dt = np.abs(np.asarray(t, float)[:, None] - np.asarray(t2, float)[None])
        K = kmat(X, X2, self.hS)
        if self.aS != 1: K *= self.aS ** dt
        if self.kH is not None:
            M = np.asarray(h)[:, None] == np.asarray(h2)[None]
            K += kmat(X, X2, self.hH) * (M if self.aH == 1 else M * self.aH ** dt)
        return K


def as_point(xi, y, d, p):
    """One observation as (1, d) and (p,) arrays. Compiled code does not check bounds, so wrong sizes must stop here."""
    x, y = np.ascontiguousarray(np.asarray(xi, float).reshape(1, -1)), np.ascontiguousarray(np.asarray(y, float).reshape(-1))
    if x.shape[1] != d or y.size != p: raise ValueError(f"expected an input of size {d} and an output of size {p}, got {x.shape[1]} and {y.size}")
    return x, y


def as_inputs(Xs, d):
    """Query inputs as a contiguous (m, d) array, checked."""
    X = np.ascontiguousarray(np.atleast_2d(np.asarray(Xs, float)))
    if X.ndim != 2 or X.shape[1] != d: raise ValueError(f"expected inputs of shape (m, {d}), got {X.shape}")
    return X


# ---------------------------------------------------------------- numba core
@njit(**FM)
def tri_mul(J, k, n):
    """J k for lower-triangular J (n, n) and k (n, m)."""
    # J k for lower-triangular J (n,n) and k (n,m), row-major
    m = k.shape[1]
    V = np.zeros((n, m))
    for i in range(n):
        Vi, Ji = V[i], J[i]
        j = 0
        while j + 3 <= i:
            a, b, c, e = Ji[j], Ji[j + 1], Ji[j + 2], Ji[j + 3]
            k0, k1, k2, k3 = k[j], k[j + 1], k[j + 2], k[j + 3]
            for l in range(m):
                Vi[l] += a * k0[l] + b * k1[l] + c * k2[l] + e * k3[l]
            j += 4
        while j <= i:
            a, k0 = Ji[j], k[j]
            for l in range(m):
                Vi[l] += a * k0[l]
            j += 1
    return V


@njit(**FM)
def tri_vec(J, k, n):
    """J k for lower-triangular J and a vector k."""
    v = np.empty(n)
    for i in range(n):
        s, Ji = 0.0, J[i]
        for j in range(i + 1):
            s += Ji[j] * k[j]
        v[i] = s
    return v


@njit(**FM)
def tri_tvec(J, v, n):
    """J^T v for lower-triangular J."""
    # J^T v
    b = np.zeros(n)
    for i in range(n):
        c, Ji = v[i], J[i]
        for j in range(i + 1):
            b[j] += c * Ji[j]
    return b


@njit(**FM)
def cross_vec(x, X, n, wS, wH, hS, hH, both):
    """Prior covariance between one input and the n stored points, with retention weights."""
    k = kmat(x, X[:n], hS)[0]
    for i in range(n):
        k[i] *= wS[i]
    if both:
        kh = kmat(x, X[:n], hH)[0]
        for i in range(n):
            k[i] += wH[i] * kh[i]
    return k


@njit(**FM)
def point_stats(x, X, n, wS, wH, hS, hH, both, J, alpha, q, lam, scale, noise, y):
    """One-point predictive: whitened covariance V and latent variance s per factor, error e, log density."""
    # one-point predictive: k*, J k* per factor, latent var (kernel units) per factor, residual, log N(y; mu, var + noise)
    k = cross_vec(x, X, n, wS, wH, hS, hH, both)
    kss = kdiag(x, hS)[0] + (kdiag(x, hH)[0] if both else 0.0)
    V, s = np.empty((len(lam), n)), np.empty(len(lam))
    for f in range(len(lam)):
        V[f] = tri_vec(J[f], k, n)
        a = kss
        for i in range(n):
            a -= V[f, i] * V[f, i]
        s[f] = max(a, 0.0)
    e, lp = np.empty(len(y)), 0.0
    for o in range(len(y)):
        mu = 0.0
        for i in range(n):
            mu += k[i] * alpha[i, o]
        e[o] = y[o] - mu
        S = scale[o] * s[q[o]] + max(noise[o], scale[o] * lam[q[o]])
        lp -= 0.5 * (LOG2PI + np.log(S) + e[o] * e[o] / S)
    return V, s, e, lp


@njit(**FM)
def append_point(J, alpha, n, V, s, e, q, lam):
    """Grow the inverse Cholesky factors J and dual weights alpha by one observation, O(n^2)."""
    # J <- [[J, 0], [-b^T/r, 1/r]], b = J^T V, r^2 = s + lam;   alpha <- [alpha - b e/r^2, e/r^2]
    for f in range(len(lam)):
        r2 = s[f] + lam[f]
        r = np.sqrt(r2)
        b = tri_tvec(J[f], V[f], n)
        row = J[f, n]
        for i in range(n):
            row[i] = -b[i] / r
        row[n] = 1 / r
        for o in range(len(e)):
            if q[o] == f:
                c = e[o] / r2
                for i in range(n):
                    alpha[i, o] -= b[i] * c
                alpha[n, o] = c


@njit(**FM)
def predict_core(Xs, X, n, wS, wH, hS, hH, both, J, alpha, q, scale, want_var):
    """Posterior mean and latent variance at inputs Xs from the dual representation."""
    m, p = Xs.shape[0], alpha.shape[1]
    k = kmat(X[:n], Xs, hS)
    for i in range(n):
        for l in range(m):
            k[i, l] *= wS[i]
    if both:
        kh = kmat(X[:n], Xs, hH)
        for i in range(n):
            c = wH[i]
            if c != 0:
                for l in range(m):
                    k[i, l] += c * kh[i, l]
    mu, var = np.zeros((m, p)), np.zeros((m, p))
    for i in range(n):
        for o in range(p):
            c = alpha[i, o]
            for l in range(m):
                mu[l, o] += c * k[i, l]
    if want_var:
        kss = kdiag(Xs, hS)
        if both:
            kss += kdiag(Xs, hH)
        for f in range(J.shape[0]):
            V = tri_mul(J[f], k, n)
            s = kss.copy()
            for i in range(n):
                for l in range(m):
                    s[l] -= V[i, l] * V[i, l]
            for o in range(p):
                if q[o] == f:
                    for l in range(m):
                        var[l, o] = scale[o] * max(s[l], 0.0)
    return mu, var


# ---------------------------------------------------------------- flat prediction for controllers
@njit(**FM)
def _rbf_sum(Xs, Z, A, il, mu):
    # mu += sum_i A[i] exp(-|x il - Z[i]|^2 / 2), Z already divided by the lengthscales
    m, n, d, p = Xs.shape[0], Z.shape[0], Xs.shape[1], A.shape[1]
    z, t, g = np.empty(m), np.empty(m), np.empty(m)
    ti = t.view(np.int64)
    XT = np.empty((d, m))
    for l in range(m):
        for k in range(d):
            XT[k, l] = Xs[l, k] * il[k]
    M = np.zeros((p, m))
    for i in range(n):
        for l in range(m):
            z[l] = 0.0
            g[l] = 0.0
        for k in range(d):
            b, xk = Z[i, k], XT[k]
            for l in range(m):
                q = xk[l] - b
                z[l] -= 0.5 * q * q
        vexp(z, m, t, ti, g, 1.0)
        for o in range(p):
            c, Mo = A[i, o], M[o]
            for l in range(m):
                Mo[l] += c * g[l]
    for o in range(p):
        for l in range(m):
            mu[l, o] += M[o, l]


@njit(**FM)
def monomials(Xs, E):
    """Polynomial features of [1, x] listed in the index table E."""
    # feature f = z[E0] z[E1] z[E2] with z = [1, x]
    m = Xs.shape[0]
    F = np.ones((m, E.shape[0]))
    for f in range(E.shape[0]):
        for r in range(E.shape[1]):
            k = E[f, r]
            if k > 0:
                for l in range(m):
                    F[l, f] *= Xs[l, k - 1]
    return F


@njit(**FM)
def fast_mean(Xs, ZS, AS, iS, ZH, AH, iH, B, C, E):
    """Predictive mean (m,p) from mem.fast(): linear part B (d+1,p) on [1,x]; RBF sums over shared points ZS (weights AS) and
    active-head points ZH (weights AH), Z = X / lengthscale, i* = 1 / lengthscale; polynomial features E with weights C."""
    m, d, p = Xs.shape[0], Xs.shape[1], B.shape[1]
    mu = np.empty((m, p))
    for l in range(m):
        for o in range(p):
            s = B[0, o]
            for k in range(d):
                s += B[k + 1, o] * Xs[l, k]
            mu[l, o] = s
    if ZS.shape[0] > 0:
        _rbf_sum(Xs, ZS, AS, iS, mu)
    if ZH.shape[0] > 0:
        _rbf_sum(Xs, ZH, AH, iH, mu)
    if E.shape[0] > 0:
        F = monomials(Xs, E)
        for l in range(m):
            for f in range(E.shape[0]):
                for o in range(p):
                    mu[l, o] += F[l, f] * C[f, o]
    return mu


@njit(**FM)
def fast_mean_var(Xs, X, wS, wH, hS, hH, J, alpha, q, scale, W, P, E):
    """Mean and LATENT variance (m,p) from mem.fast_var(): dual part (X, w, h, J, alpha) plus weight-space part (features E,
    mean W (nf,p), unscaled covariance P (nfactors,nf,nf))."""
    both = False
    for i in range(len(hH) // 2 + 1):
        both = both or hH[i] != 0
    mu, var = predict_core(Xs, X, X.shape[0], wS, wH, hS, hH, both, J, alpha, q, scale, True)
    if E.shape[0] > 0:
        F = monomials(Xs, E)
        nf = E.shape[0]
        for l in range(Xs.shape[0]):
            for o in range(len(scale)):
                a, v = 0.0, 0.0
                for i in range(nf):
                    a += F[l, i] * W[i, o]
                    for j in range(nf):
                        v += F[l, i] * P[q[o], i, j] * F[l, j]
                mu[l, o] += a
                var[l, o] += scale[o] * max(v, 0.0)
    return mu, var


def pack_fast(XS, aS, XH, aH, hS, hH):
    """Flat tuple for fast_mean from dual weights: mean(x) = sum_i kS(x, XS_i) aS_i + sum_i kH(x, XH_i) aH_i."""
    d, p = XS.shape[1], aS.shape[1]
    B = np.zeros((d + 1, p))
    for h, Z, a in ((hS, XS, aS), (hH, XH, aH)):
        if h[:d + 1].any() and len(Z):
            B[0] += h[0] * a.sum(0)
            B[1:] += h[1:d + 1, None] * (Z.T @ a)
    iS, iH = hS[d + 2:].copy(), hH[d + 2:].copy()
    n0 = np.zeros((0, d)), np.zeros((0, p))
    ZS, AS = (np.ascontiguousarray(XS * iS), np.ascontiguousarray(aS * hS[d + 1])) if hS[d + 1] else n0
    ZH, AH = (np.ascontiguousarray(XH * iH), np.ascontiguousarray(aH * hH[d + 1])) if hH[d + 1] else n0
    return ZS, AS, iS, ZH, AH, iH, B, np.zeros((0, p)), np.zeros((0, 3), np.int64)


def factor(K, lam):
    """Inverse lower Cholesky factors of K + lam_f I, shape (len(lam), n, n), row-major."""
    n = len(K)
    J = np.zeros((len(lam), n, n))
    for f, l in enumerate(lam):
        L, info = dpotrf(K + l * np.eye(n), lower=1, clean=1)
        if info: raise np.linalg.LinAlgError("K + noise not positive definite")
        J[f] = dtrtri(L, lower=1)[0]
    return J


@njit(**FM)
def eliminate(P, rel, lam, drop):
    """Backward elimination: mask of the points left after removing `drop` points, least informative first."""
    # backward elimination on P = (K + lam I)^-1: remove `drop` points one by one, each time the one with the smallest
    # rel_i * leave-one-out latent variance (1/P_ii - lam); exact O(n^2) downdate after each removal
    n = P.shape[0]
    keep = np.ones(n, np.bool_)
    for _ in range(drop):
        b, bi = np.inf, -1
        for i in range(n):
            if keep[i]:
                s = rel[i] * max(1 / P[i, i] - lam, 0.0)
                if s < b:
                    b, bi = s, i
        keep[bi] = False
        r = P[bi].copy()
        for i in range(n):
            if keep[i]:
                c, Pi = r[i] / r[bi], P[i]
                for j in range(n):
                    Pi[j] -= c * r[j]
    return keep


class _Buf:
    """Append-only storage shared by clones: rows [0, used) are immutable."""

    def __init__(self, cap, d, p, nf):
        self.cap, self.used = cap, 0
        self.X, self.Y = np.zeros((cap, d)), np.zeros((cap, p))
        self.t, self.h = np.zeros(cap), np.zeros(cap, np.int64)
        self.J = np.empty((nf, cap, cap))


class ExactMemory:
    """Exact GP posterior over one function (or shared + context-specific parts), grown one observation at a time.
    n: retained points; n_seen: points ever learned; clock: current trial; head: active context. Clones share buffers until they change."""
    def __init__(self, prior, trial=0, head=0, cap0=64):
        self.prior, self.clock, self.head, self.n = prior, float(trial), int(head), 0
        self.buf = _Buf(cap0, prior.d, prior.p, len(prior.lam))
        self.alpha = np.zeros((cap0, prior.p))
        self.both = prior.kH is not None
        self.n_seen = 0             # observations ever assimilated (n = retained)
        self._weights()

    # -- bookkeeping
    X = property(lambda s: s.buf.X[:s.n]); Y = property(lambda s: s.buf.Y[:s.n])
    t = property(lambda s: s.buf.t[:s.n]); h = property(lambda s: s.buf.h[:s.n])

    def _weights(self):
        n, P = self.n, self.prior
        self.wS, self.wH = np.ones(self.alpha.shape[0]), np.ones(self.alpha.shape[0])
        dt = self.clock - self.t
        if P.aS != 1: self.wS[:n] = P.aS ** dt
        if self.both: self.wH[:n] = (self.h == self.head) * (P.aH ** dt if P.aH != 1 else 1.0)

    def _args(self):
        P = self.prior
        return self.buf.X, self.n, self.wS, self.wH, P.hS, P.hH, self.both, self.buf.J, self.alpha, P.q

    def _own(self):
        # make room for one more row and make the tail of the buffer ours (copy-on-write)
        n, b = self.n, self.buf
        if b.used == n and n < b.cap: return
        cap = b.cap if n < b.cap else n + max(64, n // 4)
        c = _Buf(cap, self.prior.d, self.prior.p, len(self.prior.lam))
        for a in ("X", "Y", "t", "h"): getattr(c, a)[:n] = getattr(b, a)[:n]
        c.J[:, :n, :n] = b.J[:, :n, :n]
        c.used, self.buf = n, c
        if len(self.alpha) != cap:
            al = np.zeros((cap, self.prior.p)); al[:n] = self.alpha[:n]; self.alpha = al
            self._weights()

    # -- contract
    def predict(self, Xs, var=True):
        """Mean and latent variance (m, p) of the function at inputs Xs (m, d), observation noise NOT included. var=False skips the variance (zeros)."""
        Xs = as_inputs(Xs, self.prior.d)
        return predict_core(Xs, *self._args(), self.prior.scale, var)

    def _stats(self, xi, y):
        P = self.prior
        x, y = as_point(xi, y, P.d, P.p)
        return (x, y) + point_stats(x, *self._args(), P.lam, P.scale, P.noise, y)

    def logpdf(self, xi, y):
        """log p(y | xi, data so far), noise included. Does not change the memory."""
        return self._stats(xi, y)[-1]

    def update(self, xi, y):
        """Learn one observation. Returns the predictive log density it had before it was learned."""
        self._own()
        x, y, V, s, e, lp = self._stats(xi, y)
        b, n = self.buf, self.n
        append_point(b.J, self.alpha, n, V, s, e, self.prior.q, self.prior.lam)
        b.X[n], b.Y[n], b.t[n], b.h[n] = x[0], y, self.clock, self.head
        self.wS[n] = self.wH[n] = 1.0
        self.n = b.used = n + 1
        self.n_seen += 1
        return lp

    def clone(self, head=None):
        """Independent copy; learning in one does not affect the other. `head` selects the active context where a memory holds several."""
        c = copy.copy(self)
        c.alpha = self.alpha.copy()
        c.wS, c.wH = self.wS.copy(), self.wH.copy()
        if head is not None and head != c.head:
            c.head = int(head); c._weights()
        return c

    def propagate(self, dn):
        """Let dn trials pass without data (applies the retention of the prior, if any). Returns self."""
        if dn:
            self.clock += dn
            if self.prior.aS != 1 or self.prior.aH != 1: self._weights()
        return self

    def condition(self, X, Y, t=None, h=None):
        """Replace the retained data and refactorise, O(n^3). Same posterior as updating point by point."""
        P, X, Y = self.prior, np.asarray(X, float).copy(), np.asarray(Y, float).copy()
        n = len(X)
        t = np.full(n, self.clock) if t is None else np.array(t, float)
        h = np.full(n, self.head) if h is None else np.array(h, np.int64)
        b = _Buf(n + 64, P.d, P.p, len(P.lam))
        b.X[:n], b.Y[:n], b.t[:n], b.h[:n], b.used = X, Y, t, h, n
        self.alpha = np.zeros((b.cap, P.p))
        if n:
            J = factor(P.cov(X, t, h), P.lam)
            b.J[:, :n, :n] = J
            for o in range(P.p): self.alpha[:n, o] = J[P.q[o]].T @ (J[P.q[o]] @ Y[:, o])
        self.buf, self.n, self.n_seen = b, n, max(self.n_seen, n)
        self._weights()
        return self

    def select(self, cap, head=None):
        """Indices of the points to keep when at most `cap` may stay (with head=j: `cap` points of head j, all of the others).
        Policy: backward greedy elimination of the point the others predict best (smallest leave-one-out latent variance), multiplied by
        the share of its prior variance still relevant now (a^2(clock - t), so drifted-away data go first). It ignores Y, so the selection
        does not bias the residuals; dropping data can only widen the posterior. The factor with the smallest lam decides."""
        over = (self.n if head is None else int((self.h == head).sum())) - cap
        if over <= 0: return np.ones(self.n, bool)
        P, f = self.prior, int(np.argmin(self.prior.lam))
        J = np.tril(self.buf.J[f, :self.n, :self.n])
        dt = self.clock - self.t
        s, k = kdiag(self.X, P.hS), kdiag(self.X, P.hH)
        rel = (s * P.aS ** (2 * dt) + k * P.aH ** (2 * dt)) / np.maximum(s + k, 1e-300)
        if head is not None: rel = np.where(self.h == head, rel, 1e200)
        return eliminate(np.ascontiguousarray(J.T @ J), rel, P.lam[f], over)

    def compress(self, cap, head=None):
        """Keep only the points chosen by :meth:`select`. The result is the exact GP posterior given that subset (unchanged when n <= cap)."""
        keep = self.select(cap, head)
        if keep.all(): return self
        return self.condition(self.X[keep], self.Y[keep], self.t[keep], self.h[keep])

    def fast(self):
        """Flat arrays for :func:`gpcoin.models.gp.fast_mean`: the posterior mean in a form that compiled controllers can call."""
        n, al = self.n, self.alpha[:self.n]
        act = np.flatnonzero(self.wH[:n]) if self.both else np.zeros(0, np.int64)
        return pack_fast(self.X, al * self.wS[:n, None], self.X[act], al[act] * self.wH[act, None], self.prior.hS, self.prior.hH)

    def fast_var(self):
        """Flat arrays for :func:`gpcoin.models.gp.fast_mean_var`, or None if this memory has no flat variance form."""
        P, n = self.prior, self.n
        return (self.X, self.wS[:n], self.wH[:n], P.hS, P.hH, self.buf.J, self.alpha[:n], P.q, P.scale,
                np.zeros((0, P.p)), np.zeros((len(P.lam), 0, 0)), np.zeros((0, 3), np.int64))

    def components(self, Xs):
        """Posterior of the two additive parts for the active head: dict with bm, hm (means), bv, hv (vars), cov (body-head
        cross-covariance), each (m,p). Total var = bv + hv + 2 cov."""
        P, n, Xs = self.prior, self.n, as_inputs(Xs, self.prior.d)
        kb = kmat(self.X, Xs, P.hS) * self.wS[:n, None]
        kh = kmat(self.X, Xs, P.hH) * self.wH[:n, None]
        m = len(Xs)
        bv, hv, cov = np.zeros((m, P.p)), np.zeros((m, P.p)), np.zeros((m, P.p))
        for o in range(P.p):
            J = self.buf.J[P.q[o]]
            Vb, Vh = tri_mul(J, kb, n), tri_mul(J, kh, n)
            bv[:, o] = P.scale[o] * (kdiag(Xs, P.hS) - (Vb ** 2).sum(0))
            hv[:, o] = P.scale[o] * (kdiag(Xs, P.hH) - (Vh ** 2).sum(0))
            cov[:, o] = -P.scale[o] * (Vb * Vh).sum(0)
        return dict(bm=kb.T @ self.alpha[:n], hm=kh.T @ self.alpha[:n], bv=bv, hv=hv, cov=cov)

    def state_dict(self):
        """Everything learned, as plain arrays (the prior is not included)."""
        return dict(type="exact", X=self.X.copy(), Y=self.Y.copy(), t=self.t.copy(), h=self.h.copy(), clock=self.clock, head=self.head,
                    n_seen=self.n_seen)

    def load_state(self, s):
        """Restore :meth:`state_dict` into a memory built from the same prior. Returns self."""
        self.clock, self.head = s["clock"], int(s["head"])
        self.condition(s["X"], s["Y"], s["t"], s["h"])
        self.n_seen = s["n_seen"]
        return self


# ---------------------------------------------------------------- weight space
def monomial_table(d, degree):
    """All monomials of z = [1, x] up to `degree` (1 = linear with bias, 3 = cubic) as an (nf, 3) index table."""
    if degree == 1: return np.array([[0, 0, k] for k in range(d + 1)])
    return np.array([[i, j, k] for i in range(d + 1) for j in range(i, d + 1) for k in range(j, d + 1)])


@njit(**FM)
def lin_stats(x, y, W, P, E, q, lam, scale, noise):
    """One-point predictive in weight space: gains G, variances s, errors e, log density."""
    f = monomials(x, E)[0]
    nf = len(f)
    G, s = np.zeros((len(lam), nf)), np.zeros(len(lam))
    for a in range(len(lam)):
        for i in range(nf):
            for j in range(nf):
                G[a, i] += P[a, i, j] * f[j]
            s[a] += G[a, i] * f[i]
        s[a] = max(s[a], 0.0)
    e, lp = np.empty(len(y)), 0.0
    for o in range(len(y)):
        m = 0.0
        for i in range(nf):
            m += f[i] * W[i, o]
        e[o] = y[o] - m
        S = scale[o] * s[q[o]] + max(noise[o], scale[o] * lam[q[o]])
        lp -= 0.5 * (LOG2PI + np.log(S) + e[o] * e[o] / S)
    return G, s, e, lp


@njit(**FM)
def lin_update(W, P, G, s, e, q, lam):
    """Rank-one update of weight mean W and covariance P in place."""
    for a in range(len(lam)):
        c = 1 / (s[a] + lam[a])
        for i in range(G.shape[1]):
            for j in range(G.shape[1]):
                P[a, i, j] -= c * G[a, i] * G[a, j]
    for o in range(len(e)):
        c = e[o] / (s[q[o]] + lam[q[o]])
        for i in range(G.shape[1]):
            W[i, o] += c * G[q[o], i]


class LinearMemory:
    """Bayesian linear regression y_o = W_o . phi(xi) + w_o, W_o ~ N(0, scale_o diag(v)), Kalman form; identical to ExactMemory with
    the 'lin' kernel. Sufficient statistics are finite, so compress() is the identity. feats=(E, v): other monomial features."""

    def __init__(self, prior, trial=0, head=0, feats=None):
        self.prior, self.clock, self.n = prior, float(trial), 0
        self.linear = feats is None
        self.E, v = (monomial_table(prior.d, 1), prior.hS[:prior.d + 1]) if feats is None else feats
        self.P0 = np.repeat(np.diag(np.asarray(v, float))[None], len(prior.lam), 0)
        self.P, self.W = self.P0.copy(), np.zeros((len(self.E), prior.p))

    n_seen = property(lambda s: s.n)

    def predict(self, Xs, var=True):
        """Mean and latent variance (m, p) of the function at inputs Xs (m, d), observation noise NOT included. var=False skips the variance (zeros)."""
        F, P = monomials(as_inputs(Xs, self.prior.d), self.E), self.prior
        mu = F @ self.W
        if not var: return mu, np.zeros_like(mu)
        v = np.stack([((F @ Pq) * F).sum(1) for Pq in self.P], 1)
        return mu, np.maximum(v, 0)[:, P.q] * P.scale

    def _stats(self, xi, y):
        P = self.prior
        return lin_stats(*as_point(xi, y, P.d, P.p), self.W, self.P, self.E, P.q, P.lam, P.scale, P.noise)

    def logpdf(self, xi, y):
        """log p(y | xi, data so far), noise included. Does not change the memory."""
        return self._stats(xi, y)[-1]

    def update(self, xi, y):
        """Learn one observation. Returns the predictive log density it had before it was learned."""
        G, s, e, lp = self._stats(xi, y)
        lin_update(self.W, self.P, G, s, e, self.prior.q, self.prior.lam)
        self.n += 1
        return lp

    def clone(self, head=None):
        """Independent copy; learning in one does not affect the other. `head` selects the active context where a memory holds several."""
        c = copy.copy(self)
        c.P, c.W = self.P.copy(), self.W.copy()
        return c

    def propagate(self, dn):
        """Let dn trials pass without data (applies the retention of the prior, if any). Returns self."""
        self.clock += dn
        a = self.prior.aS ** dn
        if a != 1:
            self.W *= a
            self.P = a * a * self.P + (1 - a * a) * self.P0
        return self

    def compress(self, cap):
        """Reduce the stored data to at most `cap` observations. Returns self."""
        return self

    def fast(self):
        """Flat arrays for :func:`gpcoin.models.gp.fast_mean`: the posterior mean in a form that compiled controllers can call."""
        P, d = self.prior, self.prior.d
        z, zp = np.zeros((0, d)), np.zeros((0, P.p))
        o = np.ones(d)
        if self.linear: return z, zp, o, z, zp, o, self.W.copy(), zp, np.zeros((0, 3), np.int64)
        return z, zp, o, z, zp, o, np.zeros((d + 1, P.p)), self.W.copy(), self.E

    def fast_var(self):
        """Flat arrays for :func:`gpcoin.models.gp.fast_mean_var`, or None if this memory has no flat variance form."""
        P, d = self.prior, self.prior.d
        nf = len(P.lam)
        h = np.zeros(2 * d + 2)
        return np.zeros((0, d)), np.zeros(0), np.zeros(0), h, h, np.zeros((nf, 0, 0)), np.zeros((0, P.p)), P.q, P.scale, self.W, self.P, self.E

    def state_dict(self):
        """Everything learned, as plain arrays (the prior is not included)."""
        return dict(type="linear", W=self.W.copy(), P=self.P.copy(), clock=self.clock, n=self.n)

    def load_state(self, s):
        """Restore :meth:`state_dict` into a memory built from the same prior. Returns self."""
        self.W, self.P, self.clock, self.n = s["W"].copy(), s["P"].copy(), s["clock"], int(s["n"])
        return self


def make_memory(prior, trial=0, head=0):
    """Fresh memory from the prior: weight space for a purely linear single-function prior, else dual."""
    lin = prior.kH is None and prior.kS.kind == "lin"
    return (LinearMemory if lin else ExactMemory)(prior, trial=trial, head=head)

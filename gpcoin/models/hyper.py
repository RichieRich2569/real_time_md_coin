"""Empirical-Bayes hyperparameters: maximise the SUM of exact log marginal likelihoods over development contexts (Rasmussen & Williams
2006, sec. 5.4; hierarchical use as a generic prior for a new context), process noise known and fixed. Analytic gradients, L-BFGS-B.

    log p(Y) = sum_o log N(Y_o; 0, scale_o K + noise_o I),   K = kS + M * kH,   dL = <G, dK>,
    G = sum_o scale_o (a_o a_o' - (scale_o K + noise_o I)^-1) / 2,   a_o = (scale_o K + noise_o I)^-1 Y_o
M is 0 (single function), delta_ij (body-head) or exp(-|th_i - th_j|^2 / (2 lth^2)) (latent GP, used in latent.py).
scale_1 = 1 fixes the scale/amplitude ambiguity. Box bounds only, no hyperprior.
"""
import numpy as np
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.optimize import minimize
from .kernels import Kernel, kmat
from .gp import Prior, LOG2PI


def subsample(datasets, max_n, seed=0):
    """At most max_n random points of every (X, Y) data set."""
    rng = np.random.default_rng(seed)
    out = []
    for X, Y in datasets:
        i = np.sort(rng.choice(len(X), max_n, replace=False)) if len(X) > max_n else np.arange(len(X))
        out.append((np.asarray(X, float)[i], np.asarray(Y, float).reshape(len(X), -1)[i]))
    return out


class KernelPar:
    """Free log-parameters of one kernel: lin/add: v0, v_1..v_d; rbf/add: sf2, ls_1..ls_d."""

    def __init__(self, kind, d, amp):
        self.kind, self.d = kind, d
        self.lin, self.rbf = kind in ("lin", "add"), kind in ("rbf", "add")
        a = np.log(amp / (self.lin + self.rbf))
        self.x0 = np.concatenate([np.full(d + 1, a - 0.5)] * self.lin + [np.r_[a, np.full(d, 0.3)]] * self.rbf)
        self.lo = np.concatenate([np.full(d + 1, a - 14)] * self.lin + [np.r_[a - 12, np.full(d, -2.5)]] * self.rbf)
        self.hi = np.concatenate([np.full(d + 1, a + 7)] * self.lin + [np.r_[a + 7, np.full(d, 4.0)]] * self.rbf)
        self.size = len(self.x0)

    def kernel(self, x):
        """Kernel with log-parameters x."""
        e, d = np.exp(x[:self.size]), self.d
        r = e[d + 1:] if self.lin else e
        kw = dict(v0=e[0], v=e[1:d + 1]) if self.lin else {}
        if self.rbf: kw.update(sf2=r[0], ls=r[1:])
        return Kernel(self.kind, d, **kw)

    def grad(self, G, X, k, K):
        """Gradient <G, dK/dlog x> for a symmetric G."""
        # <G, dK/dlog x>, G symmetric
        g = []
        if self.lin: g += [[k.v0 * G.sum()], k.v * ((G @ X) * X).sum(0)]
        if self.rbf:
            W = G * (K - k.v0 - (X * k.v) @ X.T if self.lin else K)
            g += [[W.sum()], (2 * (W.sum(1) @ X ** 2) - 2 * ((W @ X) * X).sum(0)) / k.ls ** 2]
        return np.concatenate(g)


def lml_grad(K, Y, scale, noise):
    """Log marginal likelihood, G (dL/dK) and dL/dlog scale."""
    n, L = len(Y), 0.0
    G, gs = np.zeros((n, n)), np.zeros(len(noise))
    for o in range(len(noise)):
        C, info = dpotrf(scale[o] * K + (noise[o] + 1e-8 * scale[o] * np.trace(K) / n) * np.eye(n), lower=1, clean=1)
        if info: return -np.inf, G, gs
        Ci = dpotri(C, lower=1)[0]
        Ci = np.tril(Ci) + np.tril(Ci, -1).T
        a = Ci @ Y[:, o]
        L -= 0.5 * Y[:, o] @ a + np.log(np.diag(C)).sum() + 0.5 * n * LOG2PI
        Go = 0.5 * scale[o] * (np.outer(a, a) - Ci)
        gs[o] = (Go * K).sum()
        G += Go
    return L, G, gs


def _minimise(f, x0, lo, hi, maxiter):
    def g(x):
        L, dL = f(x)
        return (1e10, np.zeros_like(x)) if not np.isfinite(L) else (-L, -dL)
    r = minimize(g, x0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=maxiter))
    return r.x, -r.fun, r


def _amplitudes(datasets, noise):
    s = np.maximum(np.mean([np.mean(Y ** 2, 0) for _, Y in datasets], 0) - noise, 1e-3 * noise + 1e-12)
    return s[0], np.log(s[1:] / s[0])


def prior_objective(datasets, par, noise):
    """Function x -> (summed log marginal likelihood, gradient) over independent data sets."""
    def f(x):
        k, sc = par.kernel(x), np.exp(np.r_[0, x[par.size:]])
        L, g, gs = 0.0, np.zeros(par.size), np.zeros(len(noise))
        for X, Y in datasets:
            K = kmat(X, X, k.h)
            l, G, s = lml_grad(K, Y, sc, noise)
            L, g, gs = L + l, g + par.grad(G, X, k, K), gs + s
        return L, np.r_[g, gs[1:]]
    return f


def fit_prior(datasets, kind, noise, max_n=120, maxiter=80, x0=None, seed=0):
    """datasets: list of (Xi, Y), one per development context, each an independent draw from the same GP prior.
    Returns (Prior, info dict with lml, x, nit)."""
    noise, D = np.atleast_1d(np.asarray(noise, float)), subsample(datasets, max_n, seed)
    amp, ls = _amplitudes(D, noise)
    par = KernelPar(kind, D[0][0].shape[1], amp)
    x0 = np.r_[par.x0, ls] if x0 is None else x0
    x, L, r = _minimise(prior_objective(D, par, noise), x0, np.r_[par.lo, ls - 6], np.r_[par.hi, ls + 6], maxiter)
    return Prior(par.kernel(x), noise, scale=np.exp(np.r_[0, x[par.size:]])), dict(lml=L, x=x, nit=r.nit)


def body_head_objective(X, Y, c, pS, pH, noise):
    """Function x -> (log marginal likelihood, gradient) of the body + head model with labels c."""
    M = (c[:, None] == c[None]).astype(float)
    def f(x):
        kS, kH, sc = pS.kernel(x[:pS.size]), pH.kernel(x[pS.size:pS.size + pH.size]), np.exp(np.r_[0, x[pS.size + pH.size:]])
        KS, KH = kmat(X, X, kS.h), kmat(X, X, kH.h)
        L, G, gs = lml_grad(KS + M * KH, Y, sc, noise)
        return L, np.r_[pS.grad(G, X, kS, KS), pH.grad(G * M, X, kH, KH), gs[1:]]
    return f


def fit_body_head(datasets, kind_body, kind_head, noise, max_total=400, maxiter=80, aS=1.0, aH=1.0, seed=0):
    """Joint fit of body and head kernels on labelled development contexts (one dataset per context). aS, aH are only stored."""
    noise, D = np.atleast_1d(np.asarray(noise, float)), subsample(datasets, max_total // len(datasets), seed)
    X, Y = np.vstack([a for a, _ in D]), np.vstack([b for _, b in D])
    c = np.repeat(np.arange(len(D)), [len(a) for a, _ in D])
    amp, ls = _amplitudes(D, noise)
    pS, pH = KernelPar(kind_body, X.shape[1], amp / 2), KernelPar(kind_head, X.shape[1], amp / 2)
    x, L, r = _minimise(body_head_objective(X, Y, c, pS, pH, noise), np.r_[pS.x0, pH.x0, ls], np.r_[pS.lo, pH.lo, ls - 6],
                        np.r_[pS.hi, pH.hi, ls + 6], maxiter)
    n = pS.size + pH.size
    return (Prior(pS.kernel(x[:pS.size]), noise, scale=np.exp(np.r_[0, x[n:]]), kH=pH.kernel(x[pS.size:n]), aS=aS, aH=aH),
            dict(lml=L, x=x, nit=r.nit))

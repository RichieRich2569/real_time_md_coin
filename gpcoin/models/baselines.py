"""Context-free memories with the Memory interface.

rls(...)       recursive least squares with exponential forgetting (Ljung 1999, ch. 11) in its Bayesian/Kalman form: covariance divided by ff before every
               prediction, linear features with bias (degree=1) or all monomials up to degree 3. Anti-windup: no inflation once
               trace(P) would exceed the prior trace.
WindowGP       exact GP on the last W points, hyperparameters refit every k updates (warm-started L-BFGS on the window's marginal likelihood).
pooled(...)    one ExactMemory for everything, compressed to `cap` when it exceeds cap + slack (no repertoire commits it otherwise).
ZeroMemory     nominal model: mean 0, var 0.
"""
import copy
import numpy as np
from .gp import LinearMemory, ExactMemory, Prior, monomial_table, LOG2PI, pack_fast
from .hyper import KernelPar, prior_objective, _minimise


class RLSMemory(LinearMemory):
    def __init__(self, prior, ff=0.98, degree=1, v=None, trial=0):
        E = monomial_table(prior.d, degree)
        if v is None: v = prior.hS[:prior.d + 1] if degree == 1 and prior.hS[:prior.d + 1].any() else 1.0
        super().__init__(prior, trial, feats=(E, np.broadcast_to(np.asarray(v, float), (len(E),))))
        self.ff = ff
        self._forget()

    def _forget(self):
        # turn P(t|t) into P(t+1|t); called after each update so predict/logpdf always see the predictive covariance
        for f in range(len(self.P)):
            if np.trace(self.P[f]) / self.ff <= np.trace(self.P0[f]): self.P[f] /= self.ff

    def update(self, xi, y):
        lp = super().update(xi, y)
        self._forget()
        return lp


def rls(prior, ff=0.98, degree=1, v=None):
    return RLSMemory(prior, ff, degree, v)


class PooledMemory(ExactMemory):
    def __init__(self, prior, cap=256, slack=32, trial=0):
        super().__init__(prior, trial=trial, cap0=cap + slack + 1)
        self.cap, self.slack = cap, slack

    def update(self, xi, y):
        lp = super().update(xi, y)
        if self.n > self.cap + self.slack: self.compress(self.cap)
        return lp


def pooled(prior, cap=256, slack=32):
    return PooledMemory(prior, cap, slack)


class WindowGP(ExactMemory):
    def __init__(self, prior, W=80, refit_every=40, maxiter=8, trial=0):
        super().__init__(prior, trial=trial, cap0=W + 64)
        self.W, self.k, self.maxiter, self.n_fits = W, refit_every, maxiter, 0
        k = prior.kS.scaled(prior.scale[0])                     # the refit fixes scale_1 = 1
        self.par = KernelPar(k.kind, k.d, 1.0)
        lin, rb = np.r_[k.v0, k.v], np.r_[k.sf2, k.ls]
        x = np.log(np.maximum(np.concatenate([lin] * self.par.lin + [rb] * self.par.rbf), 1e-12))
        self.x = np.r_[x, np.log(prior.scale[1:] / prior.scale[0])]
        self.lo, self.hi = self.x - 4, self.x + 4               # stay within e^4 of the generic prior

    def update(self, xi, y):
        lp = super().update(xi, y)
        if self.n_seen % self.k == 0:
            f = prior_objective([(self.X[-self.W:].copy(), self.Y[-self.W:].copy())], self.par, self.prior.noise)
            self.x = _minimise(f, self.x, self.lo, self.hi, self.maxiter)[0]
            m = self.par.size
            self.prior = Prior(self.par.kernel(self.x[:m]), self.prior.noise, scale=np.exp(np.r_[0, self.x[m:]]))
            self.n_fits += 1
            self.condition(self.X[-self.W:], self.Y[-self.W:], self.t[-self.W:])
        elif self.n > self.W:
            self.condition(self.X[-self.W:], self.Y[-self.W:], self.t[-self.W:])
        return lp


class ZeroMemory:
    def __init__(self, noise, d):
        self.noise, self.d, self.p = np.atleast_1d(np.asarray(noise, float)), d, len(np.atleast_1d(noise))
        self.n, self.clock = 0, 0.0

    def predict(self, Xs, var=True):
        z = np.zeros((len(np.atleast_2d(Xs)), self.p))
        return z, z.copy()

    def logpdf(self, xi, y):
        return float(-0.5 * (LOG2PI + np.log(self.noise) + np.asarray(y, float) ** 2 / self.noise).sum())

    def update(self, xi, y):
        self.n += 1
        return self.logpdf(xi, y)

    def clone(self, head=None): return copy.copy(self)
    def propagate(self, dn): self.clock += dn; return self
    def compress(self, cap): return self

    def fast(self):
        h = np.zeros(2 * self.d + 2)
        return pack_fast(np.zeros((0, self.d)), np.zeros((0, self.p)), np.zeros((0, self.d)), np.zeros((0, self.p)), h, h)

    def fast_var(self): return None
    def state_dict(self): return dict(type="zero", n=self.n)

"""Shared latent-variable GP over dynamics, g(xi, theta_j), theta_j ~ N(0, I) (Saemundsson, Hofmann & Deisenroth 2018).

    k((xi,i),(xi',j)) = kS(xi,xi') + exp(-|theta_i - theta_j|^2 / (2 lth^2)) kH(xi,xi')          (kS = 0 unless body is given)
fit_latent: hyperparameters by maximum marginal likelihood and embeddings by MAP on labelled development data. Embeddings are identified only
up to rotation/reflection and a trade-off with lth, and their fitted uncertainty is NOT propagated (point estimates).
LatentMemory: one novel context. p(theta | its data) is integrated on a fixed grid over [-3, 3]^dq (disc of radius 3 in 2-D) with N(0, I) weights.
  adapt=True   exact joint GP at every node: the new context's own data also refine g(., theta_q). Hyperparameters, embeddings and the
               development data stay frozen. Exact up to the grid.
  adapt=False  function frozen: g at (xi, theta_q) keeps its development posterior, whose error is treated as independent between steps.
               Coherent as that model, but correlated function error is counted as independent evidence, so theta is overconfident.
predict() is moment matched (mixture mean and total variance); logpdf is the exact mixture density. predict(var=True) costs about 1 ms per point.
"""
import copy
import numpy as np
from numba import njit
from .kernels import kmat, kdiag, zero_kernel
from .gp import Prior, ExactMemory, as_point, as_inputs, FM, LOG2PI, factor, tri_mul, pack_fast, fast_mean
from .hyper import KernelPar, fit_prior, lml_grad, subsample, _minimise, _amplitudes


def sqd(A, B):
    """Squared Euclidean distances between rows of A and B."""
    return ((A[:, None] - B[None]) ** 2).sum(-1)


def latent_objective(X, Y, c, C, dq, pS, pH, noise):
    """Function x -> (log posterior, gradient) of kernels, length scale and context embeddings."""
    # x = [body, head, log scale_2.., log lth, theta (C,dq)]; returns log p(Y | theta) + log N(theta; 0, I) and gradient
    nS, nH, p = pS.size if pS else 0, pH.size, len(noise)
    I = np.eye(C)[c]
    def f(x):
        kH, sc = pH.kernel(x[nS:nS + nH]), np.exp(np.r_[0, x[nS + nH:nS + nH + p - 1]])
        l2, th = np.exp(2 * x[nS + nH + p - 1]), x[nS + nH + p:].reshape(C, dq)
        D = sqd(th, th)
        M, KH = np.exp(-0.5 * D / l2)[c][:, c], kmat(X, X, kH.h)
        K = M * KH
        if pS:
            kS = pS.kernel(x[:nS]); KS = kmat(X, X, kS.h); K = K + KS
        L, G, gs = lml_grad(K, Y, sc, noise)
        A = I.T @ (G * M * KH) @ I
        gth = -2 / l2 * (A.sum(1)[:, None] * th - A @ th)
        g = [pS.grad(G, X, kS, KS)] if pS else []
        g += [pH.grad(G * M, X, kH, KH), gs[1:], [(A * D).sum() / l2], (gth - th).ravel()]
        return L - 0.5 * (th ** 2).sum(), np.concatenate(g)
    return f


class LatentModel:
    """Frozen shared model: prior (kS, kH), lth, Theta (C,dq), development data and its factorisation."""

    def __init__(self, prior, lth, Theta, X, Y, c):
        self.prior, self.lth, self.Theta, self.X, self.Y, self.c = prior, float(lth), Theta, X, Y, c
        self.dq = Theta.shape[1]
        self.Tx = Theta[c]
        K = kmat(X, X, prior.hS) + np.exp(-0.5 * sqd(self.Tx, self.Tx) / lth ** 2) * kmat(X, X, prior.hH)
        self.J = factor(K, prior.lam)
        self.z = np.stack([self.J[f] @ Y[:, o] for o, f in enumerate(prior.q)], 1)       # whitened targets


def fit_latent(datasets, kind, noise, dq=1, body=None, max_total=300, maxiter=150, restarts=2, seed=0):
    """datasets: one (Xi, Y) per labelled context. body: optional kernel kind of a theta-independent shared part. -> (LatentModel, info)
    1-D embeddings fold into local optima from random starts, so the first start is spectral: independent per-context GPs under a common
    fitted prior, predicted on common inputs, first dq principal components across contexts. The other restarts are random; best objective wins."""
    noise, D = np.atleast_1d(np.asarray(noise, float)), subsample(datasets, max_total // len(datasets), seed)
    X, Y = np.vstack([a for a, _ in D]), np.vstack([b for _, b in D])
    C, d = len(D), X.shape[1]
    c = np.repeat(np.arange(C), [len(a) for a, _ in D])
    amp, ls = _amplitudes(D, noise)
    pS, pH = (KernelPar(body, d, amp / 2) if body else None), KernelPar(kind, d, amp)
    cat = lambda a: np.concatenate(([getattr(pS, a)] if pS else []) + [getattr(pH, a)])
    f, rng, best = latent_objective(X, Y, c, C, dq, pS, pH, noise), np.random.default_rng(seed), None
    P0 = fit_prior(D, kind, noise, seed=seed)[0]
    probe = X[rng.choice(len(X), min(100, len(X)), replace=False)]
    F = np.stack([ExactMemory(P0).condition(a, b).predict(probe, False)[0].ravel() for a, b in D])
    U, sv, _ = np.linalg.svd(F - F.mean(0), full_matrices=False)
    spectral = U[:, :dq] * np.sqrt(C)
    objs = []
    for i in range(restarts):
        x0 = np.r_[cat("x0"), ls, 0.3, (spectral if i == 0 else rng.standard_normal((C, dq))).ravel()]
        r = _minimise(f, x0, np.r_[cat("lo"), ls - 6, -1.5, np.full(C * dq, -4)], np.r_[cat("hi"), ls + 6, 2.5, np.full(C * dq, 4)], maxiter)
        objs.append(r[1])
        if best is None or r[1] > best[1]: best = r
    x, nS, nK = best[0], pS.size if pS else 0, (pS.size if pS else 0) + pH.size
    P = Prior(pS.kernel(x[:nS]) if pS else zero_kernel(d), noise, scale=np.exp(np.r_[0, x[nK:nK + len(noise) - 1]]), kH=pH.kernel(x[nS:nK]))
    m = LatentModel(P, np.exp(x[nK + len(noise) - 1]), x[nK + len(noise):].reshape(C, dq), X, Y, c)
    return m, dict(objective=best[1], restarts=objs, x=x, nit=best[2].nit)


@njit(**FM)
def node_stats(V, VN, JN, zN, z, kn, kss, n, q):
    """Predictive at one input for every grid node. V (nf,nD,Q) whitened cross-covariance to the development data; VN (nf,Q,cap,nD) the same for the
    context's own n points; JN their inverse Schur factors; zN whitened residuals; kn (n,) prior covariance to own points."""
    nf, nD, Q = V.shape
    p = len(q)
    l, s, mu = np.empty((nf, Q, n)), np.empty((nf, Q)), np.zeros((Q, p))
    for f in range(nf):
        for g in range(Q):
            v = V[f, :, g].copy()
            a = kss
            for i in range(nD):
                a -= v[i] * v[i]
            c = np.empty(n)
            for i in range(n):
                b, Vi = 0.0, VN[f, g, i]
                for j in range(nD):
                    b += Vi[j] * v[j]
                c[i] = kn[i] - b
            for i in range(n):
                b, Ji = 0.0, JN[f, g, i]
                for j in range(i + 1):
                    b += Ji[j] * c[j]
                l[f, g, i] = b
                a -= b * b
            s[f, g] = max(a, 0.0)
            for o in range(p):
                if q[o] == f:
                    b = 0.0
                    for i in range(nD):
                        b += v[i] * z[i, o]
                    for i in range(n):
                        b += l[f, g, i] * zN[g, i, o]
                    mu[g, o] = b
    return l, s, mu


@njit(**FM)
def node_append(JN, zN, l, s, e, n, q, lam):
    """Add one observation to the factors of every grid node."""
    for f in range(len(lam)):
        for g in range(l.shape[1]):
            r = np.sqrt(s[f, g] + lam[f])
            J = JN[f, g]
            for j in range(n):
                b = 0.0
                for i in range(j, n):
                    b += J[i, j] * l[f, g, i]
                J[n, j] = -b / r
            J[n, n] = 1 / r
            for o in range(len(q)):
                if q[o] == f:
                    zN[g, n, o] = e[g, o] / r


class LatentMemory:
    """Memory of one new context whose embedding theta is inferred on a grid (module docstring)."""
    def __init__(self, model, adapt=True, nodes=None, trial=0):
        self.model, self.prior, self.adapt, self.clock, self.n, self.n_seen = model, model.prior, adapt, float(trial), 0, 0
        g = np.linspace(-3, 3, nodes or (25 if model.dq == 1 else 9))
        self.nodes = np.stack(np.meshgrid(*[g] * model.dq, indexing="ij"), -1).reshape(-1, model.dq)
        self.nodes = self.nodes[(self.nodes ** 2).sum(1) <= 9.0001]
        self.kap = np.exp(-0.5 * sqd(model.Tx, self.nodes) / model.lth ** 2)            # (nD, Q)
        self.logw = -0.5 * (self.nodes ** 2).sum(1)
        self.logw -= np.logaddexp.reduce(self.logw)
        self._alloc(48 if adapt else 0)

    def _alloc(self, cap):
        # grow (or copy) the per-node storage
        Q, nf, nD, p, d, n = len(self.nodes), len(self.prior.lam), len(self.model.X), self.prior.p, self.prior.d, self.n
        X, Y, VN, JN, zN = np.zeros((cap, d)), np.zeros((cap, p)), np.zeros((nf, Q, cap, nD)), np.zeros((nf, Q, cap, cap)), np.zeros((Q, cap, p))
        if n:
            X[:n], Y[:n], VN[:, :, :n], JN[:, :, :n, :n], zN[:, :n] = self.X[:n], self.Y[:n], self.VN[:, :, :n], self.JN[:, :, :n, :n], self.zN[:, :n]
        self.X, self.Y, self.VN, self.JN, self.zN, self.cap, self.shared = X, Y, VN, JN, zN, cap, False

    weights = property(lambda s: np.exp(s.logw))

    def theta_posterior(self):
        """Posterior mean and covariance of the embedding theta."""
        w = self.weights
        m = w @ self.nodes
        return m, (self.nodes - m).T @ ((self.nodes - m) * w[:, None])

    def _nodes(self, x):
        P, M = self.prior, self.model
        k = kmat(M.X, x, P.hS) + self.kap * kmat(M.X, x, P.hH)
        V = np.stack([tri_mul(J, k, len(k)) for J in M.J])
        kn = (kmat(x, self.X[:self.n], P.hS) + kmat(x, self.X[:self.n], P.hH))[0]
        return (V,) + node_stats(V, self.VN, self.JN, self.zN, M.z, kn, kdiag(x, P.hS)[0] + kdiag(x, P.hH)[0], self.n, P.q)

    def predict(self, Xs, var=True):
        """Mean and latent variance (m, p) of the function at inputs Xs (m, d), observation noise NOT included. var=False skips the variance (zeros)."""
        Xs = as_inputs(Xs, self.prior.d)
        if not var:
            mu = fast_mean(Xs, *self.fast())
            return mu, np.zeros_like(mu)
        w, mu, v = self.weights, [], []
        for x in Xs:
            _, _, s, m = self._nodes(x[None])
            a = w @ m
            mu.append(a); v.append(w @ (s[self.prior.q].T * self.prior.scale + (m - a) ** 2))
        return np.array(mu), np.array(v)

    def _loglik(self, s, m, y):
        P = self.prior
        S = s[P.q].T * P.scale + np.maximum(P.noise, P.scale * P.lam[P.q])
        return -0.5 * (LOG2PI + np.log(S) + (y - m) ** 2 / S).sum(1)

    def logpdf(self, xi, y):
        """log p(y | xi, data so far), noise included. Does not change the memory."""
        x, y = as_point(xi, y, self.prior.d, self.prior.p)
        _, _, s, m = self._nodes(x)
        return float(np.logaddexp.reduce(self.logw + self._loglik(s, m, y)))

    def _append(self, x, y, V, l, s, m):
        if self.n == self.cap or self.shared: self._alloc(self.cap + 48 * (self.n == self.cap))
        n = self.n
        self.X[n], self.Y[n] = x, y
        self.VN[:, :, n] = V.transpose(0, 2, 1)
        node_append(self.JN, self.zN, l, s, y - m, n, self.prior.q, self.prior.lam)
        self.n = n + 1

    def update(self, xi, y):
        """Learn one observation. Returns the predictive log density it had before it was learned."""
        x, y = as_point(xi, y, self.prior.d, self.prior.p)
        V, l, s, m = self._nodes(x)
        lw = self.logw + self._loglik(s, m, y)
        lp = float(np.logaddexp.reduce(lw))
        self.logw = lw - lp
        if self.adapt: self._append(x[0], y, V, l, s, m)
        self.n_seen += 1
        return lp

    def clone(self, head=None):
        """Independent copy; learning in one does not affect the other. `head` selects the active context where a memory holds several."""
        c = copy.copy(self)
        self.shared = c.shared = True           # both copy on their next append
        return c

    def propagate(self, dn):
        """Let dn trials pass without data (applies the retention of the prior, if any). Returns self."""
        self.clock += dn                        # no drift model for the latent GP
        return self

    def compress(self, cap):
        """Above the cap the oldest own points are dropped from the function posterior; the embedding weights keep their evidence (approximation)."""
        if self.n <= cap: return self
        X, Y, lw = self.X[self.n - cap:self.n].copy(), self.Y[self.n - cap:self.n].copy(), self.logw
        self.n = 0
        self._alloc(cap + 48)
        for x, y in zip(X, Y):
            self._append(x, y, *self._nodes(x[None]))
        self.logw = lw
        return self

    def fast(self):
        """Flat arrays for :func:`gpcoin.models.gp.fast_mean`: the posterior mean in a form that compiled controllers can call."""
        M, P, w, n = self.model, self.prior, self.weights, self.n
        aD, aDk, aN = np.zeros((len(M.X), P.p)), np.zeros((len(M.X), P.p)), np.zeros((n, P.p))
        for o, f in enumerate(P.q):
            an = np.einsum("gij,gi->gj", self.JN[f][:, :n, :n], self.zN[:, :n, o])       # (Q, n)
            aq = M.J[f].T @ (M.z[:, o, None] - np.einsum("gij,gi->jg", self.VN[f][:, :n], an))   # (nD, Q)
            aD[:, o], aDk[:, o], aN[:, o] = aq @ w, (aq * self.kap) @ w, w @ an
        X = np.vstack([M.X, self.X[:n]])
        return pack_fast(X, np.vstack([aD, aN]), X, np.vstack([aDk, aN]), P.hS, P.hH)

    def fast_var(self):
        """Flat arrays for :func:`gpcoin.models.gp.fast_mean_var`, or None if this memory has no flat variance form."""
        return None

    def state_dict(self):
        """Everything learned, as plain arrays (the prior is not included)."""
        return dict(type="latent", X=self.X[:self.n].copy(), Y=self.Y[:self.n].copy(), logw=self.logw.copy(), nodes=self.nodes.copy())

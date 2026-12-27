"""Own dense GP + repertoire fixture (independent of gpcoin.models) and synthetic trials, for the inference tests."""
import gpcoin  # noqa: F401  (thread caps)
import numpy as np
from scipy.linalg import solve_triangular

NOISE = np.array([0.01])


def rbf(ls=0.5, var=1.0):
    return lambda A, B: var * np.exp(-0.5 * ((A[:, None] - B[None]) ** 2).sum(-1) / ls**2)


def linear(var=1.0):
    return lambda A, B: var * A @ B.T


class DenseGP:
    """Incremental Cholesky GP, one kernel and one noise level for all outputs."""
    def __init__(self, kernel, noise):
        self.k, self.noise = kernel, np.asarray(noise, float)
        self.X = self.L = self.A = None

    @property
    def n(self): return 0 if self.X is None else len(self.X)

    def _mv(self, x):
        kss = self.k(x, x)[0, 0]
        if self.X is None: return np.zeros(self.noise.size), kss, None
        v = solve_triangular(self.L, self.k(self.X, x)[:, 0], lower=True)
        return v @ self.A, kss - v @ v, v

    def predict(self, Xs, var=True):
        r = [self._mv(x[None]) for x in np.atleast_2d(Xs)]
        return np.array([a[0] for a in r]), np.array([np.full(self.noise.size, a[1]) for a in r])

    def logpdf(self, xi, y):
        m, s, _ = self._mv(np.asarray(xi, float)[None]); s = s + self.noise
        return float(-0.5 * np.sum((y - m) ** 2 / s + np.log(2 * np.pi * s)))

    def update(self, xi, y):
        x = np.asarray(xi, float)[None]
        m, s, v = self._mv(x); lp = self.logpdf(xi, y); d = np.sqrt(s + self.noise[0]); a = (y - m) / d
        if v is None:
            self.X, self.L, self.A = x, np.array([[d]]), a[None]
        else:
            n = self.n; L = np.zeros((n + 1, n + 1)); L[:n, :n] = self.L; L[n, :n] = v; L[n, n] = d
            self.X, self.L, self.A = np.vstack([self.X, x]), L, np.vstack([self.A, a])
        return lp

    def clone(self):
        g = DenseGP(self.k, self.noise); g.X, g.L, g.A = self.X, self.L, self.A   # update() rebinds, never writes in place
        return g

    def propagate(self, dn): pass
    def compress(self, cap): pass
    def state_dict(self): return dict(X=self.X, L=self.L, A=self.A)


class Rep:
    def __init__(self, make, mems=(), keys=()): self.make, self.m, self.k, self.K = make, mems, keys, len(mems)
    def candidate(self, j, trial): return self.make() if j == self.K else self.m[j].clone()
    def key(self, j): return () if j == self.K else self.k[j]

    def commit(self, j, mem, trial):
        m, k = list(self.m), list(self.k)
        if j == self.K: m.append(None); k.append(())
        m[j] = mem.clone(); k[j] = k[j] + (trial,)
        return Rep(self.make, tuple(m), tuple(k))


def make_rep(kernel=None, noise=NOISE):
    return Rep(lambda: DenseGP(kernel or rbf(), noise))


def make_trials(fs, labels, T, rng, noise=NOISE):
    out = []
    for c in labels:
        X = rng.uniform(-1, 1, (T, 1))
        out.append((X, fs[c](X) + rng.standard_normal((T, 1)) * np.sqrt(noise)))
    return out


def run(L, trials, truth=None):
    for n, (X, Y) in enumerate(trials):
        L.begin_trial(truth[n]) if truth is not None else L.begin_trial()
        for x, y in zip(X, Y): L.observe(x, y)
        L.end_trial()
    return L


A = lambda X: np.sin(3 * X)
B = lambda X: -np.sin(3 * X)
C = lambda X: 0.8 * np.cos(4 * X)
FS = dict(A=A, B=B, C=C)

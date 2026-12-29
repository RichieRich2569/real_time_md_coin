"""COIN's state-space memory for functions: learned retention, learned drift, process noise and bias.

COIN (Heald, Lengyel & Wolpert 2021) gives every context j a scalar state x_n = a_j x_{n-1} + d_j + noise with unknown retention a_j
and drift d_j. Here the state is a function of the input xi (n counts trials, every context evolves on every trial):

    g_n(xi) = a g_{n-1}(xi) + d(xi) + eta_n(xi),     eta_n ~ GP(0, k_q),   d ~ GP(0, k_d),   0 <= a < 1                      (1)
    y       = g_n(xi) + b + w,                       b ~ N(0, bias_var),   w ~ N(0, noise)

A new context starts from the stationary distribution of (1), as in COIN. Then, for a KNOWN a, d and b integrate out and g is an
ordinary GP over (input, trial):

    cov[g_n(xi) + b, g_n'(xi') + b] = k_m(xi, xi') + a^|n-n'| k_s(xi, xi') + bias_var                                       (2)
    k_m = k_d / (1-a)^2    prior of the LONG-RUN MEAN m = d / (1-a), the function the memory decays to
    k_s = k_q / (1-a^2)    prior of the FLUCTUATION g_n - m, which is forgotten at rate a

The unknown a is integrated over a grid a_1..a_M with prior weights:  p(a_i | D) prop. to p(a_i) p(D | a_i), where p(D | a_i) is the
running product of one-step predictive densities. The memory is therefore a mixture of M exact GPs; the grid is the only
approximation (COIN samples a and d in every particle instead).

With a constant kernel, (1) is COIN's own scalar state-space model; see gpcoin.coin_equivalent and tests/test_coin_equivalence.py.
"""
import copy
import numpy as np
from scipy.stats import truncnorm
from .kernels import Kernel, zero_kernel
from .gp import Prior, ExactMemory


def _lse(a):
    m = np.max(a)
    return m if not np.isfinite(m) else m + np.log(np.sum(np.exp(a - m)))


def constant_kernel(d, var):
    """Kernel k(x, x') = var: the function is one unknown number, the same at every input (COIN's scalar state)."""
    return Kernel("lin", d, v0=var, v=0.0)


def add_constant(kernel, var):
    """`kernel` plus a constant of variance `var` (an unknown offset, e.g. COIN's bias)."""
    if var == 0: return kernel
    return Kernel("lin" if kernel.sf2 == 0 else "add", kernel.d, kernel.v0 + var, kernel.v, kernel.sf2, kernel.ls)


class Retention:
    """Prior of the retention factor a on a grid.

    Parameters
    ----------
    values : array_like
        Grid points in [0, 1], retention PER TRIAL. A value of 1 (no forgetting at all) is allowed in the "stationary" form only.
    weights : array_like, optional
        Prior probabilities (normalised here). Default: equal.

    Examples
    --------
    >>> Retention.fixed(0.9).values
    array([0.9])
    >>> Retention.timescales(2, 200, 6)            # time constants of 2 to 200 trials, evenly spaced in log time
    """

    def __init__(self, values, weights=None):
        v = np.atleast_1d(np.asarray(values, float))
        w = np.ones(v.size) if weights is None else np.atleast_1d(np.asarray(weights, float))
        if v.ndim != 1 or w.shape != v.shape: raise ValueError("values and weights must be 1-D and of equal length")
        if not (np.all(v >= 0) and np.all(v <= 1)): raise ValueError("retention must lie in [0, 1]")
        if not (np.all(w >= 0) and w.sum() > 0): raise ValueError("weights must be non-negative and not all zero")
        self.values, self.weights = v, w / w.sum()

    @classmethod
    def fixed(cls, a):
        """A known retention factor (nothing to learn)."""
        return cls([a])

    @classmethod
    def timescales(cls, shortest=2.0, longest=500.0, n=8):
        """a = exp(-1/tau) for n time constants tau (in trials), evenly spaced in log(tau), with equal weights."""
        return cls(np.exp(-1 / np.geomspace(shortest, longest, n)))

    @classmethod
    def truncated_normal(cls, mean, precision, n=5):
        """COIN's prior: N(mean, 1/precision) truncated to [0, 1), as n equally likely points (the mid-quantiles)."""
        sd = 1 / np.sqrt(precision)
        q = (np.arange(n) + 0.5) / n
        v = truncnorm.ppf(q, (0 - mean) / sd, (1 - mean) / sd, loc=mean, scale=sd)
        return cls(np.clip(v, 0, 1 - 1e-9))

    def __repr__(self):
        return f"Retention(values={np.round(self.values, 4)}, weights={np.round(self.weights, 4)})"


class StateSpacePrior:
    """Prior over one context's evolving function; call it to get a fresh :class:`COINMemory`.

    Parameters
    ----------
    fluctuation : Kernel
        form="stationary": k_s, the variance of what is forgotten. form="coin": k_q, the process noise added on every trial.
    noise : array_like, shape (p,)
        Observation (process) noise VARIANCE of each output.
    long_run : Kernel, optional
        form="stationary": k_m, prior of the long-run mean m. form="coin": k_d, prior of the drift d. Default: none, i.e. the memory
        decays to zero (the nominal model).
    retention : Retention, optional
        Prior of a. Default ``Retention.timescales()``: time constants of 2 to 500 trials.
    scale : float or array_like, optional
        Prior variance multiplier of each output.
    form : {"stationary", "coin"}
        Which quantities stay fixed when a varies. "stationary" (default) fixes the total prior variance, so a is identified by how fast
        memories fade, and stays well behaved near a = 1. "coin" is COIN's own parameterisation (1): there k_m grows as 1/(1-a)^2.
        For one known a the two are the same model with k_d = (1-a)^2 k_m and k_q = (1-a^2) k_s.
    bias_var : float
        Variance of COIN's constant observation bias b. It is not identifiable separately from a constant part of m, so predictions
        include it.
    """

    def __init__(self, fluctuation, noise, long_run=None, retention=None, scale=1.0, form="stationary", bias_var=0.0):
        self.retention = Retention.timescales() if retention is None else retention
        if form not in ("stationary", "coin"): raise ValueError("form must be 'stationary' or 'coin'")
        if form == "coin" and self.retention.values.max() >= 1: raise ValueError("form='coin' needs retention < 1")
        self.form, self.bias_var, self.d = form, float(bias_var), fluctuation.d
        self.fluctuation, self.long_run = fluctuation, zero_kernel(self.d) if long_run is None else long_run
        if self.long_run.d != self.d: raise ValueError("both kernels need the same input dimension")
        self.priors = []
        for a in self.retention.values:
            cm, cs = (1.0, 1.0) if form == "stationary" else (1 / (1 - a) ** 2, 1 / (1 - a * a))
            self.priors.append(Prior(add_constant(self.long_run.scaled(cm), self.bias_var), noise, scale, kH=self.fluctuation.scaled(cs), aS=1.0, aH=a))
        P = self.priors[0]
        self.noise, self.scale, self.p = P.noise, P.scale, P.p

    def __call__(self):
        """A fresh memory (makes the prior usable as the `prior_factory` of IndependentRepertoire)."""
        return COINMemory(self)


class COINMemory:
    """Belief about one context's evolving function: a mixture over retention of exact GPs.

    It follows the memory contract of the package (predict, logpdf, update, clone, propagate, compress, fast), so it can replace a
    stationary GP memory anywhere except inside a JointRepertoire. Time only moves through :meth:`propagate`.
    """

    def __init__(self, prior, trial=0):
        self.prior, self.logw = prior, np.log(np.maximum(prior.retention.weights, 1e-300))
        self.members = [ExactMemory(P, trial=trial) for P in prior.priors]

    n = property(lambda s: s.members[0].n, doc="number of retained observations")
    n_seen = property(lambda s: s.members[0].n_seen, doc="number of observations ever assimilated")
    X = property(lambda s: s.members[0].X, doc="retained inputs (n, d)")
    Y = property(lambda s: s.members[0].Y, doc="retained observations (n, p)")

    @property
    def clock(self):
        """Current trial of this memory. Setting it moves a fresh memory to its birth trial."""
        return self.members[0].clock

    @clock.setter
    def clock(self, trial):
        for m in self.members:
            m.clock = float(trial); m._weights()

    # ---- learning ------------------------------------------------------------------------------------------------------
    def logpdf(self, xi, y):
        """log p(y | xi, data so far), noise included, retention integrated out. Does not change the memory."""
        return float(_lse(self.logw + np.array([m.logpdf(xi, y) for m in self.members])))

    def update(self, xi, y):
        """Learn one observation. Returns the predictive log density it had BEFORE it was learned (the evidence COIN needs)."""
        lw = self.logw + np.array([m.update(xi, y) for m in self.members])
        l = _lse(lw)
        if np.isfinite(l): self.logw = lw - l
        return float(l)

    def propagate(self, dn):
        """Let dn trials pass without data: the fluctuation is forgotten, uncertainty grows, the long-run mean is kept."""
        for m in self.members: m.propagate(dn)
        return self

    def clone(self, head=None):
        """Independent copy (data buffers are shared until one of the copies learns something)."""
        c = copy.copy(self)
        c.members, c.logw = [m.clone() for m in self.members], self.logw.copy()
        return c

    def compress(self, cap):
        """Keep at most `cap` observations, the same ones for every retention value (chosen by the most probable one)."""
        if self.n > cap:
            best = self.members[int(np.argmax(self.logw))]
            keep = best.select(cap)
            for m in self.members: m.condition(m.X[keep], m.Y[keep], m.t[keep], m.h[keep])
        return self

    # ---- predictions and parameter posteriors --------------------------------------------------------------------------
    @property
    def weights(self):
        """Posterior probability of each retention value."""
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def _mix(self, parts):
        w = self.weights
        M, V = np.array([p[0] for p in parts]), np.array([p[1] for p in parts])
        mu = np.tensordot(w, M, 1)
        return mu, np.tensordot(w, V + (M - mu) ** 2, 1)

    def predict(self, Xs, var=True):
        """Mean and variance (m, p) of g at the current trial, noise NOT included. The mixture is summarised by its exact moments."""
        parts = [m.predict(Xs, var) for m in self.members]
        if not var:
            mu = np.tensordot(self.weights, np.array([p[0] for p in parts]), 1)
            return mu, np.zeros_like(mu)
        return self._mix(parts)

    def retention(self):
        """Posterior of the retention factor: dict(values, probabilities, mean, sd)."""
        v, w = self.prior.retention.values, self.weights
        mu = float(w @ v)
        return dict(values=v.copy(), probabilities=w, mean=mu, sd=float(np.sqrt(max(w @ (v - mu) ** 2, 0.0))))

    def long_run_mean(self, Xs):
        """Mean and variance (m, p) of m(xi) + b, the function this memory decays to if it is never used again."""
        return self._mix([(c["bm"], c["bv"]) for c in (m.components(Xs) for m in self.members)])

    def drift(self, Xs):
        """Mean and variance (m, p) of COIN's drift d(xi) = (1 - a) m(xi)."""
        if self.prior.bias_var: raise ValueError("drift and bias are not separately identifiable; use long_run_mean")
        out = []
        for a, m in zip(self.prior.retention.values, self.members):
            c = m.components(Xs); out.append(((1 - a) * c["bm"], (1 - a) ** 2 * c["bv"]))
        return self._mix(out)

    # ---- fast mean prediction for the controllers ----------------------------------------------------------------------
    def fast(self):
        """Flat arrays for models.gp.fast_mean, giving the mean averaged over retention. As fast as a single GP."""
        w, F = self.weights, [m.fast() for m in self.members]
        def pool(z, a):
            same = all(f[z].shape == F[0][z].shape for f in F)          # shared inputs: add the dual weights
            if same: return F[0][z], sum(wi * f[a] for wi, f in zip(w, F))
            return np.ascontiguousarray(np.concatenate([f[z] for f in F])), np.ascontiguousarray(np.concatenate([wi * f[a] for wi, f in zip(w, F)]))
        (ZS, AS), (ZH, AH) = pool(0, 1), pool(3, 4)
        return ZS, AS, F[0][2], ZH, AH, F[0][5], sum(wi * f[6] for wi, f in zip(w, F)), F[0][7], F[0][8]

    def fast_var(self):
        """None: no flat variance form; callers use :meth:`predict`."""
        return None

    # ---- storage -------------------------------------------------------------------------------------------------------
    def state_dict(self):
        """Everything learned, as plain arrays (the prior is not included)."""
        return dict(type="coin", logw=self.logw.copy(), members=[m.state_dict() for m in self.members])

    def load_state(self, s):
        """Restore :meth:`state_dict` into a memory that was built from the same prior."""
        if len(s["members"]) != len(self.members): raise ValueError("saved state has a different retention grid")
        self.logw = np.array(s["logw"], float)
        for m, q in zip(self.members, s["members"]): m.load_state(q)
        return self

"""Repertoires: the memories owned by one contextual history (immutable; commit returns a new object).

IndependentRepertoire   one memory per context, no sharing.
JointRepertoire         BODY-HEAD g_j = g_B + g_Hj as ONE multi-task GP over all contexts (kernel kS + delta_ij kH in gp.Prior), so an
                        observation in context i also moves the predictions of every other context through the body, and body and
                        head stay posterior-correlated. A new context inherits the learned body posterior and a fresh head prior.
                        kH = None gives body-only (pooled); kS = zero_kernel(d) gives head-only (= independent).

Body schedule (body_every = M)
  M = 0   exact joint posterior, body and heads learn at every step.
  M >= 1  the body posterior is refreshed only at the end of every M-th trial; heads learn at every step. Between refreshes the belief is
              q(g_B, g_H) = p(g_B | D_c) prod_j p(g_Hj | g_B, D_c, D_pending)
          with D_c the data at the last refresh. It is a proper joint distribution whose body marginal ignores pending data, known as a
          "cut"/modularised posterior (Liu, Bayarri & Berger 2009; Plummer 2015); heads explain pending data conditional on the
          body, with body uncertainty and body-head covariance carried through exactly (CutMemory). At a refresh the pending points enter
          D_c once and q is again the EXACT joint posterior (tested). So M changes when the body learns, never what is finally learned
          (apart from the data cap). Between refreshes q is not the Bayes posterior: that is the modelled restriction.
"""
import copy
import numpy as np
from .kernels import kmat, kdiag
from .gp import Prior, ExactMemory, as_point, as_inputs, make_memory, pack_fast, tri_mul, factor, eliminate, LOG2PI


class IndependentRepertoire:
    """prior_factory: a Prior, or a zero-argument callable returning a fresh memory. commit() takes ownership of mem."""

    def __init__(self, prior_factory, cap=256):
        self.new, self.cap, self.mems, self.trials = prior_factory, cap, (), ()

    K = property(lambda s: len(s.mems))

    def candidate(self, j, trial):
        """Fresh copy of context j's memory at the given trial; j == K gives a new context from the prior."""
        if j == self.K:
            m = make_memory(self.new) if isinstance(self.new, Prior) else self.new()
            m.clock = float(trial)
            return m
        m = self.mems[j].clone()
        return m.propagate(trial - m.clock)

    def commit(self, j, mem, trial):
        """New repertoire in which context j owns `mem`. Takes ownership of mem; self is unchanged."""
        r = copy.copy(self)
        mem.compress(self.cap)
        r.mems = self.mems[:j] + (mem,) + self.mems[j + 1:]
        old = self.trials[j] if j < self.K else ()
        r.trials = self.trials[:j] + (old + (int(trial),),) + self.trials[j + 1:]
        return r

    def key(self, j):
        """Hashable identity of memory j: equal keys mean identical memories, which lets histories share work."""
        return self.trials[j] if j < self.K else ()


class CutMemory:
    """Head j on top of a frozen body posterior p(g_B | D_c) (see module docstring). a(x) = (K_H + lam)^-1 k_H(X_j, x):
        mean = m_B(x) + a(x)^T (Y_j - m_B(X_j))
        var  = k_H(x,x) - k_H(x,X_j) a(x) + S_B(x,x) - 2 a(x)^T S_B(X_j,x) + a(x)^T S_B(X_j,X_j) a(x)
    with m_B, S_B the body posterior mean and covariance under the joint GP on D_c."""

    def __init__(self, base, head, trial=None):
        self.base, self.prior, self.head = base, base.prior, int(head)
        self.clock = base.clock if trial is None else float(trial)
        i = base.h == head
        self._set(base.X[i].copy(), base.Y[i].copy(), base.t[i].copy(), np.zeros(int(i.sum()), bool))
        self.n_seen = self.n

    n = property(lambda s: len(s.X))

    def _body(self, Xs, ts):
        # body posterior mean (m,p) and J_c k_B(X_c, Xs) per factor (nf, n_c, m)
        b, P = self.base, self.prior
        k = kmat(b.X, Xs, P.hS)
        if P.aS != 1: k *= P.aS ** np.abs(ts[None] - b.t[:, None])
        k = np.ascontiguousarray(k)
        return k.T @ b.alpha[:b.n], np.stack([tri_mul(J, k, b.n) for J in b.buf.J])

    def _kt(self, h, a, A, ta, B, tb):
        K = kmat(A, B, h)
        return K if a == 1 else K * a ** np.abs(ta[:, None] - tb[None])

    def _set(self, X, Y, t, new):
        P = self.prior
        self.X, self.Y, self.t, self.new = X, Y, t, new
        self.m, self.V = self._body(X, t)
        self.S = self._kt(P.hS, P.aS, X, t, X, t)[None] - self.V.transpose(0, 2, 1) @ self.V
        self.JH = factor(self._kt(P.hH, P.aH, X, t, X, t), P.lam) if len(X) else np.zeros((len(P.lam), 0, 0))
        self._gamma()

    def _gamma(self):
        r = self.Y - self.m
        self.g = np.stack([self.JH[f].T @ (self.JH[f] @ r[:, o]) for o, f in enumerate(self.prior.q)], 1)

    def _parts(self, Xs):
        P = self.prior
        ts = np.full(len(Xs), self.clock)
        mB, Vs = self._body(Xs, ts)
        kh = self._kt(P.hH, P.aH, self.X, self.t, Xs, ts)
        kb = self._kt(P.hS, P.aS, self.X, self.t, Xs, ts)
        nf = len(P.lam)
        bv, hv, cov = np.empty((nf, len(Xs))), np.empty((nf, len(Xs))), np.empty((nf, len(Xs)))
        Sx, U = np.empty((nf, self.n, len(Xs))), np.empty((nf, self.n, len(Xs)))
        for f in range(nf):
            Sx[f] = kb - self.V[f].T @ Vs[f]                        # S_B(X_j, x)
            U[f] = self.JH[f] @ kh
            a = self.JH[f].T @ U[f]
            bv[f] = kdiag(Xs, P.hS) - (Vs[f] ** 2).sum(0)
            hv[f] = kdiag(Xs, P.hH) - (U[f] ** 2).sum(0) + (a * (self.S[f] @ a)).sum(0)
            cov[f] = -(a * Sx[f]).sum(0)
        return mB, kh.T @ self.g, bv, hv, cov, Vs, Sx, U

    def predict(self, Xs, var=True):
        """Mean and latent variance (m, p) of the function at inputs Xs (m, d), observation noise NOT included. var=False skips the variance (zeros)."""
        Xs, P = as_inputs(Xs, self.prior.d), self.prior
        if not var:
            ts = np.full(len(Xs), self.clock)
            k = self._kt(P.hS, P.aS, Xs, ts, self.base.X, self.base.t)
            mu = k @ self.base.alpha[:self.base.n] + self._kt(P.hH, P.aH, Xs, ts, self.X, self.t) @ self.g
            return mu, np.zeros_like(mu)
        mB, mH, bv, hv, cov = self._parts(Xs)[:5]
        return mB + mH, np.maximum(bv + hv + 2 * cov, 0)[P.q].T * P.scale

    def components(self, Xs):
        """Posterior of the shared and the context-specific part: dict with bm, hm (means), bv, hv (variances), cov, each (m, p)."""
        P = self.prior
        mB, mH, bv, hv, cov = self._parts(as_inputs(Xs, P.d))[:5]
        return dict(bm=mB, hm=mH, bv=bv[P.q].T * P.scale, hv=hv[P.q].T * P.scale, cov=cov[P.q].T * P.scale)

    def _point(self, xi, y):
        P = self.prior; x, y = as_point(xi, y, P.d, P.p)
        parts = self._parts(x)
        mB, mH, bv, hv, cov = parts[:5]
        S = np.maximum(bv + hv + 2 * cov, 0)[P.q, 0] * P.scale + np.maximum(P.noise, P.scale * P.lam[P.q])
        e = y - mB[0] - mH[0]
        return x, y, parts, float(-0.5 * (LOG2PI + np.log(S) + e * e / S).sum())

    def logpdf(self, xi, y):
        """log p(y | xi, data so far), noise included. Does not change the memory."""
        return self._point(xi, y)[-1]

    def update(self, xi, y):
        """Learn one observation. Returns the predictive log density it had before it was learned."""
        x, y, (mB, _, bv, _, _, Vs, Sx, U), lp = self._point(xi, y)
        P, n = self.prior, self.n
        J, S = np.zeros((len(P.lam), n + 1, n + 1)), np.empty((len(P.lam), n + 1, n + 1))
        for f in range(len(P.lam)):
            r = np.sqrt(max(kdiag(x, P.hH)[0] - (U[f] ** 2).sum(), 0.0) + P.lam[f])
            J[f, :n, :n], J[f, n, :n], J[f, n, n] = self.JH[f], -(self.JH[f].T @ U[f])[:, 0] / r, 1 / r
            S[f, :n, :n], S[f, n, :n], S[f, :n, n], S[f, n, n] = self.S[f], Sx[f, :, 0], Sx[f, :, 0], bv[f, 0]
        self.JH, self.S, self.V = J, S, np.concatenate([self.V, Vs], 2)
        self.X, self.Y, self.m = np.vstack([self.X, x]), np.vstack([self.Y, y[None]]), np.vstack([self.m, mB])
        self.t, self.new = np.append(self.t, self.clock), np.append(self.new, True)
        self.n_seen += 1
        self._gamma()
        return lp

    def clone(self, head=None):
        """Independent copy; learning in one does not affect the other. `head` selects the active context where a memory holds several."""
        return copy.copy(self)          # update() replaces arrays, never writes into them

    def propagate(self, dn):
        """Let dn trials pass without data (applies the retention of the prior, if any). Returns self."""
        self.clock += dn
        return self

    def compress(self, cap):
        """Reduce the stored data to at most `cap` observations. Returns self."""
        # same elimination policy as ExactMemory.compress, on the head kernel
        if self.n <= cap: return self
        P, f = self.prior, int(np.argmin(self.prior.lam))
        J = self.JH[f]
        keep = eliminate(np.ascontiguousarray(J.T @ J), P.aH ** (2 * (self.clock - self.t)), P.lam[f], self.n - cap)
        self._set(self.X[keep], self.Y[keep], self.t[keep], self.new[keep])
        return self

    def fast(self):
        """Flat arrays for :func:`gpcoin.models.gp.fast_mean`: the posterior mean in a form that compiled controllers can call."""
        b, P = self.base, self.prior
        return pack_fast(b.X, b.alpha[:b.n] * (P.aS ** (self.clock - b.t))[:, None], self.X, self.g * (P.aH ** (self.clock - self.t))[:, None],
                         P.hS, P.hH)

    def fast_var(self):
        """Flat arrays for :func:`gpcoin.models.gp.fast_mean_var`, or None if this memory has no flat variance form."""
        return None                     # no flat variance form; use predict

    def state_dict(self):
        """Everything learned, as plain arrays (the prior is not included)."""
        return dict(type="cut", X=self.X.copy(), Y=self.Y.copy(), t=self.t.copy(), new=self.new.copy(), clock=self.clock, head=self.head,
                    base=self.base.state_dict())


class JointRepertoire:
    """prior: gp.Prior with kS = body, kH = head kernel, aS / aH their per-trial retention (aS = 1, aH < 1: only heads drift).
    cap: retained points in total (cap_mode 'global') or per head ('head'). body_every: see module docstring.
    commit() takes ownership of mem. Heads are numbered in order of first use, so `labels` is the canonical partition."""

    def __init__(self, prior, cap=256, cap_mode="global", body_every=0):
        self.prior, self.cap, self.cap_mode, self.M = prior, cap, cap_mode, body_every
        self.mem = ExactMemory(prior)           # joint posterior (at the last refresh when M >= 1)
        self.cuts, self.since = {}, 0
        self.K, self.labels, self.trials = 0, (), ()

    def candidate(self, j, trial):
        """Fresh copy of context j's memory at the given trial; j == K gives a new context from the prior."""
        if self.M == 0:
            m = self.mem.clone(head=j)
            return m.propagate(trial - m.clock)
        if j not in self.cuts:
            self.cuts[j] = CutMemory(self.mem, j, trial)        # lazy cache, a pure function of the history
        m = self.cuts[j].clone()
        return m.propagate(trial - m.clock)

    def _cap(self, mem):
        if self.cap_mode == "global": return mem.compress(self.cap)
        for i in np.unique(mem.h): mem.compress(self.cap, head=i)
        return mem

    def commit(self, j, mem, trial):
        """New repertoire in which context j owns `mem`. Takes ownership of mem; self is unchanged."""
        r = copy.copy(self)
        r.K, r.labels, r.trials = max(self.K, j + 1), self.labels + (int(j),), self.trials + (int(trial),)
        if self.M == 0:
            r.mem = self._cap(mem)
            return r
        r.cuts = {**self.cuts, j: mem.compress(self.cap)}
        r.since = self.since + 1
        if r.since >= self.M: r._refresh(trial)
        return r

    def _refresh(self, trial):
        b, C = self.mem, list(self.cuts.values())
        X, Y, t = [np.concatenate([getattr(b, a)] + [getattr(c, a)[c.new] for c in C]) for a in "XYt"]
        h = np.concatenate([b.h] + [np.full(int(c.new.sum()), c.head) for c in C])
        o = np.argsort(t, kind="stable")
        self.mem = self._cap(ExactMemory(self.prior, trial=trial).condition(X[o], Y[o], t[o], h[o]))
        self.cuts, self.since = {}, 0

    def key(self, j):
        """Hashable identity of memory j: equal keys mean identical memories, which lets histories share work."""
        return self.trials, self.labels, int(j)

    def components(self, j, Xs, trial):
        """Body and head posterior on probe inputs: bm, hm, bv, hv, cov (each (m,p))."""
        return self.candidate(j, trial).components(Xs)

"""Baseline learners with the same contract as GPCOIN. Only OracleGate receives true labels."""
import numpy as np
from .coin import GPCOIN


class SingleMemory:
    """One memory for everything. pooled GP / RLS / window GP: pick the mem_factory. reset_each_trial: relearn every trial.
    learn=False: nominal model (the prior). cap: optional compress() budget applied at trial ends."""
    privileged = False

    def __init__(self, mem_factory, reset_each_trial=False, learn=True, cap=None):
        self.make, self.reset, self.learn, self.cap = mem_factory, reset_each_trial, learn, cap
        self.mem, self.trial, self.logevs, self.logev = mem_factory(), -1, [], 0.0

    def begin_trial(self, true_ctx=None):
        """Start a trial. true_ctx is the true context name; only privileged baselines receive it."""
        self.trial += 1
        if self.reset:
            self.mem = self.make()
        elif self.trial:
            self.mem.propagate(1)
        self.logev = 0.0

    def belief(self):
        """Current belief: list of (weight, memory, tag), heaviest first, weights sum to 1."""
        return [(1.0, self.mem, "single")]

    def observe(self, xi, y):
        """Learn one sample: input xi (d,), residual y (p,)."""
        self.logev += self.mem.update(xi, y) if self.learn else self.mem.logpdf(xi, y)

    def end_trial(self):
        """Finish the trial and commit what was learned."""
        self.logevs.append(self.logev)
        if self.cap is not None and self.mem.n > self.cap:
            self.mem.compress(self.cap)

    def diag(self):
        """Summary of the run as a dict (number of contexts, labels, timings)."""
        return dict(K_post={1: 1.0}, K_mean=1.0, map_path=(0,) * len(self.logevs), map_label=0, map_tag="single", novel_mass=0.0,
                    ess=1.0, log_evidence=self.logev, cap_hits=0)


class _Gate:
    """Shared part of the hard-gated learners: a repertoire, one committed label per trial."""
    def __init__(self, repertoire):
        self.rep, self.trial, self.path, self.logevs, self.logev = repertoire, -1, (), [], 0.0

    def _commit(self, j, mem):
        self.rep = self.rep.commit(j, mem, self.trial)
        self.path += (j,); self.logevs.append(self.logev)

    def diag(self):
        return dict(K_post={self.rep.K: 1.0}, K_mean=float(self.rep.K), map_path=self.path, map_label=self.path[-1] if self.path else None,
                    map_tag=self.belief()[0][2], novel_mass=float(self.belief()[0][2] == "new"), ess=1.0, log_evidence=self.logev, cap_hits=0)


class OracleGate(_Gate):
    """PRIVILEGED: told the true context at trial start. Memories are still learned online from scratch."""
    privileged = True

    def __init__(self, repertoire):
        super().__init__(repertoire)
        self.label = {}

    def begin_trial(self, true_ctx=None):
        """Start a trial. true_ctx is the true context name; only privileged baselines receive it."""
        self.trial += 1; self.logev = 0.0
        self.new = true_ctx not in self.label
        self.j = self.label.setdefault(true_ctx, self.rep.K)
        self.mem = self.rep.candidate(self.j, self.trial)

    def belief(self):
        """Current belief: list of (weight, memory, tag), heaviest first, weights sum to 1."""
        return [(1.0, self.mem, "new" if self.new else "c%d" % self.j)]

    def observe(self, xi, y):
        """Learn one sample: input xi (d,), residual y (p,)."""
        self.logev += self.mem.update(xi, y)

    def end_trial(self):
        """Finish the trial and commit what was learned."""
        self._commit(self.j, self.mem)


class NoveltyThreshold(_Gate):
    """Hard gate without a novel-context probability. Every known memory learns its own clone during the trial. The best one by
    accumulated evidence is used, unless its mean log density per step is below `threshold` (nats, tune on development runs;
    needs min_steps points): then the new memory is used. The decision can change during the trial; the last one is committed."""
    privileged = False

    def __init__(self, repertoire, threshold, min_steps=5, max_contexts=12):
        super().__init__(repertoire)
        self.threshold, self.min_steps, self.cap = threshold, min_steps, max_contexts

    def begin_trial(self, true_ctx=None):
        """Start a trial. true_ctx is the true context name; only privileged baselines receive it."""
        self.trial += 1; self.t = 0; self.logev = 0.0
        K = self.rep.K
        self.mems = [self.rep.candidate(j, self.trial) for j in range(K + (K < self.cap))]
        self.E = np.zeros(len(self.mems))
        self.j = self.path[-1] if self.path else 0                    # before any evidence: stay

    def belief(self):
        """Current belief: list of (weight, memory, tag), heaviest first, weights sum to 1."""
        return [(1.0, self.mems[self.j], "new" if self.j == self.rep.K else "c%d" % self.j)]

    def observe(self, xi, y):
        """Learn one sample: input xi (d,), residual y (p,)."""
        l = np.array([m.update(xi, y) for m in self.mems])
        self.logev += l[self.j]
        self.E += l; self.t += 1
        K = self.rep.K
        if K:
            self.j = int(np.argmax(self.E[:K]))
            if self.t >= self.min_steps and K < self.cap and self.E[self.j] / self.t < self.threshold:
                self.j = K

    def end_trial(self):
        """Finish the trial and commit what was learned."""
        self._commit(self.j, self.mems[self.j])
        self.mems = [self.mems[self.j]]; self.j = 0                   # belief() stays valid between trials


class FixedHMM(GPCOIN):
    """K known (privileged capacity, not labels), sticky Dirichlet rows learned, memories learned online from scratch."""
    privileged_capacity = True

    def __init__(self, repertoire, K, **kw):
        super().__init__(repertoire, birth=False, K=K, **kw)


class XuDPGP(GPCOIN):
    """In the spirit of Xu et al. (NeurIPS 2020, arXiv 2006.11441), the closest prior work: DP mixture of GP dynamics, one hard history,
    the selected expert only. Not a reproduction.
    Kept:    prior of their Eq. 3, p(k) ~ N[z_{n-1}, k] + beta 1{k = z_{n-1}}, new ~ alpha. No shared base measure, so a known context that never
             followed the current one has prior ZERO and first comes back as a duplicate; hard argmax, never revised; MPC sees one expert;
             merge of a young expert into the nearest old one if sum_i KL(p(f|D_k,x_i) || p(f|D_K,x_i)) over its points (Eq. 6) <= merge_kl.
    Changed: one assignment per TRIAL from exact sequential evidence (theirs: per time step, one likelihood term), so it knows trial
             boundaries like every method here; burn-in = one trial; kernel fixed and shared (theirs: hyperparameters by gradient
             steps, new experts initialised from a global GP); no pruning of short experts (a trial cannot be interrupted), no distillation.
    Defaults alpha=0.1, beta=1, merge_kl=20 are their CartPole values (Table S2). merge_kl=None switches the merge off.
    unseen > 0 (OUR repair, not theirs) adds a pseudo-count to every known context, so a comparison is not won by the zero alone: report both."""

    def __init__(self, repertoire, alpha=0.1, beta=1.0, merge_kl=20.0, unseen=0.0, **kw):
        super().__init__(repertoire, gamma=alpha, kappa=beta, transition="count", assignment="hard", **kw)
        self.merge_kl, self.merges, self.unseen = merge_kl, 0, unseen

    def begin_trial(self, true_ctx=None):
        """Start a trial. true_ctx is the true context name; only privileged baselines receive it."""
        super().begin_trial()
        self.data = []

    def belief(self):
        """Current belief: list of (weight, memory, tag), heaviest first, weights sum to 1."""
        _, mem, tag = super().belief()[0]
        return [(1.0, mem, tag)]

    def observe(self, xi, y):
        """Learn one sample: input xi (d,), residual y (p,)."""
        u, ev = int(np.argmax(self.rho)), self.logev
        e0 = self.E[u]
        super().observe(xi, y)
        self.logev = ev + self.E[u] - e0                              # the score of the expert that was in use, not of the mixture
        self.data.append((np.array(xi, float), np.array(y, float)))

    def end_trial(self):
        """Finish the trial and commit what was learned."""
        old = self.hist[0]
        super().end_trial()
        h, K = self.hist[0], len(old.births)
        if self.merge_kl is None or K == 0 or h.path[-1] != K: return
        X = np.array([x for x, _ in self.data])
        m1, v1 = h.rep.candidate(K, self.trial).predict(X)
        cand = [old.rep.candidate(j, self.trial) for j in range(K)]
        kl = []
        for c in cand:
            m, v = c.predict(X)
            v, w = np.maximum(v, 1e-12), np.maximum(v1, 1e-12)
            kl.append(0.5 * np.sum(v / w + (m - m1) ** 2 / w - 1 + np.log(w / v)))
        k = int(np.argmin(kl))
        if kl[k] <= self.merge_kl:
            for x, y in self.data: cand[k].update(x, y)               # relabel the trial's data: expert k is conditioned on it once
            self.hist = [self._extend(old, k, cand[k], 0.0)]
            self.log[-1]["paths_end"] = [self.hist[0].path]
            self.merges += 1

"""GP-COIN: COIN contextual inference with a function (GP) memory per context.

Generative model   beta ~ GEM(gamma);  Pi_j ~ DP(alpha+kappa, (alpha beta + kappa delta_j)/(alpha+kappa));  c_n | c_{n-1} ~ Pi_{c_{n-1}};
                   g^(j) ~ GP prior;   y_{n,t} = g^(c_n)(xi_{n,t}) + w,  c_n and g fixed within trial n.
Inference          weighted set of DISTINCT context paths (histories). beta, Pi and every g are integrated out exactly given a path
                   (hdp.py; sequential GP conditioning), so the only approximation is the finite number of histories.
Trial start        log prior of (history h, context j) = log W_h + log p(c_n=j | path_h);  j = K_h is a new context.
Each step          every distinct memory u (keyed by repertoire) has its own clone: l_u = log N(y; mu_u, S_u + W) BEFORE conditioning,
                   E_u += l_u, then that clone is conditioned on the point. rho_u ~ exp(A_u + E_u), A_u = log prior mass of all (h,j) on u.
Trial end          exact weights W_h p(j|h) exp(E) for all children; keep n_hist of them by optimal resampling
                   (Fearnhead & Clifford 2003, as restated in arXiv 1302.3721 sec. 3.1.1: duplicate-free, unbiased) or 'beam' (top n_hist: lower variance, biased to the mode).
                   Each kept child commits the clone it already conditioned; no evidence is added.

Taken from realtimecoin / COIN: the sticky HDP prior, kappa = alpha rho/(1-rho), appearance-ordered labels with one novel slot,
fully adapted weighting (p(y|c) p(c) summed over c, contexts sampled after seeing the data).
Changed: beta is integrated out, not Gibbs-sampled; distinct weighted paths, not systematic resampling plus sampling of c;
one context per trial of many points; c_1 always counts as one table (COIN floors m_00 at 1).
Cues               q_n | c_n = j ~ Phi_j,  Phi_j ~ DP(alpha_cue, beta_cue),  beta_cue ~ GEM(gamma_cue): COIN's cue model, also integrated out exactly.
State-space memory retention, drift, process noise and bias live in the memory (models/coin_memory.py); this file does not depend on them.
Not reproduced: label alignment across particles (histories are compared through the memories they own).
"""
import time
import numpy as np
from scipy.special import gammaln
from .hdp import dish_poly, dish_poly_add, expected_beta


def lse(a):
    """log(sum(exp(a))), safe when every entry is -inf."""
    m = np.max(a)
    return m if not np.isfinite(m) else m + np.log(np.sum(np.exp(a - m)))


def optimal_resample(logw, n, rng):
    """Fearnhead & Clifford (2003). Returns (indices, log weights, mass that was put to the lottery); weights sum to 1."""
    w = np.exp(logw - lse(logw))
    alive = np.flatnonzero(w > 0)
    if alive.size <= n:
        return alive, np.log(w[alive]), 0.0
    order = alive[np.argsort(-w[alive], kind="stable")]
    s = w[order]
    rest = np.cumsum(s[::-1])[::-1]                                  # rest[i] = sum of s[i:]
    i = next(i for i in range(n) if s[i] * (n - i) <= rest[i])       # largest i weights are kept exactly
    c = rest[i] / (n - i)
    cum = np.cumsum(s[i:]) / c
    u = rng.random() + np.arange(n - i)                              # systematic; every item has s/c <= 1, so no duplicates
    pick = i + np.minimum(np.searchsorted(cum, u), s.size - i - 1)
    idx = np.r_[order[:i], order[pick]]
    lw = np.log(np.r_[s[:i], np.full(n - i, c)])
    return idx, lw - lse(lw), float(rest[i])


class History:
    """One context path: labels, transition counts N, table polynomials of each context, repertoire, log weight, birth trials,
    cue counts M (contexts x cues) and table polynomials of each cue."""
    __slots__ = ("path", "N", "polys", "rep", "logw", "births", "M", "cue_polys")

    def __init__(self, path, N, polys, rep, logw, births, M=None, cue_polys=()):
        self.path, self.N, self.polys, self.rep, self.logw, self.births = path, N, polys, rep, logw, births
        self.M, self.cue_polys = np.zeros((len(births), 0)) if M is None else M, cue_polys


class GPCOIN:
    """repertoire: an EMPTY repertoire (independent or joint; immutable, so it is shared).

    transition, the context prior in ablation steps (rho = kappa/(alpha+kappa)); beta is integrated out exactly in all of them:
      'none'    c_n ~ beta iid, i.e. DP mixture, CRP(gamma)
      'sticky'  c_n ~ rho delta_{c_{n-1}} + (1-rho) beta: stay with FIXED probability, others by global frequency, no successor learning
      'hdp'     full model; 'sticky' is its limit alpha, kappa -> inf at fixed rho, and 'none' the same limit with kappa=0.
                It learns successor preferences AND the persistence of each context, so hdp-sticky measures both together.
      'count'   Xu et al. 2020 Eq. 3: N_{c,j} + kappa d_{cj}, new = gamma; no shared beta (see baselines.XuDPGP)
    birth=False, K=k: k exchangeable contexts, beta uniform, rows ~ Dir(alpha/k + kappa delta_j); 'new' is then an unused one of the k
    assignment 'particle' | 'hard' (n_hist=1, greedy MAP);  resample 'optimal' | 'beam'
    retain=False: only the current memory survives; any switch goes to a fresh one (max_contexts then does not apply)
    tau: likelihood power on the context evidence only (ablation).  max_open: at most this many memories are evaluated in a trial, by leaving out the lightest histories (biased);
    their mass is in diag()["pruned_mass"]. Default: no cap; reduce n_hist first.
    JOINT repertoires share almost no keys between histories, so their cost grows as n_hist * K: use n_hist = 2 to 4.
    prune: within a trial a memory whose posterior mass falls below this is dropped (never 'new'); the mass is reported.
    alpha_cue, gamma_cue: concentration parameters of the cue model, used only on trials that have a cue (defaults: COIN's).
    realtimecoin_start: treat the first context as RealTimeCOIN does (default False: the generative model above). RealTimeCOIN starts
    in context 0, so trial 1 counts as a transition 0 -> 0; and instead of one table for the draw c_1 ~ beta it gives context 0 one
    table only when its self-transitions hold none. This changes how readily the first context is preferred over later ones.

    Typical use, one trial at a time (gpcoin.make_gpcoin builds the model):
        model.begin_trial(cue="red"); mean, var = model.predict(Xs); model.observe(xi, y) for each sample; model.end_trial()
    """
    privileged = False
    unseen = 0.0             # 'count' only: pseudo-count of each known context

    def __init__(self, repertoire, gamma=1.0, alpha=2.0, kappa=1.0, n_hist=16, max_contexts=12, seed=0, transition="hdp",
                 birth=True, K=None, assignment="particle", resample="optimal", tau=1.0, retain=True, prune=1e-9, max_open=None,
                 alpha_cue=25.0, gamma_cue=0.1, realtimecoin_start=False):
        self.gamma, self.alpha, self.kappa = gamma, alpha, kappa
        self.transition, self.birth, self.retain, self.tau = transition, birth, retain, tau
        self.n_hist = 1 if assignment == "hard" else n_hist
        self.beam = resample == "beam" or assignment == "hard"
        self.cap = K if not birth else max_contexts
        self.prune, self.max_open = prune, max_open
        self.alpha_cue, self.gamma_cue, self.realtimecoin_start = alpha_cue, gamma_cue, realtimecoin_start
        self.cues, self.cue, self.log_cue = {}, None, 0.0      # raw cue value -> label; label and log probability of this trial's cue
        self.rng = np.random.default_rng(seed)
        self.hist = [History((), np.zeros((0, 0)), (), repertoire, 0.0, ())]
        self.trial = -1                       # index of the current (last begun) trial
        self.log = []                         # one record per trial, read by metrics.py
        self.cap_hits = self.failures = self.steps = 0
        self.t_observe, self.t_boundary = 0.0, 0.0
        self.mems, self.tags, self.E, self.A = [], [], np.zeros(0), np.zeros(0)

    # ---- context prior -------------------------------------------------------------------------------------------------
    def next_context(self, h):
        """p(c_n = 0..K_h | path), last entry = new context, before the cap is applied."""
        K = len(h.births)
        if K == 0:
            return np.ones(1)
        a, k, g = self.alpha, self.kappa, self.gamma
        if self.transition == "none":
            nj = np.bincount(h.path, minlength=K).astype(float)
            p = np.r_[nj, g] if self.birth else np.r_[nj + a / self.cap, a * (self.cap - K) / self.cap]
        elif self.transition == "count":
            p = np.r_[h.N[h.path[-1]] + self.unseen, g]
            p[h.path[-1]] += k
        else:
            if self.birth:
                b, tail = expected_beta(self._first_floored(h) if self.realtimecoin_start else h.polys, g)
            else:
                b, tail = np.full(K, 1 / self.cap), (self.cap - K) / self.cap
            c = h.path[-1]
            p = a * np.r_[b, tail]
            if self.transition == "hdp": p[:K] += h.N[c]
            p[c] += k
        p = p / p.sum()
        if not self.retain:
            c = h.path[-1]; stay = p[c]
            p[:] = 0.0; p[c] = stay; p[-1] = 1 - stay
        return p

    def _first_floored(self, h):
        """Table polynomials with RealTimeCOIN's floor: context 0 has max(1, tables of its own self-transitions) + tables from others.
        In the polynomial of context 0 the terms without a self-transition table, prod(kappa + i) * rest, move up by one power."""
        rest = dish_poly(False)
        for n in h.N[1:, 0]:
            for i in range(int(n)): rest = dish_poly_add(rest, self.alpha, i)
        none = np.exp(rest + gammaln(self.kappa + h.N[0, 0]) - gammaln(self.kappa) - h.polys[0].max())
        p = np.exp(h.polys[0] - h.polys[0].max())
        p[:rest.size] = np.maximum(p[:rest.size] - none, 0.0)
        p[1:rest.size + 1] += none
        with np.errstate(divide="ignore"): return (np.log(p),) + h.polys[1:]

    def cue_probability(self, h, q):
        """p(cue label q | c_n = 0..K_h, history), last entry = a new context. q = number of cues seen so far means an unseen cue."""
        Q, a = len(h.cue_polys), self.alpha_cue
        b, tail = expected_beta(h.cue_polys, self.gamma_cue) if Q else (np.zeros(0), 1.0)
        base = b[q] if q < Q else tail
        n = h.M.sum(1)
        return np.r_[((h.M[:, q] if q < Q else 0.0) + a * base) / (n + a), base]

    # ---- Learner interface ---------------------------------------------------------------------------------------------
    def begin_trial(self, true_ctx=None, cue=None):
        """Start a trial: predict its context from the transitions and, if given, the sensory cue (any hashable value).

        true_ctx is ignored; it exists so that privileged baselines share the interface. Afterwards belief(), predict() and
        responsibilities() describe the prediction before any movement data of this trial."""
        t0 = time.perf_counter()
        self.trial += 1
        self.cue = None if cue is None else self.cues.setdefault(cue, len(self.cues))
        keys, self.mems, self.tags, src = {}, [], [], []
        self.child, tail_lost, prior_rows = [], 0.0, []               # child = (history index, j, memory index, log prior)
        W = np.array([h.logw for h in self.hist])
        for i, h in enumerate(self.hist):
            p = self.next_context(h)
            K = len(h.births)
            prior_rows.append(p.copy())
            if self.retain and K >= self.cap:                         # truncation: the tail is removed and renormalised
                if self.birth:
                    tail_lost += np.exp(h.logw) * p[-1]
                p[-1] = 0.0
                p /= p.sum()
            if self.cue is not None: p = p * self.cue_probability(h, self.cue)
            for j in np.flatnonzero(p > 0):
                key = h.rep.key(j)
                u = keys.setdefault(key, len(keys))
                if u == len(src):
                    src.append((h.rep, j)); self.tags.append("new" if j == K else "b%d" % h.births[j])
                self.child.append((i, int(j), u, h.logw + np.log(p[j])))
        self.cap_hits += tail_lost > 0
        self.cu = np.array([c[2] for c in self.child])
        self.clp = np.array([c[3] for c in self.child])
        self.log_cue = 0.0 if self.cue is None else float(lse(self.clp))
        U = len(src)
        dropped = self._drop_histories(W) if self.max_open is not None and U > self.max_open else 0.0
        self.A = np.array([lse(self.clp[self.cu == u]) for u in range(U)])
        self.E, self.logev, self.pruned_mass = np.zeros(U), 0.0, dropped
        self.live = np.isfinite(self.A)
        self.is_new = np.array([t == "new" for t in self.tags])
        self._drop(np.flatnonzero((self._rho() < self.prune) & ~self.is_new))
        self.mems = [r.candidate(j, self.trial) if self.live[u] else None for u, (r, j) in enumerate(src)]
        self.rho = self._rho()
        self.log.append(dict(W=np.exp(W), paths=[h.path for h in self.hist], prior=prior_rows, child=[c[:3] for c in self.child],
                             lp=self.clp, E=[self.E.copy()], tail_lost=float(tail_lost), n_open=int(self.live.sum())))
        self.t_boundary += time.perf_counter() - t0

    def _drop_histories(self, W):
        """Keep the heaviest histories whose contexts together need <= max_open memories (the first one always). Whole histories go,
        never single contexts: a history without one of its known contexts would favour 'new' and invent births."""
        hi, keep, open_ = np.array([c[0] for c in self.child]), np.zeros(len(W), bool), set()
        for i in np.argsort(-W, kind="stable"):
            need = open_ | set(self.cu[hi == i].tolist())
            if not open_ or len(need) <= self.max_open:
                keep[i], open_ = True, need
        w = np.exp(W - lse(W)); left = w[keep].sum()
        self.clp = np.where(keep[hi], self.clp - np.log(left), -np.inf)
        return float(1 - left)

    def _rho(self):
        a = np.where(self.live, self.A + self.tau * self.E, -np.inf)
        return np.exp(a - lse(a))

    def _drop(self, us):
        if len(us):
            self.pruned_mass += float(self._rho()[us].sum())
            self.live[us] = False
            for u in us:
                if self.mems: self.mems[u] = None

    def belief(self):
        """Current joint belief over context and function: list of (weight, memory, tag), heaviest first, weights sum to 1.
        A memory shared by several histories appears once. tag is 'new' for a not yet instantiated context, else 'b<birth trial>'."""
        us = np.flatnonzero(self.live)
        us = us[np.argsort(-self.rho[us], kind="stable")]
        return [(float(self.rho[u]), self.mems[u], self.tags[u]) for u in us]

    def predict(self, Xs):
        """Mean and variance (m, p) of the active function at inputs Xs, averaged over contexts (observation noise NOT included)."""
        w, M, V = zip(*[(w, *m.predict(Xs)) for w, m, _ in self.belief()])
        w, M, V = np.array(w), np.array(M), np.array(V)
        mu = np.tensordot(w, M, 1)
        return mu, np.tensordot(w, V + (M - mu) ** 2, 1)

    def responsibilities(self):
        """{tag: probability} of the contexts of the current trial, given its data so far. Memories of different histories that were
        born on the same trial are added up."""
        out = {}
        for w, _, tag in self.belief(): out[tag] = out.get(tag, 0.0) + w
        return out

    def learn_trial(self, X, Y, cue=None):
        """Run one whole trial: begin, observe every row of (X, Y) in order, end. X and Y may be empty (nothing observed).
        Returns log p(Y | X, cue, past), the evidence of the movement data."""
        self.begin_trial(cue=cue)
        for x, y in zip(X, Y): self.observe(x, y)
        self.end_trial()
        return self.logev

    @property
    def memories(self):
        """Memories of the most probable history, in order of creation, brought to the last completed trial."""
        h = max(self.hist, key=lambda x: x.logw)
        return [h.rep.candidate(j, max(self.trial, 0)) for j in range(len(h.births))]

    def observe(self, xi, y):
        """Learn one sample: input xi (d,), observed residual y (p,). Call once per sample, in order, between begin_trial and end_trial."""
        t0 = time.perf_counter()
        l = np.full(self.E.size, -np.inf)
        for u in np.flatnonzero(self.live):
            l[u] = self.mems[u].update(xi, y)                         # pre-update density, then conditions this clone only
        bad = self.live & ~np.isfinite(l)
        if bad.any():
            self.failures += int(bad.sum()); l[bad] = -1e6
        with np.errstate(divide="ignore"):
            self.logev += lse(np.log(self.rho) + l)                   # log p(y_t | everything before)
        self.E[self.live] += l[self.live]
        self.rho = self._rho()
        weak = (self.rho < self.prune) & self.live & ~self.is_new
        if weak.any():
            self._drop(np.flatnonzero(weak)); self.rho = self._rho()
        self.log[-1]["E"].append(np.where(self.live, self.E, -np.inf))
        self.steps += 1
        self.t_observe += time.perf_counter() - t0

    def end_trial(self):
        """Finish the trial: extend every history by its possible contexts and keep n_hist of them. Adds no evidence."""
        t0 = time.perf_counter()
        E = np.where(self.live, self.tau * self.E, -np.inf)
        lw = self.clp + E[self.cu]
        post = np.exp(lw - lse(lw))
        if self.beam:
            idx = np.argsort(-lw, kind="stable")[:self.n_hist]
            idx = idx[np.isfinite(lw[idx])]
            new_lw, lottery = lw[idx] - lse(lw[idx]), float(1 - post[idx].sum())
        else:
            idx, new_lw, lottery = optimal_resample(lw, self.n_hist, self.rng)
        self.hist = [self._extend(self.hist[self.child[c][0]], self.child[c][1], self.mems[self.child[c][2]], w)
                     for c, w in zip(idx, new_lw)]
        self.log[-1].update(post=post, logev=self.logev, lottery=lottery, pruned=self.pruned_mass,
                            W_end=np.exp(new_lw), paths_end=[h.path for h in self.hist])
        self.t_boundary += time.perf_counter() - t0

    def _extend(self, h, j, mem, logw):
        K = len(h.births)
        new = j == K
        N = np.zeros((K + new, K + new)); N[:K, :K] = h.N
        polys = h.polys + (dish_poly(K == 0),) if new else h.polys
        if K:
            c = h.path[-1]
            shift = self.kappa * (c == j) + (N[c, j] if self.transition == "hdp" else 0.0)      # sticky: factor alpha beta + kappa d
            polys = tuple(dish_poly_add(p, self.alpha, shift) if k == j else p for k, p in enumerate(polys))
            N[c, j] += 1
        elif self.realtimecoin_start:
            polys = (dish_poly_add(dish_poly(False), self.alpha, self.kappa),); N[0, 0] = 1
        M, cp = np.zeros((K + new, len(h.cue_polys))), h.cue_polys
        M[:K] = h.M
        q = self.cue
        if q is not None:
            while len(cp) <= q: cp = cp + (dish_poly(False),); M = np.hstack([M, np.zeros((K + new, 1))])
            cp = tuple(dish_poly_add(p, self.alpha_cue, M[j, q]) if i == q else p for i, p in enumerate(cp))
            M[j, q] += 1
        return History(h.path + (j,), N, polys, h.rep.commit(j, mem, self.trial), logw, h.births + (self.trial,) * new, M, cp)

    # ---- reports -------------------------------------------------------------------------------------------------------
    def diag(self):
        """K_post is over completed trials; map_tag/novel_mass are the current belief."""
        W = np.exp([h.logw for h in self.hist])
        Kpost = {}
        for w, h in zip(W, self.hist):
            Kpost[len(h.births)] = Kpost.get(len(h.births), 0.0) + float(w)
        best = self.hist[int(np.argmax(W))]
        u = int(np.argmax(self.rho)) if self.E.size else None
        return dict(K_post=dict(sorted(Kpost.items())), K_mean=float(sum(k * v for k, v in Kpost.items())), map_path=best.path,
                    map_label=best.path[-1] if best.path else None, map_tag=None if u is None else self.tags[u],
                    novel_mass=float(self.rho[self.is_new].sum()) if self.E.size else 1.0, ess=float(1 / np.sum(W**2)),
                    n_hist=len(self.hist), n_open=int(self.live.sum()) if self.E.size else 0, transition=self.transition_matrix(best),
                    log_evidence=self.logev if self.log else 0.0, cap_hits=int(self.cap_hits),
                    tail_lost=[r["tail_lost"] for r in self.log], pruned_mass=[r.get("pruned", 0.0) for r in self.log],
                    lottery_mass=[r.get("lottery", 0.0) for r in self.log], failures=self.failures,
                    ms_per_observe=1e3 * self.t_observe / max(self.steps, 1),
                    ms_per_boundary=1e3 * self.t_boundary / max(self.trial + 1, 1))

    def transition_matrix(self, h=None):
        """Posterior-mean transition matrix (K, K+1) of one history (default MAP); last column = new context."""
        h = h or max(self.hist, key=lambda x: x.logw)
        rows = []
        for j in range(len(h.births)):
            rows.append(self.next_context(History(h.path[:-1] + (j,), h.N, h.polys, h.rep, 0.0, h.births)))
        return np.array(rows)

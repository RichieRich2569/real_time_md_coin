"""Exact posterior over context paths for tiny problems, by enumeration.

All appearance-ordered paths of n trials are listed (Bell number: 203 for n=6), so nothing is truncated: a sticky HDP over n trials
cannot use more than n contexts. For each path
    p(path, Y) = p(path) * prod_contexts N(vec Y_c; 0, K_c + W)
p(path): beta and the rows Pi integrated in closed form over the whole path (hdp.log_path_prior; Monte Carlo over beta as a check).
Evidence: joint Gaussian density of all points of a context at once (dense, own kernel call), not the online chain rule.
The online learner uses the same prior through sequential ratios and evidence through rank-one GP updates.
"""
import numpy as np
from .hdp import log_path_prior


def all_paths(n, kmax=None):
    """Every appearance-ordered context path of n trials (at most kmax contexts)."""
    paths = [(0,)]
    for _ in range(n - 1):
        paths = [p + (j,) for p in paths for j in range(min(max(p) + 2, kmax or n))]
    return paths


def log_marginal(X, Y, kernel, noise):
    """sum over outputs of log N(y; 0, K + noise I)."""
    if len(X) == 0:
        return 0.0
    K, out = kernel(X, X), 0.0
    for i in range(Y.shape[1]):
        L = np.linalg.cholesky(K + noise[i] * np.eye(len(X)))
        a = np.linalg.solve(L, Y[:, i])
        out += -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * len(X) * np.log(2 * np.pi)
    return out


def exact_posterior(trials, kernel, noise, alpha, kappa, gamma, prior=None):
    """trials: list of (X (T,d), Y (T,p)). Returns dict(paths, post, logZ, K_post, coassign (n,n))."""
    n = len(trials)
    prior = prior or (lambda p: log_path_prior(p, alpha, kappa, gamma))
    cache, paths = {}, all_paths(n)

    def ev(ids):
        if ids not in cache:
            cache[ids] = log_marginal(np.vstack([trials[i][0] for i in ids]), np.vstack([trials[i][1] for i in ids]), kernel, noise)
        return cache[ids]

    lj = np.array([prior(p) + sum(ev(tuple(i for i in range(n) if p[i] == k)) for k in range(max(p) + 1)) for p in paths])
    m = lj.max(); logZ = m + np.log(np.exp(lj - m).sum())
    post = np.exp(lj - logZ)
    return dict(paths=paths, post=post, logZ=logZ, **summaries(paths, post))


def summaries(paths, w):
    """Posterior over the number of contexts and the trial co-assignment matrix, from weighted paths."""
    n = len(paths[0])
    Kp, C = np.zeros(n + 1), np.zeros((n, n))
    for p, v in zip(paths, w):
        p = np.array(p)
        Kp[p.max() + 1] += v
        C += v * (p[:, None] == p[None])
    return dict(K_post=Kp, coassign=C)


def exact_log_predictive(trials, kernel, noise, alpha, kappa, gamma):
    """log p(Y_n | Y_{1:n-1}) for every trial n, as differences of exact log Z."""
    z = [0.0] + [exact_posterior(trials[:i + 1], kernel, noise, alpha, kappa, gamma)["logZ"] for i in range(len(trials))]
    return np.diff(z)


def compare(learner, exact, logpred=None):
    """Errors of a finished online run: total variation over paths, over K, max co-assignment error, trial log predictive error."""
    paths = [h.path for h in learner.hist]
    w = np.exp([h.logw for h in learner.hist])
    on = dict(zip(paths, w)); s = summaries(paths, w)
    out = dict(tv_path=0.5 * sum(abs(on.get(p, 0.0) - q) for p, q in zip(exact["paths"], exact["post"])),
               tv_K=0.5 * np.abs(s["K_post"] - exact["K_post"]).sum(), coassign=np.abs(s["coassign"] - exact["coassign"]).max())
    if logpred is not None:
        out["logpred"] = np.abs(np.array([r["logev"] for r in learner.log]) - logpred).max()
    return out

"""Context priors with the global weights integrated out exactly.

Sticky HDP-HMM (Teh et al. 2006; Fox et al. 2011; the prior of COIN, Heald et al. 2021):
    beta ~ GEM(gamma),  Pi_j ~ DP(alpha+kappa, (alpha beta + kappa delta_j)/(alpha+kappa)),  c_1 ~ beta,  c_n ~ Pi_{c_{n-1}}
Paths are labelled in order of appearance, so a path is a partition of the trials plus its order.
Given beta, the rows integrate out:  p(c|beta) = beta_{c_1} prod_jk (alpha beta_k + kappa d_jk)^{(N_jk)} / prod_j (alpha+kappa)^{(N_j.)}
((x)^{(n)} is the rising factorial). This is a polynomial with coefficients a_k[m] >= 0 in each beta_k, and
    E_GEM[prod_k beta_k^{m_k}] summed over atom labels = gamma^K prod_k Gamma(m_k) / (gamma)^{(M)},   M = sum m_k   (the CRP EPPF),
so beta integrates out in closed form. m_k is the number of tables serving k (non-sticky ones: Fox's override variables are summed too).
realtimecoin (context.sample_global_transition_probabilities) samples (tables, override, beta) instead; same model, checked in tests.
"""
import numpy as np
from scipy.special import gammaln


def dish_poly(first):
    """log a_k[m] of a context just born: beta^1 for the initial draw c_1 ~ beta, beta^0 before its first arrival otherwise."""
    return np.array([-np.inf, 0.0]) if first else np.array([0.0])


def dish_poly_add(la, alpha, shift):
    """Multiply by (alpha*beta + shift), shift = N_jk + kappa d_jk: one more arrival."""
    out = np.full(la.size + 1, -np.inf)
    out[1:] = la + np.log(alpha)
    if shift > 0:
        out[:-1] = np.logaddexp(out[:-1], la + np.log(shift))
    return out


def expected_beta(polys, gamma):
    """E[beta_k | path] for the K used contexts and E[unused tail | path];  = E[m_k/(gamma+M)], E[gamma/(gamma+M)]."""
    K = len(polys)
    n = sum(p.size - 1 for p in polys)
    lt = -np.log(gamma + K + 0.25 * n)                 # exponential tilt, only keeps the sums inside double range
    vs = []
    for la in polys:
        m = np.arange(la.size)
        lv = np.full(la.size, -np.inf)
        lv[1:] = la[1:] + gammaln(m[1:]) + m[1:] * lt
        vs.append(np.exp(lv - lv.max()))
    pre = [np.ones(1)]
    for v in vs[:-1]:
        x = np.convolve(pre[-1], v); pre.append(x / x.max())
    M = np.arange(n + 1)
    lf = -gammaln(gamma + M) - M * lt
    f = np.exp(lf - lf.max()) / (gamma + M)
    out, tail, suf = np.zeros(K), 0.0, np.ones(1)
    for k in range(K - 1, -1, -1):
        rest = np.convolve(pre[k], suf)
        out[k] = np.convolve(rest, vs[k] * np.arange(vs[k].size)) @ f / rest.max()
        tail = np.convolve(rest, vs[k]) @ f / rest.max() * gamma
        # each k has its own scale: normalise against the total, which is the same sum for every k
        z = np.convolve(rest, vs[k]) @ (f * (gamma + M)) / rest.max()
        out[k] /= z; tail /= z
        x = np.convolve(suf, vs[k]); suf = x / x.max()
    return out, tail


def log_path_prior(path, alpha, kappa, gamma):
    """log p(c_{1:n}) of an appearance-ordered path, whole-path formula (no sequential ratios). Used by the reference."""
    K = max(path) + 1
    N = np.zeros((K, K), int)
    for a, b in zip(path[:-1], path[1:]):
        N[a, b] += 1
    conv, lp = np.ones(1), K * np.log(gamma)
    for k in range(K):
        a = np.array([0.0, 1.0]) if k == 0 else np.ones(1)      # polynomial in beta_k, ascending powers
        for j in range(K):
            for i in range(N[j, k]):
                a = np.convolve(a, [i + kappa * (j == k), alpha])
        g = np.zeros(a.size); g[1:] = np.exp(gammaln(np.arange(1, a.size)))
        conv = np.convolve(conv, a * g)
    M = np.arange(conv.size)
    lp += np.log(np.sum(conv * np.exp(gammaln(gamma) - gammaln(gamma + M))))
    row = N.sum(1)
    return lp - np.sum(gammaln(alpha + kappa + row) - gammaln(alpha + kappa))


def log_path_prior_mc(path, alpha, kappa, gamma, n_draws, rng):
    """Same quantity by Monte Carlo over beta in size-biased order (independent check of the closed form)."""
    K = max(path) + 1
    s = rng.beta(1.0, gamma, (n_draws, K))
    left = np.hstack([np.ones((n_draws, 1)), np.cumprod(1 - s, 1)])[:, :K]
    b = np.maximum(s * left, 1e-60)                    # every path has a factor b_k, so p * left / b stays finite
    p = b[:, 0].copy()
    N, tot = np.zeros((K, K)), np.zeros(K)
    for i, j in zip(path[:-1], path[1:]):
        p *= (alpha * b[:, j] + kappa * (i == j) + N[i, j]) / (alpha + kappa + tot[i])
        N[i, j] += 1; tot[i] += 1
    return np.log(np.mean(p * np.prod(left / b, 1)))

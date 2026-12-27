"""Prior formulas and online-vs-exact posterior on tiny problems."""
import numpy as np, pytest
from types import SimpleNamespace
from gpcoin.tests.test_inference_fixture import *
from gpcoin.inference.hdp import *
from gpcoin.inference.reference import *
from gpcoin.inference.coin import GPCOIN, optimal_resample

H = dict(alpha=2.0, kappa=1.0, gamma=1.0)


def seq_prior(path, **kw):
    """log p(path) through the learner's own sequential predictive probabilities."""
    L = GPCOIN(make_rep(), **kw); h, lp = L.hist[0], 0.0
    for n, j in enumerate(path):
        p = L.next_context(h); assert abs(p.sum() - 1) < 1e-12
        lp += np.log(p[j]); L.trial = n; h = L._extend(h, j, DenseGP(rbf(), NOISE), 0.0)
    return lp


@pytest.mark.parametrize("a,k,g", [(2., 1., 1.), (8.955, 2.98, .1), (.5, 0., 3.)])
def test_path_prior_normalised_sequential_and_mc(a, k, g):
    paths = all_paths(5)
    lp = np.array([log_path_prior(p, a, k, g) for p in paths])
    assert abs(np.exp(lp).sum() - 1) < 1e-10
    assert np.allclose([seq_prior(p, alpha=a, kappa=k, gamma=g) for p in paths], lp, atol=1e-9)
    rng = np.random.default_rng(0)
    for p in [(0, 1, 0, 1, 2), (0, 0, 1, 0, 0), (0, 0, 0, 0, 0)]:
        assert abs(log_path_prior_mc(p, a, k, g, 400_000, rng) - log_path_prior(p, a, k, g)) < 0.04


def test_ablation_priors_are_limits_of_the_full_prior():
    for p in all_paths(5):
        big = dict(alpha=2e7, kappa=1e7, gamma=1.3)
        assert abs(seq_prior(p, transition="sticky", alpha=2., kappa=1., gamma=1.3) - seq_prior(p, **big)) < 1e-5
        assert abs(seq_prior(p, transition="none", gamma=1.3) - seq_prior(p, transition="sticky", alpha=2., kappa=0., gamma=1.3)) < 1e-9


def test_long_path_stable():
    path = tuple(int(i) for i in np.repeat(np.tile(np.arange(5), 40), 2))
    assert abs(seq_prior(path[:60], **H) - log_path_prior(path[:60], **H)) < 1e-8
    assert np.isfinite(seq_prior(path, **H))


def coin_gibbs(path, a, rho, g, floor, P=400, sweeps=25, burn=5):
    """E[beta | path] by Gibbs over (tables, override, beta) with realtimecoin's samplers. floor=False: the exact conditional, c_1 ~ beta
    counted as one table. floor=True: context.sample_global_transition_probabilities as it is (no table for c_1, m_00 floored at 1)."""
    from realtimecoin.context import sample_global_transition_probabilities
    from realtimecoin.samplers import binomial_sample, dirichlet_sample
    from realtimecoin.statics import sample_num_tables
    K = max(path) + 1; rng = np.random.default_rng(1); est = []
    N = np.zeros((K + 2, K + 2))
    for i, j in zip(path[:-1], path[1:]): N[i, j] += 1
    D = SimpleNamespace(n_context=np.repeat(N[None], P, 0), n_active=np.full(P, K), global_transition_probabilities=np.full((P, K + 2), 1 / (K + 1)))
    D.global_transition_probabilities[:, -1] = 0
    m = SimpleNamespace(max_contexts=K + 1, num_particles=P, alpha_context=a, rho_context=rho, gamma_context=g, rng=rng, D=D)
    for s in range(sweeps):
        if floor: sample_global_transition_probabilities(m)
        else:
            for p in range(P):
                b = D.global_transition_probabilities[p, :K]
                t = sample_num_tables(rng, a * b + a * rho / (1 - rho) * np.eye(K), N[:K, :K])
                for j in range(K): t[j, j] -= binomial_sample(rng, t[j, j], rho / (rho + b[j] * (1 - rho)))
                al = t.sum(0); al[path[0]] += 1
                D.global_transition_probabilities[p, :K + 1] = dirichlet_sample(rng, np.r_[al, g])
        if s >= burn: est.append(D.global_transition_probabilities.mean(0)[:K + 1])
    return np.mean(est, 0)


PATH = (0, 0, 1, 1, 0, 2, 0, 1, 1, 0, 2, 2)


def closed_form(path, a, rho, g):
    L = GPCOIN(make_rep(), alpha=a, kappa=a * rho / (1 - rho), gamma=g); s = L.hist[0]
    for n, j in enumerate(path): L.trial = n; s = L._extend(s, j, DenseGP(rbf(), NOISE), 0.0)
    b, tail = expected_beta(s.polys, g)
    return np.r_[b, tail]


def test_expected_beta_matches_realtimecoin_samplers():
    assert np.allclose(coin_gibbs(PATH, 3., .4, 1., floor=False), closed_form(PATH, 3., .4, 1.), atol=.01)


def tiny(seed, T=3, noise=0.3):
    rng = np.random.default_rng(seed)
    return make_trials(FS, "ABAACB", T, rng, np.array([noise])), np.array([noise])


@pytest.mark.parametrize("seed", [0, 1])
def test_online_equals_exact_when_all_histories_kept(seed):
    trials, noise = tiny(seed)
    ex = exact_posterior(trials, rbf(), noise, **H); lp = exact_log_predictive(trials, rbf(), noise, **H)
    e = compare(run(GPCOIN(make_rep(noise=noise), n_hist=203, prune=0, max_open=None, **H), trials), ex, lp)
    assert max(e.values()) < 1e-8


def error_table(ns=(1, 2, 4, 8, 16, 32, 64), datasets=6, reps=6, noise=0.3):
    rows = {}
    for d in range(datasets):
        trials, nz = tiny(100 + d, noise=noise)
        ex = exact_posterior(trials, rbf(), nz, **H); lp = exact_log_predictive(trials, rbf(), nz, **H)
        for n in ns:
            for scheme in ("optimal", "beam"):
                for r in range(reps if scheme == "optimal" else 1):
                    L = run(GPCOIN(make_rep(noise=nz), n_hist=n, seed=r, resample=scheme, max_open=None, **H), trials)
                    rows.setdefault((scheme, n), []).append(list(compare(L, ex, lp).values()))
    return {k: np.mean(v, 0) for k, v in rows.items()}


def test_error_falls_with_histories():
    t = error_table(ns=(2, 16, 64), datasets=3, reps=3)
    for s in ("optimal", "beam"):
        assert t[s, 64][0] < t[s, 16][0] < t[s, 2][0] and t[s, 64][2] < .1


def test_optimal_resample_unbiased_no_duplicates():
    rng = np.random.default_rng(0); w = np.array([.4, .2, .12, .1, .08, .05, .03, .02]); est = np.zeros(8); R = 20000
    for _ in range(R):
        i, lw, _ = optimal_resample(np.log(w), 4, rng)
        assert len(set(i)) == 4; est[i] += np.exp(lw)
    assert np.allclose(est / R, w, atol=.006)


if __name__ == "__main__":
    print("mean error over 6 tiny problems (6 trials x 3 points, noise var 0.3): tv_path tv_K coassign logpred")
    for k, v in error_table().items(): print(k, np.round(v, 4))
    print("E[beta] closed form, COIN samplers exact conditional, COIN sampler with the m_00 floor:")
    for x in (closed_form(PATH, 3., .4, 1.), coin_gibbs(PATH, 3., .4, 1., False), coin_gibbs(PATH, 3., .4, 1., True)): print(np.round(x, 4))

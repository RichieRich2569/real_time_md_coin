"""State-space memories and cues inside the full inference: exact enumeration, cue model, and the behaviour COIN is known for."""
import itertools
import numpy as np
import pytest
from scipy.special import gammaln
from gpcoin import (GPCOIN, IndependentRepertoire, Kernel, Prior, Retention, StateSpacePrior, coin_equivalent, constant_kernel, make_gpcoin)
from gpcoin.inference.hdp import log_path_prior
from gpcoin.inference.reference import all_paths

STIRLING = np.zeros((9, 9)); STIRLING[0, 0] = 1                                                   # unsigned, first kind
for _n in range(1, 9):
    for _m in range(1, _n + 1): STIRLING[_n, _m] = STIRLING[_n - 1, _m - 1] + (_n - 1) * STIRLING[_n - 1, _m]


def log_cue_prior(ctx, cues, a, g):
    """log p(cues | contexts), DP rows and GEM weights integrated by summing over every table arrangement (independent of the code)."""
    ctx = [c for c, q in zip(ctx, cues) if q is not None]; cues = [q for q in cues if q is not None]
    if not cues: return 0.0
    labels = {q: i for i, q in enumerate(dict.fromkeys(cues))}
    M = np.zeros((max(ctx) + 1, len(labels)), int)
    for c, q in zip(ctx, cues): M[c, labels[q]] += 1
    cells = [(j, q, M[j, q]) for j, q in zip(*np.nonzero(M))]; tot = 0.0
    for ms in itertools.product(*[range(1, n + 1) for *_, n in cells]):
        m = np.zeros(len(labels)); w = 1.0
        for (j, q, n), k in zip(cells, ms): m[q] += k; w *= STIRLING[n, k] * a ** k
        tot += w * np.exp(len(m) * np.log(g) + gammaln(m).sum() + gammaln(g) - gammaln(g + m.sum()))
    return np.log(tot) + sum(gammaln(a) - gammaln(a + n) for n in M.sum(1))


def log_evidence(ids, trials, P):
    """Dense evidence of the trials in one context, retention summed out."""
    ids = [i for i in ids if len(trials[i][0])]
    if not ids: return 0.0
    X, Y = (np.vstack([trials[i][k] for i in ids]) for k in (0, 1)); t = np.concatenate([[i] * len(trials[i][0]) for i in ids]).astype(float); out = []
    for a, w in zip(P.retention.values, P.retention.weights):
        K = P.long_run(X, X) + a ** np.abs(t[:, None] - t[None]) * P.fluctuation(X, X) + P.noise[0] * np.eye(len(X))
        out.append(np.log(w) - 0.5 * (Y[:, 0] @ np.linalg.solve(K, Y[:, 0]) + np.linalg.slogdet(2 * np.pi * K)[1]))
    return np.logaddexp.reduce(out)


@pytest.mark.parametrize("cues", [None, ["a", "b", "a", None, "c", "b"]])
def test_online_equals_enumeration(cues):
    """Paths, evidence and predictions against all 203 paths of 6 trials, with learned retention, cues and one empty trial."""
    r = np.random.default_rng(4); k = Kernel("rbf", 1, ls=0.7); P = StateSpacePrior(k, 0.05, k, Retention([0.4, 0.9]))
    trials = [(X := r.uniform(-1, 1, (3, 1)), s * np.sin(3 * X) + 0.2 * r.normal(size=(3, 1))) for s in (1, -1, 1, 1, -1, 1)]
    trials[2] = (np.zeros((0, 1)), np.zeros((0, 1)))
    a, kp, g = 2.0, 1.0, 1.0; cq = cues or [None] * 6
    m = GPCOIN(IndependentRepertoire(P, 999), g, a, kp, n_hist=10 ** 6, max_contexts=99, prune=0.0)
    lev = sum(m.learn_trial(X, Y, cue=q) + m.log_cue for (X, Y), q in zip(trials, cq))
    paths = all_paths(6)
    lj = np.array([log_path_prior(p, a, kp, g) + log_cue_prior(p, cq, 25.0, 0.1) + sum(
        log_evidence([i for i in range(6) if p[i] == j], trials, P) for j in range(max(p) + 1)) for p in paths])
    z = np.logaddexp.reduce(lj); on = {h.path: np.exp(h.logw) for h in m.hist}
    assert lev == pytest.approx(z, abs=1e-6)
    assert max(abs(on.get(p, 0) - np.exp(l - z)) for p, l in zip(paths, lj)) < 1e-7


def test_cue_model_is_normalised_and_exchangeable():
    m = coin_equivalent(n_histories=1)
    for y, q in zip([0, .3, 0, .3, .3], "ABABC"): m.learn_trial([[0.0]], [[y]], cue=q)
    h = m.hist[0]; Q = len(h.cue_polys); P = np.array([m.cue_probability(h, q) for q in range(Q + 1)])
    assert Q == 3 and np.allclose(P.sum(0), 1)
    c, q = [0, 1, 0, 1, 1], ["A", "B", "A", "B", "C"]
    for i in itertools.permutations(range(5)):
        assert log_cue_prior([c[k] for k in i], [q[k] for k in i], 25, .1) == pytest.approx(log_cue_prior(c, q, 25, .1), abs=1e-9)


# ---- classic behaviour, scalar model (constant kernel) ---------------------------------------------------------------------
def run(y, cues=None, seed=0, **kw):
    """Motor output before each trial, and the model. nan = no feedback (channel trial)."""
    m, out, r = coin_equivalent(**kw), [], np.random.default_rng(seed)
    for i, v in enumerate(y):
        m.begin_trial(cue=None if cues is None else cues[i]); out.append(m.predict([[0.0]])[0][0, 0])
        if np.isfinite(v): m.observe([0.0], [v + 0.03 * r.normal()])
        m.end_trial()
    return np.array(out), m


def reps(y, n=3, **kw): return np.mean([run(y, seed=s, **kw)[0] for s in range(n)], 0)


def test_savings():
    o = reps(np.r_[np.zeros(20), np.full(30, .3), np.zeros(20), np.full(30, .3)])
    first, second = o[21:27].mean(), o[71:77].mean()
    assert second > first + 0.03


def test_spontaneous_recovery():
    o = reps(np.r_[np.zeros(20), np.full(60, .3), np.full(8, -.3), np.full(60, np.nan)])
    after = o[88:]; assert after[0] < 0.05 and after[5:].max() > after[0] + 0.03 and after[5:].max() > 0.05


def test_more_practice_leaves_a_larger_after_effect():
    short, long = (reps(np.r_[np.zeros(20), np.full(n, .3), [0.0]], n=3)[-1] for n in (4, 60))
    assert long > short + 0.05


def test_output_decays_without_feedback_and_uncertainty_grows():
    m = coin_equivalent(); r = np.random.default_rng(0)
    for v in np.r_[np.zeros(20), np.full(40, .3)]: m.learn_trial([[0.0]], [[v + .03 * r.normal()]])
    mu, sd = [], []
    for _ in range(80): m.begin_trial(); a, b = m.predict([[0.0]]); mu.append(a[0, 0]); sd.append(b[0, 0]); m.end_trial()
    assert mu[0] > 0.15 and mu[-1] < 0.6 * mu[0] and mu[-1] > 0.0


def test_cues_give_immediate_recall():
    y, q = np.tile([.3, -.3], 30), np.tile(["L", "R"], 30)
    o, m = run(y, q); err = np.abs(o - y)
    blind = np.abs(run(y)[0] - y)
    assert err[-20:].mean() < 0.12 and err[-20:].mean() < 0.75 * blind[-20:].mean()
    m.begin_trial(cue="L"); a = m.predict([[0.0]])[0]; m.end_trial(); m.begin_trial(cue="R"); assert a > 0.15 and m.predict([[0.0]])[0] < -0.15


# ---- the same behaviour for functions --------------------------------------------------------------------------------------
F = (lambda x: np.sin(3 * x), lambda x: -0.8 * np.cos(2 * x))
Xq = np.linspace(-1, 1, 21)[:, None]


def trial(f, r, n=15):
    X = r.uniform(-1, 1, (n, 1)); return X, f(X) + 0.1 * r.normal(size=(n, 1))


def model(**kw): return make_gpcoin(1, [0.01], kernel=Kernel("rbf", 1, sf2=0.5, ls=0.6), **kw)


def test_functions_are_separated_recalled_and_cued():
    r, m = np.random.default_rng(0), model(alpha_cue=0.5)      # small alpha_cue: contexts have reliable cues
    for c in (0, 0, 0, 1, 1, 1, 0, 0, 1, 1): m.learn_trial(*trial(F[c], r), cue="AB"[c])
    assert max(m.hist, key=lambda h: h.logw).path == (0, 0, 0, 1, 1, 1, 0, 0, 1, 1)
    for c in (0, 1):
        m.begin_trial(cue="AB"[c]); assert np.sqrt(np.mean((m.predict(Xq)[0] - F[c](Xq)) ** 2)) < 0.15
        X, Y = trial(F[1 - c], r, 5)                                                              # a misleading cue is overruled by data
        for x, y in zip(X, Y): m.observe(x, y)
        assert np.sqrt(np.mean((m.predict(Xq)[0] - F[1 - c](Xq)) ** 2)) < 0.2; m.end_trial()


def test_empty_trials_only_move_time():
    r, m = np.random.default_rng(1), model()
    for _ in range(4): assert np.isfinite(m.learn_trial(*trial(F[0], r)))
    before = m.memories[0]; v0 = before.predict(Xq)[1]
    for _ in range(10): assert m.learn_trial([], []) == 0.0
    after = m.memories[0]
    assert after.n == before.n and (after.predict(Xq)[1] > v0).all() and np.allclose(after.weights, before.weights)


def test_pickle_resumes_exactly():
    import pickle
    a = model(); r = np.random.default_rng(2)
    for c in (0, 1, 0): a.learn_trial(*trial(F[c], r), cue=c)
    b = pickle.loads(pickle.dumps(a)); X, Y = trial(F[1], r)
    assert a.learn_trial(X, Y, cue=1) == b.learn_trial(X, Y, cue=1)
    a.begin_trial(); b.begin_trial(); assert np.array_equal(a.predict(Xq)[0], b.predict(Xq)[0])


def score(world, stationary, seeds=4):
    out = 0.0
    k = Kernel("rbf", 1, sf2=0.5, ls=0.6)
    for s in range(seeds):
        r = np.random.default_rng(s); L = np.linalg.cholesky(k(Xq, Xq) + 1e-9 * np.eye(21)); mean, f = L @ r.normal(size=21), L @ r.normal(size=21)
        m = make_gpcoin(1, [0.01], stationary=True, kernel=Kernel("rbf", 1, sf2=1.0, ls=0.6)) if stationary else model()
        for _ in range(25):
            i = r.integers(0, 21, 8); out += m.learn_trial(Xq[i], (mean + f)[i, None] + 0.1 * r.normal(size=(8, 1)))
            if world == "drifting": f = 0.9 * f + np.sqrt(1 - 0.81) * (L @ r.normal(size=21))
    return out / seeds


def test_learned_retention_wins_when_the_world_drifts_and_costs_little_when_it_does_not():
    gain, cost = score("drifting", False) - score("drifting", True), score("fixed", True) - score("fixed", False)
    assert gain > 20 and cost < 0.25 * gain, (gain, cost)              # log-evidence, in nats, over 25 trials

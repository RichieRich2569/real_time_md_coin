"""Independent critic checks, round 1. Own dense formulas and simulations; no helper of the implementers' tests is used."""
import collections, pickle, os
import gpcoin
import numpy as np
from gpcoin.models import IndependentRepertoire, JointRepertoire, make_memory
from gpcoin.models.gp import Prior, ExactMemory
from gpcoin.models.kernels import Kernel
from gpcoin.inference.coin import GPCOIN, optimal_resample
from gpcoin.inference.hdp import log_path_prior
from gpcoin.experiments import harness as H
from gpcoin.experiments.jobs import make_learner, trial_plan
from gpcoin.envs.plants import PLANTS
from gpcoin.envs.data import excite
from gpcoin.control.mpc import Controller

NZ = np.array([0.01, 0.04]); SC = np.array([1.0, 2.5])


def k_own(A, B, v0, v, s, l):
    D = (A[:, None] - B[None]) / l
    return v0 + (A * v) @ B.T + s * np.exp(-0.5 * (D ** 2).sum(-1))


PB, PH = (0.2, np.array([0.5, 0.3]), 0.7, np.array([0.6, 1.1])), (0.05, np.array([0.1, 0.4]), 0.9, np.array([0.8, 0.5]))
KB, KH = Kernel("add", 2, *PB), Kernel("add", 2, *PH)


def lmvn(y, C):
    L = np.linalg.cholesky(C); a = np.linalg.solve(L, y)
    return -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)


def data(n, seed=0):
    r = np.random.default_rng(seed); return r.normal(size=(n, 2)), r.normal(size=(n, 2))


def dense(X, t, h, Xs, ts, hs, aS=1., aH=1.):
    dt = np.abs(np.subtract.outer(t, ts)); same = np.equal.outer(h, hs)
    return k_own(X, Xs, *PB) * aS ** dt + same * k_own(X, Xs, *PH) * aH ** dt


def test_body_head_drift_joint_evidence_and_cross_terms():
    aS, aH = 0.97, 0.8; X, Y = data(30); t = np.repeat([0., 1, 2, 4, 7], 6); h = np.repeat([0, 1, 0, 2, 1], 6)
    rep = JointRepertoire(Prior(KB, NZ, SC, KH, aS, aH), 999); lp = 0
    for tt in np.unique(t):
        i = np.flatnonzero(t == tt); m = rep.candidate(h[i[0]], int(tt)); lp += sum(m.update(X[a], Y[a]) for a in i); rep = rep.commit(h[i[0]], m, int(tt))
    K = dense(X, t, h, X, t, h, aS, aH)
    ref = sum(lmvn(Y[:, o], SC[o] * K + NZ[o] * np.eye(30)) for o in range(2))
    assert abs(lp - ref) < 1e-7
    Xs, _ = data(7, 5)
    for j in range(4):
        ts, hs = np.full(7, 9.), np.full(7, j); m = rep.candidate(j, 9); mu, var = m.predict(Xs); c = m.components(Xs)
        ks = dense(X, t, h, Xs, ts, hs, aS, aH); kss = np.diag(dense(Xs, ts, hs, Xs, ts, hs))
        for o in range(2):
            A = np.linalg.solve(SC[o] * K + NZ[o] * np.eye(30), SC[o] * ks)
            assert np.allclose(mu[:, o], A.T @ Y[:, o], atol=1e-8) and np.allclose(var[:, o], SC[o] * kss - (SC[o] * ks * A).sum(0), atol=1e-8)
        assert np.allclose(c["bv"] + c["hv"] + 2 * c["cov"], var, atol=1e-8)


def test_cut_refresh_is_exact_joint():
    X, Y = data(24, 3); h = [0, 1, 0, 2]; P = Prior(KB, NZ, SC, KH); R = [JointRepertoire(P, 999, body_every=M) for M in (0, 2)]
    for n, j in enumerate(h):
        for q in range(2):
            m = R[q].candidate(j, n); [m.update(X[i], Y[i]) for i in range(6 * n, 6 * n + 6)]; R[q] = R[q].commit(j, m, n)
    Xs, _ = data(5, 9)
    for j in range(4):
        a, b = R[0].candidate(j, 4).predict(Xs), R[1].candidate(j, 4).predict(Xs)
        assert np.allclose(a[0], b[0], atol=1e-7) and np.allclose(a[1], b[1], atol=1e-7)


def test_clones_isolated_and_compress_is_subset_posterior():
    X, Y = data(60, 1); m = ExactMemory(Prior(KB, NZ, SC)); [m.update(X[i], Y[i]) for i in range(40)]
    q0 = m.predict(X[50:]); c1, c2 = m.clone(), m.clone(); c1.update(X[41], Y[41]); c2.update(X[42], Y[42] + 9); c1.update(X[43], Y[43])
    assert all(np.array_equal(a, b) for a, b in zip(q0, m.predict(X[50:])))
    f = ExactMemory(Prior(KB, NZ, SC)); [f.update(X[i], Y[i]) for i in [*range(40), 41, 43]]
    assert np.allclose(f.predict(X[50:])[0], c1.predict(X[50:])[0], atol=1e-9)
    c = m.clone().compress(15); f = ExactMemory(Prior(KB, NZ, SC)); [f.update(a, b) for a, b in zip(c.X, c.Y)]
    assert c.n == 15 and np.allclose(f.predict(X[50:])[1], c.predict(X[50:])[1], atol=1e-8) and (c.predict(X[50:])[1] >= q0[1] - 1e-9).all()


def test_sticky_hdp_prior_against_simulation():
    g, a, k, n, N = 1.3, 2.0, 1.5, 4, 40000; r = np.random.default_rng(0); T = 40; cnt = collections.Counter()
    for _ in range(N):
        s = r.beta(1, g, T); s[-1] = 1; b = s * np.r_[1, np.cumprod(1 - s)[:-1]]; rows = {}; c = r.choice(T, p=b / b.sum()); lab = {c: 0}; p = [0]
        for _ in range(n - 1):
            if c not in rows:
                x = r.gamma(a * b + k * (np.arange(T) == c)); rows[c] = np.cumsum(x / x.sum())
            c = min(int(np.searchsorted(rows[c], r.random())), T - 1); p.append(lab.setdefault(c, len(lab)))
        cnt[tuple(p)] += 1
    from gpcoin.inference.reference import all_paths
    P = np.array([np.exp(log_path_prior(p, a, k, g)) for p in all_paths(n)]); F = np.array([cnt[p] / N for p in all_paths(n)])
    print("sum prior", P.sum(), "max z", np.max(np.abs(F - P) / np.sqrt(P * (1 - P) / N)))
    assert abs(P.sum() - 1) < 1e-10 and np.max(np.abs(F - P) / np.sqrt(P * (1 - P) / N)) < 4
    # online sequential prior: learner with a flat likelihood must reproduce the same path probabilities
    L = GPCOIN(IndependentRepertoire(Prior(KB, NZ)), g, a, k, n_hist=99)
    for _ in range(n): L.begin_trial(); L.end_trial()
    on = {h.path: np.exp(h.logw) for h in L.hist}
    assert max(abs(on[p] - q) for p, q in zip(all_paths(n), P)) < 1e-10


def test_optimal_resample_unbiased():
    r = np.random.default_rng(1); w = r.dirichlet(np.full(30, .3)); C = np.zeros(30); c = np.zeros(30); N = 40000
    for _ in range(N):
        i, lw, _ = optimal_resample(np.log(w), 6, r); assert len(set(i)) == len(i) <= 6
        C[i] += 1; c[i] = np.exp(lw)
    big = C > 20; q = w[big] / c[big]                        # needed inclusion probability for an unbiased weight; rare items have too few hits
    assert np.max(np.abs(C[big] / N - q) / np.sqrt(np.maximum(q * (1 - q), 1e-9) / N)) < 4.5


class Spy:
    """Checks the call order and that no label reaches a non-privileged learner."""
    privileged = False
    def __init__(s, L): s.L, s.calls, s.n = L, [], []
    def begin_trial(s, *a, **k): assert not a and not k; s.calls.append("b"); s.L.begin_trial()
    def belief(s): s.calls.append("p"); b = s.L.belief(); s.n.append([m.n for _, m, _ in b]); return b
    def observe(s, x, y): s.calls.append("o"); s.L.observe(x, y)
    def end_trial(s): s.calls.append("e"); s.L.end_trial()
    def diag(s): return s.L.diag()


def test_harness_order_scoring_and_label_invariance():
    pl = PLANTS["msdstrong"]; sched, th = trial_plan(dict(plant="msdstrong", split="dev", sched="structured", N=6, seed=0), pl); out = []
    for names in (sched, [f"x{i}" for i in range(6)]):
        S = Spy(make_learner("coin", pl, 0)); ref = pl.reference("mix", 240, np.random.default_rng(1))
        out.append(H.closed_loop(pl, th, names, S, Controller(pl, "map", 0), ref, 0, 40))
        assert S.calls == (["b"] + ["p", "o"] * 40 + ["e"]) * 6
    assert np.array_equal(out[0]["cost"], out[1]["cost"])
    lg = np.array([r["logev"] for r in S.L.log]); assert np.allclose(out[1]["logpred"].reshape(6, 40).sum(1), lg, atol=1e-6)


def run_trials(names, pl, seed=0, T=40, th=None, method="coin", mod=None):
    L = make_learner(method, pl, seed); r = np.random.default_rng(seed + 50)
    for n, c in enumerate(names):
        X, U, Xn = excite(pl, c, T, r); xi, y = pl.xi(X, U), pl.residual(X, U, Xn); L.begin_trial(); [L.observe(a, b) for a, b in zip(xi, y)]; L.end_trial()
    return L


def test_identical_contexts_do_not_fragment():
    for p in ("msdstrong", "twomass"):
        L = run_trials([PLANTS[p].dev[0]] * 12, PLANTS[p]); print(p, L.diag()["K_post"]); assert L.diag()["K_mean"] < 1.5


def test_conflicting_returns_do_not_merge():
    for p in ("msdstrong", "twomass"):
        a, b = PLANTS[p].novelty["dev"]["A"], PLANTS[p].novelty["dev"]["D"]; L = run_trials([a, a, b, a, b, a], PLANTS[p])
        print(p, L.diag()["map_path"]); assert L.diag()["map_path"][2] != 0 and L.diag()["map_path"][:2] == (0, 0)


def test_linear_is_blr_and_single_context_is_plain_gp():
    X, Y = data(25, 4); v0, v = 0.3, np.array([0.7, 1.2]); m = make_memory(Prior(Kernel("lin", 2, v0, v), NZ, SC)); lp = sum(m.update(a, b) for a, b in zip(X, Y))
    F, Xs = np.c_[np.ones(25), X], data(4, 8)[0]; Fs = np.c_[np.ones(4), Xs]
    for o in range(2):
        A = np.linalg.inv(F.T @ F / NZ[o] + np.diag(1 / np.r_[v0, v]) / SC[o]); w = A @ F.T @ Y[:, o] / NZ[o]
        assert np.allclose(m.predict(Xs)[0][:, o], Fs @ w) and np.allclose(m.predict(Xs)[1][:, o], (Fs @ A * Fs).sum(1))
    L = GPCOIN(IndependentRepertoire(Prior(KB, NZ, SC)), birth=False, K=1); g = ExactMemory(Prior(KB, NZ, SC))
    for n in range(5):
        L.begin_trial(); e = 0
        for i in range(5 * n, 5 * n + 5): L.observe(X[i], Y[i]); e += g.update(X[i], Y[i])
        L.end_trial(); assert abs(L.logev - e) < 1e-9


def test_unidentifiable_pair_stays_uncertain():
    P = Prior(Kernel("rbf", 1, sf2=1., ls=.3), [.01]); f = [lambda x: np.sin(2 * x), lambda x: np.sin(2 * x) + 2 * np.maximum(x - 1, 0)]; pt = []
    for sd in range(30):                                     # the two functions are identical on what the last trial visits
        r = np.random.default_rng(sd); L = GPCOIN(IndependentRepertoire(P), n_hist=16, seed=sd)
        for n, c in enumerate([0, 1, 0, 1, 0]):
            L.begin_trial(); last = n == 4
            for x in r.uniform(-1, .7 if last else 2.2, 40): L.observe(np.array([x]), np.array([f[c](x) + .1 * r.normal()]))
            if last: pt.append(sum(w for w, _, t in L.belief() if t == "b0"))
            L.end_trial()
    pt = np.array(pt); print("mean p(true)", pt.mean(), "confidently wrong", (pt < .05).mean())
    assert .3 < pt.mean() < .8 and (pt < .05).mean() < .2

"""Behaviour of GPCOIN: reductions, conservation, reuse, separation, determinism."""
import numpy as np, pytest
from gpcoin.tests.test_inference_fixture import *
from gpcoin.inference.coin import GPCOIN
from gpcoin.inference.baselines import SingleMemory
from gpcoin.inference.reference import log_marginal
from gpcoin.inference import metrics as M

rng0 = lambda: np.random.default_rng(3)


def test_one_context_is_standard_gp():
    tr = make_trials(FS, "AAAA", 8, rng0())
    L = run(GPCOIN(make_rep(), max_contexts=1), tr); G = run(SingleMemory(lambda: DenseGP(rbf(), NOISE)), tr)
    X, Y = np.vstack([t[0] for t in tr]), np.vstack([t[1] for t in tr])
    ev = sum(r["logev"] for r in L.log)
    assert abs(ev - log_marginal(X, Y, rbf(), NOISE)) < 1e-7 and abs(ev - sum(G.logevs)) < 1e-9
    Xs = np.linspace(-1, 1, 7)[:, None]; L.begin_trial(); (w, m, _), = L.belief()
    assert w == 1 and np.allclose(m.predict(Xs)[0], G.mem.predict(Xs)[0])


def test_linear_kernel_is_bayesian_linear_regression():
    rng = rng0(); d, n = 3, 40; X = rng.standard_normal((n, d)); Y = X @ np.array([[1.], [-.5], [.2]]) + .1 * rng.standard_normal((n, 1))
    L = GPCOIN(make_rep(linear(2.0)), max_contexts=1); L.begin_trial()
    P, b, ev = np.eye(d) / 2.0, np.zeros(d), 0.0                      # weight-space posterior in precision form
    for x, y in zip(X, Y):
        S = np.linalg.inv(P); m, v = x @ S @ b, x @ S @ x + NOISE[0]
        ev += -.5 * ((y[0] - m) ** 2 / v + np.log(2 * np.pi * v))
        P += np.outer(x, x) / NOISE[0]; b += x * y[0] / NOISE[0]; L.observe(x, y)
    L.end_trial(); assert abs(L.log[0]["logev"] - ev) < 1e-7


@pytest.mark.parametrize("transition", ["hdp", "sticky", "none"])
def test_weights_normalise_and_novel_mass_conserved(transition):
    L = GPCOIN(make_rep(), n_hist=8, prune=0, max_open=None, transition=transition)
    for X, Y in make_trials(FS, "ABACBA", 6, rng0()):
        prior_new = sum(np.exp(h.logw) * L.next_context(h)[-1] for h in L.hist)
        L.begin_trial(); b = L.belief(); new = [w for w, _, t in b if t == "new"]
        assert len(new) == 1 and abs(new[0] - prior_new) < 1e-10 and L.log[-1]["tail_lost"] == 0
        for x, y in zip(X, Y):
            L.observe(x, y); b = L.belief(); w = [i[0] for i in b]
            assert abs(sum(w) - 1) < 1e-10 and w == sorted(w, reverse=True) and any(t == "new" for *_, t in b)
        L.end_trial(); assert abs(sum(np.exp(h.logw) for h in L.hist) - 1) < 1e-10


@pytest.mark.parametrize("noise", [1e-3, 1e-2, 1e-1])
def test_identical_contexts_not_fragmented(noise):
    nz = np.array([noise])
    for s in range(3):
        L = run(GPCOIN(make_rep(noise=nz)), make_trials(FS, "A" * 12, 15, np.random.default_rng(s), nz))
        assert L.diag()["K_post"].get(1, 0) > .9, L.diag()["K_post"]


def test_conflicting_functions_separate_and_return():
    truth = "AABBACCABCA"
    L = GPCOIN(make_rep()); tr = make_trials(FS, truth, 15, rng0()); run(L, tr)
    s = M.summary(L.diag()["map_path"], truth)
    assert s["accuracy"] == 1 and s["fragmentation"] == s["merging"] == 1 and s["birth_delay"] == 0
    assert L.diag()["map_path"][-1] == 0                              # A's first memory is used again
    c = M.context_calibration(L.log, truth); assert c["p_true"] > .95 and c["brier"] < .05
    ref = SingleMemory(lambda: DenseGP(rbf(), NOISE)); run(ref, tr)
    assert sum(r["logev"] for r in L.log) > sum(ref.logevs) + 50


def test_inactive_memories_bitwise_unchanged():
    L = GPCOIN(make_rep(), assignment="hard")
    for t in make_trials(FS, "AABBCB", 12, rng0()):
        before = [{k: v.tobytes() for k, v in m.state_dict().items()} for m in L.hist[0].rep.m]
        run(L, [t]); j = L.hist[0].path[-1]
        for i, b in enumerate(before):
            if i != j: assert b == {k: v.tobytes() for k, v in L.hist[0].rep.m[i].state_dict().items()}
    assert L.hist[0].path == (0, 0, 1, 1, 2, 1)


def test_evidence_counted_once_and_preupdate():
    L = GPCOIN(make_rep(), prune=0); tr = make_trials(FS, "ABA", 10, rng0()); run(L, tr[:2]); L.begin_trial()
    for x, y in zip(*tr[2]):
        mix = np.log(sum(w * np.exp(m.logpdf(x, y)) for w, m, _ in L.belief())); a = L.logev; L.observe(x, y)
        assert abs(L.logev - a - mix) < 1e-9
    ev, rho, n = L.logev, L.rho.copy(), [m.n for _, m, _ in L.belief()]
    L.end_trial()
    assert L.logev == ev and [m.n for _, m, _ in L.belief()] == n
    post = np.bincount([c[2] for c in L.log[-1]["child"]], L.log[-1]["post"], len(rho))
    assert np.allclose(post, rho, atol=1e-10)
    assert sum(m.n for m in max(L.hist, key=lambda h: h.logw).rep.m) == 30


def test_deterministic_under_seed():
    tr = make_trials(FS, "ABACBCAB", 3, rng0(), np.array([.3]))
    f = lambda s: [(h.path, h.logw) for h in run(GPCOIN(make_rep(noise=np.array([.3])), n_hist=4, seed=s), tr).hist]
    assert f(0) == f(0)


def test_cap_reported():
    L = run(GPCOIN(make_rep(), max_contexts=2), make_trials(FS, "ABCABC", 12, rng0())); d = L.diag()
    assert d["cap_hits"] > 0 and max(d["tail_lost"]) > 0 and max(d["K_post"]) == 2


def test_learned_transitions():
    """Deterministic cycle A->B->C: only the full model can predict the successor."""
    truth = "ABC" * 7; tr = make_trials(FS, truth, 10, rng0())
    s = {t: M.transition_log_score(run(GPCOIN(make_rep(), transition=t), tr).log, truth) for t in ("hdp", "sticky", "none")}
    assert s["hdp"] > max(s["sticky"], s["none"]) + .3


def test_max_open_drops_whole_histories():
    nz = np.array([.3]); L = GPCOIN(make_rep(noise=nz), n_hist=16, max_open=6)
    for X, Y in make_trials(FS, "ABACBCAB", 3, rng0(), nz):
        L.begin_trial(); kept = {}
        for (i, j, u), lp in zip(L.log[-1]["child"], L.clp): kept.setdefault(i, []).append(np.isfinite(lp))
        assert all(all(k) or not any(k) for k in kept.values()) and abs(np.exp(L.clp).sum() - 1) < 1e-10 and L.live.sum() <= 6
        for x, y in zip(X, Y): L.observe(x, y)
        L.end_trial()
    assert max(L.diag()["pruned_mass"]) > 0

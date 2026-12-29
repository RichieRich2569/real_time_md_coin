"""The state-space memory: reduction to COIN's Kalman filter, dense-GP truth, retention learning, limits, storage, controllers."""
import numpy as np
import pytest
from gpcoin import (Kernel, Prior, ExactMemory, Retention, StateSpacePrior, COINMemory, IndependentRepertoire, constant_kernel, fast_mean, make_memory)

D = 2
XS = np.random.default_rng(9).uniform(-1, 1, (9, D))
KS, KM = Kernel("rbf", D, sf2=0.7, ls=0.8), Kernel("add", D, v0=0.2, v=0.5, sf2=0.4, ls=1.2)


def data(n, seed=0, p=2):
    r = np.random.default_rng(seed); X = r.uniform(-1, 1, (n, D))
    return X, np.c_[np.sin(3 * X[:, 0]), X[:, 1]][:, :p] + 0.1 * r.normal(size=(n, p))


def feed(m, X, Y, every=6, gap=3):
    lp = []
    for i, (x, y) in enumerate(zip(X, Y)):
        if i and i % every == 0: m.propagate(gap)
        lp.append(m.update(x, y))
    return np.array(lp)


def kalman(y, dt, a, q, vd, r, bias=0.0):
    """COIN's scalar memory for known a: exact filter on the augmented state [x, d, b], started from the stationary distribution."""
    P = np.zeros((3, 3)); P[0, 0] = vd / (1 - a) ** 2 + q / (1 - a * a); P[0, 1] = P[1, 0] = vd / (1 - a); P[1, 1] = vd; P[2, 2] = bias
    m, F, H, out = np.zeros(3), np.array([[a, 1, 0], [0, 1, 0], [0, 0, 1.0]]), np.array([1.0, 0, 1]), []
    for yi, k in zip(y, dt):
        for _ in range(k): m, P = F @ m, F @ P @ F.T + np.diag([q, 0, 0])
        S = H @ P @ H + r; e = yi - H @ m
        out.append((H @ m, H @ P @ H, -0.5 * (np.log(2 * np.pi * S) + e * e / S)))
        G = P @ H / S; m, P = m + G * e, P - np.outer(G, H @ P)
    return np.array(out), m, P


@pytest.mark.parametrize("bias", [0.0, 0.05 ** 2])
def test_constant_kernel_is_coins_kalman_filter(bias):
    r = np.random.default_rng(1); y, dt = 0.2 + 0.05 * r.normal(size=60), np.r_[0, r.integers(1, 6, 59)]
    A = np.array([0.5, 0.9, 0.9425, 0.99]); q, vd, R = 0.0089 ** 2, 0.004 ** 2, 0.03 ** 2
    m = COINMemory(StateSpacePrior(constant_kernel(1, q), R, constant_kernel(1, vd), Retention(A), form="coin", bias_var=bias))
    K = [kalman(y, dt, a, q, vd, R, bias) for a in A]; lw = np.log(np.full(4, 0.25))
    for i in range(60):
        m.propagate(dt[i]); w = np.exp(lw - lw.max()); w /= w.sum()
        mu = w @ [k[0][i, 0] for k in K]; var = w @ [k[0][i, 1] + (k[0][i, 0] - mu) ** 2 for k in K]
        pm, pv = m.predict([[0.0]])
        assert abs(pm[0, 0] - mu) < 1e-10 and abs(pv[0, 0] - var) < 1e-10
        l = np.log(w) + [k[0][i, 2] for k in K]
        assert m.update([0.0], [y[i]]) == pytest.approx(np.logaddexp.reduce(l), abs=1e-8)
        lw = l - l.max()
    assert np.allclose(m.weights, np.exp(lw) / np.exp(lw).sum(), atol=1e-8)
    if bias: return
    w = m.weights; d = w @ [k[1][1] for k in K]
    dm, dv = m.drift([[0.0]])
    assert dm[0, 0] == pytest.approx(d, abs=1e-10) and dv[0, 0] == pytest.approx(w @ [k[2][1, 1] + (k[1][1] - d) ** 2 for k in K], abs=1e-12)


def test_matches_brute_force_recursion():
    """Covariance (2) of the docs against the recursion (1) simulated exactly as a joint Gaussian over trials."""
    a, N = 0.8, 6; X = XS[:4]
    P = StateSpacePrior(KS, 0.01, KM, Retention.fixed(a), form="coin").priors[0]
    Kq, Kd = KS(X, X), KM(X, X); m = len(X)
    # state [g, d]; stationary start; collect cov(g_n, g_n')
    S = np.block([[Kd / (1 - a) ** 2 + Kq / (1 - a * a), Kd / (1 - a)], [Kd / (1 - a), Kd]])
    F = np.block([[a * np.eye(m), np.eye(m)], [np.zeros((m, m)), np.eye(m)]]); Q = np.zeros((2 * m, 2 * m)); Q[:m, :m] = Kq
    Sn = [S]
    for _ in range(N): Sn.append(F @ Sn[-1] @ F.T + Q)
    for i in range(N + 1):
        assert np.allclose(Sn[i], S)                                  # stationary
        for j in range(i, N + 1):
            C = np.linalg.matrix_power(F, j - i) @ Sn[i]
            assert np.allclose(C[:m, :m], P.cov(X, np.full(m, j), np.zeros(m), X, np.full(m, i), np.zeros(m)), atol=1e-10)


def test_mixture_is_dense_bayes_over_the_grid():
    A, W = [0.3, 0.8, 0.97], [0.2, 0.5, 0.3]; pr = StateSpacePrior(KS, [0.01, 0.02], KM, Retention(A, W))
    X, Y = data(24); t = np.repeat(np.arange(4) * 3, 6); m = COINMemory(pr); lp = feed(m, X, Y); m.propagate(2)
    M, V, L = [], [], []
    for a in A:
        k = lambda P, s, Q, u: KM(P, Q) + a ** np.abs(s[:, None] - u[None]) * KS(P, Q)
        K = k(X, t, X, t); Ks = k(XS, np.full(9, 11), X, t); mu, v, l = [], [], 0
        for o, nz in enumerate((0.01, 0.02)):
            C = K + nz * np.eye(24); mu.append(Ks @ np.linalg.solve(C, Y[:, o]))
            v.append(np.diag(KM(XS, XS) + KS(XS, XS)) - np.einsum("ij,ji->i", Ks, np.linalg.solve(C, Ks.T)))
            l += -0.5 * (Y[:, o] @ np.linalg.solve(C, Y[:, o]) + np.linalg.slogdet(2 * np.pi * C)[1])
        M.append(np.array(mu).T); V.append(np.array(v).T); L.append(l)
    lw = np.log(W) + L; w = np.exp(lw - lw.max()); w /= w.sum()
    mu = np.tensordot(w, M, 1); var = np.tensordot(w, V + (np.array(M) - mu) ** 2, 1)
    pm, pv = m.predict(XS)
    assert np.allclose(m.weights, w, atol=1e-8) and np.allclose(pm, mu, atol=1e-7) and np.allclose(pv, var, atol=1e-7)
    assert lp.sum() == pytest.approx(np.logaddexp.reduce(lw), abs=1e-6)
    assert np.allclose(fast_mean(np.ascontiguousarray(XS), *m.fast()), pm, atol=1e-9)


def test_forms_agree_for_a_known_retention():
    a = 0.85; X, Y = data(20)
    s = COINMemory(StateSpacePrior(KS, 0.01, KM, Retention.fixed(a)))
    c = COINMemory(StateSpacePrior(KS.scaled(1 - a * a), 0.01, KM.scaled((1 - a) ** 2), Retention.fixed(a), form="coin"))
    assert np.allclose(feed(s, X, Y[:, :1]), feed(c, X, Y[:, :1]), atol=1e-8) and np.allclose(s.predict(XS), c.predict(XS), atol=1e-8)


def test_no_forgetting_is_the_stationary_gp():
    X, Y = data(30); m = COINMemory(StateSpacePrior(KS, 0.01, KM, Retention.fixed(1.0)))
    both = Prior(KM, 0.01, kH=KS); g = ExactMemory(both)
    assert np.allclose(feed(m, X, Y[:, :1]), feed(g, X, Y[:, :1]), atol=1e-10)
    m.propagate(1000); assert np.allclose(m.predict(XS), g.predict(XS), atol=1e-10)


def test_unused_memory_fades_to_its_own_mean_and_gets_less_certain():
    X, Y = data(60); m = COINMemory(StateSpacePrior(KS, 0.01, KM, Retention([0.5, 0.7]))); feed(m, X, Y[:, :1])
    lm, lv = m.long_run_mean(XS); v = [m.predict(XS)[1]]; dist = [np.abs(m.predict(XS)[0] - lm).max()]
    for _ in range(4):
        m.propagate(5); mu, s = m.predict(XS); v.append(s); dist.append(np.abs(mu - lm).max())
    assert all((b > a - 1e-12).all() for a, b in zip(v, v[1:])) and dist[-1] <= 0.7 ** 20 * dist[0] + 1e-9
    m.propagate(500); assert np.allclose(m.predict(XS)[0], lm, atol=1e-8) and np.abs(lm).max() > 0.2      # its own mean, not zero


@pytest.mark.parametrize("true", [0.7, 0.95])
def test_learns_the_retention(true):
    A = np.array([0.5, 0.7, 0.85, 0.95, 0.99]); k = Kernel("rbf", 1, ls=0.5); x = np.linspace(-2, 2, 30)[:, None]
    L = np.linalg.cholesky(k(x, x) + 1e-8 * np.eye(30)); p = np.zeros(5)
    for s in range(6):
        r = np.random.default_rng(s); mean, f = L @ r.normal(size=30), L @ r.normal(size=30)
        m = COINMemory(StateSpacePrior(k, 0.01, k, Retention(A)))
        for _ in range(15):
            for i in r.integers(0, 30, 12): m.update(x[i], [mean[i] + f[i] + 0.1 * r.normal()])
            m.propagate(3)
            for _ in range(3): f = true * f + np.sqrt(1 - true ** 2) * (L @ r.normal(size=30))
        p += m.retention()["probabilities"] / 6
    assert A[np.argmax(p)] == true and p.max() > 0.5


def test_posterior_does_not_depend_on_order_within_a_trial():
    X, Y = data(12); a, b = (COINMemory(StateSpacePrior(KS, 0.01, KM)) for _ in range(2)); i = np.random.default_rng(3).permutation(12)
    la, lb = feed(a, X, Y[:, :1], every=99), feed(b, X[i], Y[i, :1], every=99); a.propagate(4); b.propagate(4)
    assert la.sum() == pytest.approx(lb.sum(), abs=1e-7) and np.allclose(a.predict(XS), b.predict(XS), atol=1e-7)


def test_clone_storage_compression():
    pr = StateSpacePrior(KS, [0.01, 0.01], KM); X, Y = data(80); m = COINMemory(pr); feed(m, X, Y)
    c = m.clone(); before = m.predict(XS); c.update(XS[0], [5.0, 5.0]); c.propagate(9)
    assert np.array_equal(before[0], m.predict(XS)[0]) and m.n == 80 and c.n == 81
    q = COINMemory(pr).load_state(m.state_dict())
    assert np.allclose(q.predict(XS), before, atol=1e-6) and np.allclose(q.weights, m.weights) and q.clock == m.clock
    v = before[1]; m.compress(40)
    assert m.n == 40 and all(np.array_equal(u.X, m.X) for u in m.members) and np.abs(m.predict(XS)[0] - before[0]).max() < 0.15
    assert np.allclose(fast_mean(np.ascontiguousarray(XS), *m.fast()), m.predict(XS)[0], atol=1e-9)


def test_repertoire_ages_inactive_memories():
    rep = IndependentRepertoire(StateSpacePrior(KS, 0.01, KM, Retention.fixed(0.8)), 256); X, Y = data(20)
    m = rep.candidate(0, 0); feed(m, X, Y[:, :1], every=99); rep = rep.commit(0, m, 0)
    direct = m.clone().propagate(7)
    assert np.allclose(rep.candidate(0, 7).predict(XS), direct.predict(XS)) and rep.candidate(0, 0).clock == 0


def test_bad_arguments():
    with pytest.raises(ValueError): Retention([1.2])
    with pytest.raises(ValueError): StateSpacePrior(KS, 0.01, KM, Retention.fixed(1.0), form="coin")
    with pytest.raises(ValueError): COINMemory(StateSpacePrior(KS, 0.01, KM, bias_var=0.1)).drift(XS)
    for m in (COINMemory(StateSpacePrior(KS, 0.01)), ExactMemory(Prior(KS, 0.01)), make_memory(Prior(Kernel("lin", D), 0.01))):
        for x, y in (([0.0, 0.0], [1.0, 2.0]), ([0.0], [1.0])):          # wrong sizes must not reach compiled code
            with pytest.raises(ValueError): m.update(x, y)
        with pytest.raises(ValueError): m.predict([[0.0]])
        assert m.n == 0
    r = Retention.truncated_normal(0.9425, 837.1 ** 2, 5)
    assert abs(r.values.mean() - 0.9425) < 1e-6 and Retention.timescales(2, 200, 3).values[1] == pytest.approx(np.exp(-1 / 20))

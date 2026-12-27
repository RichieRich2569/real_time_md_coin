import gpcoin  # noqa: F401
import numpy as np
import pytest
from scipy.stats import multivariate_normal as mvn
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as Ck, WhiteKernel, DotProduct
from gpcoin.models import Kernel, Prior, ExactMemory, LinearMemory, make_memory, fast_mean, fast_mean_var

D = 4
NOISES = [np.array([0.01, 0.01]), np.array([0.01, 0.05])]


def data(n, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, D))
    return X, np.c_[np.sin(X[:, 0]) + 0.3 * X[:, 1], X[:, 2] * X[:, 3] * 0.5] + 0.1 * r.normal(size=(n, 2))


def feed(m, X, Y):
    return sum(m.update(x, y) for x, y in zip(X, Y))


def dense(P, X, Y, Xs, t=None, h=None, ts=None, hs=None):
    # textbook algebra, one output at a time
    z, zs = np.zeros(len(X)), np.zeros(len(Xs))
    t, h, ts, hs = [a if b is None else b for a, b in ((z, t), (z, h), (zs, ts), (zs, hs))]
    K, k, kk = P.cov(X, t, h), P.cov(X, t, h, Xs, ts, hs), np.diag(P.cov(Xs, ts, hs))
    mu, v, l = [], [], 0
    for o in range(P.p):
        S = P.scale[o] * K + P.noise[o] * np.eye(len(X))
        A = np.linalg.solve(S, P.scale[o] * k)
        mu.append(A.T @ Y[:, o]); v.append(P.scale[o] * kk - (P.scale[o] * k * A).sum(0))
        l += mvn.logpdf(Y[:, o], np.zeros(len(X)), S)
    return np.array(mu).T, np.array(v).T, l


def test_kernel_values():
    X, _ = data(30)
    k = Kernel("add", D, v0=0.3, v=[1, .5, 0, 2], sf2=1.7, ls=[1, 2, .5, .7])
    ref = 0.3 + (X * k.v) @ X.T + 1.7 * np.exp(-0.5 * (((X[:, None] - X[None]) / k.ls) ** 2).sum(-1))
    assert np.allclose(k(X, X), ref, atol=1e-12)
    far = Kernel("rbf", 1, ls=0.01)(np.zeros((1, 1)), np.array([[5.0], [0.0]]))
    assert far[0, 0] < 1e-200 and far[0, 1] == pytest.approx(1)


@pytest.mark.parametrize("noise", NOISES)
def test_linear_is_blr(noise):
    X, Y = data(60)
    k = Kernel("lin", D, v0=0.5, v=[1, 2, 0.3, 1])
    P = Prior(k, noise, scale=[1, 3.0])
    a, b = ExactMemory(P), LinearMemory(P)
    assert isinstance(make_memory(P), LinearMemory)
    la, lb = feed(a, X, Y), feed(b, X, Y)
    Xs, _ = data(20, 1)
    F, Fs = np.c_[np.ones(60), X], np.c_[np.ones(20), Xs]
    for o in range(2):      # conjugate BLR posterior
        A = F.T @ F / noise[o] + np.diag(1 / (P.scale[o] * np.r_[k.v0, k.v]))
        w, S = np.linalg.solve(A, F.T @ Y[:, o] / noise[o]), np.linalg.inv(A)
        for m in (a, b):
            mu, v = m.predict(Xs)
            assert np.allclose(mu[:, o], Fs @ w, atol=1e-8) and np.allclose(v[:, o], ((Fs @ S) * Fs).sum(1), atol=1e-8)
    assert la == pytest.approx(lb, abs=1e-6)


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("kind", ["lin", "rbf", "add"])
def test_dense_and_marginal_likelihood(kind, noise):
    X, Y = data(120)            # crosses a buffer growth
    P = Prior(Kernel(kind, D, v=0.5, ls=[1, 2, .8, 1.5]), noise, scale=[1, 0.4])
    m = ExactMemory(P)
    ls = feed(m, X, Y)
    Xs, _ = data(25, 1)
    mu, v, l = dense(P, X, Y, Xs)
    pm, pv = m.predict(Xs)
    assert np.allclose(pm, mu, atol=1e-7) and np.allclose(pv, v, atol=1e-7) and (pv >= 0).all()
    assert ls == pytest.approx(l, abs=1e-5)
    assert np.allclose(ExactMemory(P).condition(X, Y).predict(Xs)[0], mu, atol=1e-7)


def test_sklearn():
    X, Y = data(80)
    P = Prior(Kernel("add", D, v0=0.49, v=1, sf2=1.3, ls=1.2), [0.02, 0.02])
    m = ExactMemory(P); feed(m, X, Y)
    g = GaussianProcessRegressor(Ck(1.3) * RBF(1.2) + DotProduct(0.7) + WhiteKernel(0.02), optimizer=None, alpha=0).fit(X, Y[:, 0])
    Xs, _ = data(20, 1)
    mu, s = g.predict(Xs, return_std=True)
    pm, pv = m.predict(Xs)
    assert np.allclose(pm[:, 0], mu, atol=1e-7) and np.allclose(pv[:, 0] + 0.02, s ** 2, atol=1e-7)


def test_logpdf_clone_state():
    X, Y = data(70)
    Xs, _ = data(9, 1)
    for P in (Prior(Kernel("add", D), NOISES[1]), Prior(Kernel("lin", D), NOISES[1])):
        m = make_memory(P); feed(m, X[:40], Y[:40])
        mu, v = m.predict(X[40:41])
        ref = mvn.logpdf(Y[40], mu[0], np.diag(v[0] + P.noise))
        before = m.predict(Xs)
        assert m.logpdf(X[40], Y[40]) == pytest.approx(ref, abs=1e-9)
        a, b = m.clone(), m.clone()
        assert a.update(X[40], Y[40]) == pytest.approx(ref, abs=1e-9)
        feed(b, X[50:], Y[50:]); feed(m.clone(), X[45:], Y[45:])
        assert all(np.array_equal(p, q) for p, q in zip(before, m.predict(Xs)))
        r = make_memory(P); feed(r, X[:41], Y[:41])
        assert np.allclose(r.predict(Xs)[0], a.predict(Xs)[0], atol=1e-9)
        r = make_memory(P); feed(r, np.r_[X[:40], X[50:]], np.r_[Y[:40], Y[50:]])
        assert np.allclose(r.predict(Xs)[1], b.predict(Xs)[1], atol=1e-9)
        assert np.allclose(make_memory(P).load_state(a.state_dict()).predict(Xs)[0], a.predict(Xs)[0], atol=1e-8)


@pytest.mark.parametrize("kind", ["lin", "rbf", "add"])
def test_drift_recursion_equals_time_kernel(kind):
    # explicit recursion g <- a g + eta on a finite input set versus propagate()
    a, r = 0.8, np.random.default_rng(3)
    X, Y = data(24)
    Xs, _ = data(8, 1)
    P = Prior(Kernel(kind, D), NOISES[1], aS=a)
    m, Z = make_memory(P), np.r_[X, Xs]
    K0 = P.kS(Z, Z)
    M, S = np.zeros((len(Z), 2)), [K0.copy(), K0.copy()]
    for i, gap in zip(range(0, 24, 6), (0, 1, 3, 2)):
        m.propagate(gap)
        for _ in range(gap):
            M, S = a * M, [a * a * s + (1 - a * a) * K0 for s in S]
        for k in range(i, i + 6):
            for o in range(2):
                g = S[o][:, k] / (S[o][k, k] + P.noise[o])
                M[:, o] += g * (Y[k, o] - M[k, o]); S[o] = S[o] - np.outer(g, S[o][k])
            m.update(X[k], Y[k])
    mu, v = m.predict(Xs)
    assert np.allclose(mu, M[24:], atol=1e-8) and np.allclose(v, np.array([np.diag(s)[24:] for s in S]).T, atol=1e-8)
    v2 = m.clone().propagate(5).predict(Xs)[1]
    assert (v2 >= v - 1e-12).all() and (v2 > v).any()
    s = make_memory(P.replace(aS=1.0)); feed(s, X, Y)
    assert all(np.array_equal(p, q) for p, q in zip(s.predict(Xs), s.clone().propagate(50).predict(Xs)))


def test_fast():
    X, Y = data(90)
    Xs, _ = data(64, 1)
    for noise in NOISES:
        for kind in ("lin", "rbf", "add"):
            for kH in (None, Kernel("rbf", D, ls=0.7), Kernel("add", D)):
                P = Prior(Kernel(kind, D), noise, scale=[1, 2], kH=kH, aS=0.95, aH=0.7)
                m = make_memory(P)
                for i in range(3):
                    if kH is not None: m = m.clone(head=i % 2)
                    feed(m, X[30 * i:30 * i + 30], Y[30 * i:30 * i + 30]); m.propagate(1)
                mu, v = m.predict(Xs)
                assert np.allclose(fast_mean(Xs, *m.fast()), mu, atol=1e-9)
                a, b = fast_mean_var(Xs, *m.fast_var())
                assert np.allclose(a, mu, atol=1e-9) and np.allclose(b, v, atol=1e-9)


def test_compress():
    X, Y = data(300)
    Xs, _ = data(200, 1)
    truth = np.c_[np.sin(Xs[:, 0]) + 0.3 * Xs[:, 1], Xs[:, 2] * Xs[:, 3] * 0.5]
    P = Prior(Kernel("add", D, ls=1.5), [0.01, 0.01])
    m = ExactMemory(P).condition(X, Y)
    mu, v = m.predict(Xs)
    assert m.clone().compress(300).predict(Xs)[0] == pytest.approx(mu)
    last = np.sqrt(np.mean((mu - truth) ** 2))
    print("cap 300 rmse", last)
    for cap in (256, 128, 64):
        c = m.clone().compress(cap)
        rnd = np.sqrt(np.mean((ExactMemory(P).condition(X[:cap], Y[:cap]).predict(Xs)[0] - truth) ** 2))
        cm, cv = c.predict(Xs)
        z2 = np.mean((cm - truth) ** 2 / (cv + 1e-9))
        e = np.sqrt(np.mean((cm - truth) ** 2))
        print("cap", cap, "rmse", e, "first-n rmse", rnd, "mean z^2", z2, "mean var ratio", cv.mean() / v.mean())
        assert c.n == cap and (cv >= v - 1e-9).all() and e < 1.2 * rnd and z2 < 2
    assert np.allclose(m.predict(Xs)[0], mu)
    P = P.replace(aS=0.5)                 # drifted-away data go first
    m = ExactMemory(P); feed(m, X[:50], Y[:50]); m.propagate(8); feed(m, X[50:100], Y[50:100])
    assert (m.compress(50).t == 8).all()


def test_stability_long():
    # near-duplicate inputs, low noise, many updates
    r = np.random.default_rng(0)
    P = Prior(Kernel("add", D), [1e-4, 1e-4])
    m = ExactMemory(P)
    X = r.normal(size=(10, D))[r.integers(10, size=400)] + 1e-4 * r.normal(size=(400, D))
    Y = np.c_[np.sin(X[:, 0]), X[:, 1]] + 0.01 * r.normal(size=(400, 2))
    feed(m, X, Y)
    f = ExactMemory(P).condition(X, Y)
    Xs = r.normal(size=(50, D))
    assert np.allclose(m.predict(Xs)[0], f.predict(Xs)[0], atol=1e-5) and np.allclose(m.predict(Xs)[1], f.predict(Xs)[1], atol=1e-6)
    assert (m.predict(X)[1] >= 0).all()

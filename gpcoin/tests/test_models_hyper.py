import gpcoin  # noqa: F401
import time
import numpy as np
import pytest
from scipy.optimize import approx_fprime
from gpcoin.models import (Kernel, zero_kernel, Prior, ExactMemory, fast_mean, fit_prior, fit_body_head, fit_latent, LatentMemory, LatentModel,
                           rls, pooled, WindowGP, ZeroMemory)
from gpcoin.models.hyper import KernelPar, prior_objective, body_head_objective
from gpcoin.models.latent import latent_objective
from gpcoin.tests.test_models_gp import dense

D = 3
NOISE = np.array([0.01, 0.02])


def draw(P, n, C, rng, share=None):
    # C contexts from the prior, common body when share is given
    X = rng.normal(size=(C * n, D)); c = np.repeat(np.arange(C), n)
    L = np.linalg.cholesky(P.cov(X, c * 0, c) + 1e-9 * np.eye(C * n))
    Y = np.stack([np.sqrt(P.scale[o]) * L @ rng.normal(size=C * n) + np.sqrt(P.noise[o]) * rng.normal(size=C * n) for o in range(P.p)], 1)
    return [(X[c == i], Y[c == i]) for i in range(C)]


def test_gradients():
    r = np.random.default_rng(0)
    X, Y, c = r.normal(size=(24, D)), r.normal(size=(24, 2)), np.repeat([0, 1, 2], 8)
    a, b = KernelPar("add", D, 1.0), KernelPar("rbf", D, 0.5)
    lat = np.r_[a.x0, b.x0, 0.2, 0.1, r.normal(size=6)]
    for f, x in ((prior_objective([(X[:12], Y[:12]), (X[12:], Y[12:])], a, NOISE), np.r_[a.x0, 0.2]),
                 (body_head_objective(X, Y, c, a, b, NOISE), np.r_[a.x0, b.x0, 0.2]),
                 (latent_objective(X, Y, c, 3, 2, a, b, NOISE), lat),
                 (latent_objective(X, Y, c, 3, 2, None, b, NOISE), lat[a.size:])):
        x = x + 0.2 * r.normal(size=len(x))
        assert np.allclose(f(x)[1], approx_fprime(x, lambda z: f(z)[0], 1e-6), rtol=1e-3, atol=2e-3)


def test_fit_prior_recovers():
    r = np.random.default_rng(1)
    P = Prior(zero_kernel(D), NOISE, scale=[1, 3], kH=Kernel("rbf", D, sf2=0.8, ls=[0.7, 1.5, 3]))
    ds = draw(P, 100, 8, r)
    t = time.perf_counter(); Q, info = fit_prior(ds, "rbf", NOISE); t = time.perf_counter() - t
    print("fit_prior s", t, info["nit"], Q.kS, Q.scale)
    f = prior_objective(ds, KernelPar("rbf", D, 1.0), NOISE)
    assert info["lml"] > f(np.log(np.r_[0.8, 0.7, 1.5, 3, 3]))[0]          # at least as good as the truth
    assert np.allclose(Q.kS.ls, [0.7, 1.5, 3], rtol=0.35) and 1.5 < Q.scale[1] < 6 and t < 30


def test_fit_body_head():
    P = Prior(Kernel("lin", D, v0=0.01, v=[2, 1, 0.01]), NOISE, kH=Kernel("rbf", D, sf2=0.3, ls=1.0))
    t = time.perf_counter(); Q, info = fit_body_head(draw(P, 50, 8, np.random.default_rng(2)), "lin", "rbf", NOISE); t = time.perf_counter() - t
    print("fit_body_head s", t, info["nit"], Q.kS, Q.kH)
    assert np.allclose(Q.kH.ls, 1, rtol=0.4) and 0.15 < Q.kH.sf2 < 0.6 and Q.kS.v[2] < 0.2 and t < 30


def family(th, n, r):
    X = r.normal(size=(n, D))
    return X, np.c_[th * np.sin(X[:, 0]) + 0.5 * X[:, 1], (th + 0.5) * X[:, 2]] + 0.1 * r.normal(size=(n, 2))


def test_latent():
    r = np.random.default_rng(3)
    ths = np.array([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    t = time.perf_counter(); mod, info = fit_latent([family(a, 40, r) for a in ths], "add", [0.01, 0.01], dq=1); t = time.perf_counter() - t
    print("fit_latent s", t, info["nit"], info["restarts"], mod.Theta.ravel(), mod.lth)
    assert abs(np.corrcoef(mod.Theta[:, 0], ths)[0, 1]) > 0.95 and t < 40
    X, Y = family(0.75, 40, r)
    Xs, Yt = family(0.75, 100, r)
    err = {}
    for adapt in (True, False):
        m = LatentMemory(mod, adapt=adapt); l0 = m.logpdf(X[0], Y[0]); assert m.update(X[0], Y[0]) == pytest.approx(l0)
        for x, y in zip(X[1:12], Y[1:12]): m.update(x, y)
        mu, v = m.predict(Xs)
        assert np.allclose(fast_mean(Xs, *m.fast()), mu, atol=1e-8) and (v >= 0).all() and m.weights.sum() == pytest.approx(1)
        err[adapt] = np.sqrt(np.mean((mu - Yt) ** 2))
        c = m.clone(); c.update(X[20], Y[20]); assert np.array_equal(m.predict(Xs[:3])[0], mu[:3])
    P0 = ExactMemory(Prior(Kernel("add", D), [0.01, 0.01])); [P0.update(x, y) for x, y in zip(X[:12], Y[:12])]
    base = np.sqrt(np.mean((P0.predict(Xs)[0] - Yt) ** 2))
    print("latent rmse", err, "independent GP", base)
    assert err[True] < 0.8 * base


def test_latent_grid_exact():
    # mixture of exact joint GPs: evidence, mean and variance versus dense algebra at every node
    r = np.random.default_rng(4)
    th, c = np.array([[-1.0, 0.2], [0.4, -0.7], [1.0, 1.0]]), np.repeat([0, 1, 2], 10)
    X, Y, Xn, Yn, Xs = r.normal(size=(30, D)), r.normal(size=(30, 2)), r.normal(size=(7, D)), r.normal(size=(7, 2)), r.normal(size=(5, D))
    P = Prior(Kernel("lin", D, v=0.3), NOISE, kH=Kernel("add", D))
    m = LatentMemory(LatentModel(P, 0.9, th, X, Y, c), nodes=5)
    w0 = m.weights.copy()
    lp = sum(m.update(x, y) for x, y in zip(Xn, Yn))
    A, Z = np.r_[X, Xn], np.r_[Y, Yn]
    L, mu, var = [], [], []
    for q in m.nodes:
        def K(a, ta, b, tb): return P.kS(a, b) + np.exp(-0.5 * ((ta[:, None] - tb[None]) ** 2).sum(-1) / 0.81) * P.kH(a, b)
        T, Ts = np.r_[th[c], np.tile(q, (7, 1))], np.tile(q, (5, 1))
        KA, k, l, mq, vq = K(A, T, A, T), K(A, T, Xs, Ts), 0, [], []
        for o in range(2):
            S = KA + NOISE[o] * np.eye(37)
            g = lambda n: -0.5 * (Z[:n, o] @ np.linalg.solve(S[:n, :n], Z[:n, o]) + np.linalg.slogdet(2 * np.pi * S[:n, :n])[1])
            l += g(37) - g(30)
            mq.append(k.T @ np.linalg.solve(S, Z[:, o])); vq.append(np.diag(K(Xs, Ts, Xs, Ts)) - (k * np.linalg.solve(S, k)).sum(0))
        L.append(l); mu.append(np.array(mq).T); var.append(np.array(vq).T)
    lw = np.log(w0) + L; w = np.exp(lw - np.logaddexp.reduce(lw)); mu, var = np.array(mu), np.array(var)
    a = np.einsum("q,qmp->mp", w, mu)
    assert lp == pytest.approx(np.logaddexp.reduce(lw), abs=1e-7) and np.allclose(m.weights, w, atol=1e-9)
    pm, pv = m.predict(Xs)
    assert np.allclose(pm, a, atol=1e-8) and np.allclose(pv, np.einsum("q,qmp->mp", w, var + (mu - a) ** 2), atol=1e-8)
    assert np.allclose(fast_mean(Xs, *m.fast()), a, atol=1e-8)
    m.compress(4); assert m.n == 4 and np.allclose(m.weights, w)


def test_baselines():
    r = np.random.default_rng(5)
    X, Y = family(1.0, 200, r); Xs, Yt = family(1.0, 50, r)
    P = Prior(Kernel("add", D), [0.01, 0.01])
    L = Prior(Kernel("lin", D), [0.01, 0.01])
    a, b = rls(L, ff=1.0), ExactMemory(L)
    for x, y in zip(X[:50], Y[:50]): assert a.update(x, y) == pytest.approx(b.update(x, y), abs=1e-6)     # ff = 1 is BLR
    for m in (rls(L, 0.98), rls(L, 0.98, degree=3), WindowGP(P, W=60, refit_every=40), pooled(P, cap=64, slack=16), ZeroMemory([0.01, 0.01], D)):
        t = time.perf_counter()
        for x, y in zip(X, Y):
            l = m.logpdf(x, y); assert m.update(x, y) == pytest.approx(l)
        t = time.perf_counter() - t
        mu, v = m.predict(Xs)
        print(type(m).__name__, "rmse", np.sqrt(np.mean((mu - Yt) ** 2)), "ms/step", 1e3 * t / 200, "n", m.n)
        assert np.allclose(fast_mean(Xs, *m.fast()), mu, atol=1e-9) and (v >= 0).all()
        c = m.clone(); c.update(X[0], Y[0] + 1); assert np.array_equal(m.predict(Xs)[0], mu)
    # forgetting follows a change, ordinary BLR does not
    f, s = rls(L, 0.95), ExactMemory(L)
    for k, w in enumerate([1.0] * 100 + [-1.0] * 100):
        for m in (f, s): m.update(X[k], w * X[k, :2])
    assert np.abs(f.predict(Xs)[0] + Xs[:, :2]).mean() < 0.1 * np.abs(s.predict(Xs)[0] + Xs[:, :2]).mean()

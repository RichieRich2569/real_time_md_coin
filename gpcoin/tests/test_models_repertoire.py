import gpcoin  # noqa: F401
import numpy as np
import pytest
from gpcoin.models import (Kernel, zero_kernel, Prior, ExactMemory, make_memory, fast_mean, IndependentRepertoire, JointRepertoire)
from gpcoin.tests.test_models_gp import dense

D, T = 3, 12
SEQ = (0, 1, 0, 2, 1, 0)


def trials(seq=SEQ, seed=0):
    r = np.random.default_rng(seed)
    out = []
    for c in seq:
        X = r.normal(size=(T, D))
        out.append((X, np.c_[np.sin(X[:, 0]) + 0.5 * c * X[:, 1], X[:, 2] * (c - 1)] + 0.1 * r.normal(size=(T, 2))))
    return out


def run(rep, seq=SEQ, tr=None):
    lp = 0
    for n, (c, (X, Y)) in enumerate(zip(seq, tr or trials(seq))):
        m = rep.candidate(c, n)
        lp += sum(m.update(x, y) for x, y in zip(X, Y))
        rep = rep.commit(c, m, n)
    return rep, lp


def stack(seq=SEQ):
    tr = trials(seq)
    return np.vstack([a for a, _ in tr]), np.vstack([b for _, b in tr]), np.repeat(np.arange(len(seq)), T), np.repeat(seq, T)


XS = np.random.default_rng(9).normal(size=(15, D))
KB, KH = Kernel("add", D, ls=1.5), Kernel("rbf", D, sf2=0.5)
NOISE = [0.01, 0.03]


@pytest.mark.parametrize("a", [(1, 1), (1, 0.7), (0.9, 0.7)])
def test_joint_is_dense_multitask(a):
    P = Prior(KB, NOISE, kH=KH, aS=a[0], aH=a[1])
    rep, lp = run(JointRepertoire(P, cap=1000))
    X, Y, t, h = stack()
    for j in range(4):          # j = 3 is a new head: learned body + fresh head prior
        mu, v, l = dense(P, X, Y, XS, t, h, np.full(15, 7), np.full(15, j))
        m = rep.candidate(j, 7)
        pm, pv = m.predict(XS)
        assert np.allclose(pm, mu, atol=1e-7) and np.allclose(pv, v, atol=1e-7) and lp == pytest.approx(l, abs=1e-6)
        c = m.components(XS)
        assert np.allclose(c["bm"] + c["hm"], mu, atol=1e-7) and np.allclose(c["bv"] + c["hv"] + 2 * c["cov"], v, atol=1e-7)
        if j < 3: assert (np.abs(c["cov"]) > 1e-3).any()        # ignoring the cross term would be wrong
        else: assert np.allclose(c["hm"], 0) and np.allclose(c["hv"], 0.5) and np.allclose(c["cov"], 0)


def test_limits():
    ind, li = run(IndependentRepertoire(Prior(KH, NOISE), cap=1000))
    hd, lh = run(JointRepertoire(Prior(zero_kernel(D), NOISE, kH=KH), cap=1000))
    bd, lb = run(JointRepertoire(Prior(KB, NOISE, kH=None), cap=1000))
    X, Y, _, _ = stack()
    pool = ExactMemory(Prior(KB, NOISE)); lp = sum(pool.update(x, y) for x, y in zip(X, Y))
    assert li == pytest.approx(lh, abs=1e-7) and lb == pytest.approx(lp, abs=1e-7)
    for j in range(4):
        for a, b in ((ind.candidate(j, 6), hd.candidate(j, 6)), (bd.candidate(j, 6), pool)):
            assert all(np.allclose(p, q, atol=1e-8) for p, q in zip(a.predict(XS), b.predict(XS)))


def test_immutable_and_keys():
    P = Prior(KB, NOISE, kH=KH)
    X, Y = trials()[0]
    for rep in (IndependentRepertoire(P.replace(kH=None)), JointRepertoire(P), JointRepertoire(P, body_every=2)):
        rep, _ = run(rep)
        k, before = [rep.key(j) for j in range(4)], [rep.candidate(j, 6).predict(XS) for j in range(4)]
        assert len(set(k)) == 4 and rep.K == 3
        for j in (0, 3):
            m = rep.candidate(j, 6)
            for x, y in zip(X, Y): m.update(x, y)
            assert rep.commit(j, m, 6).K == max(3, j + 1)
        assert [rep.key(j) for j in range(4)] == k
        assert all(np.array_equal(a, b) for j in range(4) for a, b in zip(before[j], rep.candidate(j, 6).predict(XS)))


@pytest.mark.parametrize("a", [(1, 1), (1, 0.7), (0.9, 0.7)])
def test_schedule_refresh_is_exact(a):
    P = Prior(KB, NOISE, scale=[1, 2], kH=KH, aS=a[0], aH=a[1])
    ex, _ = run(JointRepertoire(P, cap=1000))
    for M in (1, 3):            # 6 trials: both schedules have just refreshed
        r, _ = run(JointRepertoire(P, cap=1000, body_every=M))
        assert r.mem.n == 6 * T and not r.cuts
        for j in range(4):
            A, B = ex.candidate(j, 6), r.candidate(j, 6)        # B is a CutMemory without pending data
            assert all(np.allclose(p, q, atol=1e-7) for p, q in zip(A.predict(XS), B.predict(XS)))
            assert all(np.allclose(A.components(XS)[k], B.components(XS)[k], atol=1e-7) for k in ("bm", "hm", "bv", "hv", "cov"))


@pytest.mark.parametrize("a", [(1, 1), (0.9, 0.7)])
def test_cut_posterior(a):
    # pending data: compare with the definition q = p(B|D_c) p(H|B, all head data), marginalised by Monte Carlo over B
    P = Prior(KB, [0.02, 0.02], kH=KH, aS=a[0], aH=a[1])
    rep, _ = run(JointRepertoire(P, cap=1000, body_every=4))    # refreshed after trial 3; trials 4, 5 pending
    X, Y, t, h = stack()
    j, c, i, s = 0, t < 4, h == 0, np.full(15, 6)
    m = rep.candidate(j, 6)
    base = ExactMemory(P).condition(X[c], Y[c], t[c], h[c])
    base.head = 99; base.clock = 6; base._weights()
    assert np.allclose(m.components(XS)["bm"], base.components(XS)["bm"], atol=1e-8)          # body ignores pending data
    assert np.allclose(m.components(XS)["bv"], base.components(XS)["bv"], atol=1e-8)
    PB, PH = Prior(KB, 0.02, aS=a[0]), Prior(KH, 0.02, aS=a[1])
    Z, tz = np.r_[X[i], XS], np.r_[t[i], s]
    n = i.sum()
    kbc = PB.cov(Z, tz, tz, X[c], t[c], t[c])
    G = np.linalg.solve(P.cov(X[c], t[c], h[c]) + 0.02 * np.eye(c.sum()), kbc.T)
    mB, SB = G.T @ Y[c, 0], PB.cov(Z, tz, tz) - kbc @ G
    B = mB + np.random.default_rng(0).normal(size=(40000, len(Z))) @ np.linalg.cholesky(SB + 1e-9 * np.eye(len(Z))).T
    kh = PH.cov(X[i], t[i], t[i], XS, s, s)
    A = np.linalg.solve(PH.cov(X[i], t[i], t[i]) + 0.02 * np.eye(n), kh)
    f = B[:, n:] + (Y[i, 0] - B[:, :n]) @ A
    mu, v = m.predict(XS)
    ref = f.var(0) + 0.5 - (kh * A).sum(0)
    assert np.allclose(mu[:, 0], f.mean(0), atol=0.02) and np.allclose(v[:, 0], ref, rtol=0.04)
    assert np.allclose(fast_mean(XS, *m.fast()), mu, atol=1e-9) and np.allclose(m.predict(XS, False)[0], mu, atol=1e-10)
    x, y = XS[0], np.array([0.3, -0.2])
    lp = m.logpdf(x, y)
    S = v[0] + 0.02
    assert lp == pytest.approx(-0.5 * (np.log(2 * np.pi * S) + (y - mu[0]) ** 2 / S).sum()) and m.update(x, y) == pytest.approx(lp)
    inc = m.predict(XS)
    m._set(m.X, m.Y, m.t, m.new)            # incremental factors equal a rebuild
    assert all(np.allclose(p, q, atol=1e-8) for p, q in zip(inc, m.predict(XS)))


def test_caps_and_head_drift():
    P = Prior(KB, NOISE, kH=KH, aH=0.6)
    g, _ = run(JointRepertoire(P, cap=30)); p, _ = run(JointRepertoire(P, cap=14, cap_mode="head"))
    s, _ = run(JointRepertoire(P, cap=20, body_every=2))
    assert g.mem.n == 30 and s.mem.n == 20 and all((p.mem.h == j).sum() <= 14 for j in range(3)) and p.mem.n > 28
    a, b = g.components(0, XS, 6), g.components(0, XS, 12)
    assert np.allclose(a["bv"], b["bv"]) and np.allclose(a["bm"], b["bm"]) and (b["hv"] >= a["hv"] - 1e-12).all() and (b["hv"] > a["hv"]).any()
    assert np.allclose(g.components(0, XS, 200)["hv"], 0.5)

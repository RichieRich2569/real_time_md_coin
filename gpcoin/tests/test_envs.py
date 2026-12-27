"""Plants, schedules and logged data (contract, integration, nominal model, normalisation)."""
import numpy as np
import pytest
from gpcoin.envs.plants import PLANTS, NAMES, make_plant, _msd
from gpcoin.envs.schedules import make_schedule, drift_thetas
from gpcoin.envs.data import dataset

BASE = [PLANTS[n] for n in NAMES]
ids = lambda p: p.name


def pts(p, n=300, seed=0):
    r = np.random.default_rng(seed)
    return r.uniform(-1, 1, (n, p.nx)) * p.P.xs, r.uniform(-1, 1, n) * p.u_max


@pytest.mark.parametrize("p", BASE, ids=ids)
def test_integration_converges(p):
    X, U = pts(p); P0 = p.P
    for c in p.contexts:
        out = []
        for sub in (P0.sub, 64): p.P = P0._replace(sub=sub); out.append(p.step_true(X, U, c))
        p.P = P0
        assert np.max(np.abs(out[0] - out[1])[:, p.p:] / P0.ys) < 0.02, c      # normalised units, well below the noise sd 0.05


def rk4_ref(f, x, u, h, n):      # independent reference integrator
    for _ in range(n):
        k1 = f(x, u); k2 = f(x + h / 2 * k1, u); k3 = f(x + h / 2 * k2, u); k4 = f(x + h * k3, u)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def test_formula_parity():
    # accelerations written out again from the papers' / prior study's formulas, not imported
    def msd(c):
        def f(x, u):
            q, v = x
            F = c[0] * q**3 + c[1] * 1.5 * np.tanh(3 * q) + c[2] * 0.5 * v * abs(v) + c[3] * 1.2 * np.tanh(5 * v) + c[4] * np.sin(2 * q) + c[5] * u
            return np.array([v, u - q - 0.3 * v - F])
        return f

    def pend(c):
        return lambda x, u: np.array([x[1], (u - c[0] * 3 * np.sin(x[0]) - 0.3 * x[1] - c[1] * np.tanh(5 * x[1])) / c[0]])

    def two(c):
        def f(x, u):
            q1, q2, v1, v2 = x; d = q1 - q2; F = 2 * d + 0.3 * (v1 - v2) + c[0] * d**3 + c[1] * np.tanh(3 * d)
            return np.array([v1, v2, c[4] * u - q1 - 0.3 * v1 - F, (F - 0.2 * v2 - c[2] * v2 * abs(v2) - c[3] * np.tanh(5 * v2) - c[6] * np.tanh(3 * q2)) / c[5]])
        return f

    def cart(c):
        def f(x, u):       # mass-matrix form solved numerically
            _, a, v, w = x; m, l, s, k = c[0], c[1], np.sin(a), np.cos(a)
            M = np.array([[1 + m, m * l * k], [m * l * k, m * l * l]])
            b = [c[3] * u - 0.5 * v - c[4] * x[0] - c[5] * x[0]**3 - c[2] * np.tanh(5 * v) + m * l * s * w * w, -m * 9.81 * l * s - (0.05 * w + c[6] * w * abs(w))]
            return np.array([v, w, *np.linalg.solve(M, b)])
        return f
    for name, mk in (("msdstrong", msd), ("pend", pend), ("twomass", two), ("cartpole", cart)):
        p = PLANTS[name]; X, U = pts(p, 6)
        for c in p.dev:
            for x, u in zip(X, U):
                assert np.allclose(p.step_true(x, u, c), rk4_ref(mk(p.contexts[c]), x, u, p.dt / p.P.sub, p.P.sub), atol=1e-10), (name, c)


def test_cart_energy_conserved_without_damping():
    # free motion, no input: E = 1/2 v^2 + m/2 |v_payload|^2 - m g l cos a + 1/2 ks p^2 decreases only through the nominal dampers
    p = PLANTS["cartpole"]; th = p.theta_nom.copy(); th[4] = 2.0; m, l = th[0], th[1]; x = np.array([0.5, 0.8, 0.0, 0.0])
    E = lambda x: .5 * x[2]**2 + .5 * m * (x[2]**2 + 2 * l * np.cos(x[1]) * x[2] * x[3] + l * l * x[3]**2) - m * 9.81 * l * np.cos(x[1]) + x[0]**2
    e, W = [E(x)], 0.0
    for _ in range(400):
        xn = p.step_true(x, 0.0, th); W += 0.5 * p.dt * sum(0.5 * z[2]**2 + 0.05 * z[3]**2 for z in (x, xn)); x = xn; e.append(E(x))
    assert np.all(np.diff(e) < 1e-6) and abs(e[0] - e[-1] - W) < 0.01 * (e[0] - e[-1])


@pytest.mark.parametrize("p", BASE, ids=ids)
def test_nominal_and_residual(p):
    X, U = pts(p)
    assert np.allclose(p.residual(X, U, p.step_true(X, U, p.theta_nom)), 0, atol=1e-9)
    Y = np.random.default_rng(1).normal(size=(len(X), p.p)); assert np.allclose(p.residual(X, U, p.step_model(X, U, Y)), Y, atol=1e-9)
    for c in p.contexts:      # the residual closes the velocity channels exactly and positions to the dt/2 rule
        Xt = p.step_true(X, U, c); E = np.abs(p.step_model(X, U, p.residual(X, U, Xt)) - Xt)
        assert E[:, p.p:].max() < 1e-9 and E[:, :p.p].max() < 0.02
        if c not in ("free",): assert np.abs(p.residual(X, U, Xt)).max() > 0.2 or p.name == "msdnosep"


@pytest.mark.parametrize("p", [make_plant(n, z) for n in ("pend", "twomass", "cartpole") for z in ("weak", "strong")], ids=ids)
def test_noise_only_on_velocities(p):
    x, c = 0.3 * p.P.xs, p.dev[0]; r = np.random.default_rng(0)
    D = np.array([p.sample(x, 1.0, c, r) for _ in range(4000)]) - p.step_true(x, 1.0, c)
    assert np.all(D[:, :p.p] == 0) and np.allclose((D[:, p.p:] / p.P.ys).var(0), p.noise, rtol=0.12)


@pytest.mark.parametrize("p", BASE, ids=ids)
def test_scaling_splits_and_data(p):
    assert np.allclose(p.xi(p.P.xs, p.P.us), 1.0) and p.xi(p.P.xs, 0.0).shape == (1, p.d)
    assert not set(p.dev) & set(p.heldout) and all(c in p.contexts for c in p.dev + p.heldout)
    if p.name[:5] not in ("msdam", "msdno"):
        assert len(p.dev) >= 4 and len(p.heldout) >= 5
        assert not any(np.array_equal(p.contexts[a], p.contexts[b]) for a in p.dev for b in p.heldout)
        assert set(p.novelty["dev"].values()).isdisjoint(p.novelty["heldout"].values())
        assert all(set(v) == {"A", "Anear", "Arel", "D"} and set(v.values()) <= set(p.contexts) for v in p.novelty.values())
    for ex in ("high", "low"):
        D = dataset(p, p.dev[0], 100, np.random.default_rng(3), excitation=ex)
        assert D["xi"].shape == (100, p.d) and D["y"].shape == (100, p.p) and np.abs(D["U"]).max() <= p.u_max and np.abs(D["xi"]).max() < 3
    H = dataset(p, p.dev[0], 400, np.random.default_rng(3)); L = dataset(p, p.dev[0], 400, np.random.default_rng(3), excitation="low")
    assert L["xi"].std() < 0.6 * H["xi"].std()


def test_schedules():
    N = ["a", "b", "c", "d"]; r = np.random.default_rng
    assert make_schedule("abacba", N, 8, r(0)) == list("abacbaab") and make_schedule("abacba", N, 12, r(0), dwell=2) == list("aabbaaccbbaa")
    for d in (1, 2, 4):
        s = make_schedule("blocks", N, 40, r(1), dwell=d); assert all(len(set(s[i:i + d])) == 1 for i in range(0, 40, d)) and all(s[i] != s[i - 1] for i in range(d, 40, d))
    s = make_schedule("novelty", dict(A="a", Anear="n", Arel="r", D="d"), 16, r(0)); assert "".join(s) == "aaaannaarraaddaa"
    g = make_schedule("growing", N, 30, r(0)); assert len(g) == 30 and [g.index(c) for c in N] == sorted(g.index(c) for c in N)
    assert make_schedule("structured", N, 30, r(4)) == make_schedule("structured", N, 30, r(4))


@pytest.mark.parametrize("dwell", [1, 2])
def test_structured_unstructured_matched(dwell):
    N = ["a", "b", "c", "d"]
    def runs(s):
        cut = [0] + [i for i in range(1, len(s)) if s[i] != s[i - 1]] + [len(s)]; return [(s[i], j - i) for i, j in zip(cut[:-1], cut[1:])]
    H = []
    for seed in range(10):
        A, B = (runs(make_schedule(k, N, 60, np.random.default_rng(seed), dwell=dwell)) for k in ("structured", "unstructured"))
        assert sorted(A) == sorted(B)              # same (context, dwell) runs: frequencies and dwells match exactly
        def top(R):                                # mean probability of the most common successor
            M = {c: {} for c in N}
            for (x, _), (y, _) in zip(R[:-1], R[1:]): M[x][y] = M[x].get(y, 0) + 1
            return np.mean([max(v.values()) / sum(v.values()) for v in M.values() if v])
        assert top(A) == 1.0; H.append(top(B))
    assert np.mean(H) < 0.55                       # chance level 1/3 plus small-sample maximum


def test_drift():
    p = PLANTS["twomass"]; s = ["hard"] * 30 + ["sat"] * 30
    for k in ("none", "ramp", "walk"):
        th = np.array(drift_thetas(p, s, k, 0.03, np.random.default_rng(0))); a = th[:30, 0] / 4.0
        assert np.all(th[:, 5] == 1) and np.allclose(th[0], p.contexts["hard"])
        assert (np.ptp(a) == 0) if k == "none" else (0.1 < np.ptp(a) and np.abs(np.diff(a)).max() < 0.15)
    assert make_plant("pend").theta_nom[4] == 1 and drift_thetas(PLANTS["pend"], ["m1.4"] * 5, "ramp", 0.1)[4][4] == 0


def test_ambiguous_pair():
    p = PLANTS["msdamb"]; a, b = p.dev; X, U = pts(p); safe = np.abs(U) <= 3
    D = np.abs(p.step_true(X, U, a) - p.step_true(X, U, b))[:, 1]; assert D[safe].max() == 0 and D[np.abs(U) > 4].min() > 0.05
    q = PLANTS["msdnosep"]; X, U = pts(q); assert np.array_equal(q.step_true(X, U, a), q.step_true(X, U, b))

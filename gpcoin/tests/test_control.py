"""CEM-MPC: determinism, rule equivalences, exact costs, fallback, and oracle headroom (no learner results used)."""
import numpy as np
import pytest
from gpcoin.envs.plants import PLANTS
from gpcoin.envs.data import dataset
from gpcoin.envs.audit import episode
from gpcoin.control.mpc import Controller, CFG, roll_gp, roll_nom, roll_true, sample_fast, merge_fast
from gpcoin.models.gp import Prior, make_memory, fast_mean
from gpcoin.models.kernels import Kernel


def memory(p, ctx, n=60, seed=0, kind="add", ls=1.0):
    m = make_memory(Prior(Kernel(kind, p.d, v0=0.1, v=1.0, sf2=2.0, ls=ls), p.noise)); D = dataset(p, ctx, n, np.random.default_rng(seed)) if n else None
    for i in range(n): m.update(D["xi"][i], D["y"][i])
    return m


@pytest.fixture(scope="module")
def two():
    p = PLANTS["twomass"]; return p, [memory(p, c, seed=i) for i, c in enumerate(p.dev[:3])]


def drive(p, rule, belief, T=12, **kw):
    C = Controller(p, rule, 3, **kw); C.set_truth(p.dev[0]); ref = p.reference("step", 60, np.random.default_rng(0)); x = np.zeros(p.nx); us = []
    for t in range(T): u, info = C.act(x, ref[t:], belief); us.append(u); x = p.step_true(x, u, p.dev[0])
    return np.array(us), info


def test_deterministic_and_bounded(two):
    p, M = two; B = [(0.5, M[0], 0), (0.3, M[1], 1), (0.2, M[2], 2)]
    for rule in ("true", "nominal", "map", "mean", "moment", "expected", "blend"):
        a, info = drive(p, rule, B, 6); b, _ = drive(p, rule, B, 6)
        assert np.array_equal(a, b) and np.abs(a).max() <= p.u_max and info["fallback"] == 0, rule
    a, _ = drive(p, "expected", B, 6, fsample=True); assert np.array_equal(a, drive(p, "expected", B, 6, fsample=True)[0])
    C = Controller(p, "map", 3); r = p.reference("step", 60, np.random.default_rng(0)); u = C.act(np.zeros(4), r, B)[0]; C.act(np.zeros(4), r, B); C.reset()
    assert C.act(np.zeros(4), r, B)[0] == u


def test_rules_agree_with_one_memory(two):
    p, M = two; ref = drive(p, "map", [(1.0, M[0], 0)])[0]
    for rule in ("expected", "mean", "blend"): assert np.allclose(drive(p, rule, [(1.0, M[0], 0)])[0], ref, atol=1e-9), rule
    # duplicates of one memory, and a memory below the 0.02 weight floor, change nothing
    dup = [(0.5, M[0], 0), (0.49, M[0].clone(), 1), (0.01, M[1], 2)]
    for rule in ("expected", "mean", "blend"):
        a, info = drive(p, rule, dup); assert np.allclose(a, ref, atol=1e-6) and info["n_memories_used"] == 2, rule


def test_empty_memory_is_nominal(two):
    p, _ = two; new = memory(p, "hard", n=0)
    for rule in ("map", "expected", "mean", "blend"): assert np.allclose(drive(p, rule, [(1.0, new, "new")])[0], drive(p, "nominal", None)[0], atol=1e-12)


@pytest.mark.parametrize("name", ["msdstrong", "twomass", "cartpole"])
def test_rollout_costs(name):
    # numba rollouts against a plain python loop through the public plant and memory interface
    p = PLANTS[name]; m = memory(p, p.dev[0]); r = np.random.default_rng(0); Us = r.uniform(-1, 1, (5, p.H)) * p.u_max * 0.3; R = p.reference("sine", 5, r)[:p.H + 1]; x0 = 0.1 * p.P.xs
    def loop(step):
        J = np.zeros(5); X = np.repeat(x0[None], 5, 0)
        for t in range(p.H): X = step(X, Us[:, t]); J += p.stage(X, Us[:, t], R[t + 1]) * (3.0 if t == p.H - 1 else 1.0)
        return J
    assert np.allclose(roll_nom(p.P, x0, Us, R), loop(p.step_nom))
    assert np.allclose(roll_true(p.P, x0, Us, R, p.contexts[p.dev[1]]), loop(lambda X, U: p.step_true(X, U, p.dev[1])))
    assert np.allclose(roll_gp(p.P, x0, Us, R, m.fast()), loop(lambda X, U: p.step_model(X, U, m.predict(p.xi(X, U), var=False)[0])), rtol=1e-6)


def test_mean_rule_and_moment_variance(two):
    p, M = two; w = np.array([0.5, 0.3, 0.2]); X = np.random.default_rng(0).uniform(-1, 1, (20, p.d))
    mu = sum(wj * m.predict(X)[0] for wj, m in zip(w, M)); assert np.allclose(fast_mean(X, *merge_fast([m.fast() for m in M], w)), mu, atol=1e-6)
    assert merge_fast([M[0].fast(), memory(p, "sat", ls=0.7).fast()], w[:2]) is None
    # unequal lengthscales use the step-wise path; it must give the same cost as the merged one on equal lengthscales
    C = Controller(p, "mean"); Us = np.random.default_rng(1).uniform(-2, 2, (6, p.H)); R = p.reference("step", 5, np.random.default_rng(0))[:p.H + 1]
    a = C._mix(M, w, False)(np.zeros(4), Us, R); import gpcoin.control.mpc as mpc; keep = mpc.merge_fast; mpc.merge_fast = lambda f, w: None
    b = C._mix(M, w, False)(np.zeros(4), Us, R); mpc.merge_fast = keep; assert np.allclose(a, b, rtol=1e-8)
    assert np.all(C._mix(M, w, True)(np.zeros(4), Us, R) > a)                 # variance only adds cost
    # analytic variance weights against Monte Carlo on the linear nominal plant: independent residual noise of known variance
    v = 0.5; g = np.random.default_rng(2); n = 20000; Xs = np.zeros((n, 4)); J = np.zeros(n); u = Us[0]
    for t in range(p.H):
        Xs = p.step_model(Xs, np.full(n, u[t]), np.sqrt(v) * g.normal(size=(n, 2))); J += p.stage(Xs, np.full(n, u[t]), R[t + 1]) * (3.0 if t == p.H - 1 else 1.0)
    want = roll_nom(p.P, np.zeros(4), Us[:1], R)[0] + v * mpc.var_weights(p, np.zeros(4), p.H).sum(); assert abs(J.mean() - want) < 4 * J.std() / np.sqrt(n)


@pytest.mark.parametrize("kind", ["rbf", "add", "lin"])
def test_function_draws_have_posterior_moments(kind):
    p = PLANTS["msdstrong"]; m = memory(p, "2.5q3", n=15, kind=kind); r = np.random.default_rng(0); Z = r.uniform(-1, 1, (8, p.d)); mu, var = m.predict(Z)
    F = np.array([fast_mean(Z, *sample_fast(m, Z, r))[:, 0] for _ in range(3000)])
    assert np.all(np.abs(F.mean(0) - mu[:, 0]) < 5 * np.sqrt(var[:, 0] / 3000) + 1e-3) and np.allclose(F.var(0), var[:, 0], rtol=0.15, atol=1e-3)


def test_fallback_counted():
    p = PLANTS["msdstrong"]; bad = memory(p, "2.5q3", n=10); bad.alpha[:] = np.nan; ref = p.reference("step", 20, np.random.default_rng(0))
    C = Controller(p, "map", 0); u, info = C.act(np.zeros(2), ref, [(1.0, bad, 0)]); assert info["fallback"] == 1 and np.isfinite(u) and C.n_fallback == 1
    u, info = C.act(np.array([50.0, 0.0]), ref, [(1.0, bad, 0)]); assert info["fallback"] == 2 and u == 0


@pytest.mark.parametrize("name,ctx", [("msdstrong", "3.75tanh3q"), ("msdstrong", "3tanh5v"), ("twomass", "hard"), ("twomass", "sat"), ("cartpole", "fric4"), ("cartpole", "m1.5,l1.0")])
def test_oracle_beats_nominal(name, ctx):
    p = PLANTS[name]; J = {r: np.mean([episode(p, ctx, r, s, k, T=100)["J"] for s in (0, 1) for k in ("step", "mix")]) for r in ("true", "nominal")}
    assert J["true"] < 0.95 * J["nominal"]

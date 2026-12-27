"""Inference with the real memories (gpcoin.models). Run as a script for the timing and the development sensitivity tables."""
import sys, time
import numpy as np
from gpcoin.tests.test_inference_fixture import make_trials, make_rep, run, FS, DenseGP
from gpcoin.models import Kernel, Prior, IndependentRepertoire, JointRepertoire, zero_kernel, make_memory
from gpcoin.inference.coin import GPCOIN
from gpcoin.inference.baselines import SingleMemory, OracleGate, XuDPGP
from gpcoin.inference import metrics as M

NZ = np.array([0.01])
RBF = Kernel("rbf", 1, sf2=1.0, ls=0.5)


def test_same_result_as_fixture_gp():
    tr = make_trials(FS, "AABBACCABCA", 15, np.random.default_rng(3))
    a, b = run(GPCOIN(IndependentRepertoire(Prior(RBF, NZ))), tr), run(GPCOIN(make_rep()), tr)
    assert np.allclose([r["logev"] for r in a.log], [r["logev"] for r in b.log], atol=1e-6)
    assert [h.path for h in a.hist] == [h.path for h in b.hist] and np.allclose([h.logw for h in a.hist], [h.logw for h in b.hist], atol=1e-5)


def test_head_only_joint_equals_independent():
    tr = make_trials(FS, "ABACB", 10, np.random.default_rng(4))
    a = run(GPCOIN(IndependentRepertoire(Prior(RBF, NZ)), n_hist=4), tr)
    b = run(GPCOIN(JointRepertoire(Prior(zero_kernel(1), NZ, kH=RBF)), n_hist=4), tr)
    assert np.allclose([r["logev"] for r in a.log], [r["logev"] for r in b.log], atol=1e-6)


def test_joint_body_head_finds_contexts():
    truth = "AABBACCABCA"; tr = make_trials(FS, truth, 15, np.random.default_rng(3))
    L = run(GPCOIN(JointRepertoire(Prior(Kernel("rbf", 1, sf2=.5, ls=.5), NZ, kH=Kernel("rbf", 1, sf2=.5, ls=.5))), n_hist=8), tr)
    assert M.matched_accuracy(L.diag()["map_path"], truth) == 1


def test_inactive_real_memories_unchanged_and_capped():
    L = GPCOIN(IndependentRepertoire(Prior(RBF, NZ), cap=30), assignment="hard")
    for t in make_trials(FS, "AABBCBAAA", 12, np.random.default_rng(5)):
        before = [(m, m.X.tobytes(), m.Y.tobytes(), m.alpha[:m.n].tobytes()) for m in L.hist[0].rep.mems]
        run(L, [t]); j = L.hist[0].path[-1]
        for i, (m, *b) in enumerate(before):
            assert b == [m.X.tobytes(), m.Y.tobytes(), m.alpha[:m.n].tobytes()]      # the old object is never written to, active or not
            if i != j: assert L.hist[0].rep.mems[i] is m
    assert L.hist[0].path == (0, 0, 1, 1, 2, 1, 0, 0, 0) and L.hist[0].rep.mems[0].n == 30


# ---------------------------------------------------------------- scripts
def rff(d, p, ls, rng, nf=300):
    """A function drawn from the RBF prior (random Fourier features), i.e. a well-specified context."""
    w, b, a = rng.standard_normal((nf, d)) / ls, rng.uniform(0, 2 * np.pi, nf), rng.standard_normal((nf, p))
    return lambda X: np.sqrt(2 / nf) * np.cos(X @ w.T + b) @ a


def schedule(K, n, stay, rng):
    out = [0]
    while len(out) < n: out.append(out[-1] if rng.random() < stay else int(rng.integers(K)))
    return out


def world(seed, K=4, n=24, T=40, d=3, p=1, noise=0.05, stay=0.4, related=0.0):
    """K functions from the prior; related: share of variance in common. Inputs: a smooth random walk (correlated, as in control)."""
    r = np.random.default_rng(seed); ls = 1.0
    body, heads = rff(d, p, ls, r), [rff(d, p, ls, r) for _ in range(K)]
    truth = schedule(K, n, stay, r); tr = []
    x = np.zeros(d)
    for c in truth:
        X = np.empty((T, d))
        for t in range(T): x = 0.9 * x + 0.35 * r.standard_normal(d); X[t] = x
        tr.append((X, np.sqrt(related) * body(X) + np.sqrt(1 - related) * heads[c](X) + np.sqrt(noise) * r.standard_normal((T, p))))
    return truth, tr, Prior(Kernel("rbf", d, sf2=1.0, ls=ls), np.full(p, noise))


def timing():
    print("timing: d=5, p=2, T=40, 30 trials (1200 steps), 4 contexts, cap 200 points, 16 histories")
    for name, kw in (("clear, noise .01", dict(noise=.01)), ("ambiguous, noise 1, related .7", dict(noise=1., related=.7))):
        truth, tr, prior = world(0, n=30, d=5, p=2, **kw)
        jp = Prior(prior.kS.scaled(.7), prior.noise, kH=prior.kS.scaled(.3))
        for lab, f in (("independent", lambda: GPCOIN(IndependentRepertoire(prior, cap=200))),
                       ("independent, n_hist 8", lambda: GPCOIN(IndependentRepertoire(prior, cap=200), n_hist=8)),
                       ("joint, n_hist 4", lambda: GPCOIN(JointRepertoire(jp, cap=256), n_hist=4)), ("joint, n_hist 2", lambda: GPCOIN(JointRepertoire(jp, cap=256), n_hist=2))):
            L = f(); run(L, tr[:2]); L = f()
            ms = []
            for X, Y in tr:
                L.begin_trial()
                for x, y in zip(X, Y):
                    t = time.perf_counter(); L.observe(x, y); ms.append(1e3 * (time.perf_counter() - t))
                L.end_trial()
            d = L.diag()
            print(f"  {name:32s} {lab:24s} observe mean {np.mean(ms):.2f} p95 {np.percentile(ms,95):.2f} ms; boundary {d['ms_per_boundary']:.1f} ms/trial; "
                  f"open mean {np.mean([r['n_open'] for r in L.log]):.1f} max {max(r['n_open'] for r in L.log)}; acc {M.matched_accuracy(d['map_path'], truth):.2f} K {d['K_mean']:.1f}", flush=True)


def score(make, worlds):
    R = []
    for truth, tr, prior, O in worlds:
        L = run(make(prior), tr); path = L.diag()["map_path"]; s = M.summary(path, truth)
        ev = sum(r["logev"] for r in L.log)
        R.append([s["accuracy"], s["ari"], s["fragmentation"], s["merging"], L.diag()["K_mean"] - s["n_true"], (O - ev) / (len(tr) * len(tr[0][0])),
                  M.transition_log_score(L.log, truth), M.context_calibration(L.log, truth)["brier"]])
    return np.mean(R, 0)


def sensitivity(regime, seeds=5, only=None):
    np.set_printoptions(suppress=True, linewidth=150)
    kw = dict(clear=dict(noise=.05), hard=dict(noise=.5, T=12, related=.5), single=dict(noise=.2, K=1))[regime]
    W = []
    for s in range(seeds):
        truth, tr, prior = world(100 + s, **kw)
        W.append((truth, tr, prior, sum(run(OracleGate(IndependentRepertoire(prior)), tr, truth).logevs)))
    R = lambda p: IndependentRepertoire(p)
    base = dict(gamma=1., alpha=2., kappa=1.)
    print(f"{regime} {kw}, {seeds} seeds, 24 trials: acc ARI frag merge K-Ktrue nll/step-oracle trans.logscore Brier(end)")
    rows = [("default g1 a2 k1", {})] + [(f"gamma={g}", dict(gamma=g)) for g in (.1, .3, 3.)] + [(f"alpha={a}", dict(alpha=a)) for a in (.5, 9.)] \
        + [(f"kappa={k}", dict(kappa=k)) for k in (0., 4.)] + [("COIN .1/8.96/2.99", dict(gamma=.1, alpha=8.955, kappa=2.987)), ("sticky", dict(transition="sticky")),
        ("none", dict(transition="none")), ("hard", dict(assignment="hard")), ("beam 16", dict(resample="beam")), ("n_hist=64", dict(n_hist=64)), ("n_hist=8", dict(n_hist=8)), ("n_hist=4", dict(n_hist=4)), ("max_open=8", dict(max_open=8))]
    if only: rows = [r for r in rows if r[0].startswith(only)]
    for lab, k in rows: print(f"  {lab:20s}", np.round(score(lambda p: GPCOIN(R(p), **{**base, **k}), W), 3), flush=True)
    for lab, k in (("Xu merge 20", {}), ("Xu merge 200", dict(merge_kl=200.)), ("Xu merge 20 unseen .1", dict(unseen=.1)), ("Xu merge 20 unseen 1", dict(unseen=1.))):
        print(f"  {lab:20s}", np.round(score(lambda p: XuDPGP(R(p), **k), W), 3), flush=True)
    for c in (.25, .5, 2.): print(f"  noise believed x{c:<5}", np.round(score(lambda p: GPCOIN(R(p.replace(noise=p.noise * c)), **base), W), 3), flush=True)


if __name__ == "__main__":
    timing() if sys.argv[1] == "timing" else sensitivity(sys.argv[1], int((sys.argv + [5])[2]) if len(sys.argv) > 2 else 5, tuple(sys.argv[3].split(',')) if len(sys.argv) > 3 else None)

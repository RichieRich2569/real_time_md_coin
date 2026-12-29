"""GP-COIN with a constant kernel against the original model (realtimecoin.RealTimeCOIN): motor output on every trial.

With known retention and drift the two are the same model and must agree up to particle noise. When they are learned, RealTimeCOIN's
sampler keeps a small offset that more particles do not remove; test_single_context_* shows which side is exact."""
import numpy as np
import pytest
from realtimecoin import RealTimeCOIN
from gpcoin import coin_equivalent
from gpcoin.tests.test_coin_memory import kalman

KNOWN = dict(prior_precision_retention=1e14, prior_precision_drift=1e14)


def noisy(*blocks, seed=0):
    y = np.concatenate([np.full(n, v) for v, n in blocks]); return y + 0.03 * np.random.default_rng(seed).normal(size=len(y))


SAVINGS = noisy((0, 10), (.3, 20), (0, 10), (.3, 12))
RECOVERY = noisy((0, 10), (.3, 30), (-.3, 4), (np.nan, 14))


def real_time(y, cues, runs, particles=60, **kw):
    out = []
    for s in range(runs):
        c, o = RealTimeCOIN(num_particles=particles, rng=s, **kw), []
        for t, v in enumerate(y):
            if cues is not None: c.observe_q(float(cues[t]))
            o.append(float(np.ravel(c.predictive_feedback_moments(None if cues is None else _label(c, cues[t]))[0])[0])); c.observe_y(None if np.isnan(v) else v)
        out.append(o)
    return np.array(out)


def _label(c, q):
    from realtimecoin.state import peek_cue_label
    return peek_cue_label(c, float(q))


def gp(y, cues=None, **kw):
    m, o = coin_equivalent(**kw), []
    for t, v in enumerate(y):
        m.begin_trial(cue=None if cues is None else int(cues[t])); o.append(m.predict([[0.0]])[0][0, 0])
        if np.isfinite(v): m.observe([0.0], [v])
        m.end_trial()
    return np.array(o)


def rms(a, b): return np.sqrt(np.mean((a - b) ** 2))


@pytest.mark.parametrize("name", ["savings", "recovery", "cued"])
def test_same_output_when_retention_and_drift_are_known(name):
    y, q = dict(savings=(SAVINGS, None), recovery=(RECOVERY, None), cued=(np.where((c := np.random.default_rng(2).integers(0, 2, 40)) == 0, .25, -.25)
                + 0.03 * np.random.default_rng(3).normal(size=40), c))[name]
    R, g = real_time(y, q, 8, **KNOWN), gp(y, q, **KNOWN); se = np.sqrt(np.mean(R.var(0, ddof=1) / 8))
    assert rms(g, R.mean(0)) < 0.002 + 2 * se, (rms(g, R.mean(0)), se)
    assert np.ptp(g) > 0.15                                                    # the comparison is about a real adaptation curve


@pytest.mark.parametrize("name,kw", [("savings", {}), ("recovery", {}), ("savings", dict(infer_bias=True))])
def test_close_output_when_they_are_learned(name, kw):
    y = dict(savings=SAVINGS, recovery=RECOVERY)[name]; r, g = real_time(y, None, 4, **kw).mean(0), gp(y, **kw)
    assert np.corrcoef(r, g)[0, 1] > 0.98 and rms(r, g) < 0.025


def test_single_context_is_exact_and_realtimecoin_is_not():
    kw = dict(max_contexts=1, prior_precision_retention=1e14, prior_precision_drift=100.0 ** 2)
    exact = kalman(SAVINGS, np.r_[0, np.ones(len(SAVINGS) - 1, int)], 0.9425, 0.0089 ** 2, 1e-4, 9e-4)[0][:, 0]
    assert np.abs(gp(SAVINGS, **kw) - exact).max() < 1e-9
    R = real_time(SAVINGS, None, 6, **kw); assert 0.005 < rms(R.mean(0), exact) < 0.05

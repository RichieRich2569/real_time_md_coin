import numpy as np, pandas as pd, pytest
from gpcoin.experiments.verdicts import holm, tci, contrast
from gpcoin.experiments.analyse import penalise


def frame(f, n=10, plants=("p",), nominal=100., oracle=50., sd=.005):
    r = np.random.default_rng(0); rows = []
    for p in plants:
        for s in range(n):
            for m, c in dict(nominal=nominal, oracle=oracle, a=60 * f, b=60.).items(): rows.append(dict(plant=p, seed=s, method=m, rule="", J=c * np.exp(sd * r.standard_normal())))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("f,v", [(1.0, "equivalent"), (.85, "better"), (1.2, "worse"), (.96, "inconclusive")])
def test_verdict_labels(f, v): assert contrast("x", frame(f, sd=.005 if f != .96 else .03), ["p"], "a", "b").verdict[0] == v


def test_no_headroom(): assert contrast("x", frame(.5, oracle=98.), ["p"], "a", "b").verdict[0].startswith("not valid")


def test_holm(): assert np.allclose(holm([.01, .04, .03, .5]), [.04, .09, .09, .5])


def test_t_coverage():
    r = np.random.default_rng(1); hit = [(lambda c: c[1] < 0 < c[2])(tci(r.standard_normal(6))) for _ in range(4000)]; assert .935 < np.mean(hit) < .965


def test_penalty_when_nominal_and_learner_diverge():
    d = pd.DataFrame(dict(seed=0, method=["nominal", "coin", "oracle", "reset"], J=[np.inf, np.nan, 10., 20.], J_ret=[1., 0., 2., 4.], J_part=[500., 7., 10., 20.], has_cost=True))
    q = penalise(d, ["seed"], ["J", "J_ret"]).set_index("method"); assert q.J["coin"] == 60 and q.J["nominal"] == 500 and q.J_ret["coin"] == 12 and q.J["reset"] == 20

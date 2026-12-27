"""Baselines, ablations, privilege and metrics."""
import numpy as np, pytest
from gpcoin.tests.test_inference_fixture import *
from gpcoin.inference.coin import GPCOIN
from gpcoin.inference.baselines import SingleMemory, OracleGate, FixedHMM, NoveltyThreshold, XuDPGP
from gpcoin.inference import metrics as M

rng0 = lambda: np.random.default_rng(3)
gp = lambda: DenseGP(rbf(), NOISE)
TRUTH = "AABBACCABCA"


class Poison:
    def _no(self, *a): raise AssertionError("true context was read")
    __eq__ = __hash__ = __str__ = __repr__ = __bool__ = __getattr__ = __iter__ = __index__ = _no


LEARNERS = dict(full=lambda: GPCOIN(make_rep()), hard=lambda: GPCOIN(make_rep(), assignment="hard"), crp=lambda: GPCOIN(make_rep(), transition="none"),
                sticky=lambda: GPCOIN(make_rep(), transition="sticky"), tau=lambda: GPCOIN(make_rep(), tau=.5), hmm=lambda: FixedHMM(make_rep(), 3),
                mix=lambda: GPCOIN(make_rep(), transition="none", birth=False, K=3), capped=lambda: GPCOIN(make_rep(), max_open=4),
                novelty=lambda: NoveltyThreshold(make_rep(), -1.0), forget=lambda: GPCOIN(make_rep(), retain=False), pooled=lambda: SingleMemory(gp),
                reset=lambda: SingleMemory(gp, reset_each_trial=True), nominal=lambda: SingleMemory(gp, learn=False),
                xu=lambda: XuDPGP(make_rep()), xu_unseen=lambda: XuDPGP(make_rep(), unseen=.1), xu_nomerge=lambda: XuDPGP(make_rep(), merge_kl=None))


@pytest.mark.parametrize("name", LEARNERS)
def test_no_leak_and_expected_partition(name):
    tr = make_trials(FS, TRUTH, 15, rng0()); L = LEARNERS[name]()
    assert not L.privileged
    run(L, tr, [Poison()] * len(tr)); path = L.diag()["map_path"]
    if name in ("full", "hard", "crp", "sticky", "tau", "hmm", "mix", "capped", "novelty", "xu_unseen"): assert M.matched_accuracy(path, TRUTH) == 1, path
    if name == "forget": assert path == (0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7)
    assert abs(sum(w for w, *_ in L.belief()) - 1) < 1e-9


def test_xu_prior_equation():
    """Eq. 3 of Xu et al.: counts from the current context plus beta on staying; new = alpha; never-seen successors get zero."""
    L = run(XuDPGP(make_rep(), alpha=.1, beta=1., merge_kl=None), make_trials(FS, "AABCC", 15, rng0()))
    h = L.hist[0]; assert h.path == (0, 0, 1, 2, 2)
    assert np.allclose(L.next_context(h), np.array([0, 0, 1 + 1, .1]) / 2.1)
    L = run(XuDPGP(make_rep(), merge_kl=None), make_trials(FS, "ABCA", 15, rng0()))
    assert L.hist[0].path == (0, 1, 2, 3)                             # C->A never seen: a duplicate of A


def test_xu_merge_moves_the_data_once():
    tr = make_trials(FS, "ABCA", 15, rng0())
    L = run(XuDPGP(make_rep(), merge_kl=1e9), tr[:1] + tr[3:])        # A then A: nothing to merge
    assert L.hist[0].path == (0, 0) and L.merges == 0
    L = run(XuDPGP(make_rep(), merge_kl=200.), tr)
    assert L.hist[0].path == (0, 1, 2, 0) and L.merges == 1
    assert [m.n for m in L.hist[0].rep.m] == [30, 15, 15] and L.log[-1]["paths_end"] == [(0, 1, 2, 0)]


def test_oracle_gate():
    tr = make_trials(FS, TRUTH, 15, rng0()); O = OracleGate(make_rep()); assert O.privileged
    run(O, tr, TRUTH); assert M.matched_accuracy(O.diag()["map_path"], TRUTH) == 1
    L = run(GPCOIN(make_rep()), tr)
    assert sum(O.logevs) > sum(r["logev"] for r in L.log)


def test_metrics_on_known_cases():
    t = list("AABBAB")
    assert M.adjusted_rand([0, 0, 1, 1, 0, 1], t) == 1 and M.matched_accuracy([5, 5, 2, 2, 5, 2], t) == 1
    s = M.summary([0, 0, 0, 1, 2, 1], t); assert s["fragmentation"] == 2 and s["merging"] == 4 / 3
    assert M.birth_delay([0, 0, 0, 1, 2, 1], t) == dict(A=0, B=1)
    assert abs(M.matched_accuracy([0] * 6, t) - .5) < 1e-12 and M.adjusted_rand([0] * 6, t) == 0

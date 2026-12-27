"""Method registry and job functions of every experiment (main agent). A job is a flat dict; the result file name is its hash.

Priors: GP hyperparameters are fitted once per plant by empirical Bayes on logged DEVELOPMENT-context data (experiments/priors.py) and are
the same generic prior for every GP method, the novel context included. No held-out context is ever used for them."""
import os, pickle, time
import numpy as np
import gpcoin
from gpcoin.envs.plants import PLANTS
from gpcoin.envs.schedules import make_schedule, drift_thetas
from gpcoin.envs.data import excite, dataset
from gpcoin.control.mpc import Controller
from gpcoin.models import (IndependentRepertoire, JointRepertoire, ZeroMemory, WindowGP, make_memory, pooled, rls)
from gpcoin.inference.coin import GPCOIN
from gpcoin.inference.baselines import SingleMemory, OracleGate, NoveltyThreshold, FixedHMM, XuDPGP
from gpcoin.experiments import harness as H

CAP = 256
_PRI = {}


def priors(plant):
    base = plant.name.replace("_strong_noise", "")
    if not _PRI:
        with open(os.path.join(H.ROOT, "configs", "priors.pkl"), "rb") as f: _PRI.update(pickle.load(f))
    P = _PRI[base]
    return {k: v.replace(noise=plant.noise) for k, v in P.items()} if base != plant.name else P


HYP = dict(gamma=1.0, alpha=2.0, kappa=1.0)          # overwritten by configs/frozen.json when present
THR = {}
_f = os.path.join(H.ROOT, "configs", "frozen.json")
if os.path.exists(_f):
    import json
    _c = json.load(open(_f)); HYP.update(_c["coin"]); THR.update(_c["novelty_threshold"]); MAIN = _c["kernel"]; WIN = _c["window"]; FF = _c["rls_ff"]
else:
    MAIN, WIN, FF = "add", 80, 0.98


def make_learner(m, plant, seed, K=None, a=1.0, cap=CAP, tau=1.0):
    """m = name[:option]. Returns a learner. a = assumed per-trial function retention."""
    P = priors(plant); g = P[MAIN]; name, _, opt = m.partition(":")
    pr = g if a == 1.0 else g.replace(aS=a)
    ind = lambda q=pr: IndependentRepertoire(q, cap)
    kw = dict(seed=seed, tau=tau, **HYP)
    if name in ("nominal", "oracle"): return SingleMemory(lambda: ZeroMemory(plant.noise, plant.d), learn=False)
    if name == "coin": return GPCOIN(ind(), **kw)
    if name in ("coin_none", "coin_sticky"): return GPCOIN(ind(), transition=name[5:], **kw)
    if name == "coin_hard": return GPCOIN(ind(), assignment="hard", **kw)
    if name == "coin_forget": return GPCOIN(ind(), retain=False, **kw)
    if name == "coin_lin": return GPCOIN(ind(P["lin"]), **kw)
    if name == "coin_rbf": return GPCOIN(ind(P["rbf"]), **kw)
    if name == "coin_drift": return GPCOIN(ind(g.replace(aS=float(opt))), **kw)
    if name == "coin_body": return GPCOIN(JointRepertoire(P["bh"], 2 * cap, "global", body_every=int(opt or 0)), **{**kw, "n_hist": 8, "max_open": 10})
    if name == "xu": return XuDPGP(ind(), seed=seed)
    if name == "xu_fix": return XuDPGP(ind(), seed=seed, unseen=0.1)
    if name == "fixedhmm": return FixedHMM(ind(), K, seed=seed, alpha=HYP["alpha"], kappa=HYP["kappa"])
    if name == "threshold": return NoveltyThreshold(ind(), THR.get(plant.name.replace("_strong_noise", ""), -6.0))
    if name == "oracle_gate": return OracleGate(ind())
    if name == "oracle_gate_lin": return OracleGate(ind(P["lin"]))
    if name == "oracle_gate_body": return OracleGate(JointRepertoire(P["bh"], 2 * cap, "global", body_every=int(opt or 0)))
    if name == "pooled": return SingleMemory(lambda: pooled(pr, cap))
    if name == "reset": return SingleMemory(lambda: make_memory(pr), reset_each_trial=True)
    if name == "window": return SingleMemory(lambda: WindowGP(g, int(opt or WIN), 40))
    if name == "rls": return SingleMemory(lambda: rls(P["lin"], float(opt or FF), 1))
    if name == "rlscub": return SingleMemory(lambda: rls(P["lin"], float(opt or FF), 3))
    raise KeyError(m)


def trial_plan(j, plant):
    """Contexts and thetas of every trial, from the job and the seed only (identical for all methods)."""
    rng = np.random.default_rng([j["seed"], 11])
    names = plant.novelty[j["split"]] if j["sched"] == "novelty" else list(getattr(plant, j["split"]))[: j.get("K") or None]
    if j["sched"] not in ("novelty", "abacba", "growing") : names = [names[i] for i in rng.permutation(len(names))]
    sched = make_schedule(j["sched"], names, j["N"], rng, j.get("dwell", 1))
    if j.get("drift"): return sched, drift_thetas(plant, sched, j["drift"], j.get("rate", 0.05), rng)
    return sched, [plant.theta(c) for c in sched]


def extras(L):
    out = dict(log=[{k: r[k] for k in ("W", "paths", "child", "lp", "E", "logev") if k in r} for r in getattr(L, "log", [])])
    if len(out["log"]):   # evidence after 0, 5, 10, 20 and all observations is enough for the context metrics
        for r in out["log"]:
            n = len(r["E"]) - 1; r["E"] = {k: r["E"][min(k, n)].astype(np.float32) for k in (0, 5, 10, 20, n)}; r["n_obs"] = n
    out["merges"] = getattr(L, "merges", 0)
    return out


def run_control(j):
    plant = PLANTS[j["plant"]]; T = j.get("T", 40); s = j["seed"]
    sched, thetas = trial_plan(j, plant)
    L = make_learner(j["method"], plant, s, K=len(set(sched)), a=j.get("a", 1.0), cap=j.get("cap", CAP))
    rule = {"nominal": "nominal", "oracle": "true"}.get(j["method"], j.get("rule", "map"))
    C = Controller(plant, rule, s)
    ref = plant.reference(j.get("ref", "mix"), len(sched) * T, np.random.default_rng([s, 5]))
    out = H.closed_loop(plant, thetas, sched, L, C, ref, s, T)
    return {**out, **extras(L)}


def run_logged(j):
    """Open loop: every method sees the same logged transitions (one excitation trajectory per trial)."""
    plant = PLANTS[j["plant"]]; T = j.get("T", 20); s = j["seed"]
    sched, thetas = trial_plan(j, plant)
    L = make_learner(j["method"], plant, s, K=len(set(sched)), a=j.get("a", 1.0), cap=j.get("cap", CAP), tau=j.get("tau", 1.0))
    rng = np.random.default_rng([s, 7]); orng = np.random.default_rng([s, 8]); lps, se, diags = [], [], []
    nz = np.asarray(plant.noise)
    for n, th in enumerate(thetas):
        X, U, Xn = excite(plant, th, T, rng, j.get("exc", "high"))
        xi, y = plant.xi(X, U), plant.residual(X, U, Xn)
        if j.get("outliers"):       # isolated transient disturbances, 3% of steps, 15 noise sd
            hit = orng.random(T) < j["outliers"]; y = y + hit[:, None] * 15 * np.sqrt(nz) * orng.choice([-1, 1], (T, plant.p))
        L.begin_trial(true_ctx=sched[n]) if L.privileged else L.begin_trial()
        for t in range(T):
            b = L.belief(); W = np.array([w for w, *_ in b]); M, V = zip(*[m.predict(xi[t:t + 1]) for _, m, _ in b])
            M, V = np.array(M)[:, 0], np.array(V)[:, 0] + nz
            lps.append(np.logaddexp.reduce(np.log(W + 1e-300) - 0.5 * (np.log(2 * np.pi * V) + (y[t] - M) ** 2 / V).sum(1)))
            se.append((y[t] - W @ M) ** 2)
            L.observe(xi[t], y[t])
        L.end_trial(); diags.append(L.diag())
    return dict(logpred=np.array(lps), se=np.array(se), names=sched, thetas=[np.asarray(a).tolist() for a in thetas], diags=diags, T=T, **extras(L))

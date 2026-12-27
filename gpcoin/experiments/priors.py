"""Fit the generic GP priors on logged DEVELOPMENT contexts (empirical Bayes). Output configs/priors.pkl + printed summary."""
import gpcoin, os, pickle, time
import numpy as np
from gpcoin.envs.plants import PLANTS
from gpcoin.envs.data import dataset
from gpcoin.models import fit_prior, fit_body_head
from gpcoin.models.gp import monomial_table, monomials
from gpcoin.experiments.harness import ROOT


def fit_lin(D, noise, degree):
    """Parametric learners get their own noise = process noise + misfit variance, one fraction of Var(y) per output, chosen with the
    feature variances by the same marginal likelihood (critic B1: process noise alone makes a misspecified linear model overconfident)."""
    E = monomial_table(D[0][0].shape[1], degree)              # row 0 is the constant
    D = [(monomials(np.ascontiguousarray(X), E)[:, 1:], Y) for X, Y in D]
    var = np.mean([Y.var(0) for _, Y in D], 0); m = np.full(len(var), 0.03); best = None
    f = lambda m: fit_prior(D, "lin", noise + m * var, max_n=80, maxiter=40)
    for o in range(len(var)):
        for v in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6):
            q = m.copy(); q[o] = v; P, info = f(q)
            if best is None or info["lml"] > best[0]: best = (info["lml"], q, P)
        m = best[1]
    P = best[2]; v = np.r_[P.kS.v0, P.kS.v]
    return P, v, m


def one(name):
    pl = PLANTS[name]; t = time.time()
    dev = pl.dev if name != "msdamb" else [*pl.dev, "free"]
    D = [(d["xi"], d["y"]) for d in (dataset(pl, c, 160, np.random.default_rng([900, i])) for i, c in enumerate(dev))]
    out = {k: fit_prior(D, k, pl.noise)[0] for k in ("rbf", "add")}
    out["lin"], _, m1 = fit_lin(D, pl.noise, 1); c, v, m3 = fit_lin(D, pl.noise, 3)
    out["cub"] = out["lin"].replace(noise=c.noise, scale=c.scale); out["cub_v"] = v
    out["misfit"] = {k: out[k].noise - pl.noise for k in ("lin", "cub")}; print(name, "misfit fraction of Var(y): lin", m1, "cubic", m3, flush=True)
    out["bh"], _ = fit_body_head(D, "add", "add", pl.noise)
    return name, out, time.time() - t


if __name__ == "__main__":
    import multiprocessing as mp
    P = {}
    with mp.Pool(3) as pool: R = pool.map(one, ["cartpole", "twomass", "msdstrong", "pend", "msdamb"], chunksize=1)
    for k, v, dt in R:
        P[k] = v
        print(k, round(dt, 1), "s", {a: (b.kS, np.round(np.atleast_1d(b.scale), 2)) for a, b in v.items() if a in ("lin", "rbf", "add", "bh")}, "head", v["bh"].kH, flush=True)
    P["msdnosep"] = P["msdamb"]
    with open(os.path.join(ROOT, "configs", "priors.pkl"), "wb") as f: pickle.dump(P, f)

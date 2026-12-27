"""Fit the generic GP priors on logged DEVELOPMENT contexts (empirical Bayes). Output configs/priors.pkl + printed summary."""
import gpcoin, os, pickle, time
import numpy as np
from gpcoin.envs.plants import PLANTS
from gpcoin.envs.data import dataset
from gpcoin.models import fit_prior, fit_body_head
from gpcoin.experiments.harness import ROOT


def one(name):
    pl = PLANTS[name]; t = time.time()
    dev = pl.dev if name != "msdamb" else [*pl.dev, "free"]
    D = [(d["xi"], d["y"]) for d in (dataset(pl, c, 160, np.random.default_rng([900, i])) for i, c in enumerate(dev))]
    out = {k: fit_prior(D, k, pl.noise)[0] for k in ("lin", "rbf", "add")}
    out["bh"], _ = fit_body_head(D, "add", "add", pl.noise)
    return name, out, time.time() - t


if __name__ == "__main__":
    import multiprocessing as mp
    P = {}
    with mp.Pool(3) as pool: R = pool.map(one, ["cartpole", "twomass", "msdstrong", "pend", "msdamb"], chunksize=1)
    for k, v, dt in R:
        P[k] = v
        print(k, round(dt, 1), "s", {a: (b.kS, np.round(np.atleast_1d(b.scale), 2)) for a, b in v.items()}, "head", v["bh"].kH, flush=True)
    P["msdnosep"] = P["msdamb"]
    with open(os.path.join(ROOT, "configs", "priors.pkl"), "wb") as f: pickle.dump(P, f)

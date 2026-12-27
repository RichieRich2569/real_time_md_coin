"""Known-context jobs. E1: which kernel represents the dynamics (offline data, frozen model). E5: few-shot transfer to a new context.
Labels are given to every method here (no contextual inference)."""
import copy, os, pickle
import numpy as np
from gpcoin.envs.plants import PLANTS
from gpcoin.envs.data import excite, dataset
from gpcoin.control.mpc import Controller
from gpcoin.models import JointRepertoire, IndependentRepertoire, ZeroMemory, make_memory, fit_latent, LatentMemory, rls
from gpcoin.inference.baselines import SingleMemory
from gpcoin.experiments import harness as H
from gpcoin.experiments.jobs import priors, obs_noise

ZQ = {50: 0.67449, 90: 1.64485, 95: 1.95996}


def feed(mem, d, n0=0, n1=None):
    for x, y in zip(d["xi"][n0:n1], d["y"][n0:n1]): mem.update(x, y)
    return mem


def score(plant, mem, trajs, h=10):
    """One-step and h-step (open-loop rollout) errors on test trajectories, NLL and interval coverage (noise added once)."""
    X = np.concatenate([t[0] for t in trajs]); U = np.concatenate([t[1] for t in trajs]); Xn = np.concatenate([t[2] for t in trajs])
    y = plant.residual(X, U, Xn); m, v = mem.predict(plant.xi(X, U)); v = v + obs_noise(mem, plant); z = (y - m) / np.sqrt(v)
    out = dict(rmse=float(np.sqrt(np.mean((y - m) ** 2))), nll=float(0.5 * np.mean(np.log(2 * np.pi * v) + z ** 2)),
               **{f"cov{k}": float(np.mean(np.abs(z) < q)) for k, q in ZQ.items()})
    S = np.concatenate([np.arange(0, len(t[1]) - h, 5) + i * len(t[1]) for i, t in enumerate(trajs)]); x = X[S].copy()
    for k in range(h):
        x = plant.step_model(x, U[S + k], mem.predict(plant.xi(x, U[S + k]), var=False)[0]); x = np.clip(x, -5 * plant.P.xlim, 5 * plant.P.xlim)
    out["msrmse"] = float(np.sqrt(np.mean(((x - Xn[S + h - 1]) / plant.P.xs) ** 2)))
    return out


def control(plant, mem, ctx, seed, rule="map", trials=3, T=40):
    C = Controller(plant, rule, seed); ref = plant.reference("mix", trials * T, np.random.default_rng([seed, 5]))
    r = H.closed_loop(plant, [plant.theta(ctx)] * trials, [ctx] * trials, SingleMemory(lambda: mem, learn=False), C, ref, seed, T, observe=False, noise_of=obs_noise)
    return r["J"], r["failed_at"]


def run_e1(j):
    plant = PLANTS[j["plant"]]; s = j["seed"]; P = priors(plant); rows = []
    for ci, c in enumerate(getattr(plant, j["split"])):
        d = dataset(plant, c, max(j["ns"]), np.random.default_rng([s, ci, 1]))
        test = [excite(plant, c, 40, np.random.default_rng([s, ci, 2, k])) for k in range(6)]
        test = [t for t in test if np.all(np.isfinite(t[2])) and not np.any(np.abs(t[2]) > plant.P.xlim)]
        z = ZeroMemory(plant.noise, plant.d)
        JN, fN = control(plant, z, c, s, "nominal"); JO, fO = control(plant, z, c, s, "true")
        rows += [dict(ctx=c, model="nominal", n=0, J=JN, fail=fN, **score(plant, z, test)), dict(ctx=c, model="oracle", n=0, J=JO, fail=fO)]
        for k in ("lin", "rbf", "add", "cubic"):
            mem = rls(P["cub"], 1.0, 3, P["cub_v"]) if k == "cubic" else make_memory(P[k]); n0 = 0
            for n in j["ns"]:
                feed(mem, d, n0, n); n0 = n
                J, f = control(plant, mem, c, s) if n in j["ctrl"] else (np.nan, -1)
                rows.append(dict(ctx=c, model=k, n=n, J=J, fail=f, **score(plant, mem, test)))
    return rows


def run_e5(j):
    """Background: 4 development contexts x 64 labelled transitions. New: one held-out context (or a development one left out).
    ind = fresh independent GP; body = pooled: one function for all contexts, main GP prior; bh = joint body+head; lat = shared function of a latent embedding (frozen
    function, embedding posterior integrated); ind_near = independent GP, but the best-fitting old memory continues (no new memory)."""
    plant = PLANTS[j["plant"]]; s = j["seed"]; P = priors(plant); new = j["ctx"]; rows = []
    bg = [c for c in plant.dev if c != new]
    D = [dataset(plant, c, 64, np.random.default_rng([s, i, 21])) for i, c in enumerate(bg)]
    d = dataset(plant, new, 128, np.random.default_rng([s, 99, 21]))
    tst = lambda c, k: [t for t in (excite(plant, c, 40, np.random.default_rng([s, k, 22, i])) for i in range(6))
                        if np.all(np.isfinite(t[2])) and not np.any(np.abs(t[2]) > plant.P.xlim)]
    Tn = tst(new, 99); Tb = [tst(c, i) for i, c in enumerate(bg)]
    K = len(bg); reps = dict(ind=IndependentRepertoire(P["add"], 512), body=JointRepertoire(P["add"], 1024),
                             bh=JointRepertoire(P["bh"], 1024))
    for r in reps:
        for i in range(K):
            m = reps[r].candidate(i, 0) if r != "body" else reps[r].candidate(i, 0)
            reps[r] = reps[r].commit(i, feed(m, D[i]), 0)
    mems = {r: reps[r].candidate(K, 0) for r in reps}
    lat, info = fit_latent([(x["xi"], x["y"]) for x in D], "add", plant.noise, dq=1, seed=s)
    mems["lat"] = LatentMemory(lat, adapt=True)
    old = [reps["ind"].candidate(i, 0) for i in range(K)]; ev = np.zeros(K)
    z = ZeroMemory(plant.noise, plant.d); JN, _ = control(plant, z, new, s, "nominal"); JO, _ = control(plant, z, new, s, "true")
    rows += [dict(model="nominal", n=0, J=JN, **score(plant, z, Tn)), dict(model="oracle", n=0, J=JO)]
    n0 = 0
    for n in j["ns"]:
        for r, m in mems.items():
            feed(m, d, n0, n)
            J, f = control(plant, m, new, s) if n in j["ctrl"] else (np.nan, -1)
            rows.append(dict(model=r, n=n, J=J, fail=f, **score(plant, m, Tn)))
        for i in range(K):
            for x, y in zip(d["xi"][n0:n], d["y"][n0:n]): ev[i] += old[i].update(x, y)
        m = old[int(np.argmax(ev))]; J, f = control(plant, m, new, s) if n in j["ctrl"] else (np.nan, -1)
        rows.append(dict(model="ind_near", n=n, J=J, fail=f, **score(plant, m, Tn)))
        n0 = n
    # retention: error on the background contexts before and after the new context was learned
    for r in ("ind", "body", "bh"):
        after = reps[r].commit(K, mems[r], 1)
        for i in range(K):
            a, b = score(plant, reps[r].candidate(i, 1), Tb[i]), score(plant, after.candidate(i, 1), Tb[i])
            rows.append(dict(model=r, n=-1, bg=bg[i], rmse0=a["rmse"], rmse1=b["rmse"], nll0=a["nll"], nll1=b["nll"]))
    return rows

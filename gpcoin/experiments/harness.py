"""Closed-loop harness and resumable low-priority job runner (main agent / experiment role).

One loop for every method. Truth (context names, theta) is written to the log and is passed to a learner only if
learner.privileged is True. Noise is drawn from a stream that depends on (seed) only, so methods are paired."""
import hashlib, json, os, pickle, subprocess, sys, time, traceback
from datetime import datetime, timezone
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "results", "raw")


def now(): return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def commit():
    r = lambda *a: subprocess.check_output(["git", "-C", ROOT, *a], text=True).strip()
    return r("rev-parse", "--short", "HEAD") + ("+dirty" if r("status", "--porcelain", "-uno", "--", "*.py") else "")


def closed_loop(plant, thetas, names, learner, ctrl, ref, seed, T=40, x0=None, observe=True, noise_of=None):
    """thetas[n], names[n]: true parameters and label of trial n. Returns per-step and per-trial records."""
    prng = np.random.default_rng([seed, 2])
    x = np.zeros(plant.nx) if x0 is None else np.array(x0, float)
    N = len(thetas); S = N * T
    X, U = np.zeros((S + 1, plant.nx)), np.zeros(S)
    cost, lp, err = np.zeros(S), np.full(S, np.nan), np.full((S, plant.p), np.nan)
    z = np.full((S, plant.p), np.nan); t_ctrl, t_obs = np.zeros(S), np.zeros(S)
    beliefs, diags, fallback, s = [], [], 0, 0
    X[0] = x; noise = np.asarray(plant.noise); ctrl.reset(); failed_at = -1
    for n in range(N):
        if ctrl.rule == "true": ctrl.set_truth(thetas[n])
        t0 = time.perf_counter()
        learner.begin_trial(true_ctx=names[n]) if learner.privileged else learner.begin_trial()
        t_obs[s] += time.perf_counter() - t0
        for t in range(T):
            t0 = time.perf_counter()
            b = learner.belief()
            u, info = ctrl.act(x, ref[s:s + plant.H + 1], b)
            t_ctrl[s] = time.perf_counter() - t0
            fallback += int(bool(info.get("fallback")))
            xn = plant.sample(x, u, thetas[n], prng)
            xi = plant.xi(x[None], np.array([u]))[0]; y = plant.residual(x[None], np.array([u]), xn[None])[0]
            # pre-update mixture prediction (scored before the observation is assimilated)
            W = np.array([w for w, *_ in b]); M, V = zip(*[m.predict(xi[None]) for _, m, _ in b])
            M, V = np.array(M)[:, 0], np.array(V)[:, 0] + (noise if noise_of is None else np.array([noise_of(m, plant) for _, m, _ in b]))
            ll = np.log(W + 1e-300) - 0.5 * (np.log(2 * np.pi * V) + (y - M) ** 2 / V).sum(1)
            lp[s] = np.logaddexp.reduce(ll); mu = W @ M; var = W @ (V + M ** 2) - mu ** 2
            err[s], z[s] = y - mu, (y - mu) / np.sqrt(var)
            if t in (0, 4, 9, T - 1): beliefs.append((n, t, [(round(float(w), 4), g) for w, _, g in b[:8]]))
            t0 = time.perf_counter()
            if observe: learner.observe(xi, y)
            t_obs[s] += time.perf_counter() - t0
            cost[s] = float(plant.stage(xn[None], np.array([u]), ref[s + 1])[0])
            X[s + 1], U[s] = xn, u; x = xn; s += 1
            if failed_at < 0 and plant.failed(x): failed_at = s
            if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e3:   # diverged: stop, remaining cost is NaN
                cost[s:] = np.nan
                return pack(locals())
        t0 = time.perf_counter(); learner.end_trial(); t_obs[s - 1] += time.perf_counter() - t0
        diags.append(learner.diag())
    return pack(locals())


def pack(v):
    c, T = v["cost"], v["T"]
    return dict(X=v["X"].astype(np.float32), U=v["U"].astype(np.float32), cost=c, trial_cost=c.reshape(-1, T).sum(1), J=float(c.sum()),
                logpred=v["lp"], err=v["err"].astype(np.float32), z=v["z"].astype(np.float32), names=list(v["names"]),
                thetas=[np.asarray(a).tolist() for a in v["thetas"]], ref=np.asarray(v["ref"])[:len(c) + 1], beliefs=v["beliefs"], diags=v["diags"],
                fallback=v["fallback"], failed_at=v["failed_at"], t_ctrl=v["t_ctrl"].astype(np.float32), t_obs=v["t_obs"].astype(np.float32))


def stamp():
    """Hash of everything a result depends on besides its job: code, priors, frozen settings (critic B4)."""
    h = hashlib.sha1(); C = os.path.join(ROOT, "configs")
    fs = [os.path.join(ROOT, d, f) for d in ("models", "inference", "envs", "control") for f in sorted(os.listdir(os.path.join(ROOT, d))) if f.endswith(".py")]
    fs += [os.path.join(ROOT, "experiments", f) for f in ("harness.py", "jobs.py", "known.py")] + [os.path.join(C, f) for f in ("priors.pkl", "frozen.json") if os.path.exists(os.path.join(C, f))]
    for f in fs: h.update(open(f, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


# ---------- resumable runner: one pickle per job ----------
def job_path(exp, job):
    h = hashlib.sha1(json.dumps(job, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return os.path.join(RAW, exp, f"{job.get('plant', 'x')}_{str(job.get('method', 'x')).replace(':', '-')}_s{job.get('seed', 0)}_{h}.pkl")


def _one(a):
    fn, exp, job, meta = a
    p = job_path(exp, job); t0 = time.time()
    try:
        out = fn(job)
    except Exception:
        os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
        with open(os.path.join(ROOT, "logs", f"{exp}_errors.log"), "a") as f: f.write(f"{now()} {job}\n{traceback.format_exc()}\n")
        return job, False, time.time() - t0
    tmp = p + ".tmp"
    with open(tmp, "wb") as f: pickle.dump(dict(job=job, out=out, wall_s=time.time() - t0, saved=now(), **meta), f)
    os.replace(tmp, p)
    return job, True, time.time() - t0


def _low():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def run_jobs(exp, fn, jobs, workers=3):
    import multiprocessing as mp
    os.makedirs(os.path.join(RAW, exp), exist_ok=True)
    st = stamp(); todo = []
    for j in jobs:
        p = job_path(exp, j)
        if os.path.exists(p):
            with open(p, "rb") as f: old = pickle.load(f).get("stamp")
            if old == st: continue
            if exp.startswith("heldout"): raise SystemExit(f"{p} was made with configuration {old}, current is {st}: refusing to mix")
        todo.append(j)
    meta = dict(commit=commit(), stamp=st); t0 = time.time(); bad = 0
    print(f"{now()} {exp}: {len(todo)} of {len(jobs)} jobs to run, commit {meta['commit']}", flush=True)
    with mp.Pool(workers, initializer=_low) as pool:
        for i, (j, ok, dt) in enumerate(pool.imap_unordered(_one, [(fn, exp, j, meta) for j in todo]), 1):
            bad += not ok
            if i % 10 == 0 or not ok or i == len(todo):
                print(f"{now()} {exp} {i}/{len(todo)} failed={bad} last={dt:.0f}s {j if not ok else ''}", flush=True)
    print(f"{now()} {exp} done in {time.time() - t0:.0f}s, failures {bad}", flush=True)


def load(exp):
    d = os.path.join(RAW, exp); out = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".pkl"):
            with open(os.path.join(d, f), "rb") as h: out.append(pickle.load(h))
    st = {r.get("stamp") for r in out}
    if len(st) > 1: raise SystemExit(f"{exp}: results from {len(st)} configurations {st}; rerun the stale jobs")
    return out


def boot(d, n=10000, seed=0):
    """Mean and 95% percentile bootstrap CI; the unit is the seed (paired difference or ratio)."""
    d = np.asarray(d, float)
    bs = np.random.default_rng(seed).choice(d, (n, len(d))).mean(1)
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def boot_ratio(a, b, n=10000, seed=0):
    """Pooled relative change sum(a)/sum(b) - 1 with paired seed bootstrap."""
    a, b = np.asarray(a, float), np.asarray(b, float); I = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    r = a[I].sum(1) / b[I].sum(1) - 1
    return float(a.sum() / b.sum() - 1), float(np.quantile(r, .025)), float(np.quantile(r, .975))

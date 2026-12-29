"""Trial-level context schedules and slow parameter drift. A schedule is a list of context names, one per trial.

make_schedule(kind, names, n_trials, rng, dwell=1):
  single        names[0] throughout
  abacba        A B A C B A, repeated; each entry held for `dwell` trials (needs 3 names)
  blocks        runs of exactly `dwell` trials, uniformly random successor (never itself)
  structured    runs with a fixed cyclic successor (hidden order drawn from rng); dwell drawn from {dwell, 2 dwell}
  unstructured  the SAME multiset of (context, dwell) runs as `structured` with the same rng state, in an order whose successor is
                close to uniform, so context frequencies and dwell distribution match exactly and only predictability differs
  novelty       names = dict(A, Anear, Arel, D) or the 4 names in that order; blocks A A Anear A Arel A D A, equal length (the
                last block absorbs the remainder); exact returns of A follow each probe
  growing       context k enters after k blocks: 0, 01, 012, ...; within each round the seen contexts are in random order
"""
import numpy as np


def _expand(runs, n): return [c for c, d in runs for _ in range(d)][:n]


def _shuffle_runs(runs, rng, tries=200):
    """Random order without equal neighbours, choosing among `tries` draws the one with the most uniform successor table."""
    names = sorted({c for c, _ in runs}); ix = {c: i for i, c in enumerate(names)}; best = None
    for _ in range(tries):
        left = [runs[i] for i in rng.permutation(len(runs))]; out = []
        while left:
            cnt = {c: sum(r[0] == c for r in left) for c in names}
            ok = [i for i, r in enumerate(left) if not out or r[0] != out[-1][0]]
            if not ok: break
            top = max(cnt.values())                       # a context holding more than half of what is left must go next
            need = [i for i in ok if cnt[left[i][0]] == top and 2 * top > len(left)]
            out.append(left.pop((need or ok)[0]))
        if left: continue
        M = np.zeros((len(names),) * 2)
        for a, b in zip(out[:-1], out[1:]): M[ix[a[0]], ix[b[0]]] += 1
        s = (M ** 2).sum()
        if best is None or s < best[0]: best = (s, out)
    return best[1] if best else runs


def make_schedule(kind, names, n_trials, rng, dwell=1):
    """List of n_trials context names of the given kind (module docstring)."""
    if kind == "novelty":
        A, An, Ar, D = [names[k] for k in ("A", "Anear", "Arel", "D")] if isinstance(names, dict) else names
        seq = [A, A, An, A, Ar, A, D, A]; b = max(1, n_trials // 8)
        return (_expand([(c, b) for c in seq], 8 * b) + [A] * n_trials)[:n_trials]
    names = list(names); K = len(names)
    if kind == "single": return [names[0]] * n_trials
    if kind == "abacba":
        seq = [names[i] for i in (0, 1, 0, 2, 1, 0)]
        return _expand([(c, dwell) for c in seq] * (n_trials // (6 * dwell) + 1), n_trials)
    if kind == "blocks":
        runs = [names[rng.integers(K)]]
        while len(runs) * dwell < n_trials: runs.append(rng.choice([c for c in names if c != runs[-1]]).item())
        return _expand([(c, dwell) for c in runs], n_trials)
    if kind in ("structured", "unstructured"):
        order = [names[i] for i in rng.permutation(K)]; runs, tot = [], 0
        while tot < n_trials:
            d = min(int(dwell * rng.integers(1, 3)), n_trials - tot); runs.append((order[len(runs) % K], d)); tot += d
        return _expand(runs if kind == "structured" else _shuffle_runs(runs, rng), n_trials)
    if kind == "growing":
        out, k = [], 1
        while len(out) < n_trials:
            seen = [names[i] for i in rng.permutation(min(k, K))]
            if out and len(seen) > 1 and seen[0] == out[-1]: seen = seen[1:] + seen[:1]
            out += _expand([(c, dwell) for c in seen], 10 ** 9); k += 1
        return out[:n_trials]
    raise KeyError(kind)


def drift_thetas(plant, sched, kind="ramp", rate=0.02, rng=None):
    """Per-trial theta(n) = theta_nom + s_n (theta_c - theta_nom): constant within a trial, moving between trials (all contexts share s_n).
    kind: 'none' s=1;  'ramp' s = 1 - rate n, reflected in [0.4, 1];  'walk' s = clipped random walk with sd `rate` per trial in [0.4, 1.6].
    Factorial drift x switch: combine kind with sched = 'single' (no switches) or any switching schedule."""
    n = len(sched)
    if kind == "none": s = np.ones(n)
    elif kind == "ramp":
        ph = (rate * np.arange(n)) % 1.2; s = 1.0 - np.minimum(ph, 1.2 - ph)
    else:
        s = np.ones(n)
        for i in range(1, n): s[i] = np.clip(s[i - 1] + rate * rng.standard_normal(), 0.4, 1.6)
    th0 = plant.theta_nom.copy(); out = []
    for c, si in zip(sched, s):
        th = plant.theta(c); t = th0 + si * (th - th0)
        if plant.kind == 1: t[4] = 0.0             # pendulum: the 'linearised' flag is not a physical parameter
        if plant.kind == 0: t[7] = th[7]           # the actuator threshold u0 does not drift
        out.append(t)
    return out

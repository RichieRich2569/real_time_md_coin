"""Tuning audit with ORACLE and NOMINAL controllers only (no learner). python -m gpcoin.envs.audit [plant ...] [--split dev|heldout]"""
import sys
import numpy as np
from gpcoin.envs.plants import PLANTS
from gpcoin.control.mpc import Controller


def episode(plant, theta, rule, seed, kind="step", T=160, planner_theta=None, **cfg):
    """Closed loop with common random numbers: planner, noise and reference streams depend on the seed only."""
    C = Controller(plant, rule, seed, **cfg); C.set_truth(theta if planner_theta is None else planner_theta)
    ref = plant.reference(kind, T, np.random.default_rng([seed, 7])); nr = np.random.default_rng([seed, 2])
    x = np.zeros(plant.nx); J, Us, fail, ms, Xs = 0.0, [], False, [], []
    for t in range(T):
        u, info = C.act(x, ref[t:t + plant.H + 1]); ms.append(info["plan_ms"])
        x = plant.sample(x, u, theta, nr); Us.append(u); Xs.append(x)
        if plant.failed(x): fail = True; J += 1e3; break
        J += plant.stage(x, u, ref[t + 1])[0]
    return dict(J=J / T, sat=np.mean(np.abs(Us) > 0.999 * plant.u_max), fail=fail, ms=np.median(ms), fb=C.n_fallback, X=np.array(Xs), ref=ref,
                rmse=np.sqrt(np.mean((np.array(Xs)[:, :plant.p] @ plant.P.C - ref[1:len(Xs) + 1, 0]) ** 2)))


def table(name, ctxs, seeds=(0, 1, 2), kinds=("step", "sine", "mix"), **cfg):
    p = PLANTS[name]; rows = []
    for c in ctxs:
        N, O = ([episode(p, c, r, s, k, **cfg) for s in seeds for k in kinds] for r in ("nominal", "true"))
        m = lambda E, k: np.mean([e[k] for e in E])
        rows.append((c, m(N, "J"), m(O, "J"), 1 - m(O, "J") / m(N, "J"), m(N, "rmse"), m(O, "rmse"), m(N, "sat"), m(O, "sat"), m(N, "fail"), m(O, "fail"),
                     sum(e["fb"] for e in N + O), m(O, "ms")))
        print(f"{name:11s} {c:16s} JN {rows[-1][1]:7.3f} JO {rows[-1][2]:7.3f} headroom {100*rows[-1][3]:5.1f}%  rmse {rows[-1][4]:.3f}/{rows[-1][5]:.3f}  "
              f"sat {rows[-1][6]:.2f}/{rows[-1][7]:.2f}  fail {rows[-1][8]:.2f}/{rows[-1][9]:.2f}  fb {rows[-1][10]}  oracle ms {rows[-1][11]:.1f}", flush=True)
    N, O = sum(r[1] for r in rows), sum(r[2] for r in rows)
    print(f"{name:11s} POOLED headroom {100 * (1 - O / N):.1f}%", flush=True)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]; split = "heldout" if "--heldout" in a else "dev"
    for n in [q for q in a if not q.startswith("--")] or ["msdstrong", "pend", "twomass", "cartpole", "msdamb", "msdnosep"]:
        table(n, getattr(PLANTS[n], split))

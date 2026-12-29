"""Tuning audit with ORACLE and NOMINAL controllers only (no learner). python -m gpcoin.envs.audit [plant ...] [--heldout | --novelty | --ambiguity]"""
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
    """Print and return headroom (nominal against oracle cost) for the given contexts of one plant."""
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


def ambiguity(name, seeds=5):
    """Checks on the two ambiguous contexts (oracle only): evidence at safe inputs |u| <= u0 against how much the best action differs."""
    p = PLANTS[name]; a, b = p.desc["ambiguous"]; u0 = min(p.desc["u0"], p.u_max); g = np.random.default_rng(0)
    X = np.stack([g.uniform(-1.2, 1.2, 4000), g.uniform(-2, 2, 4000)], 1)
    dy = lambda U: np.abs(p.step_true(X, U, a) - p.step_true(X, U, b))[:, 1] / p.P.ys[0] / p.noise_sd[0]
    gap = []
    for s in range(seeds):      # action each oracle takes at the states visited while tracking a sine in context a
        ref = p.reference("sine", 120, np.random.default_rng([s, 7])); Cs = [Controller(p, "true", s, pop=128, iters=5, elite=16) for _ in "ab"]
        x = np.zeros(p.nx); Cs[0].set_truth(a); Cs[1].set_truth(b)
        for n in range(120):
            u = [C.act(x, ref[n:])[0] for C in Cs]; gap.append((abs(u[0] - u[1]), abs(u[0]) <= u0)); x = p.step_true(x, u[0], a)
    gap = np.array(gap)
    J = lambda c, th, k: np.mean([episode(p, c, "true", s, k, planner_theta=th)["J"] for s in range(3)])      # cost of planning with the wrong context
    r = dict(safe=dy(g.uniform(-u0, u0, 4000)).max(), beyond=dy(np.full(4000, p.u_max)).mean(), gap=gap[:, 0].mean(), gap_safe=gap[gap[:, 1] > 0, 0].mean(), share_safe=gap[:, 1].mean(),
             regret={k: (1 - J(a, a, k) / J(a, b, k), 1 - J(b, b, k) / J(b, a, k)) for k in ("step", "sine")})
    print(f"{name}: max |dy|/sd at |u|<={u0}: {r['safe']:.2g}; mean |dy|/sd at u_max: {r['beyond']:.1f}; oracle action gap on a sine {r['gap']:.2f}, "
          f"{r['gap_safe']:.2f} on the {100*r['share_safe']:.0f}% of steps with a safe action (u_max {p.u_max}); cost saved by knowing the context ({a}, {b}): " + ", ".join(f"{k} {100*v[0]:.0f}%/{100*v[1]:.0f}%" for k, v in r["regret"].items()), flush=True)
    return r


if __name__ == "__main__":
    a = sys.argv[1:]; split = "heldout" if "--heldout" in a else "dev"
    if "--ambiguity" in a: ambiguity("msdamb"); ambiguity("msdnosep"); sys.exit()
    for n in [q for q in a if not q.startswith("--")] or ["msdstrong", "pend", "twomass", "cartpole", "msdamb", "msdnosep"]:
        ctx = [c for v in PLANTS[n].novelty.values() for c in v.values() if c not in PLANTS[n].dev + PLANTS[n].heldout] if "--novelty" in a else None
        table(n, ctx or getattr(PLANTS[n], split))

"""The experiment grid. python -m gpcoin.experiments.grid dev|heldout [EXP ...] [--workers 3] [--seeds a b c]
dev uses development contexts and seeds 0-2; heldout uses held-out contexts and seeds 100+ (frozen configs/frozen.json required)."""
import argparse, json, os
import gpcoin
from gpcoin.experiments import harness as H
from gpcoin.experiments.jobs import run_control, run_logged
from gpcoin.experiments.known import run_e1, run_e5
from gpcoin.envs.plants import PLANTS

P4 = ["msdstrong", "pend", "twomass", "cartpole"]
REFM = ["nominal", "oracle", "oracle_gate"]
FULL = REFM + ["coin", "coin_none", "coin_sticky", "coin_hard", "coin_forget", "coin_lin", "xu", "xu_fix", "fixedhmm", "threshold", "pooled",
               "reset", "window", "rls", "rlscub"]


def grid(exp, split):
    J = []; add = lambda **k: J.append(dict(split=split, **k))
    if exp == "e1":
        for p in P4: add(plant=p, method="known", ns=[16, 32, 64, 128], ctrl=[16, 64, 128])
    if exp == "e2":            # cold start, unknown repertoire, 32 trials x 2 s
        for p in P4:
            for m in FULL: add(plant=p, sched="structured", N=32, T=40, method=m)
    if exp == "e2t":           # successor structure: same frequencies and dwell, different predictability (logged data, 0.5 s trials)
        for p in ("msdstrong", "twomass"):
            for s in ("structured", "unstructured"):
                for m in ("coin", "coin_sticky", "coin_none", "fixedhmm", "xu_fix"): add(plant=p, sched=s, N=80, T=10, method=m)
    if exp == "e2tc":          # the same in closed loop
        for p in ("msdstrong", "twomass"):
            for s in ("structured", "unstructured"):
                for m in REFM + ["coin", "coin_sticky", "coin_none"]:
                    add(plant=p, sched=s, N=80, T=10, method=m, **({"rule": "expected"} if m.startswith("coin") else {}))
    if exp == "e3":            # A A A' A R A D A, 3 trials each, closed loop
        for p in P4:
            for m in REFM + ["coin", "coin_none", "xu_fix", "threshold", "pooled", "reset"]: add(plant=p, sched="novelty", N=24, T=40, method=m)
    if exp == "e3l":           # the same sequence and a single repeated context, logged data under stress
        for p in P4:
            for sch in ("novelty", "single"):
                for c, kw in dict(base={}, lowexc=dict(exc="low"), noise={}, outliers=dict(outliers=0.03)).items():
                    for m in ("coin", "threshold", "xu_fix", "pooled"):
                        add(plant=p + ("_strong_noise" if c == "noise" else ""), sched=sch, N=24, T=40, method=m, cond=c, **kw)
    if exp == "e4":            # short dwell and noise: does memory pay when relearning is slow?
        for p in ("msdstrong", "twomass", "cartpole"):
            for z in ("", "_strong_noise"):
                for T in (10, 20, 40):
                    for m in REFM + ["coin", "xu_fix", "reset", "window", "rls", "pooled"]:
                        add(plant=p + z, sched="unstructured", N=1280 // T, T=T, method=m)
    if exp == "e5":            # few-shot transfer, known contexts
        for p in P4:
            for c in (PLANTS[p].heldout if split == "heldout" else PLANTS[p].dev): add(plant=p, method="transfer", ctx=c, ns=[0, 8, 16, 32, 64, 128], ctrl=[0, 16, 64])
    if exp == "e5i":           # body-head with inferred contexts and body schedules
        for p in ("msdstrong", "twomass"):
            for m in REFM + ["coin", "coin_body:0", "coin_body:1", "coin_body:5", "coin_body:20", "oracle_gate_body:0"]:
                add(plant=p, sched="growing", N=30, T=20, method=m)
    if exp == "e6":            # drift x switches
        for p in ("msdstrong", "twomass"):
            for sch in ("single", "structured"):
                for d in ("none", "walk"):
                    for m in REFM + ["coin", "coin_drift:0.99", "coin_drift:0.95", "coin_drift:0.8", "reset", "rls"]:
                        add(plant=p, sched=sch, N=40, T=20, method=m, drift=d, rate=0.12)
    if exp == "e7":            # one belief, several decision rules; low and high ambiguity
        for p in ("msdstrong", "twomass", "msdamb", "msdnosep"):
            for m in REFM: add(plant=p, sched="unstructured", N=64, T=20, method=m)
            for r in ("map", "mean", "moment", "expected", "blend"): add(plant=p, sched="unstructured", N=64, T=20, method="coin", rule=r)
    if exp == "e8":            # repertoire growth and data budget: cost and time
        for n in (64, 128, 256): add(plant="twomass", sched="growing", N=60, T=40, method="coin", cap=n)
    return J


FN = dict(e1=run_e1, e5=run_e5, e2t=run_logged, e3l=run_logged)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("split"); a.add_argument("exps", nargs="*"); a.add_argument("--workers", type=int, default=3)
    a.add_argument("--seeds", type=int, nargs="*"); a.add_argument("--methods", nargs="*"); a.add_argument("--plants", nargs="*"); a = a.parse_args()
    if a.split == "heldout": assert os.path.exists(os.path.join(H.ROOT, "configs", "frozen.json")), "freeze first"
    for e in a.exps:
        seeds = a.seeds or ([0, 1, 2] if a.split == "dev" else list(range(100, 110)))
        jobs = [dict(j, seed=s) for s in seeds for j in grid(e, a.split) if (not a.methods or j["method"] in a.methods) and (not a.plants or j["plant"] in a.plants)]
        H.run_jobs(f"{a.split}_{e}", FN.get(e, run_control), jobs, a.workers)

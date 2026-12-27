"""Latency of GP-COIN timed alone, one process (S6): E2 held-out seeds 100-102, plus the busiest planned case (expected-cost rule, 0.5 s trials)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd, psutil
from gpcoin.experiments import harness as H
from gpcoin.experiments.jobs import run_control
rows = []; run_control(dict(split="heldout", plant="msdstrong", sched="structured", N=2, T=40, method="coin", seed=100))        # compile first
for p in ("cartpole", "twomass", "msdstrong", "pend"):
    for case, kw in dict(map_2s=dict(sched="structured", N=32, T=40), expected_half_s=dict(sched="unstructured", N=80, T=10, rule="expected")).items():
        if case == "expected_half_s" and p == "pend": continue
        o = [run_control(dict(split="heldout", plant=p, method="coin", seed=s, **kw)) for s in (100, 101, 102)]; c = np.concatenate([r["t_ctrl"] for r in o]) * 1e3; u = np.concatenate([r["t_obs"] for r in o]) * 1e3; t = c + u
        rows.append(dict(plant=p, case=case, steps=len(t), p50=np.median(t), p95=np.quantile(t, .95), p99=np.quantile(t, .99), max=t.max(), late=np.mean(t > 50), ctrl_p95=np.quantile(c, .95), learn_p95=np.quantile(u, .95), rss_mb=psutil.Process().memory_info().rss / 2**20))
d = pd.DataFrame(rows); d.to_csv(os.path.join(H.ROOT, "results", "metrics", "runtime_alone.csv"), index=False); print(d.round(2).to_string())

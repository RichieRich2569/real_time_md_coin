"""POST HOC (not preregistered): where does GP-COIN lose to the bank with true labels? E2, return trials, split by whether the most probable
memory before any data of the trial was born under the true mechanism."""
import os
import numpy as np, pandas as pd
from gpcoin.experiments import harness as H
from gpcoin.experiments.figures import runs
rows = []
for p in ("cartpole", "twomass", "msdstrong", "pend"):
    R = {m: runs("e2", p, m) for m in ("coin", "oracle_gate", "reset")}
    for a, b, c in zip(*R.values()):
        assert a["job"]["seed"] == b["job"]["seed"] == c["job"]["seed"]; s = a["job"]["seed"]; a, b, c = a["out"], b["out"], c["out"]; B = {(n, t): x for n, t, x in a["beliefs"]}
        for n in range(1, len(a["names"])):
            if a["names"][n] not in a["names"][:n]: continue
            g = B[(n, 0)][0][1]; rows.append(dict(plant=p, seed=s, trial=n, right=g != "new" and a["names"][int(g[1:])] == a["names"][n], vs_gate=a["trial_cost"][n] - b["trial_cost"][n], vs_reset=a["trial_cost"][n] - c["trial_cost"][n]))
d = pd.DataFrame(rows); t = d.groupby(["plant", "right"]).agg(trials=("trial", "size"), vs_gate=("vs_gate", "mean"), vs_reset=("vs_reset", "mean"), sum_gate=("vs_gate", "sum")).reset_index()
t["share_of_excess"] = t.sum_gate / t.groupby("plant").sum_gate.transform("sum"); t.to_csv(os.path.join(H.ROOT, "results", "metrics", "heldout_posthoc_start.csv"), index=False); print(t.round(2).to_string())

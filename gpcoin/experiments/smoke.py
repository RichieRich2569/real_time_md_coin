"""Quick smoke run of the closed loop on development contexts: python -m gpcoin.experiments.smoke PLANT N METHOD..."""
import sys, time
import numpy as np
from gpcoin.experiments.jobs import run_control
from gpcoin.inference.metrics import summary
pl, N = sys.argv[1], int(sys.argv[2])
for m in sys.argv[3:]:
    t = time.time(); r = run_control(dict(plant=pl, split="dev", sched="structured", N=N, seed=0, method=m))
    s = summary(r["diags"][-1]["map_path"], r["names"]) if r["diags"] else {}
    print(f"{pl} {m:12s} J={r['J']:8.1f} last half={r['cost'][len(r['cost']) // 2:].sum():7.1f} nll={-np.nanmean(r['logpred']):6.2f} K={s.get('n_memories')} acc={s.get('accuracy', 0):.2f} "
          f"fail={r['failed_at']} ctrl p50={1e3 * np.median(r['t_ctrl']):.1f} obs mean={1e3 * np.mean(r['t_obs']):.1f} ms wall={time.time() - t:.0f}s", flush=True)

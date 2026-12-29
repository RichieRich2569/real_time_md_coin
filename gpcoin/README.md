# gpcoin: COIN with Gaussian-process memories

**Using the library:** read [`docs/gpcoin.md`](../docs/gpcoin.md) (repository root) and `examples/gpcoin_quickstart.py`. The wheel contains
`api.py`, `inference/`, `models/`, `control/` and `envs/`.

**The December 2026 study** (rest of this page) used the code at commit 1f2e59f, before learned retention and cues were added. Check out that
commit to reproduce its numbers: any source change alters the run stamp.

A workspace of the RealTimeCOIN repository (git worktree `workspaces/gp-coin`, branch `gp-coin`). Start with `HANDBACK.md`.

- `inference/` sticky HDP context inference over weighted histories, exact reference, simpler gates
- `models/` GP and state-space memories (`coin_memory.py`: learned retention, drift, bias), kernels, body/head and latent GPs, drift, compression
- `envs/`, `control/` plants (`envs/FROZEN.md`), oracle checks, sampling-based predictive control
- `experiments/` job grid, harness, analysis, verdicts, figures, slides
- `configs/` frozen settings and priors; `results/metrics`, `results/figures`; `docs/` literature and critic reports

## Reproduce
From the workspace root, Python 3 with `gpcoin/requirements.lock.txt` installed in `gpcoin/.venv`:
```
PY=gpcoin/.venv/Scripts/python.exe
$PY -m pytest -q gpcoin/tests                                            # full suite, a few minutes (RealTimeCOIN comparisons are the slow part)
$PY -m gpcoin.experiments.grid heldout e2 --seeds 100 --methods nominal oracle reset coin --workers 2      # quick check
$PY -m gpcoin.experiments.grid heldout e2 e3 e1 e5 e4 --workers 3        # primary runs, 10 seeds
$PY -m gpcoin.experiments.grid heldout e2t e5i e6 e2tc e3l e8 e7 --seeds 100 101 102 103 104 105 --workers 3
$PY -m gpcoin.experiments.analyse heldout e2                             # tables
$PY -m gpcoin.experiments.verdicts heldout                               # preregistered verdicts
$PY -m gpcoin.experiments.runtime                                        # latency, run it alone
$PY -m gpcoin.experiments.posthoc_start
$PY -m gpcoin.experiments.figures                                        # fig3 to fig7
$PY -m gpcoin.experiments.make_slides TEMPLATE.pptx OUT.pptx
```
The full held-out grid took 68 minutes with 3 low-priority workers. Raw runs (`results/raw`) are kept on disk, not in git.
A changed source file, prior or setting changes the run stamp, and held-out analysis then refuses to mix results.

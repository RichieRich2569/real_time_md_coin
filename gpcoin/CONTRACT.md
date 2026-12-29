# Interface contract (v1, main agent). Change only through the main agent.

Python: `gpcoin/.venv/Scripts/python.exe`, run from the workspace root `F:/Projects/real_time_md_coin/workspaces/gp-coin`
(package import `from gpcoin.models import ...`). numpy/scipy/numba only in library code; no torch. Style: short plain functions,
a header docstring naming equations/source papers, few helpers, no input-validation boilerplate.

LOW POWER: other experiments are running on the same machine. BLAS threads = 1 (`gpcoin.experiments` and the tests set the env vars; the library itself does not), numba
single-threaded (no parallel=True), at most 2 processes per agent, below-normal priority. No GPU. A test or check should
take about a minute or less; split long suites by file and run them side by side (2 at a time) rather than dropping any.

## Time
Trial n has T control steps (default T=40, dt=0.05). Context and function are FIXED within a trial; trial boundaries are observable to
every method (also to memoryless baselines); context identity never is. Physical state is NOT reset between trials.
Order inside a step: belief (pre-action) -> action -> physical transition -> y -> observe(xi,y) once. end_trial() adds no evidence.

## Plant (envs/plants.py) — arrays are batched on the first axis
    PLANTS[name] -> plant with: name, nx, nu (=1), d (dim of xi), p (number of residual outputs), dt, u_max, H (planner horizon),
      noise  (p,) process-noise VARIANCE in normalised residual units (known, given to all methods)
      contexts: dict[str, theta]  with splits  plant.dev / plant.heldout : list[str]
    step_true(X, U, theta) -> Xn (noise free, RK4 substeps)      sample(x, u, theta, rng) -> xn (adds process noise on velocities)
    step_nom(X, U) -> Xn        step_model(X, U, Y) -> Xn  (nominal + normalised residual Y (m,p))
    xi(X, U) -> (m,d) fixed data-independent normalisation       residual(X, U, Xn) -> (m,p) normalised
    stage(X, U, r, ru?) -> (m,)     reference(kind, T_total, rng) -> array indexed by global step
    limits: plant.failed(x) -> bool
    envs/schedules.py: make_schedule(kind, names, n_trials, rng) -> list[str]; exposes kinds documented there

## Memory (models/) — one belief over ONE function g: R^d -> R^p; outputs share the input kernel and are conditionally independent
    mem.predict(Xs, var=True) -> mu (m,p), var (m,p)   LATENT variance, noise NOT included
    mem.logpdf(xi, y) -> float      log N(y; mu, var + noise), pre-update, no change of state
    mem.update(xi, y) -> float      returns the same pre-update logpdf, then conditions in place on the point (exactly once)
    mem.clone(), mem.propagate(dn)  (function evolution over dn elapsed trials; identity when a=1), mem.compress(cap), mem.n, mem.state_dict()
    mem.fast() -> tuple of plain arrays for a numba mean-prediction kernel (see control/)
    Prior mean 0 = nominal model.
    COINMemory (coin_memory.py) implements this for g_n = a g_{n-1} + d + eta with unknown a; propagate(dn) applies the retention.

## Repertoire (models/repertoire.py) — the set of memories one contextual history owns (immutable; copy-on-write)
    rep.K; rep.candidate(j, trial) -> fresh mem clone for context j (j == rep.K means NEW, from the prior), propagated to `trial`
    rep.commit(j, mem, trial) -> new Repertoire;   rep.key(j) -> hashable identity (equal keys => identical memory, used to de-duplicate)
    IndependentRepertoire(prior_factory, cap): key = tuple of trial ids assigned to j
    JointRepertoire(...): BODY-HEAD / multi-task; one joint GP, key = (canonical partition of all trials, j)

## Learner (inference/, baselines too) — the ONLY thing the harness and controllers see
    L.begin_trial(true_ctx=None)     true_ctx is passed only when L.privileged is True; GPCOIN also takes cue=<any hashable>
    L.belief() -> list[(weight, mem, tag)] sorted by weight, weights sum to 1, novel hypothesis included (tag 'new')
    L.observe(xi, y)                 xi (d,), y (p,)
    L.end_trial()
    L.diag() -> dict  (K posterior, map label, novel mass, ess, transition matrix, log evidence of the trial, cap hits, timings)

## Controller (control/)
    C = Controller(plant, rule, rng_seed);  C.act(x, refs, belief) -> u (float), info(dict: plan_ms, n_memories_used, fallback)
    rules: 'map', 'mean', 'moment', 'expected' (scenario expected cost), 'blend' ; C.reset(). dynamics oracle: rule 'true' with set_truth(theta).

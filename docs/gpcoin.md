# GP-COIN guide

`gpcoin` is COIN with functions as memories. The original COIN gives every context one number (or vector) that decays and drifts from
trial to trial. GP-COIN gives every context a function g(xi) of an input xi, for example state and action, with a Gaussian-process
prior. The function itself decays and drifts from trial to trial, with a retention and a drift that are learned per context.

## Install

```
pip install "realtimecoin[gp]"        # from a checkout: pip install -e ".[gp,test]"
```

`numba` compiles on first use, so the first trial of a fresh install takes some seconds. The matrices are small: set
`OMP_NUM_THREADS=1` before importing NumPy if several models run at once.

## The model

For trial n, sample t, context j:

    c_n | c_{n-1}       ~ sticky HDP                                      which context is active
    q_n | c_n = j       ~ Phi_j,  Phi_j ~ DP(alpha_cue, beta_cue)         optional cue
    g_{n,j}(xi)         = a_j g_{n-1,j}(xi) + d_j(xi) + eta_{n,j}(xi)     every context evolves on every trial
    y_{n,t}             = g_{n,c_n}(xi_{n,t}) + b_j + w_{n,t}             only the active one is observed

d_j, eta_{n,j} are Gaussian processes, b_j is a constant bias, w is Gaussian noise with a known variance. Started from its stationary
distribution, each function is itself a GP with covariance

    k_m(xi, xi') + a^|n-n'| k_s(xi, xi') + var(b),     k_m = k_d / (1-a)^2,   k_s = k_q / (1-a^2)

so drift, process noise and bias are integrated out exactly. The retention a is the only parameter that is not Gaussian; it is summed out
on a grid (`Retention`). Contexts, transitions and cues are inferred over a weighted set of distinct context histories, with all their
parameters integrated out. The approximations are therefore: the number of histories, the retention grid, and the samples kept per memory.

## Use

```python
import gpcoin
model = gpcoin.make_gpcoin(input_dim=3, noise=[0.01, 0.02])      # two outputs

model.begin_trial(cue="red")            # cue optional
mean, var = model.predict(Xs)           # (m, 2) each, averaged over contexts, noise not included
for xi, y in samples: model.observe(xi, y)
model.end_trial()

model.learn_trial([], [])               # a trial without data: only time passes
```

| Question | Call |
| --- | --- |
| Which context is active? | `model.responsibilities()`: `{'b0': .., 'new': ..}`, `b0` = born on trial 0 |
| Every memory with its weight | `model.belief()` |
| What has context j learned? | `model.memories[j].predict(Xs)` |
| How fast does it forget? | `model.memories[j].retention()` |
| What does it decay to? | `model.memories[j].long_run_mean(Xs)`; the drift itself: `.drift(Xs)` |
| How probable was this trial? | return value of `model.learn_trial(X, Y)` (log evidence) |
| Approximation and speed report | `model.diag()` |

Save and restore a model between trials with `pickle`. A short script is in `examples/gpcoin_quickstart.py`. The notebook
`examples/gpcoin_examples.ipynb` covers every feature and the common paradigms (install with `.[gp,examples]`).

## Settings that matter

- **`kernel`, `long_run`, `noise`.** Scale inputs and outputs to order 1, then set these from data. `gpcoin.fit_prior(datasets, "add",
  noise)` fits a kernel by maximum likelihood on data sets that each come from one context. The defaults are only a starting point.
- **`retention`.** `Retention.timescales(shortest, longest, n)` (default 2 to 500 trials, 8 values), `Retention.fixed(a)`,
  `Retention.truncated_normal(mean, precision, n)` (COIN's prior), or your own values and weights. Cost grows in proportion to n.
- **`stationary=True`.** Functions that never change. Cheapest, and right if contexts are fixed.
- **`gamma, alpha, kappa`.** Tendency to create contexts, concentration of transitions, extra weight on staying in the same context.
- **`alpha_cue`.** COIN's default of 25 learns cues slowly. Use about 0.5 when each context has one reliable cue.
- **`form` of `StateSpacePrior`.** "stationary" (default) fixes the prior variance of the function whatever a is. "coin" fixes the variances
  of d and eta as COIN does; then the long-run variance grows as 1/(1-a)^2, so the prior on a must stay well below 1.

What cannot be learned from data: the bias b and a constant part of the long-run mean have the same effect on y, so only their sum is
identified. The retention becomes informative only when a context is revisited after gaps of different length.

## Relation to RealTimeCOIN

`gpcoin.coin_equivalent()` takes RealTimeCOIN's parameter names and defaults, and uses a constant kernel, so each memory is one number.

- Retention and drift known: motor output equals RealTimeCOIN's up to its particle noise (savings, spontaneous recovery and cued
  schedules).
- Retention and drift learned: the curves have the same shape (correlation above 0.98) but differ by about 0.01 to 0.02 for a perturbation of
  0.3. More particles do not remove the difference. With a single context, where the exact answer is a Kalman filter, `gpcoin` matches
  it to 1e-9 and RealTimeCOIN does not, so the difference is an approximation in RealTimeCOIN's parameter sampling.
- RealTimeCOIN starts in context 0, counts a first transition 0 to 0, and floors the table count of that context at one. `coin_equivalent`
  reproduces this (`realtimecoin_start=True`); `make_gpcoin` follows the generative model above.
- One difference from the multi-dimensional RealTimeCOIN: `gpcoin` has one retention per context, shared by all outputs, not a matrix.

## Limits

- Every trial has one context. Changes within a trial are not modelled.
- Learned retention works with independent memories. The shared body/head repertoire and the latent GP keep a fixed retention or none.
- `capacity` samples are kept per memory (default 256). Older or redundant samples are dropped, never averaged.
- With n_c contexts the context prior is truncated at `max_contexts`; `diag()["cap_hits"]` counts how often that mattered.

## Tests

`pytest gpcoin/tests` checks the memories against dense GP algebra, the Kalman filter and the simulated recursion; the inference against
enumeration of every context path (with learned retention, cues and empty trials); the scalar case against RealTimeCOIN; and behaviour:
savings, spontaneous recovery, after-effects, decay without feedback, cue recall, and recovery of the true retention.

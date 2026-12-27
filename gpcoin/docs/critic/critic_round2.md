# Critic G, round 2: fixes and preregistration

Read on 2026-12-27, about 11:05-11:15Z, before any held-out run (no `heldout_*` folder exists). Scripts: `logs/critic/r2_a.py`, `r2_b.py`, `r2_c.py`.
Most development results exist for seed 0 only (E2 was adding seeds while I read it), so the cost numbers below are indications, not estimates.

**Verdict: do not start yet.** The learners need no change. Four blockers: three in the plan or analysis, one in baseline tuning.

## Status of round 1
| | Status | Evidence |
|---|---|---|
| B1 linear/RLS baselines | fixed; one new tuning gap (blocker 4) | misfit noise fitted; `reset_lin`, `reset_cub` added; `coin_lin` now ties coin on cartpole (362.5 / 362.5) and twomass (510 / 517), on the E2 seeds finished when I read it (seed 0, partly 1) |
| B2 E5 body baseline | fixed | `known.py` uses `P["add"]`; `coin_h8` added as the matched control |
| B3 failures | partly fixed (blocker 3) | penalty works when only the learner diverges; no run has diverged so far |
| B4 provenance | fixed | every current dev folder has the single stamp 7346dc51b256, equal to the code now; `dev_tune` has the older stamp, as expected; held-out refuses to mix |
| B5 analyses | tables fixed, verdicts missing (blocker 2) | E1/E5/E2tc/E8 paths are handled in code; no code yields the preregistered verdicts |

## BLOCKERS
**1. The two-mass short-trial exclusion is not supported by the data and hides results against coin.** DECISIONS (11:05Z) says the oracle is as bad as or worse than nominal
with 0.5 s trials and excludes these cells from every control verdict. On seed 0 that holds in E2tc structured only (headroom -171 %). Elsewhere headroom passes the 5 % rule and coin loses:

| cell, T = 10 | headroom | coin / nominal | reset / nominal | oracle gate / nominal |
|---|---|---|---|---|
| E4 | 8.9 % | 1.52 | 0.99 | 1.10 |
| E4 strong noise | 13.5 % | 1.80 | 1.09 | 1.53 |
| E7 (map) | 13.3 % | 2.24 | - | 0.99 |
| E2tc unstructured (expected) | 13.3 % | 1.22 | - | 0.99 |

Fix: delete the blanket exclusion; apply only the preregistered rule (held-out headroom >= 5 %, per cell), and report all cells. State this known weakness of coin in the report.

**2. The verdicts are not computable as written.** No script does Holm, margins, equivalence, the P4 difference of differences, or S1/S2 per seed. Write and commit it before the first held-out run, and fix these definitions:
- *Interval.* Percentile bootstrap is too narrow: simulated coverage of the nominal 95 % interval is 86 % at n = 6 and 90 % at n = 10 (normal data); a t interval gives 94-96 %. Use a paired t interval on per-seed log ratios (or a studentised bootstrap), with matching p values for Holm.
- *P4* must name its column. `trans` (probability of the true context before any data) is the right one; `nll_start` (first 5 steps) is another quantity. `trans` has a 1e-6 floor; also report ARI.
- *P5* uses `J_ret`: say it is the first trial of each return block (3 of 24 trials), and take headroom and margin from `J_ret` too. Two-mass has none there (seed 0: oracle 34.0, nominal 33.7), although total cost has 23-27 %.
- *P5 question.* E3 has no `coin_hard`, so P5 cannot test "uncertain inference vs simple gates". Add it to E3 or reword the question. In E2, coin_hard ties coin.
- *P2.* On msdstrong and twomass the best comparator is currently reset GP, so P2 repeats P1. Restrict P2 to non-GP learners, or state the overlap. Choose only after all three development seeds are in.

**3. Failure handling has three holes** (`analyse.py:table`; synthetic checks).
- If nominal and a learner both diverge, the learner gets `J_ret` = `J_half` = 0, the best possible score.
- E1/E5 return before the penalty: with 2 of 3 runs diverged the mean cost is that of the survivor. S1 and S2 use these.
- A method missing for every seed is accepted, and E1/E5 have no completeness check. Compare with the list from `grid()`.

**4. The surprise threshold sits at the edge of its tuning grid on all four plants** (-3, the highest value tried), and it is a P5 comparator.
A well-fitted memory scores about +1 to +2.5 nats per step, so -3 is lax. Two development seeds:

| E2 | cost at -3 | cost at 0 | ARI at -3 | ARI at 0 |
|---|---|---|---|---|
| msdstrong | 419.8, 399.6 | 414.0, 397.6 | .53, .73 | 1.0, 1.0 |
| pend | 328.1, 349.2 | 328.6, 348.0 | .76, .90 | 1.0, 1.0 |
| twomass | 513.8, 518.2 | 541.9, 521.7 | 1.0, .97 | 1.0, .97 |
| cartpole | 375.3, 362.7 | the same | 1.0, 1.0 | 1.0, 1.0 |

Fix: extend the grid to -1, 0, 1 and choose by the same rule. Cost effects are small, so P5 may not change, but the comparator's context recovery is understated now.

## NOTES
- **Held-out exposure in development.** `dev_e8` uses `all=1`, which includes the held-out and held-out novelty contexts, and learner costs there have been seen. `frozen.json` (10:34Z) predates these files (10:54Z on), so I see no tuning from it. Disclose it, label E8 exploratory, and run no more dev E8. I found no other leak.
- **Other tuned values at a grid edge:** RLS 0.8 (pend, twomass), window 20 (msdstrong, pend) and 160 (cartpole). They are not near the best comparator, but do not claim superiority over "tuned RLS/window" without extending the grid or saying so.
- **S1** may well fail: with fair noise, coin_lin ties coin on three plants (E2 seeds finished so far).
- **S2:** E5 has cost at 0, 16 and 64 samples only, so cost at 8 is not available.
- **S4:** msdamb headroom is 3.4 %, so the ambiguity plant will probably not count. `expected` also spends one full planning budget per memory; disclose it.
- **S6:** latency was measured with 3 workers on a shared PC. Time it alone for the claim.
- **Sensitivity:** prior amplitude x4 gives a better two-mass count; keeping the default is right, since that was seen on development data only.
- **Commit** before running: all results so far say `95cac2a+dirty`.
- P1 needs three clear wins and pend is about 0 %, so it can easily fail. That is a fair test; do not relax it.

## Not checked
The latent GP, the Xu-paper parameter values, and development seeds 1-2 (still running).

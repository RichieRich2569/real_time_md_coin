# Held-out analysis plan (written before any held-out run)
Held-out mechanisms, seeds 100-109 (10) for E1, E2, E3, E4, E5; seeds 100-105 (6) for E2t, E2tc, E3l, E5i, E6, E7, E8. Unit = seed. Interval = paired t on per-seed log cost ratios, 95 % (the percentile bootstrap covers only 86-90 % at these seed counts). All verdicts are computed by `experiments/verdicts.py`, committed before the first held-out run.
Plants for control: msdstrong, pend, twomass, cartpole. A cell (plant x condition) counts for a control claim only if its own held-out oracle headroom is >= 5 %; every cell is reported, including those where GP-COIN is worse than nominal. Failure penalty as in `analyse.py`.
Margin per plant: min(5 %, 0.2 x headroom) of the comparator's cost. "Better" = Holm-adjusted p < .05 across the plants of the contrast AND mean change beyond the margin. "Equivalent" = whole CI inside +-margin. Otherwise inconclusive. A claim is NOT SUPPORTED when its rule can no longer be met (too many plants equivalent, worse or invalid), and INCONCLUSIVE in between.

| # | Question | Contrast | Supported if |
|---|---|---|---|
| P1 | Useful memory | E2 cost, coin vs reset GP | better on >= 3 of 4 plants, worse on none |
| P2 | Useful memory vs strong simple learner | E2 cost, coin vs the non-GP, non-contextual learner with the lowest development cost (reset linear on cartpole, msdstrong, twomass; reset cubic on pend). P1 covers the GP version | better on >= 3 of 4 |
| P3 | Nonparametric discovery | E2 cost, coin vs oracle gate | equivalent on >= 3 of 4 AND mean ARI >= .8 on >= 3 of 4 |
| P4 | HDP transition structure | E2t log probability of the true context before any data of the trial (`trans`), hdp minus sticky, structured minus unstructured | CI > 0 on both plants |
| P5 | Weighted histories vs simpler gates | E3 `J_ret` (first trial of each return block, 3 of 24 trials; headroom also from `J_ret`), coin vs threshold, vs Xu-style with fixed novelty and vs hard single-path assignment | better than all three on >= 2 of 4 |
| S1 | GP generality | E2 cost, coin vs coin_lin; E1 RMSE at 128 samples, add vs lin | better on >= 2 of 4 |
| S2 | Body/head sharing | E5 trial cost and RMSE at 8-16 samples, bh vs ind (cost and RMSE judged separately, S2 is the cost) | better on >= 2 of 4 |
| S3 | Drift | E6 single drifting context, coin_drift:0.95 vs coin (one drift rate is primary, others shown) | better on both plants |
| S4 | Decision rule | E7, expected vs map | better on >= 2 valid plants |
| S5 | Short dwell | E4, T=10 and 40, coin vs reset and vs reset_lin | descriptive |
| S6 | Runtime | per-step control + update p95 <= 50 ms (the control period) | all plants in E2 |

E8 is exploratory: one development run of it used all contexts, including held-out ones, after the settings were frozen. `expected` in S4 spends one planning budget per memory. S6 is timed alone on the PC. E3l (noise, outliers), E8 (repertoire) and E2tc are descriptive. Oracle prediction scores are not reported (the oracle does not predict through a learned model). FixedHMM knows K; oracle gate is given labels.

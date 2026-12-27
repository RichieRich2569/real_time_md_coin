# Held-out analysis plan (written before any held-out run)
Held-out mechanisms, seeds 100-109 (10) for E1, E2, E3, E4, E5; seeds 100-105 (6) for E2t, E2tc, E3l, E5i, E6, E7, E8. Unit = seed. Ratios are of summed cost, paired bootstrap over seeds, 95 % CI.
Plants for control: msdstrong, pend, twomass, cartpole. A plant counts for a control claim only if held-out oracle headroom >= 5 %. Failure penalty as in `analyse.py`.
Margin per plant: min(5 %, 0.2 x headroom) of the comparator's cost. "Better" = CI below 0 after Holm across plants (bootstrap p) AND mean change beyond the margin. "Equivalent" = whole CI inside +-margin. Otherwise inconclusive.

| # | Question | Contrast | Supported if |
|---|---|---|---|
| P1 | Useful memory | E2 cost, coin vs reset GP | better on >= 3 of 4 plants, worse on none |
| P2 | Useful memory vs strong simple learner | E2 cost, coin vs the non-contextual learner with the lowest development cost on that plant (listed below) | better on >= 3 of 4 |
| P3 | Nonparametric discovery | E2 cost, coin vs oracle gate | equivalent on >= 3 of 4 AND mean ARI >= .8 on >= 3 of 4 |
| P4 | HDP transition structure | E2t trial-start log score, hdp minus sticky, structured minus unstructured | CI > 0 on both plants |
| P5 | Sequential uncertain inference vs simple gates | E3 return-to-A cost, coin vs threshold and vs Xu-style with fixed novelty | better than both on >= 2 of 4 |
| S1 | GP generality | E2 cost, coin vs coin_lin; E1 RMSE at 128 samples, add vs lin | better on >= 2 of 4 |
| S2 | Body/head sharing | E5 trial cost and RMSE at 8-16 samples, bh vs ind | better on >= 2 of 4 |
| S3 | Drift | E6 single + walk, coin_drift:0.95 vs coin (one drift rate is primary, others shown) | better on both plants |
| S4 | Decision rule | E7, expected vs map | better on >= 2 valid plants |
| S5 | Short dwell | E4, T=10 and 40, coin vs reset and vs reset_lin | descriptive |
| S6 | Runtime | per-step control + update p95 <= 50 ms (the control period) | all plants in E2 |

E3l (noise, outliers), E8 (repertoire) and E2tc are descriptive. Oracle prediction scores are not reported (the oracle does not predict through a learned model). FixedHMM knows K; oracle gate is given labels.

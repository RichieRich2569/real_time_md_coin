# GP–COIN: methods, experiments and results

27 December 2026. Simulation only. The one-page verdict is in `HANDBACK.md`; the analysis plan was committed before the final runs (`PREREGISTRATION.md`, commit 5db3d3d).

## 1. Question
Can COIN-style contextual inference organise the learning of general dynamics functions, and which of its parts help control?

## 2. Model
- **Context inference.** Sticky hierarchical Dirichlet process over contexts, with global weights and transition rows integrated out (gamma 1, alpha 2, kappa 1; not tuned). 16 weighted histories of context assignments, each scoring the familiar memories and one new memory on every sample *before* it is learned. Histories are thinned with the unbiased scheme of Fearnhead and Clifford (2003), checked here through a secondary source and by simulation.
- **Memories.** One GP per context and output for the residual over a nominal model. Kernel: linear plus RBF, with priors fitted on development mechanisms. Up to 256 stored points, then compression. Variants: linear, RBF, body/head (shared plus private covariance), shared latent GP, drift between trials.
- **Control.** Sampling-based predictive control (64 candidates, 3 iterations, horizon 15–20 steps of 0.05 s) using the most probable memory. Alternatives: mean dynamics, moment-matched, expected cost, blended actions.
- **Not implemented:** cues, learned retention/drift/bias, responsibility-weighted updates, switches within a trial.

## 3. Experiments
Plants: cart-pole (hanging), two coupled masses, strong nonlinear spring, near-linear pendulum, and an ambiguous spring. Five held-out mechanisms per plant plus a held-out novelty set. Development used seeds 0–2 and other mechanisms. Final runs used seeds 100–109 (100–105 for E2t, E2tc, E3l, E5i, E6, E7, E8). Unit of analysis: seed. Intervals: 95 % paired t on log cost ratios. Verdict margin: the smaller of 5 % and a fifth of the oracle headroom. Holm correction across plants.

Every baseline had its own tuning on development data. "Reset" methods are told when the mechanism switches. The fixed HMM is told the number of contexts. The oracle gate gets true labels. All methods are told trial boundaries and noise.

**Integrity.** 4,608 final jobs, none crashed or missing, one code stamp. 13 closed-loop runs diverged: cubic RLS on cart-pole 5; and with 0.5 s trials: cart-pole pooled 1, cart-pole strong noise nominal 1 and reset 1, two masses reset 1 and RLS 1, two masses strong noise pooled 1, RLS 1 and GP–COIN 1. GP–COIN also left the state limits without diverging in 9 other two-mass runs with 0.5 or 1 s trials. A diverged run costs at least three times the nominal run. One development run of E8 had used held-out mechanisms after the settings were frozen, so E8 is exploratory.

## 4. Preregistered results
Change of the first method against the second; negative cost or error is better. P4 is a gain in log probability, positive is better.

| Contrast | Plant | Change [95 %] | Verdict |
|---|---|---|---|
| P1 memory vs reset GP | msdstrong | +3.2 [-3.3, +10.1] % | inconclusive |
| P1 memory vs reset GP | pend | -0.4 [-0.8, -0.0] % | equivalent |
| P1 memory vs reset GP | twomass | -24.9 [-37.9, -9.1] % | better |
| P1 memory vs reset GP | cartpole | -6.6 [-8.6, -4.5] % | better |
| P2 vs best simple learner | msdstrong | -1.3 [-6.7, +4.3] % | inconclusive |
| P2 vs best simple learner | pend | -1.0 [-1.4, -0.6] % | equivalent |
| P2 vs best simple learner | twomass | -30.2 [-53.0, +3.7] % | inconclusive |
| P2 vs best simple learner | cartpole | -4.7 [-6.0, -3.4] % | inconclusive |
| P3 vs oracle gate | msdstrong | +5.4 [-0.3, +11.4] % | inconclusive |
| P3 vs oracle gate | pend | +0.3 [+0.1, +0.6] % | equivalent |
| P3 vs oracle gate | twomass | +10.8 [+5.4, +16.4] % | worse |
| P3 vs oracle gate | cartpole | +1.8 [+0.3, +3.2] % | equivalent |
| P4 hdp - sticky, structured - unstructured | msdstrong | +0.99 [+0.76, +1.22] nats | better |
| P4 hdp - sticky, structured - unstructured | twomass | +0.86 [+0.60, +1.12] nats | better |
| P4 hdp - none, structured - unstructured | msdstrong | +0.97 [+0.73, +1.21] nats | better |
| P4 hdp - none, structured - unstructured | twomass | +0.82 [+0.48, +1.16] nats | better |
| P5 return to A vs threshold | msdstrong | -0.0 [-0.7, +0.6] % | equivalent |
| P5 return to A vs threshold | pend | -0.1 [-0.7, +0.5] % | equivalent |
| P5 return to A vs threshold | twomass | -2.1 [-6.4, +2.3] % | inconclusive |
| P5 return to A vs threshold | cartpole | -1.4 [-3.2, +0.5] % | equivalent |
| P5 return to A vs xu_fix | msdstrong | -0.2 [-0.8, +0.5] % | equivalent |
| P5 return to A vs xu_fix | pend | -0.1 [-0.5, +0.3] % | equivalent |
| P5 return to A vs xu_fix | twomass | -1.2 [-3.2, +1.0] % | equivalent |
| P5 return to A vs xu_fix | cartpole | -0.5 [-1.4, +0.4] % | equivalent |
| P5 return to A vs coin_hard | msdstrong | +0.4 [-0.3, +1.1] % | equivalent |
| P5 return to A vs coin_hard | pend | +0.1 [-0.1, +0.3] % | equivalent |
| P5 return to A vs coin_hard | twomass | +0.8 [-2.6, +4.3] % | equivalent |
| P5 return to A vs coin_hard | cartpole | -0.1 [-0.5, +0.2] % | equivalent |
| S1 kernel: add vs lin memories | msdstrong | -5.2 [-8.2, -2.1] % | better |
| S1 kernel: add vs lin memories | pend | -0.2 [-0.5, +0.1] % | equivalent |
| S1 kernel: add vs lin memories | twomass | -15.3 [-33.6, +8.0] % | inconclusive |
| S1 kernel: add vs lin memories | cartpole | +1.0 [-0.2, +2.2] % | equivalent |
| S1b RMSE at 128 samples, add vs lin | msdstrong | -41.2 [-46.4, -35.5] % | better |
| S1b RMSE at 128 samples, add vs lin | pend | -13.3 [-16.6, -9.9] % | better |
| S1b RMSE at 128 samples, add vs lin | twomass | -13.0 [-19.4, -6.2] % | better |
| S1b RMSE at 128 samples, add vs lin | cartpole | -14.0 [-20.6, -6.9] % | better |
| S2 transfer: body-head vs independent, cost at 8-16 samples | msdstrong | -0.1 [-0.4, +0.3] % | equivalent |
| S2 transfer: body-head vs independent, cost at 8-16 samples | pend | +0.4 [-0.1, +0.9] % | equivalent |
| S2 transfer: body-head vs independent, cost at 8-16 samples | twomass | -28.6 [-50.1, +2.3] % | inconclusive |
| S2 transfer: body-head vs independent, cost at 8-16 samples | cartpole | -0.3 [-5.1, +4.8] % | inconclusive |
| S2b transfer: RMSE at 8-16 samples | msdstrong | -1.5 [-2.3, -0.6] % | inconclusive |
| S2b transfer: RMSE at 8-16 samples | pend | +30.7 [+9.4, +56.3] % | worse |
| S2b transfer: RMSE at 8-16 samples | twomass | +2.0 [-6.4, +11.0] % | inconclusive |
| S2b transfer: RMSE at 8-16 samples | cartpole | -3.4 [-6.9, +0.2] % | inconclusive |
| S3 drift model vs none, single drifting context | msdstrong | -1.0 [-3.2, +1.2] % | equivalent |
| S3 drift model vs none, single drifting context | twomass | +1.8 [-5.7, +9.8] % | inconclusive |
| S4 expected cost vs MAP | msdstrong | -3.4 [-7.9, +1.2] % | inconclusive |
| S4 expected cost vs MAP | twomass | +24.8 [-38.1, +151.4] % | not valid (headroom < 5 %) |
| S4 expected cost vs MAP | cartpole | -0.9 [-5.6, +4.0] % | inconclusive |
| S4 expected cost vs MAP | msdamb | -0.1 [-3.9, +3.9] % | not valid (headroom < 5 %) |

Rules: P1, P2, P3 INCONCLUSIVE. P4 SUPPORTED. P5 NOT SUPPORTED (equivalent to the hard single-path rule on all four plants). S1 INCONCLUSIVE for control, SUPPORTED for prediction error. S2 INCONCLUSIVE. S3 NOT SUPPORTED. S4 INCONCLUSIVE. S6 SUPPORTED.

"Not valid" means that even true dynamics gave less than 5 % improvement, so the cell cannot show a benefit. It does not hide harm: GP–COIN cost 4 % more than nominal on the ambiguous spring [+2, +6].

## 5. Learning from scratch (E2)
Mean cost over 32 trials of 2 s, 10 seeds.

| method | cart-pole | two masses | strong spring | pendulum |
|---|---|---|---|---|
| nominal | 561 | 1236 | 868 | 426 |
| oracle | 378 | 609 | 490 | 374 |
| oracle_gate | 389 | 754 | 499 | 374 |
| coin | 396 | 843 | 533 | 375 |
| coin_hard | 396 | 872 | 535 | 375 |
| coin_none | 397 | 832 | 525 | 377 |
| coin_sticky | 396 | 840 | 535 | 376 |
| coin_forget | 411 | 994 | 543 | 377 |
| coin_lin | 393 | 1033 | 561 | 376 |
| fixedhmm | 401 | 817 | 530 | 376 |
| xu_fix | 394 | 884 | 535 | 376 |
| xu | 573 | 2626 | 692 | 386 |
| threshold | 403 | 862 | 545 | 377 |
| reset | 424 | 1147 | 509 | 377 |
| reset_lin | 416 | 1367 | 534 | 378 |
| reset_cub | 434 | 1659 | 576 | 379 |
| window | 613 | 4297 | 624 | 383 |
| rls | 446 | 5893 | 572 | 380 |
| rlscub | diverged in 5 of 10 | 5210 | 1258 | 427 |
| pooled | 710 | 3312 | 882 | 405 |

- Adjusted Rand index of the final assignment: spring 1.00, pendulum 1.00, cart-pole .83, two masses .78. Mean memory counts 5.0, 5.0, 9.1, 8.1 for five mechanisms.
- Against the hard rule, the Xu-style gate with a fixed novelty score and the no-transition model, cost is equivalent on three plants and unresolved on two masses (these E2 comparisons were not preregistered). Weighted histories gave a better partition on two masses (.78 against .64 for the hard rule and the Xu-style gate).
- `coin_forget`, which starts a new memory every time, costs 18 % more on two masses, 4 % on cart-pole and at most 2 % elsewhere: keeping memories is what matters where memory matters at all.
- **P4 in detail.** With ordered contexts the learned transitions gain 0.69 and 0.58 nats per trial over stickiness. About 30 % of the preregistered effect comes from the learned transitions doing *worse* than stickiness when the order is random. In closed loop the cost change is −2.4 % [−5.6, +1.0] on the spring.

## 6. Novelty and stress (E3, E3l)
In all 40 runs the friction variant and the opposite dynamics were stored apart from A, and A was recalled on the first and last return. The near variant shared A's memory in 9 of 10 runs on two masses and in none elsewhere, so the model rarely merges small variations.

Logged-data stress, one repeated mechanism (6 seeds): mean memory count on cart-pole / two masses / spring / pendulum was 5.8 / 3.5 / 1.0 / 1.1 in the base case, 1.0 / 1.0 / 1.0 / 1.1 with weak excitation, 4.1 / 1.3 / 1.1 / 1.4 with strong noise, and 11.9 / 10.0 / 7.4 / 9.9 with 3 % outliers (cap 12). Outliers and, on two plants, a single clean mechanism cause false memories.

A likely contributor is overconfidence: on cart-pole the 90 % interval covers 69 % of test points after 128 samples. Prior amplitude ×4 reduced the count on development data; it was not adopted because it was seen only there.

## 7. Short trials and noise (E4, descriptive)
| Dwell, comparator | Plant | GP–COIN cost change | Verdict |
|---|---|---|---|
| T=10 vs reset | msdstrong | +3 [-0, +7] % | inconclusive |
| T=10 vs reset | msdstrong_strong_noise | +6 [+4, +9] % | worse |
| T=10 vs reset | twomass | -32 [-84, +181] % | not valid (headroom < 5 %) |
| T=10 vs reset | twomass_strong_noise | +33 [-69, +481] % | not valid (headroom < 5 %) |
| T=10 vs reset | cartpole | -3 [-8, +2] % | inconclusive |
| T=10 vs reset | cartpole_strong_noise | diverged reference, see text | see text |
| T=10 vs reset_lin | msdstrong | +4 [-1, +8] % | inconclusive |
| T=10 vs reset_lin | msdstrong_strong_noise | +6 [+3, +9] % | worse |
| T=10 vs reset_lin | twomass | -4 [-68, +191] % | not valid (headroom < 5 %) |
| T=10 vs reset_lin | twomass_strong_noise | -7 [-79, +318] % | not valid (headroom < 5 %) |
| T=10 vs reset_lin | cartpole | +1 [-5, +8] % | inconclusive |
| T=10 vs reset_lin | cartpole_strong_noise | -12 [-19, -5] % | see text |
| T=10 vs oracle_gate | msdstrong | +12 [+8, +16] % | worse |
| T=10 vs oracle_gate | msdstrong_strong_noise | +16 [+11, +20] % | worse |
| T=10 vs oracle_gate | twomass | +54 [-50, +373] % | not valid (headroom < 5 %) |
| T=10 vs oracle_gate | twomass_strong_noise | +74 [-65, +754] % | not valid (headroom < 5 %) |
| T=10 vs oracle_gate | cartpole | +10 [+5, +15] % | worse |
| T=10 vs oracle_gate | cartpole_strong_noise | +7 [+2, +12] % | see text |
| T=10 vs nominal | msdstrong | -19 [-21, -16] % | better |
| T=10 vs nominal | msdstrong_strong_noise | -17 [-19, -14] % | better |
| T=10 vs nominal | twomass | +235 [+23, +809] % | not valid (headroom < 5 %) |
| T=10 vs nominal | twomass_strong_noise | +362 [+12, +1802] % | not valid (headroom < 5 %) |
| T=10 vs nominal | cartpole | -18 [-24, -11] % | better |
| T=10 vs nominal | cartpole_strong_noise | diverged reference, see text | see text |
| T=40 vs reset | msdstrong | -1 [-3, +2] % | equivalent |
| T=40 vs reset | msdstrong_strong_noise | -2 [-5, +1] % | inconclusive |
| T=40 vs reset | twomass | -23 [-40, -1] % | inconclusive |
| T=40 vs reset | twomass_strong_noise | -31 [-38, -23] % | better |
| T=40 vs reset | cartpole | -6 [-8, -3] % | better |
| T=40 vs reset | cartpole_strong_noise | -15 [-24, -5] % | better |
| T=40 vs reset_lin | msdstrong | -6 [-9, -2] % | better |
| T=40 vs reset_lin | msdstrong_strong_noise | -4 [-7, -2] % | inconclusive |
| T=40 vs reset_lin | twomass | -29 [-44, -11] % | better |
| T=40 vs reset_lin | twomass_strong_noise | -35 [-51, -14] % | better |
| T=40 vs reset_lin | cartpole | -6 [-13, +2] % | inconclusive |
| T=40 vs reset_lin | cartpole_strong_noise | -15 [-25, -2] % | inconclusive |
| T=40 vs oracle_gate | msdstrong | +4 [+1, +7] % | inconclusive |
| T=40 vs oracle_gate | msdstrong_strong_noise | +5 [+3, +7] % | inconclusive |
| T=40 vs oracle_gate | twomass | +16 [+6, +27] % | worse |
| T=40 vs oracle_gate | twomass_strong_noise | +22 [-2, +52] % | inconclusive |
| T=40 vs oracle_gate | cartpole | +3 [+2, +4] % | equivalent |
| T=40 vs oracle_gate | cartpole_strong_noise | +3 [+1, +5] % | equivalent |
| T=40 vs nominal | msdstrong | -41 [-49, -33] % | better |
| T=40 vs nominal | msdstrong_strong_noise | -41 [-48, -32] % | better |
| T=40 vs nominal | twomass | -36 [-51, -15] % | better |
| T=40 vs nominal | twomass_strong_noise | -23 [-44, +6] % | inconclusive |
| T=40 vs nominal | cartpole | -28 [-30, -25] % | better |
| T=40 vs nominal | cartpole_strong_noise | -25 [-30, -19] % | better |

Cart-pole, strong noise, 0.5 s: nominal and reset each diverged in one of ten seeds, GP–COIN in none; pooled ratios are not meaningful there. The median per-seed headroom is 27 %. Post hoc without that seed, GP–COIN is −15 % against nominal [−22, −8] and −12 % against reset [−19, −4].
Two masses, 0.5 s: the controller is worse than nominal even with true dynamics. GP–COIN cost more than nominal in 10 of 10 seeds with weak noise and 8 of 10 with strong noise.

## 8. Sharing, drift, decision rules, repertoire
- **Known contexts (E5).** Body/head matched separate GPs in cost on spring and pendulum and was unresolved on the other two. Learning a new mechanism slightly changed old body/head predictions on cart-pole (error .183 to .207) and pendulum (.080 to .092).
- **Inferred contexts (E5i).** No body schedule (frozen, every 1, 5 or 20 trials) differed reliably from separate GPs.
- **Drift (E6).** No drift rate was reliably better. On two masses with switches the drift models tended to cost more.
- **Decision rules (E7).** No rule reliably beat the most probable memory. The expected-cost rule spends one planning budget per memory.
- **Growing repertoire (E8, exploratory, 11 mechanisms).** On the spring 12.7–13.5 memories, cost 5–6 % above the oracle gate and about 2 % above reset; budgets of 64, 128 and 256 points were similar. On two masses GP–COIN cost two to three times the oracle gate.

## 9. Runtime
Timed alone on this PC, 3 seeds: p95 2.5–4.7 ms and p99 7.6–9.7 ms with the most probable memory; p95 13–19 ms with expected cost; maximum 38 ms; no step over 50 ms; 175 MB. Component targets missed: an ambiguous belief update takes 4.6 ms (target 3) and one GP prediction with unequal noise 0.57 ms (target 0.5).

## 10. Where the remaining cost comes from (post hoc)
Return trials were split by whether the favourite memory before any data was right. Trials with a wrong start account for 88 % (cart-pole), 93 % (two masses), 95 % (spring) and 95 % (pendulum) of the extra cost over the bank with true labels. On the spring, a wrong start costs more than starting from an empty memory. This was found after seeing the data and needs a fresh test.

## 11. Limits
Five fixed mechanisms per plant: seeds vary order, noise and reference, so nothing here generalises to a population of plants. Two-mass intervals are 10–60 points wide; "inconclusive" there is not evidence of no effect. Window and cubic RLS tuning still ended at a grid edge on some plants. The latent GP and the parameter values taken from Xu et al. were not audited. Statuses and forbidden claims: `docs/critic/critic_final.md`.

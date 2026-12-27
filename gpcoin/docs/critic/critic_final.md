# Critic G, final audit of the held-out results (2026-12-27)

Own code on the raw pickles (`logs/critic/r3.py`, `r3b.py`); `analyse.py` and `verdicts.py` were not imported. Unit = seed, paired t on log cost ratios.
Negative = GP-COIN costs less.

## 1. Recomputation: all checked numbers match `heldout_verdicts.csv`
| | msdstrong | pend | twomass | cartpole |
|---|---|---|---|---|
| P1 vs reset GP | +3.2 % [-3.3, +10.1] | -0.4 % [-0.8, -0.0], equivalent | **-24.9 % [-37.9, -9.1]** | **-6.6 % [-8.6, -4.5]** |
| P3 vs oracle gate | +5.4 % [-0.3, +11.4] | +0.3 % [+0.1, +0.6], equivalent | +10.8 % [+5.4, +16.4], worse | +1.8 % [+0.3, +3.2], equivalent |
| ARI | 1.00 | 1.00 | .78 | .83 |
| P5 vs coin_hard (`J_ret`) | +0.4 %, equivalent | +0.1 %, equivalent | +0.8 %, equivalent | -0.1 %, equivalent |

P4 (hdp minus sticky, structured minus unstructured): msdstrong +0.99 nats per trial [0.76, 1.22], twomass +0.86 [0.60, 1.12].
P5 against the threshold and Xu-style gates also matches: 7 of those 8 cells are equivalent, twomass vs threshold is inconclusive.
Preregistered labels are applied as written: P1, P2, P3 INCONCLUSIVE; P4 SUPPORTED; P5 NOT SUPPORTED; S1 INCONCLUSIVE; S1b SUPPORTED; S2 INCONCLUSIVE; S3 NOT SUPPORTED; S4 INCONCLUSIVE.

## 2. Integrity
- **Chronology: sound.** Freeze commit 5db3d3d at 11:18:34Z; first held-out job list 11:18:37Z, first result 11:18:40Z. `verdicts.py` and `analyse.py` are unchanged since. Some DECISIONS entries inside that commit are stamped 11:20-11:30Z, later than the commit; correct those times.
- **Stamps:** all 4,608 held-out files have one stamp (4a3af56edc43, equal to the code now) and commit 5db3d3d.
- **Completeness:** no grid job missing, none extra. **Pairing:** within every cell all methods share contexts, parameters and reference.
- **"0 failures" means no job crashed.** 13 closed-loop runs diverged: E2 cartpole rlscub 5; E4 at T=10: cartpole pooled 1; cartpole strong noise nominal 1, reset 1; twomass reset 1, rls 1; twomass strong noise pooled 1, rls 1 and **coin 1** (seed 102). Coin also left the state limits in twomass short-trial runs without diverging (E4 2, E7 3, E2tc 1, E8 3). Say this.
- **Penalties** do not touch P1, P3, P4 or P5: no method in those contrasts diverged there.
- **Leakage:** none found beyond the disclosed development run of E8.
- **cartpole strong noise, T=10 (headroom prints 1.0).** Nominal and reset both diverged on seed 107, and nominal's partial cost swamps the sum. Do not print 1.0 or any pooled ratio to nominal. Report: nominal and reset diverged in 1 of 10 seeds, coin in none; median per-seed headroom 27 % (29 % without that seed). Post hoc, without seed 107: coin -15 % vs nominal [-22, -8], -12 % vs reset [-19, -4], +8 % vs oracle gate [+2, +13]. The reset_lin contrast uses finite runs and stands (-12 %).
- **twomass, T=10 (headroom -3.2 and -2.8).** One oracle run costs about 55,000, but the true-dynamics planner is also worse than nominal in most seeds. "Not valid" is correct for claims about learning; it must not hide that coin cost more than nominal in 10 of 10 seeds (weak noise) and 8 of 10 (strong).

## 3. Status
| Topic | Status | Reason |
|---|---|---|
| Correctness | SUPPORTED | Independent dense-GP, HDP-simulation, resampling, order and label-blindness tests pass; held-out numbers reproduce. |
| GP generality | INCONCLUSIVE | One-step RMSE is 13-41 % below linear on all four plants, but control is better on one only (msdstrong -5 %), equivalent on pend and cartpole, open on twomass. |
| Nonparametric discovery | INCONCLUSIVE (preregistered) | Works on msdstrong and pend (5 of 5 contexts, ARI 1). It over-splits on twomass (K 8.1) and cartpole (K 9.1; truth 5), and is worse than the oracle gate on twomass. |
| Useful memory | INCONCLUSIVE overall; positive on 2 of 4 plants | Large on twomass, moderate on cartpole, none on pend, none shown on msdstrong. |
| Transition learning | SUPPORTED for prediction only | See 4b. |
| Sharing (body/head) | INCONCLUSIVE | Transfer cost equivalent on two plants, open on two; RMSE on pend is 31 % worse. With inferred contexts no body schedule differs from the matched coin. |
| Timescales (drift) | NOT SUPPORTED | Drift 0.95 is equivalent on msdstrong, +1.8 % on twomass (open). No drift rate is reliably better in any E6 cell. |
| Control decision rules | INCONCLUSIVE | No rule beats MAP on any plant; the ambiguity plant had under 5 % headroom, so the question was barely tested. |
| Runtime | SUPPORTED | Timed alone: p95 at most 4.7 ms (MAP) and 19 ms (expected cost), maximum 38 ms, limit 50 ms; three seeds, this PC, up to about 9 contexts. |
| Switches within a trial, partial observation, exploration, hardware, large repertoires | NOT TESTED | Dropped, or exploratory only (E8). |

## 4. What the labels hide
**a. The full Bayesian machinery gave no measurable control gain.** In E2, coin against:

| | msdstrong | pend | twomass | cartpole |
|---|---|---|---|---|
| hard single path | -0.5 % eq. | 0.0 % eq. | -2.5 % [-7.7, +3.0] | +0.2 % eq. |
| Xu-style gate, our repair | -0.4 % eq. | -0.1 % eq. | -4.2 % [-10.2, +2.1] | +0.5 % eq. |
| no transitions | +1.3 % eq. | -0.4 % eq. | +1.2 % [-4.5, +7.2] | -0.1 % eq. |

These E2 comparisons were not preregistered, but they agree with P5. What paid, where anything did, is *having separate GP memories and returning to them*. Any sensible gate gets that.
Weighted histories do give a better partition on two-mass (ARI .78 vs .64 for hard and Xu-style) and msdstrong (1.00 vs .94, .93), not on cartpole (.83 for all three; the simple threshold has .92).

**b. P4 is a difference of differences.** About 30 % of it (0.30 of 0.99; 0.28 of 0.86) is HDP doing *worse* than sticky when the order is random. With structure the gain is 0.69 and 0.58 nats per trial. The result survives a softer probability floor (0.01: +0.86, +0.79).
In closed loop (E2tc, 6 seeds) it gives no reliable cost gain: msdstrong -2.4 % [-5.6, +1.0]; twomass has no valid headroom.

**c. Short trials reverse the memory result.** At 0.5 s, coin is *worse* than resetting on msdstrong with strong noise (+6.2 % [+3.5, +9.0]) and tends that way with weak noise (+3.4 %). It is 7-16 % worse than the oracle gate on every valid 0.5 s cell. The idea that memory pays most when relearning is short holds only on cartpole with strong noise.

**d. On msdamb, MAP coin costs 4 % more than nominal [+1.7, +6.3].** The cell is "not valid", so no table verdict shows this.

**e. Near variants are not reused.** In E3 the slightly changed A' got its own memory in 10 of 10 runs on three plants (reused in 9 of 10 on twomass). Conflicting dynamics were always separated and A was always recalled. So the model separates and recalls, but it does not merge small variations.

**f. Better RMSE is not better calibration.** On cartpole at 128 samples the 90 % interval of the main GP covers 69 % (linear 86 %) and its NLL is worse (4.7 vs 2.9). Overconfident memories are a plausible cause of the extra births; not tested.

**g. P2 on cartpole** is "inconclusive" only because -4.7 % [-6.0, -3.4] is just inside the 5 % margin. The gain is reliable but small.

## 5. Claims that must not be made
1. "GP-COIN outperforms COIN-like or Xu-style gates", or that uncertainty over histories improves control.
2. "Memory beats relearning" without naming the plants and the 2 s trials.
3. "Discovers the correct number of contexts" in general.
4. "Learned transitions improve control", or that HDP is better whatever the context order.
5. "Nonlinear GPs are needed for control", or superiority over a tuned window GP or RLS (their tuning was still at a grid edge on some plants).
6. "Outperforms Xu et al.": `xu` is our per-trial adaptation, not a reproduction.
7. Any benefit of body/head sharing, drift modelling or belief-aware control rules; any link to biological timescales.
8. Generalisation to a population of plants or contexts: five fixed held-out mechanisms per plant (one novelty set); seeds vary order, noise and reference only.
9. "No failures", stability or safety.

## 6. Unresolved objections
- Trial boundaries and process noise are given to every method, so online switch detection is untested.
- Over-splitting on twomass and cartpole is unexplained; prior amplitude x4 helped on development data and needs a fresh holdout.
- The planner itself fails on twomass with 0.5 s trials, even with true dynamics.
- 6 or 10 seeds leave twomass intervals 10-60 points wide; "inconclusive" there is not evidence of no effect.
- Not audited: the latent GP, the Xu-paper parameter values, and the E3l results beyond completeness.

**Fair one-line summary:** a correct, real-time GP version of COIN that finds and recalls dynamics without labels and beats relearning on two of four plants at 2 s trials, with no control advantage shown over a simple hard gate on the same GP memories.

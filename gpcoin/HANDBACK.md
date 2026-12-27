# GP–COIN handback (27 December 2026)

**Verdict.** A complete GP–COIN now exists: it starts with no memories, labels or context count, learns dynamics as Gaussian processes, recalls them and controls four simulated plants in real time. Its memories lowered control cost against relearning on two of four plants. The full Bayesian inference over context histories showed **no control advantage** over a simple hard rule using the same GP memories.

| Topic | Status | Evidence (held-out mechanisms) |
|---|---|---|
| Correctness | SUPPORTED | Matches exact enumeration when all histories are kept (error below 1e-8); December results reproduced 24/24; critic recomputed the primary numbers |
| GP generality | INCONCLUSIVE | One-step error 13–41 % below linear on all four plants; control clearly better on one |
| Nonparametric discovery | INCONCLUSIVE | Exact on strong spring and pendulum (5 of 5); splits too much on two masses (8.1) and cart-pole (9.1) |
| Useful memory | INCONCLUSIVE by the planned 3-of-4 rule | Cost vs relearning: two masses −25 % [−38, −9], cart-pole −7 % [−9, −5], pendulum equivalent, strong spring +3 % [−3, +10] |
| Transition learning | SUPPORTED, prediction only | 0.86–0.99 nats per trial (difference of differences); no reliable cost gain |
| Body/head sharing | INCONCLUSIVE | No reliable cost gain; prediction 31 % worse on the pendulum |
| Drift / timescales | NOT SUPPORTED | No drift rate reliably better |
| Control decision rules | INCONCLUSIVE | No rule beat the most probable memory; the ambiguity plant had too little to gain |
| Runtime | SUPPORTED | p95 at most 4.7 ms (19 ms for expected cost) against a 50 ms limit, 175 MB |
| Switches within a trial, partial observation, exploration, cues, soft memory updates, hardware | NOT TESTED | |

**Caveats that change the reading**
- Trial boundaries and process noise are given to every method. "Reset" is also told when the mechanism switches.
- At 0.5 s trials the memory benefit mostly vanishes. With strong noise GP–COIN is 6 % worse than resetting on the strong spring.
- On two masses with 0.5 s trials the controller fails even with the true dynamics; there GP–COIN cost more than the nominal controller in 10 of 10 seeds.
- On the ambiguous spring GP–COIN cost 4 % more than nominal.
- 3 % outliers turn one mechanism into 7–12 memories.
- 13 of the closed-loop runs diverged, one of them GP–COIN's (two masses, strong noise, 0.5 s). None is in a primary contrast. No stability or safety claim is made.

**Novelty warning for the paper.** Xu et al. (NeurIPS 2020, arXiv 2006.11441) already combine an online mixture of GP dynamics, context inference and predictive control. Our `xu` and `xu_fix` are adaptations, not reproductions. The defensible contribution is evidence on when memory and inference matter, plus exact-posterior checks. See `docs/literature/memo.md`.

**Next decision (recommended).** 88–95 % of the extra cost over a bank given the true labels comes from return trials that start with the wrong memory as favourite (post hoc). Test a cautious start-of-trial rule on fresh mechanisms, then outlier handling and GP calibration. Pause drift and body/head.

**Where things are.** Slides `GP_COIN_Results_Presentation.pptx`; full report `report.md`; critic `docs/critic/critic_final.md`; plan `PREREGISTRATION.md`; log `DECISIONS.md`; how to rerun `README.md`.

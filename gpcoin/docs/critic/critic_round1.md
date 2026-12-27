# Independent critic, round 1 (verbatim report; read-only reviewer)

**CRITIC G, ROUND 1. Verdict: the inference and GP core is correct on everything I tested. Do NOT start held-out runs yet.** The blockers are in baselines, analysis and provenance. My tests: `gpcoin/tests/test_critic_r1.py` (10 pass, 22 s). Scratch scripts: `gpcoin/logs/critic/r1_*.py`.

## BLOCKING
**B1. The linear and RLS baselines are strawmen** (`jobs.py:50,65,66`; `MAIN, WIN, FF` at `:36`).
- They get process noise only, with no model-misfit variance. Several linear prior variances look pinned at their fit bounds (twomass v=379.6 three times).
- `coin_lin`, dev, 3 seeds: K=12 on every plant, 14–20 cap hits, cov90 0.30–0.76.
- RLS at ff=0.98 costs more than nominal on twomass (3243 vs 1681). `rlscub` is worse than nominal on all four plants; its prior variance is an unfitted 1.0.
- My msdstrong checks (seed 0 only):

| method | J |
|---|---|
| coin | 412.5 |
| reset linear + misfit noise | **410.6** |
| reset RLS | 414.7 |
| rls ff=0.9 | 431.7 |
| rls ff=0.98 | 472.8 |
| coin_lin, original → misfit noise | 459.4 → 424.2 |

- On twomass every linear variant stayed poor (best 1049 vs coin 521), so GP superiority there may be real.
- *Fix:* fit linear learner noise on dev; tune ff and window on dev, including 0.9 and W=40 (twomass window 1006 → 785); add `reset_lin`; fit the cubic prior.

**B2. E5 "body-only" is not a pooled GP** (`known.py:69`, `P["bh"].replace(kH=None)`).
- It keeps only the residual body kernel. Prior rms sd, body vs `add`: msdstrong 0.036 vs 1.44; pend 0.14 vs 0.58; cartpole 0.41 vs 1.20; twomass 0.51 vs 1.00. On msdstrong it is almost the nominal model.
- *Fix:* use `P["add"]`.
- The fitted msdstrong body is about zero, so body-head reduces to independent GPs and E5i on msdstrong cannot test sharing. Use twomass plus cartpole; keep msdstrong as a null.

**B3. Failed runs are dropped** (`analyse.py:40`, `dropna`; the closure sums also skip NaN).
- Synthetic check: a method diverging in 5 of 10 seeds is reported as equal to coin (ratio 0.0, n=5).
- No dev_e2 run is non-finite so far; one twomass RLS run left the state limits.
- *Fix:* predefine a penalty cost, use all seeds, print failure counts, and error on missing jobs.

**B4. Results are not tied to their configuration** (`harness.py:74,102`).
- The file name hashes only the job dict. I changed alpha and got the same path, so reruns after tuning or a fix silently reuse old results.
- *Fix:* put hashes of frozen.json, priors.pkl and code in the metadata, and refuse a mismatch.

**B5. Analysis is missing or broken for planned experiments** (`analyse.py`).
- `row()` crashes on E1/E5 (their output is a list).
- For E2tc, `:55` picks base `coin/map`, which does not exist there, so no contrasts are printed.
- From reading: E8 caps are pooled by `aggfunc="first"`.

## NON-BLOCKING
- **Freeze:** plants.py changed after the freeze (twomass dev D was uncontrollable). It is now documented, held-out contexts are stated unchanged, and the file predates dev1.
- **Twomass fragmentation:** coin K=6.3 vs 4 true. Diagnose on dev.
- **`coin_body`** uses n_hist 8 and max_open 10; coin uses 16 and no limit. Add a matched coin.
- **E6:** no oracle gate with drift. Choose retention `a` on dev, or report all values.
- **E3:** on pend, "near" and "related" are not distinguishable (1.5 vs 1.6 noise sd held-out).
- **E8 / growing:** at most 5 contexts, entering in the same order for every seed. This is not a scaling test.
- **E7 (msdamb, seed 0):** MAP 363.4, expected 363.6, oracle gate 356.9. Only 1.8% is available to any decision rule, so a null is uninformative.
- **Persistence:** default kappa/(alpha+kappa)=1/3 equals the schedules' self-transition rate (0.33). Report sensitivity.
- **`trans` score** has a 1e-6 floor, so it mixes identification errors with transition knowledge.
- **`oracle` NLL** is the nominal model's; do not report it.
- **Disclose:** FixedHMM knows K; OracleGate gets labels; all methods know trial boundaries and noise. GP priors were fitted on dev contexts, so dev scores are in-sample. I found no held-out leak in the prior code.

## VERIFIED NUMERICALLY
- Call order is belief → act → observe; end_trial adds no evidence. Renaming labels gives identical costs. Harness log scores sum to the learner's trial evidence (tolerance 1e-6).
- Body-head with drift and two outputs: sequential evidence equals my dense joint likelihood (<1e-7); mean, variance and cross terms agree to 1e-8, new head included. Delayed-body refresh equals the exact joint.
- Clones are isolated; compress equals the GP on the kept subset.
- Sticky HDP: 40,000 simulated paths, max |z| 1.6; probabilities sum to 1; online matches closed form to 1e-10.
- Resampling is unbiased. My first version of this test failed through my own standard-error floor; I corrected it.
- One context equals a plain GP; linear equals BLR. Identical contexts: P(K=1) ≥ 0.998. Conflicting returns were recovered on two plants.
- Unidentifiable pair: my first single-seed test failed (0.994 on the wrong memory), so I replaced it with 30 seeds and a looser criterion chosen after seeing results. Mean p(true) 0.59; confidently wrong in 7%. Report this as a limitation.
- Not checked: latent GP, Xu-paper parameter values.

## DEV SIGNAL (E2, 3 seeds; coin cost relative to each)
| plant | reset GP | oracle gate |
|---|---|---|
| cartpole | −8.3% [−10.1, −5.2] | +1.0% |
| twomass | −9.3% [−18.9, +0.5] | +6.6% |
| msdstrong | −1.2% [−3.2, +1.4] | +1.5% |
| pend | 0.0% | +0.4% |

Hard assignment, sticky, no-transition, fixedhmm and xu_fix are all within about 1.2% of coin.

## PRIMARY CONTRASTS
1. coin vs reset GP, cost, E2, per plant.
2. coin vs best dev-tuned non-contextual baseline (after B1).
3. coin vs oracle gate (equivalence).
4. hdp vs sticky, structured minus unstructured, early-trial log score (E2t).
5. E3: return-to-A cost, coin vs threshold and xu_fix.

Holm-correct across plants. **Margin: min(5%, 0.2 × headroom)**, equivalence only if the whole CI lies inside. The frozen planner already loses 2.6–4.6% to its reference budget, so smaller effects are not practically meaningful; pend's 8% headroom needs about 1.6%. The seed SD for coin/reset on twomass is about 10%, so 10 seeds may be inconclusive there.

## CLAIMS
**Can support:** online discovery and recall without labels or K; memory value versus relearning, by plant and dwell; prediction and calibration.
**Cannot support:** generalisation over context populations (fixed contexts; seeds vary order, noise and reference); large-repertoire scaling; switch detection within a trial; control benefit of the full posterior over hard assignment, unless held-out data show it; superiority to Xu et al. (`xu` fails through its zero prior, and `xu_fix` ties).

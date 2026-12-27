# GP–COIN: parallel agentic research and implementation plan

**Project:** Timescales of Learning  
**Audience:** Main coding/research agent and delegated specialist agents  
**Objective:** Implement and evaluate a complete closed-loop GP–COIN model, rather than another isolated GP benchmark. Investigate contextual memory, generalisation, specialisation, novelty, and learning across timescales. Produce a concise results presentation at the end.

## 1. Research position and starting evidence

Use the existing `gp-contextual-control` branch / `gpcc/` code if available. Read the prior results archive `gp_contextual_control_key_results.zip`, especially `HANDBACK.md`, `report.md`, `DECISIONS.md`, `docs/literature.md`, and critic reviews. Read the project's belief-state and GP observation theory notes if available. Do not overwrite the prior study.

The previous study established a useful substrate: contextual GP residual experts, a sticky HMM gate and MAP-expert control. It reported 12–20% cost reductions against nominal control on three higher-headroom plants, 91–97% inferred-context accuracy and approximately 95–97% oracle-gate gap closure at 3 s dwell. Linear banks matched GP banks on two plants, while GPs were advantageous on the strongly nonlinear plant. Reset GPs relearned rapidly (about 20 steps); memory saved only 3.7% cumulative cost there. Hybrid transfer showed promise (6% versus 15% above oracle cost after 64 observations of a new mechanism). Novelty threshold detection was poor (0–22% true positive rate). Mixture control did not materially outperform MAP control. Exact expert MPC was real-time in the prior setting at ≤256 points per context; shared GP and mixture variants were slower. These are prior results, not new experiment outcomes. The strong plant was introduced post hoc; the earlier handback and critic differ in interpretation and some interim numbers. Reproduce before relying on claims.

**Revised hypotheses:**

- A GP is a general probabilistic representation of dynamics, not a model that must beat specialised linear models everywhere. Evaluate generality, accuracy, calibration, control, extrapolation and computational price together.
- Contexts are useful predictive memories, not necessarily ground-truth physical categories. Reuse a familiar memory when it explains a new scenario sufficiently well. Create a new memory when separation is supported by evidence and improves long-term prediction or control.
- Shared and specialised GP functions may implement the BODY–HEAD principle at the dynamics level. Different learning timescales must be imposed/tested; the additive kernel alone does not establish them.
- COIN already represents beliefs. Maintain one inference model and expose different control decision rules; do not implement a redundant “belief COIN”.
- Harder plants must test meaningful limitations (slow relearning, ambiguity, recurrence, drift), not be selected only because GPs win.

## 2. Main agent instructions and parallel execution

The main agent owns the integration branch, shared interfaces, experiment registry, compute allocation and final claims. Delegate independent worktrees/branches, never simultaneous edits to the same modules. Ask each specialist to read this document and return an implementation, tests, reproducible command, concise findings, limitations and commit reference. Agents may propose changes, but main agent approves interface changes and critic approves changes to evaluation before confirmatory runs.

| Agent | Independent work package | First handoff |
|---|---|---|
| A – Inference | Bayesian nonparametric GP–COIN, transition learning, birth, memory updates | Exact tiny reference + online implementation |
| B – Dynamics | GP kernels, independent/shared/latent/hybrid models, uncertainty | Common model interface and verified predictors |
| C – Environments | Harder plants, schedules, matched data, drift and ambiguity | Frozen development and held-out configs |
| D – Control | Common controller and alternative belief-use rules | Controller tests and fair compute budget |
| E – Experiments | Reproduce previous results, evaluation harness, baseline parity, statistics | Registry and automated smoke suite |
| F – Literature | Check primary sources, derive options, look for counterexamples | Short annotated memo and recommendations |
| G – Critic | Independent code and result audit, adversarial tests | Blocking findings, negative controls, final verdict |

A–F start in parallel using synthetic interface fixtures only for unit tests. Actual research observations must arise from physical simulation transitions. G is read-only with a separate audit worktree; may write independent tests and recompute metrics without altering results. If native subagents unavailable, main agent simulates role separation sequentially or uses independent processes/worktrees; report the limitation honestly.

**Execution loop:** Literature/hypothesis → implement → unit test → smoke experiment → critic audit → fix/retest → freeze config → held-out experiment → critic independently recomputes → main agent synthesises. Run up to two focused follow-up rounds on development seeds if the critic finds a real ambiguity. Never tune on held-out seeds; any follow-up after observing them is exploratory and needs a fresh holdout. Track every failure and abandoned variant.

**Provisional resource budget:** target 8 wall-clock hours, hard stop 12 (or the user's explicit limit); CPU-first, use existing accelerated dependencies if available. Reserve 10% for final audit and presentation. Checkpoint every experiment; cap workers and BLAS threads to available cores; avoid nested parallel oversubscription. Prioritise P0 core correctness, P1 complete model and hard dynamics, P2 hybrid/drift, P3 expensive optional extensions. At hard stop deliver partial results and exact commands, not invented conclusions. Main agent may reduce grid/seed count before held-out runs, documenting why.

## 3. Shared mathematical contract

Use observed state initially. Define trial index $n$, control step $t$, physical input $\xi_{n,t}=(x_{n,t},u_{n,t})$, and residual observation

$$y_{n,t}=x_{n,t+1}-f_0(x_{n,t},u_{n,t})=g_n^{(c_n)}(\xi_{n,t})+w_{n,t},\quad w\sim\mathcal N(0,W).$$

The primary setting holds context and function fixed within a trial; the physical state need not reset at a trial boundary. The real-time alternative allows contextual transitions at control steps; compare at matched physical dwell time, not the same per-step persistence. Do not provide hidden trial boundaries in an experiment intended to infer switches online. Specify whether cues are available; no context labels or true parameters enter inferred methods.

For each hypothesis $j$ (including a previously unseen context), use **pre-update** predictive evidence:

$$L_t^{(j)}=\int p(y_t\mid g_j,\xi_t)\,p(dg_j\mid c=j,\mathcal H_t).$$

When the conditional predictive residual is Gaussian with latent covariance $S_j$, $L_t^{(j)}=\mathcal N(y_t;\mu_j,S_j+W)$. Add noise only once. If uncertain past assignments or latent embeddings make this non-Gaussian, marginalise over those hypotheses rather than falsely calling the approximation exact. Evaluate sequential conditionals, not independent likelihoods from an unchanged GP on correlated points.

$$\rho_{j,t+1}=\frac{\pi_{j,t}L_t^{(j)}}{\sum_k\pi_{k,t}L_t^{(k)}}.$$

At a trial boundary, $\pi$ is a predictive contextual prior from the learned transition model. Within a fixed-context trial, the next prior for that context is the current posterior (no transition application). For a real-time switching model, propagate the belief through transitions before each new context governs a transition. Define timing in code explicitly: action uses predictive information available before the physical transition; update uses the newly observed residual only. End-of-trial evidence is not assimilated again.

Use log-space likelihoods, normalised weights, a documented numerical jitter policy and seeded RNGs. Do not use a temperature merely to mask overconfident or duplicated likelihoods: first diagnose covariance/noise, conditioning and approximation error; calibrated tempering is an explicit ablation.

## 4. Agent A — Complete GP–COIN (P0/P1)

### A1. Implement the generative model and reference inference

Read Heald, Lengyel & Wolpert (2021), original COIN methods/code, and primary work on sticky HDP-HMMs and switching GP experts. Reuse existing COIN machinery where justified; state precisely what changes and what is not reproduced (e.g. cues, parameter evolution, inference scheme). The primary independent-GP model is a proposed function-valued extension, not an unchanged COIN algorithm.

Use a nonparametric contextual prior, for example $\beta\sim\mathrm{GEM}(\gamma)$, $\Pi_j\sim\mathrm{DP}(\alpha+\kappa,(\alpha\beta+\kappa\delta_j)/(\alpha+\kappa))$, and $c_n\mid c_{n-1}\sim\mathrm{Cat}(\Pi_{c_{n-1}})$. Learn transition relationships from uncertain contextual histories; include an uninstantiated tail. Choose initial hyperpriors on development data and report sensitivity. A computational truncation is permitted but document cap, tail mass and cap hits. Retain inactive memories; no simulator-provided number of contexts.

Implement an enumerated tiny reference (few trials, finite truncation, fixed kernel parameters), summing over context paths with conditionally exact GP evidence. Check online approximation against it. A small labelled linear-kernel case should match Bayesian linear regression, and a one-context case standard GP regression. If existing COIN observation code is reusable, also run its original scalar benchmark separately.

### A2. Online inference and memory management

Implement a particle/beam-style contextual history approximation with per-hypothesis sufficient GP state or equivalent rigorously documented inference. Each hypothesis preserves contextual assignments, transition counts, GP memories and novel mass. Predict, weight, branch/sample, update only the relevant conditional model, normalise/resample as necessary. Use copy-on-write to limit duplicated memory. Report effective sample size, context-count distribution, particle collapse and numerical failures. Compare a cheaper hard assignment and responsibility-weighted update against the reference; do not label fractional GP updates exact. Avoid updating all expert memories with the same transition by default. If uncertain assignments are marginalised, maintain their dependencies where feasible.

A complete minimum model must infer from scratch with unknown repertoire, retain/retrieve inactive memories, learn transitions, and support stationary function learning plus a controlled drift variant (agent B). No pre-trained expert bank in the primary cold-start test. Warm start with learned memories is a separate transfer test.

### A3. Novelty as useful memory allocation

Treat a new memory as a competing predictive hypothesis with nonzero prior mass and a proper GP prior. Its likelihood must be evaluated without fitting it to the observation first. Across a trial, compare the sequential evidence for continued use of an old memory versus a new function drawn from the prior, allowing the candidate to learn conditionally as evidence accumulates. Commit new memories via the posterior/hypothesis machinery; provisional births and optional merge/prune are approximations/ablations, not mandatory COIN mechanisms. Do not delete an inactive context solely because it is infrequent.

Test four cases: exact recurrence; small continuous perturbation; new related mechanism; persistent conflicting dynamics on common input support. Also transient outliers, high noise and irrelevant unexcited differences. Assess false fragmentation and false merging separately. For small perturbations, memory reuse is desirable if future predictions and control remain good; for incompatible returning mechanisms, failure to separate should be diagnosed by interference and persistent loss. Ground-truth labels are diagnostic only. Define control-relevant separability on development data via common-support predictive differences relative to noise and oracle-action/cost consequences; publish the rule before held-out tests. Include ambiguous cases where no correct unique context count exists. Report count/posterior, birth delays, reuse, fragmentation, interference, held-out predictive loss, return cost, plus label metrics only where the target partition is identifiable. Compare novelty threshold baseline, fixed HMM, nonparametric no-transition mixture and full model.

## 5. Agent B — GP representation and learning timescales (P0/P2)

Implement the same interface for all models: posterior prediction (latent mean/covariance), observation update, clone, optional between-trial propagation, data budget, checkpoint. Use independent output GPs as a transparent starting approximation; correlated outputs optional. All models share inputs, nominal dynamics, noise assumptions and normalisation (training only).

Compare: pooled GP; independent contextual GPs; linear kernel; nonlinear kernel; additive linear+nonlinear kernel; categorical shared multi-task GP; shared latent GP $g(\xi,\theta_j)$; and hybrid BODY–HEAD $g_j(\xi)=g_B(\xi)+g_{H,j}(\xi)$. Include previous best model and linear Bayesian bank. Kernel selection/fit budgets comparable; no true physical parameters for primary latent GP. A parameter-conditioned GP is an explicitly privileged diagnostic. For latent embeddings, learn from causal history, integrate embedding uncertainty when feasible, freeze shared model in first novel-task adaptation comparison, then test continued learning separately. Report latent identifiability and coordinate drift, not just pretty embeddings.

For independent body/head priors, implement joint covariance

$$k((\xi,i),(\xi',j))=k_B(\xi,\xi')+\delta_{ij}k_{H,i}(\xi,\xi').$$

Condition jointly on each residual once; the body and head become posterior-correlated. Predict total covariance including cross terms, or use the direct joint kernel. Do not train both on the full target independently and add the predictions. Verify zero body and zero head recover independent and pooled cases. New heads inherit learned body uncertainty and a fresh head prior. Compare body-only, head-only, additive shared body and latent-conditioned shared body+heads if feasible. Examine whether body is contaminated by incompatible contexts; quantify negative transfer and calibration. Decomposition is prior-dependent, not uniquely identifiable.

**Timescales:** compare stationary GP learning, fast head updates with body updates only at trial boundaries, and slower body updates every M trials (e.g. M=1,5,20). Ensure deferred observations are processed once with coherent joint posterior or explicitly documented alternating approximation. Separate schedule effects from hyperparameter updates; use equal data budgets and report head/body posterior changes on common probe inputs. Shared dynamics model ≠ original shared action policy; test as a conceptual analogue only. Optional action-level residual decomposition is a separate controller ablation, not equivalent.

**Actual function evolution:** implement a valid between-trial process, e.g. $g_n^{(j)}=a_jg_{n-1}^{(j)}+(1-a_j)m_j+\eta_n^{(j)}$ with independent GP innovations of covariance $(1-a_j^2)k_j$ for stationary marginal covariance when $|a_j|\le1$. Equivalent time kernel $a_j^{|n-n'|}k_j(\xi,\xi')$ for $0\le a_j\le1$. Propagate inactive memories with elapsed trials; keep fixed within trial. Compare stationary ($a=1$), gradual drift and rapid forgetting. For shared body variant specify which functions evolve. If using a time kernel, respect history and cap; uncertainty should increase during unobserved drift, not during stationary retrieval. Test drift vs switches factorially. Do not confuse posterior changes with true environment changes.

**Scaling:** exact models first, budget 64/128/256 observations per head and matched total storage; separately test fixed per-context versus fixed global memory. Compare bounded dictionaries or inducing-point approximations only after exact parity; report retained data policy, calibration degradation, end-to-end latency (update + inference + optimisation), memory and throughput. Never report isolated predictor timing as full control deadline.

## 6. Agent C — Environments and physical data (P0/P1)

Reproduce existing basic/gain/strong MSD and pendulum benchmarks as anchors. Then introduce two frozen harder physical families: (i) coupled two- or three-mass spring-damper with nonlinear coupling, actuator gain and friction changes; (ii) two-link pendulum or cart-pole with payload, length, friction, actuator and restoring-force variations. Start with fully observed states, known nominal model, bounded actions and safe simulation limits; later add measurement noise and partial state observation with the same causal state estimator for all methods. Distinguish process from measurement noise; do not treat noisy residuals as independent without checking.

Plant examples: nominal masses 1 kg, springs 1–2 N/m, dampers 0.2–0.5 Ns/m, nonlinear terms $a(q_i-q_j)^3$, saturating springs, $b v|v|$ or smooth friction; initial $\Delta t=0.05$s, 20–40 step horizon if computationally feasible, tune references/action limits using oracle/nominal only. Pendulum parameters, integration accuracy and limits explicitly logged. Values are development starting points, not validated configurations. Check plant energy, integration and actuator saturation; use a common integrator and discrete nominal map. Choose at least one near-linear negative-control family. Freeze environments before learner comparison; report low-headroom cases rather than silently discard them.

Cross these conditions in a staged, not exhaustive, grid:

| Regime | Test purpose |
|---|---|
| Repeated stationary single context | No unnecessary births, GP calibration |
| A→B→A→C→B→A with hidden identities | Memory and transitions |
| Small variant A′, conflicting new D, exact return A | Appropriate reuse versus creation |
| Related/unrelated/mixed mechanisms | Transfer and specialisation |
| Short dwells (0.5/1/3/10 s) | Memory versus relearning |
| Low/high excitation, weak/strong noise | Slow learning and ambiguity |
| Gradual drift plus abrupt switches | Evolution versus fragmentation |
| Matched transition sequences with different successor structure | Learned transitions versus persistence |
| Ambiguous observations but distinct desirable actions | Value of belief use / informative actions |
| Long sequence with increasing number of contexts | Cumulative learning and bounded computation |

For transition-learning comparisons, match frequencies and dwell distribution; change successor predictability. For ambiguity, design via oracle/reference predictions on development trajectories: weak evidence under common safe inputs yet materially different optimal actions; include a case where no safe action distinguishes contexts. Predefine reference targets, initial states, schedule and disturbances. Train/test splits include held-out mechanisms/parameter values, not just new random seeds. For system identification use identical logged physical transitions (bounded exploratory inputs, multiple initial conditions). For closed loop allow separate trajectories under matched interaction budgets, schedules and common random numbers where possible. No direct sampled residual functions outside unit tests and oracle evaluation.

## 7. Agent D — Control decisions from the same COIN belief (P1/P3)

Reuse the previous MPC baseline where practical. Keep objective, horizon, constraints, optimiser evaluation budget, warm-start policy, action bounds and fallback identical across models; log actual compute. Nominal stabilising control and true-dynamics oracle references for each environment, plus oracle context gate with learned models (different oracle). No formal safety/stability claims from simulation.

Expose a prediction interface for the contextual mixture:

$$p(x'\mid x,u,\mathcal H)=\sum_j\rho_j\,\mathcal N(x'; f_0+\mu_j,S_j+W).$$

Use the appropriate pre-action context probability; integrate latent parameter uncertainty for latent GPs. Test MAP expert selection first; compare mean dynamics, moment-matched covariance, exact mixture one-step cost, expected scenario costs, and probability-weighted independently computed actions. Distinguish optimising expected cost from taking the cost of expected dynamics. All use the same inference state, not separate COIN implementations. For multi-step scenarios hold context fixed during a trial and draw a coherent GP function across the trajectory; allow transitions only at the appropriate timescale. Independent function-error draws at each step are not equivalent. Compare horizon switch prediction only where transitions are identifiable. Report accuracy/runtime trade-offs and fallback counts.

Optional P3: small-horizon information-aware control (belief updated under hypothetical observations), with matched compute, on an ambiguous-but-distinct-action task; compare a passive expected-cost controller and an explicit exploration reference. This is a genuine belief-space control extension, not required to establish GP–COIN inference. Risk-aware cost and chance constraints optional only after calibration; report empirical violation rates, not certified guarantees.

## 8. Agent E — Experiments, metrics and evaluation

### Required experiment matrix (execute in this order)

| ID / priority | Comparison | Decisive evidence |
|---|---|---|
| E0 / P0 | Reproduce old baseline; unit tests and tiny exact posterior | Correctness, numerical parity, no leakage |
| E1 / P1 | Linear, nonlinear, additive GP; nominal / oracle; known-context banks | GP generality across plants and control-relevant prediction |
| E2 / P1 | Cold-start GP–COIN vs fixed HMM (K known privileged), nonparametric no-transition, pooled GP, reset/window GP and RLS forgetting | Online discovery, recall, learned transition value |
| E3 / P1 | Familiar, near, related and conflicting new mechanisms; outliers; return sequences | Useful repertoire, reuse versus destructive merging |
| E4 / P1 | Harder coupled plant + second nonlinear plant; limited excitation and short dwell | Memory vs competent relearning; generalisation |
| E5 / P2 | Independent vs body/head vs latent vs pooled, with known and inferred contexts | Transfer, interference, body inheritance and speed |
| E6 / P2 | Stationary and drifting variants; body/head update rates; no drift ablation | Memory evolution and actual timescale effects |
| E7 / P2 | Same belief, different controllers on low/high ambiguity | When decision-rule complexity is useful |
| E8 / P3 | Real-time switches, partial observability, large repertoire, budgeted GPs, optional exploration | Robustness, scaling and limits |

Run E1 and E2/E3 development as soon as their components are available; E4 uses the first integrated release. E5 may begin on labelled data in parallel with A, but final comparisons require the inferred gate. E6/E7 use the same frozen integrated APIs. P3 not a prerequisite for a complete trial-based GP–COIN implementation. If integration fails, retain informative independent results but mark complete GP–COIN unvalidated.

**Baselines:** include nominal, true dynamics oracle, oracle gate + learned models, linear Bayesian bank with same inference where feasible, competent RLS forgetting, genuinely refitted window GP, pooled GP, fixed HMM experts (disclose trained experts/true K), no-transition DP mixture, full GP–COIN. Reset-at-true-switch is privileged and not equivalent to practical online relearning. Compare full model with ablations for birth, learned successor preferences, memory retention, drift, sharing; keep other factors fixed. For no-birth cold start use a fixed-K development-selected model and disclose capacity. Count all pretraining, hyperparameter tuning, samples, wall time and storage; distinguish matched-data vs matched-compute comparisons.

**Metrics:** one-step RMSE/NLL, coverage of 50/90/95% predictive intervals, multi-step prediction error, cumulative and per-trial control cost, tracking RMSE, constraint/actuator violations, failure rates, recovery time and first-return transient cost; prequential loss, transition log score, predicted vs observed successor rates, context posterior calibration on identifiable cases, useful birth/reuse/fragmentation, forgetting on fixed held-out probe trajectories, transfer curves at 0/8/16/32/64/128 observations, body/head drift and error; p50/p95/p99 latency, deadline misses, update/inference/control split, peak memory and context count. For noisy partial state cases, separate state-estimation error from dynamics prediction.

**Statistics:** 3 development seeds for smoke runs; target ≥10 untouched paired seeds per primary comparison (5 minimum exploratory if budget constrained), report per-seed data and paired bootstrap CIs; resample trajectories/seeds not individual correlated timesteps. Predefine primary contrasts and practical equivalence margin (e.g. 5% control cost, justified before evaluation), report uncertainty and raw units. Use pooled gap closure $\sum(J_N-J_M)/\sum(J_N-J_O)$ only when denominator materially positive; never average unstable per-seed oracle ratios. Report absolute cost and headroom. Do not equate non-significance with equivalence. No arbitrary 10–20% requirement for every plant. Do not hide negative results or infer stability from bounded runs.

## 9. Agent F and G — literature, critic and decisions

Literature agent starts from previous `docs/literature.md` and verifies primary publications: COIN (Heald et al., 2021); sticky HDP-HMM (Fox et al.); Infinite Mixtures of GP Experts (Rasmussen & Ghahramani); Local GP Regression (Nguyen-Tuong et al.); multi-task GP (Bonilla et al.); PILCO (Deisenroth & Rasmussen); latent-variable GP meta-learning (Sæmundsson et al.); GP change-point models, evolving GP kernels and online sparse GP inference. Seek literature specifically on unknown expert count, contextual recurrence, shared/private covariance and switching control. Record verified citation, method, assumption, applicability, failure mode, and specific test or implementation decision. Distinguish original COIN capabilities from proposed additions. Literature review informs choices, not an excuse to expand scope indefinitely.

Critic must independently check: temporal leakage, pre-update evidence, process-noise counted once, correlated evidence, posterior assignment uncertainty, shared/body-head cross covariance, stationary vs drift semantics, unknown-context prior fairness, no privileged labels, true-switch reset privilege, baseline refits and compute budgets, estimator parity, oracle headroom, freeze chronology, statistical unit, code reproducibility and presentation claims. Required counterexamples: identical contexts (no fragmentation); novel physical configuration explainable by old memory; conflicting returning dynamics that should not merge; unidentifiable dynamics; single-context and linear cases; shared-body negative transfer; switching-prior advantage disappears on matched unstructured transitions. Recompute at least two primary contrasts directly from raw runs. A critic's objection should trigger a specific falsification experiment or be explicitly unresolved, not a moving success threshold.

Main agent maintains `DECISIONS.md`: timestamp, claim, evidence, critic objection, proposed change, frozen/development status, resolution and commit. Report separate statuses for correctness, GP generality, nonparametric discovery, useful memory, sharing/timescales, control decision rules and runtime: SUPPORTED / NOT SUPPORTED / INCONCLUSIVE / NOT TESTED. A working complete model with modest improvement is scientifically useful; a model that fails to learn a coherent repertoire is not validated merely because GPs predict well.

## 10. Engineering and integration contract

Suggested layout under a new `gpcoin/` folder, adapt to existing code rather than rewrite:

```text
gpcoin/{envs,models,inference,control,experiments,tests}/
configs/{dev,heldout}/
results/{raw,metrics,figures,animations,logs}/
docs/{literature,critic,report,methods}/
PLAN.md  DECISIONS.md  HANDBACK.md  README.md
```

Shared API: `env.reset(seed, config) -> observation`, `env.step(u) -> observation, cost, done, info`; private truth logging separate from learner input. `model.predict(xi) -> mean, latent_cov`, `model.update(xi, y, noise)`, `model.propagate(elapsed_trials)`, `clone()/state_dict()`. `coin.predict_contexts(boundary, cue=None) -> hypotheses, weights, predictions`; `coin.observe(xi,y,noise)` once; `coin.end_trial()` bookkeeping only (no repeated evidence). `controller.act(x, belief, reference) -> action, timing`. Expose conditional prediction and new-context prior; use immutable inference snapshots during optimisation. Agents agree exact signatures at kickoff. Store truth, predictions, actions, posterior, events, cost, timings, seed, configuration hash and model revision in machine-readable records. Smoke tests cover update ordering, dimension, SPD, normalisation, novel mass conservation, posterior parity, memory preservation, deterministic seed and hidden truth isolation.

Integration milestones: M0 shared schema + baseline smoke; M1 exact tiny reference and model parity; M2 cold-start unknown-context GP–COIN with closed-loop simple plant; M3 harder physical plant + novelty/recall + drift; M4 shared/hybrid integration and control comparisons; M5 frozen audit and handback. Commit at each milestone. Use smoke run checkpoints to avoid wasting long runs on broken code. Provide environment lockfile and one command per primary figure/experiment, plus a quick reproduction command.

## 11. Final deliverables and quick presentation (mandatory)

Deliver `HANDBACK.md` (one-page verdict + numbers + caveats), `report.md` (methods, all experiments, uncertainty, negative results), `DECISIONS.md`, independent `critic_final.md`, literature memo, raw metrics/configs/code references and reproducible scripts. Export a compact archive with key results, figures and README (large raw data separately if needed).

Generate a simple **7–8-slide PowerPoint or PDF** at the end, using actual results from frozen runs and source filenames/seed counts in captions. Use the supplied slide template if available, replacing all placeholders; never present prior results as new. Target 5–7 minutes. Use large readable plots and 1–2 sentences per slide. Suggested order:

1. Question and architecture: COIN = organisation, GP = representation, control = application.
2. Previous evidence and new experimental setup (label prior results).
3. Complete GP–COIN: inferred context raster, predicted/updated probabilities and memory count; show a cold-start run.
4. Novelty: same/near/new incompatible/return examples with true mechanism hidden from learner; show both helpful reuse and any harmful merging.
5. Hard dynamics: paired control costs versus nominal, RLS/window, oracle gate; return transient and uncertainty.
6. BODY–HEAD: adaptation curves, forgetting and body/head learning schedule; show transfer and counterexample.
7. Drift, transitions and belief use: one compact comparison panel plus runtime.
8. What worked, what did not, critic verdict, limitations and next research decision.

Produce figures even for negative results: physical trajectories/references and input, context responsibilities and memory birth events, residual predictions and calibrated bands, return/adaptation plots, control-cost CIs and latency. Optionally export 10–20 s MP4/GIF comparisons of the harder plant with common axes, reference and context/estimated state; avoid time-consuming video production at expense of core runs. Final slides must visibly mark NOT TESTED or INCONCLUSIVE where appropriate. The main agent presents an integrated answer to whether GP–COIN can organise general function learning across timescales, not a cherry-picked leaderboard.

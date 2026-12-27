# GP-COIN literature memo

2026-12-27. Extends `F:/Projects/Timescales_BeliefSpaceCOIN/gpcc/docs/literature.md` ("prior memo"), whose checks are not repeated: iMGPE, local GP, multi-task GP, latent GP, PILCO, cautious MPC, streaming GPs, GP change points, McKinnon & Schoellig 2018.

Reading level: **[F]** method sections read in full text (not necessarily appendices); **[A]** abstract only; **[S]** search extract of the record only, page not opened.

## Sources

| # | Source | Method | Assumption | Applies to us | Failure mode | Test / decision |
|---|---|---|---|---|---|---|
| 1 | Heald, Lengyel & Wolpert 2021, *Nature* 600:489-493. [PMC8809113](https://pmc.ncbi.nlm.nih.gov/articles/PMC8809113/), [code](https://github.com/jamesheald/COIN) [F; supplement not read] | Sticky HDP over contexts, cues, scalar linear-Gaussian state per context; particle learning; output is the probability-weighted mean | Scalar state per context | Parent model | Averaging outputs need not be right for nonlinear control (our inference) | Run its scalar benchmark separately; state the unreproduced parts |
| 2 | Teh, Jordan, Beal & Blei 2006, *JASA* 101:1566-1581. [PDF](https://www.stats.ox.ac.uk/~teh/research/npbayes/jasa2006.pdf) [A] | Child DPs share atoms through a DP-distributed base; MCMC | Exchangeable within group | Lets transition rows share contexts | Offline sampler | Keep global weights beta; check novel mass |
| 3 | Fox, Sudderth, Jordan & Willsky 2011, *Ann. Appl. Stat.* 5:1020-1056. [arXiv](https://arxiv.org/abs/0905.2592) [F, partly] | Adds self-transition mass kappa; blocked Gibbs on a truncation; hyperpriors on concentrations | Persistent states | Our contextual prior | Without kappa: redundant, rapidly switching states | kappa=0 ablation; sensitivity to alpha, gamma, kappa |
| 4 | **Xu et al. 2020**, NeurIPS. [arXiv:2006.11441](https://arxiv.org/abs/2006.11441) [F] | **Online infinite mixture of GP dynamics**; sticky prior using transition counts from the previous context; hard argmax assignment; merge/prune; distillation; MPC with the selected expert | Abrupt switches among substantially different dynamics | **Closest prior work** | Authors report detection delay; new experts learn from scratch; an assignment is evaluated only once | Mandatory baseline: hard-assignment, count-based sticky variant |
| 5 | **McKinnon & Schoellig 2017**, ICRA. [PDF](https://www.dynsyslab.org/wp-content/papercite-data/pdf/mckinnon-icra17.pdf) [F] | DP mixture of GP **residuals on a nominal model**; mode from a recent window; empty GP is the "safe mode" | Constant mode over a short window; no two new modes in a row | Same residual and novelty idea, earlier than #4 | At standstill all modes fit, so the most-populated one wins. Robot was driven manually: prediction only, no closed loop | Unexcited-segment test |
| 6 | Nagabandi, Finn & Levine 2019 (MOLe), ICLR. [arXiv:1812.07671](https://arxiv.org/abs/1812.07671) [F, partly] | CRP mixture of neural dynamics, EM + SGD, model-based RL | Meta-trained prior | Label-free create/recall for control | Needs meta-training; CRP prior is not Markov | Cite; do not reimplement |
| 7 | Ren et al. 2022, ICLR. [arXiv:2202.06557](https://arxiv.org/abs/2202.06557) [F, partly] | **Sticky HDP context transitions** with neural dynamics; variational; context distillation; policy or MPC | Markov contexts; batch epochs | HDP + control already exists | Unseen contexts "not fully automated"; reports slow adaptation and many errors for #4 under fast switching | Short-dwell test; report rare-context mass, do not delete it |
| 8 | **Wang, Wang & Wang, 8 Dec 2026** (FCI), preprint. [arXiv:2612.14069](https://arxiv.org/abs/2612.14069) [F, partly] | COIN-inspired sticky CRP per *module*; Rao-Blackwellised particles; locked base plus fast tracker; robot manipulation | Linear-Gaussian signatures | **Concurrent: COIN for adaptive agents** | Authors list drifting/nonlinear signatures as future work | Cite prominently; do not claim "first COIN controller" |
| 9 | Petkos 2008, PhD thesis, Edinburgh. [Record](https://era.ed.ac.uk/items/4a5b1711-19de-4675-9f5c-6e5dab29b90e/full) [F, partly] | HMM-gated nonlinear (LWPR) models via EM, for arm control; also continuous latent contexts | Number of models known or estimated | Early contextual nonlinear control | Discrete banks generalise poorly over a continuum | Near-variant A' test |
| 10 | Fearnhead & Clifford 2003, *JRSS-B* 65:887-899. [Record](https://econpapers.repec.org/RePEc:bla:jorssb:v:65:y:2003:i:4:p:887-899) [A] | Particle filter for discrete histories with tractable conditionals; resampling optimal among unbiased schemes under squared error | Conditional tractability | Fits exact GPs given an assignment path | Finite particles still lose old alternatives (our inference) | Enumerate children, then resample; compare with the exact tiny posterior |
| 11 | Van Vaerenbergh et al. 2012, *IEEE TNNLS* 23:1313-1326. [Record](https://gtas.unican.es/pub/282) [S] | Kernel RLS with principled forgetting, incl. back-to-prior | Time-varying function | Matches the PLAN's a^\|n-n'\| evolution in spirit; equations unchecked | Forgetting also erases useful memories (our inference) | Verify recursion against the explicit time kernel |
| 12 | Hensman, Lawrence & Rattray 2013, *BMC Bioinformatics* 14:252. [PMC3766667](https://pmc.ncbi.nlm.nih.gov/articles/PMC3766667/) [F, via page extraction] | Group GP + replicate GP: covariance k_g + k_f within, k_g across | Known grouping | **Primary source for body/head**; fills the prior memo's gap | Known labels; type-II ML | Off-diagonal blocks must equal k_B |
| 13 | O'Connell et al. 2022 (Neural-Fly), *Science Robotics* 7:eabm6597. [arXiv:2205.06908](https://arxiv.org/abs/2205.06908) [A] | Pretrained shared basis, fast linear adaptation | Shared representation | Slow body, fast head | Needs pretraining data | Count pretraining in budgets |

## Original COIN vs our proposed additions

**Already in COIN; not ours:** a context belief; an always-available novel context; learned transitions with a sticky HDP; cue learning; retained memories; per-context drift; online particle inference; probability-weighted output. There is no "belief COIN" to invent.

**Proposed changes:**
1. Scalar state becomes a function g_j(x,u). Evidence becomes input-dependent: contexts are distinguishable only where excited, and one context's data can support prediction elsewhere.
2. The novel context's stationary state distribution becomes a GP prior. Birth therefore depends on kernel amplitude, lengthscale and noise.
3. Drift moves from a scalar to a function process.
4. Memories may share a body, which correlates them; per-context independence is lost.
5. Output becomes an input to planning, not a weighted average of memories.

**Not reproduced unless implemented:** cues, COIN's parameter inference, fits to human data.

## Closest prior work and remaining novelty

**A nonparametric mixture of GP dynamics with inferred contexts, used for control, already exists: Xu et al. (2020).** It is online, label-free, creates and recalls GPs, has a sticky previous-context-dependent prior and drives MPC. McKinnon & Schoellig (2017) had DP-GP residual experts on a robot, without closing the loop. Ren et al. (2022) had sticky-HDP contexts with control. Wang et al. (Dec 2026) brought COIN-style inference to adaptive agents. We must not claim any of these as firsts, nor "learned transitions" alone: Xu's prior already counts transitions.

**What I did not find** (nine targeted searches, not a systematic review): all of the following together.
- A shared HDP base, uncertain assignment histories and conditionally exact GP evidence, checked against an enumerated posterior. Xu et al. use hard assignments and a likelihood approximation.
- Function-valued memories that evolve between trials, including while inactive.
- A body/head GP covariance under *inferred*, unbounded contexts. Xu et al. initialise new experts' hyperparameters from a global GP and name sharing across dynamics as future work.
- Evaluation of when a new memory is *useful* for prediction and control, not only whether labels are recovered.

**Verdict: incremental as an algorithm; potentially publishable as a synthesis plus evidence.** The defensible claim is "COIN with function-valued memories, and when posterior uncertainty, learned transitions, sharing and drift each matter for control".. If soft histories, HDP sharing and body/head all give no benefit, the remaining contribution is a careful negative or diagnostic study.

## Counterexamples to look for

1. **Hard assignment is enough:** Xu-style matches the full model on cost and return error.
2. **No excitation:** near rest, all contexts fit and the prior decides (#5). Belief should hold, not drift to the most-used memory.
3. **Prior-driven birth:** changing GP amplitude alone changes the context count.
4. **Near variants:** a continuum becomes many contexts (#9), or a harmful merge.
5. **Transition learning is idle:** no gain over stickiness when successors are unstructured; possible harm if structure changes.
6. **Drift/switch confusion:** drift explains a switch, or births explain drift.
7. **Body contamination:** conflicting contexts worsen new-context prediction.
8. **Fast relearning:** reset or weighted linear learners match memory at long dwell.
9. **Particle loss:** the correct old assignment disappears before a delayed disambiguating observation.

## Recommended decisions

1. **Add a Xu-style baseline** inside our code: same GPs, kernels and controller; hard argmax; count-based sticky prior; optional merge. It is not a reproduction. This is the most important comparison.
2. **Inference:** Rao-Blackwellised discrete histories with exact GPs; enumerate existing + novel children, combine duplicates, resample following #10. Gate on agreement with the enumerated posterior. Read the full paper before coding the resampler.
3. **Ablate the prior in steps:** no-transition DP, sticky only, sticky + learned rows, full HDP. Otherwise a gain cannot be attributed to the HDP.
4. **Treat the GP prior as the novelty model.** Fix it on development seeds, report birth sensitivity to amplitude, lengthscale and noise, and score whole trials sequentially. Include unexcited segments.
5. **Body/head:** joint covariance k_B + delta_ij k_H (#12), conditioned once. Test labelled contexts first, then inferred.
6. **Drift:** implement the explicit time kernel as reference, and any recursion as an approximation tested against it.
7. **Merging** stays an ablation. Never prune for rarity alone.
8. **Control:** MAP expert first, as in #4. Test mixtures only where beliefs are ambiguous and actions differ. Information-aware (dual) control was not reviewed here; keep it optional.
9. **Before submission:** read the COIN and Xu supplements, open the [S] item, and recheck for follow-ups to #8.

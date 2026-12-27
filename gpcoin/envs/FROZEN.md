# FROZEN: plants, tasks and controller

Frozen 2026-12-27T10:07:10Z, before any learner result was looked at. Choices used only the ORACLE and NOMINAL controllers on
development contexts. The held-out and novelty tables below were computed after the freeze and changed nothing.
Regenerate: `python -m gpcoin.envs.audit [plant ...] [--heldout | --novelty | --ambiguity]`.
sha256: `envs/plants.py` d7e15cee87077c83, `control/mpc.py` edae82bc8573d8a3 (changed after the freeze at 10:07Z, see Changes).

## Common
dt 0.05 s, RK4 with zero-order hold (substeps below), trial T = 40 steps. States are positions then velocities. The nominal model is the same RK4 map at
theta_nom. Residual y = (v' - v'_nom) / Y_SCALE. GP input xi = (x / xs, u / us). Process noise acts on velocities only: sd 0.05 (weak) or
0.20 (strong, plant name + `_strong_noise`) in normalised residual units, known to all methods.
Cost per step: Qz (z - r)^2 + Qzd (zd - rd)^2 + R u^2 + x' diag(qx) x, with z = C . positions; the last horizon step is weighted by Qf.
References (r, rd), |r| <= r_max: `step` (new uniform level every 2 s, rd = 0), `sine` (0.85 r_max at f_ref), `mix` (0.5 r_max sine at 0.85 f_ref + 0.42 r_max
square at 0.15 Hz). f_ref = 0.4 Hz (one-mass plants), 0.25 Hz (twomass, cartpole).

| plant | nx, d, p | H | u_max | substeps | xs | us | Y_SCALE | C | Qz, Qzd, R, Qf | qx | state limits | r_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| msdstrong | 2, 3, 1 | 15 | 6 | 5 | 1.2, 2.5 | 6 | 0.1 | 1 | 10, 0.1, 0.01, 3 | 0, 0 | 3, 15 | 1.2 |
| pend | 2, 3, 1 | 15 | 6 | 5 | 1.2, 2.5 | 6 | 0.1 | 1 | 10, 0.1, 0.01, 3 | 0, 0 | 3, 15 | 1.2 |
| twomass | 4, 5, 2 | 20 | 8 | 3 | 1.5, 1.2, 3, 2.5 | 8 | 0.1, 0.1 | 0, 1 | 10, 0.1, 0.005, 3 | 0, 0, 0.02, 0 | 5, 4, 25, 20 | 1 |
| cartpole | 4, 5, 2 | 20 | 8 | 2 | 1.2, 0.8, 2.5, 4 | 8 | 0.1, 0.2 | 1, 0.6 | 10, 0.1, 0.005, 3 | 0, 1, 0, 0.05 | 4, 1.57, 20, 40 | 1 |
| msdamb | 2, 3, 1 | 15 | 6 | 5 | 1.2, 2.5 | 6 | 0.1 | 1 | 10, 0.1, 0.01, 3 | 0, 0 | 3, 15 | 1.2 |
| msdnosep | 2, 3, 1 | 15 | 2.7 | 5 | 1.2, 2.5 | 6 | 0.1 | 1 | 10, 0.1, 0.01, 3 | 0, 0 | 3, 15 | 1.2 |

Roles: `msdstrong` = strongly nonlinear anchor and `pend` = NEAR-LINEAR negative control, both with the prior study's physics (in that study a linear bank tied the GP bank
on pend). `twomass` and `cartpole` = the two harder plants. `cartpole` hangs (a crane with a payload): an upright pole would turn model error into falls and resets, but trials
here do not reset the state. `msdamb` / `msdnosep` = ambiguity cases.

## Contexts (theta)

**msdstrong** theta = [q^3, 1.5tanh3q, 0.5v|v|, 1.2tanh5v, sin2q, u, extra actuator slope beyond u0, u0 (99 = none)]; nominal [0, 0, 0, 0, 0, 0, 0, 99]

| context | theta | role |
|---|---|---|
| 2.5q3 | 2.5, 0, 0, 0, 0, 0, 0, 99 | dev; novelty dev: A |
| 3.75tanh3q | 0, 2.5, 0, 0, 0, 0, 0, 99 | dev |
| 1.25v\|v\| | 0, 0, 2.5, 0, 0, 0, 0, 99 | dev |
| 3tanh5v | 0, 0, 0, 2.5, 0, 0, 0, 99 | dev |
| 2.9q3 | 2.9, 0, 0, 0, 0, 0, 0, 99 | novelty dev: Anear |
| 2.5q3+fric | 2.5, 0, 0, 1, 0, 0, 0, 99 | novelty dev: Arel |
| -0.6q3-1.5tanh3q | -0.6, -1, 0, 0, 0, 0, 0, 99 | novelty dev: D |
| 3sin2q | 0, 0, 0, 0, 3, 0, 0, 99 | held-out; novelty heldout: A |
| -3.75tanh3q | 0, -2.5, 0, 0, 0, 0, 0, 99 | held-out; novelty heldout: D |
| q3+2.4tanh5v | 1, 0, 0, 2, 0, 0, 0, 99 | held-out |
| -1.5sin2q+v\|v\| | 0, 0, 2, 0, -1.5, 0, 0, 99 | held-out |
| 1.5tanh3q+3q3 | 3, 1, 0, 0, 0, 0, 0, 99 | held-out |
| 3.4sin2q | 0, 0, 0, 0, 3.4, 0, 0, 99 | novelty heldout: Anear |
| 3sin2q+v\|v\| | 0, 0, 1.5, 0, 3, 0, 0, 99 | novelty heldout: Arel |

**pend** theta = [mass, friction, torsional spring, actuator gain, linearised flag]; nominal [1, 0, 0, 1, 1]

| context | theta | role |
|---|---|---|
| m0.6 | 0.6, 0, 0, 1, 0 | dev |
| m1.0+fric | 1, 0.5, 0, 1, 0 | dev |
| m1.4 | 1.4, 0, 0, 1, 0 | dev; novelty dev: A |
| m1.8+fric | 1.8, 0.5, 0, 1, 0 | dev |
| m1.55 | 1.55, 0, 0, 1, 0 | novelty dev: Anear |
| m1.4+fric | 1.4, 0.4, 0, 1, 0 | novelty dev: Arel |
| m0.7,g1.2 | 0.7, 0, 0, 1.2, 0 | novelty dev: D |
| m1.2+fric | 1.2, 0.25, 0, 1, 0 | held-out |
| m2.2 | 2.2, 0, 0, 1, 0 | held-out; novelty heldout: A |
| m0.8,g0.6 | 0.8, 0, 0, 0.6, 0 | held-out; novelty heldout: D |
| m1,ks2 | 1, 0, 2, 1, 0 | held-out |
| m1.6,g1.5 | 1.6, 0, 0, 1.5, 0 | held-out |
| m2.0 | 2, 0, 0, 1, 0 | novelty heldout: Anear |
| m2.2+fric | 2.2, 0.4, 0, 1, 0 | novelty heldout: Arel |

**twomass** theta = [coupling cubic a, coupling tanh3d, drag v|v| on mass 2, friction tanh5v on mass 2, actuator gain, m2, ground spring tanh3q2]; nominal [0, 0, 0, 0, 1, 1, 0]

| context | theta | role |
|---|---|---|
| hard | 4, 0, 0, 0, 1, 1, 0 | dev; novelty dev: A |
| sat | 0, 2.5, 0, 0, 1, 1, 1.5 | dev |
| drag,g0.6 | 0, 0, 1, 0, 0.6, 1, 0 | dev |
| fric,g1.5 | 0, 0, 0, 1, 1.5, 1, 0 | dev |
| hard+ | 4.8, 0, 0, 0, 1, 1, 0 | novelty dev: Anear |
| hard+fric | 4, 0, 0, 0.6, 1, 1, 0 | novelty dev: Arel |
| soft,m0.6,g1.5 | 0, -0.4, 0, 0, 1.5, 0.6, 0 | novelty dev: D |
| hard,gs | 2.5, 0, 0, 0, 1, 1, 2 | held-out; novelty heldout: A |
| gs- | 0, 0, 0, 0, 1, 1, -1.5 | held-out; novelty heldout: D |
| m2=2 | 0, 0, 0.5, 0, 1, 2, 0 | held-out |
| sat,g0.7 | 0, 1.5, 0, 0.8, 0.7, 1, 0 | held-out |
| drag,g1.6 | 1, 0, 1.5, 0, 1.6, 1, 0 | held-out |
| hard,gs+ | 2.9, 0, 0, 0, 1, 1, 2.3 | novelty heldout: Anear |
| hard,gs,fric | 2.5, 0, 0, 0.6, 1, 1, 2 | novelty heldout: Arel |

**cartpole** theta = [payload m, length l, cart friction tanh5v, actuator gain, cart spring, cart cubic spring, pole friction w|w|]; nominal [0.3, 0.6, 0, 1, 0, 0, 0]

| context | theta | role |
|---|---|---|
| m1.5,l1.0 | 1.5, 1, 0, 1, 0, 0, 0 | dev; novelty dev: A |
| fric4 | 0.3, 0.6, 4, 1, 0, 0, 0 | dev |
| m1.0,l0.3 | 1, 0.3, 0, 1, 0, 0, 0 | dev |
| ks-4 | 0.3, 0.6, 0, 1, -4, 0, 0 | dev |
| m1.7,l1.05 | 1.7, 1.05, 0, 1, 0, 0, 0 | novelty dev: Anear |
| m1.5,l1.0,fric | 1.5, 1, 1.5, 1, 0, 0, 0 | novelty dev: Arel |
| l0.3,ks-4,g1.3 | 0.3, 0.3, 0, 1.3, -4, 0, 0 | novelty dev: D |
| fric3,g0.7 | 0.3, 0.6, 3, 0.7, 0, 0, 0 | held-out; novelty heldout: A |
| m2,cub-3 | 2, 0.6, 0, 1, 0, -3, 0 | held-out |
| l0.35,ks-3 | 0.8, 0.35, 0, 1, -3, 0, 0 | held-out |
| m1.2,l1.2,polefric | 1.2, 1.2, 0, 1, 0, 0, 0.3 | held-out |
| cub-3,g1.3 | 0.3, 0.6, 0, 1.3, 0, -3, 0 | held-out; novelty heldout: D |
| fric3.4,g0.7 | 0.3, 0.6, 3.4, 0.7, 0, 0, 0 | novelty heldout: Anear |
| fric3,g0.7,m1 | 1, 0.6, 3, 0.7, 0, 0, 0 | novelty heldout: Arel |

**msdamb** theta = [q^3, 1.5tanh3q, 0.5v|v|, 1.2tanh5v, sin2q, u, extra actuator slope beyond u0, u0 (99 = none)]; nominal [0, 0, 0, 0, 0, 0, 0, 99]

| context | theta | role |
|---|---|---|
| boost | 0, 0, 0, 0, 0, 0, 1, 3 | dev |
| stall | 0, 0, 0, 0, 0, 0, -0.7, 3 | dev |
| free | 0, 0, 0, 0, 0, 0, 0, 99 | reference |
| boost_h | 0, 0, 1, 0, 0, 0, 0.8, 2.7 | held-out |
| stall_h | 0, 0, 1, 0, 0, 0, -0.6, 2.7 | held-out |

`msdnosep` has the contexts of msdamb with u_max = 2.7 = the smallest threshold.

## Controller
CEM: population 64, 3 iterations, 8 elites, initial sd 0.4 u_max, sd floor 0.02 u_max, AR(1) noise along the horizon (0.6), warm start = shifted mean, the mean is kept as
candidate 0. The budget is per dynamics hypothesis. Weight floor 0.02 for multi-memory rules.

Audit (oracle, dev contexts: 2 per plant, 2 seeds, step and mix, 100 steps; mean cost per step, lower is better):

| budget | msdstrong | twomass | cartpole |
|---|---|---|---|
| 256 x 8, white noise (reference) | 0.578 | 0.510 | 0.496 |
| 128 x 4, white | 0.590 | 0.517 | 0.504 |
| 64 x 4, white | 0.606 | 0.518 | 0.506 |
| 64 x 3, white | 0.616 | 0.523 | 0.512 |
| **64 x 3, AR 0.6 (frozen)** | 0.599 | 0.524 | 0.519 |
| 64 x 3, AR 0.8 | 0.587 | 0.523 | 0.521 |
| 32 x 3, white | 0.635 | 0.529 | 0.524 |

The frozen budget costs 2.6 to 4.6 % against the reference. Horizon (oracle, pop 128 x 5): twomass H 12/16/20/30 = 0.80/0.57/0.55/0.55 (hard), 0.59/0.47/0.47/0.48 (sat);
cartpole 0.64/0.53/0.51/0.51 (m1.5,l1.0), 0.66/0.52/0.50/0.53 (ks-4). H = 20.

## Integration accuracy
Largest one-step velocity error against 64 substeps, in normalised residual units (weak noise sd = 0.05), over 400 excitation points in every context: msdstrong 1.1e-5, pend 2.1e-6,
twomass 1.3e-6, cartpole 1.3e-3. msdamb 4.5e-06. The dt/2 position rule of step_model errs by at most 2.4e-3 (cartpole).
Excitation trajectories dropped for leaving the limits: 1 each for msdstrong and cartpole across all contexts.

## Headroom, development contexts
Headroom = 1 - J_oracle / J_nominal; 3 seeds x (step, sine, mix), 160 steps from rest, common random numbers; J = mean cost per step.

| plant | context | J nominal | J oracle | headroom % | RMSE N/O | saturation N/O | failures N/O | fallbacks |
|---|---|---|---|---|---|---|---|---|
| msdstrong | 2.5q3 | 0.421 | 0.393 | 6.7 | 0.167/0.155 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdstrong | 3.75tanh3q | 0.586 | 0.415 | 29.2 | 0.210/0.156 | 0.00/0.01 | 0.00/0.00 | 0 |
| msdstrong | 1.25v|v| | 0.627 | 0.557 | 11.1 | 0.205/0.182 | 0.00/0.03 | 0.00/0.00 | 0 |
| msdstrong | 3tanh5v | 0.858 | 0.625 | 27.2 | 0.247/0.190 | 0.01/0.05 | 0.00/0.00 | 0 |
| msdstrong | **pooled** |  |  | 20.1 |  |  |  |  |
| pend | m0.6 | 0.333 | 0.315 | 5.5 | 0.150/0.136 | 0.00/0.00 | 0.00/0.00 | 0 |
| pend | m1.0+fric | 0.412 | 0.408 | 1.2 | 0.159/0.157 | 0.00/0.01 | 0.00/0.00 | 0 |
| pend | m1.4 | 0.533 | 0.480 | 9.9 | 0.177/0.171 | 0.00/0.01 | 0.00/0.00 | 0 |
| pend | m1.8+fric | 1.309 | 0.596 | 54.5 | 0.289/0.190 | 0.09/0.02 | 0.00/0.00 | 0 |
| pend | **pooled** |  |  | 30.5 |  |  |  |  |
| msdamb | boost | 0.374 | 0.353 | 5.7 | 0.153/0.140 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdamb | stall | 1.614 | 0.648 | 59.8 | 0.313/0.204 | 0.10/0.03 | 0.00/0.00 | 0 |
| msdamb | **pooled** |  |  | 49.7 |  |  |  |  |
| msdnosep | boost | 1.430 | 1.430 | 0.0 | 0.315/0.315 | 0.14/0.14 | 0.00/0.00 | 0 |
| msdnosep | stall | 1.430 | 1.430 | 0.0 | 0.315/0.315 | 0.14/0.14 | 0.00/0.00 | 0 |
| msdnosep | **pooled** |  |  | 0.0 |  |  |  |  |
| twomass | hard | 2.726 | 0.457 | 83.2 | 0.370/0.179 | 0.11/0.00 | 0.00/0.00 | 0 |
| twomass | sat | 1.804 | 0.381 | 78.9 | 0.361/0.161 | 0.07/0.00 | 0.00/0.00 | 0 |
| twomass | drag,g0.6 | 0.836 | 0.785 | 6.0 | 0.248/0.224 | 0.01/0.02 | 0.00/0.00 | 0 |
| twomass | fric,g1.5 | 0.812 | 0.526 | 35.2 | 0.264/0.188 | 0.00/0.00 | 0.00/0.00 | 0 |
| twomass | **pooled** |  |  | 65.2 |  |  |  |  |
| cartpole | m1.5,l1.0 | 0.596 | 0.447 | 25.1 | 0.205/0.168 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | fric4 | 0.667 | 0.464 | 30.4 | 0.225/0.165 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | m1.0,l0.3 | 0.489 | 0.400 | 18.2 | 0.165/0.153 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | ks-4 | 0.524 | 0.427 | 18.4 | 0.181/0.160 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | **pooled** |  |  | 23.6 |  |  |  |  |

### Strong process noise
| plant | context | J nominal | J oracle | headroom % | RMSE N/O | saturation N/O | failures N/O | fallbacks |
|---|---|---|---|---|---|---|---|---|
| twomass_strong_noise | hard | 2.840 | 0.459 | 83.8 | 0.378/0.179 | 0.11/0.00 | 0.00/0.00 | 0 |
| twomass_strong_noise | sat | 1.801 | 0.383 | 78.7 | 0.360/0.162 | 0.08/0.00 | 0.00/0.00 | 0 |
| twomass_strong_noise | drag,g0.6 | 0.840 | 0.789 | 6.1 | 0.248/0.225 | 0.01/0.02 | 0.00/0.00 | 0 |
| twomass_strong_noise | fric,g1.5 | 0.804 | 0.527 | 34.4 | 0.262/0.188 | 0.00/0.00 | 0.00/0.00 | 0 |
| twomass_strong_noise | **pooled** |  |  | 65.7 |  |  |  |  |
| cartpole_strong_noise | m1.5,l1.0 | 0.623 | 0.459 | 26.3 | 0.210/0.169 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole_strong_noise | fric4 | 0.679 | 0.471 | 30.6 | 0.227/0.166 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole_strong_noise | m1.0,l0.3 | 0.499 | 0.408 | 18.2 | 0.168/0.156 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole_strong_noise | ks-4 | 0.534 | 0.436 | 18.3 | 0.183/0.162 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole_strong_noise | **pooled** |  |  | 24.0 |  |  |  |  |
| msdstrong_strong_noise | 2.5q3 | 0.422 | 0.393 | 6.7 | 0.166/0.155 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdstrong_strong_noise | 3.75tanh3q | 0.587 | 0.415 | 29.2 | 0.210/0.156 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdstrong_strong_noise | 1.25v|v| | 0.628 | 0.557 | 11.2 | 0.205/0.182 | 0.00/0.03 | 0.00/0.00 | 0 |
| msdstrong_strong_noise | 3tanh5v | 0.861 | 0.626 | 27.3 | 0.248/0.191 | 0.01/0.06 | 0.00/0.00 | 0 |
| msdstrong_strong_noise | **pooled** |  |  | 20.2 |  |  |  |  |

## Headroom, held-out contexts (after the freeze)
| plant | context | J nominal | J oracle | headroom % | RMSE N/O | saturation N/O | failures N/O | fallbacks |
|---|---|---|---|---|---|---|---|---|
| msdstrong | 3sin2q | 0.497 | 0.395 | 20.5 | 0.191/0.155 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdstrong | -3.75tanh3q | 3.558 | 1.623 | 54.4 | 0.504/0.316 | 0.16/0.12 | 0.00/0.00 | 0 |
| msdstrong | q3+2.4tanh5v | 0.632 | 0.525 | 17.0 | 0.208/0.174 | 0.01/0.02 | 0.00/0.00 | 0 |
| msdstrong | -1.5sin2q+v|v| | 0.825 | 0.646 | 21.8 | 0.235/0.198 | 0.02/0.06 | 0.00/0.00 | 0 |
| msdstrong | 1.5tanh3q+3q3 | 0.484 | 0.392 | 18.9 | 0.188/0.154 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdstrong | **pooled** |  |  | 40.3 |  |  |  |  |
| pend | m1.2+fric | 0.456 | 0.443 | 2.8 | 0.165/0.165 | 0.00/0.01 | 0.00/0.00 | 0 |
| pend | m2.2 | 2.494 | 0.745 | 70.1 | 0.392/0.215 | 0.11/0.06 | 0.00/0.00 | 0 |
| pend | m0.8,g0.6 | 0.502 | 0.471 | 6.3 | 0.173/0.170 | 0.00/0.01 | 0.00/0.00 | 0 |
| pend | m1,ks2 | 0.407 | 0.389 | 4.4 | 0.163/0.154 | 0.00/0.00 | 0.00/0.00 | 0 |
| pend | m1.6,g1.5 | 0.410 | 0.406 | 1.0 | 0.156/0.157 | 0.00/0.00 | 0.00/0.00 | 0 |
| pend | **pooled** |  |  | 42.5 |  |  |  |  |
| twomass | hard,gs | 1.500 | 0.475 | 68.3 | 0.335/0.181 | 0.03/0.00 | 0.00/0.00 | 0 |
| twomass | gs- | 1.396 | 0.602 | 56.8 | 0.341/0.197 | 0.00/0.00 | 0.00/0.00 | 0 |
| twomass | m2=2 | 1.305 | 0.980 | 24.9 | 0.326/0.239 | 0.00/0.02 | 0.00/0.00 | 0 |
| twomass | sat,g0.7 | 0.671 | 0.516 | 23.1 | 0.214/0.188 | 0.01/0.00 | 0.00/0.00 | 0 |
| twomass | drag,g1.6 | 0.591 | 0.447 | 24.5 | 0.219/0.175 | 0.00/0.00 | 0.00/0.00 | 0 |
| twomass | **pooled** |  |  | 44.7 |  |  |  |  |
| cartpole | fric3,g0.7 | 0.771 | 0.513 | 33.4 | 0.243/0.173 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | m2,cub-3 | 0.808 | 0.473 | 41.4 | 0.237/0.169 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | l0.35,ks-3 | 0.544 | 0.424 | 22.1 | 0.178/0.154 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | m1.2,l1.2,polefric | 0.595 | 0.427 | 28.3 | 0.207/0.156 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | cub-3,g1.3 | 0.388 | 0.397 | -2.2 | 0.156/0.157 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | **pooled** |  |  | 28.1 |  |  |  |  |
| msdamb | boost_h | 0.410 | 0.374 | 8.7 | 0.164/0.144 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdamb | stall_h | 0.947 | 0.695 | 26.7 | 0.251/0.212 | 0.05/0.04 | 0.00/0.00 | 0 |
| msdamb | **pooled** |  |  | 21.2 |  |  |  |  |

## Headroom, remaining novelty contexts (after the freeze; pooled row covers only the listed ones)
| plant | context | J nominal | J oracle | headroom % | RMSE N/O | saturation N/O | failures N/O | fallbacks |
|---|---|---|---|---|---|---|---|---|
| msdstrong | 2.9q3 | 0.426 | 0.390 | 8.3 | 0.169/0.155 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdstrong | 2.5q3+fric | 0.480 | 0.432 | 10.0 | 0.180/0.161 | 0.00/0.01 | 0.00/0.00 | 0 |
| msdstrong | -0.6q3-1.5tanh3q | 1.409 | 0.522 | 63.0 | 0.297/0.170 | 0.11/0.02 | 0.00/0.00 | 0 |
| msdstrong | 3.4sin2q | 0.528 | 0.399 | 24.5 | 0.199/0.155 | 0.00/0.00 | 0.00/0.00 | 0 |
| msdstrong | 3sin2q+v|v| | 0.566 | 0.455 | 19.7 | 0.205/0.163 | 0.00/0.01 | 0.00/0.00 | 0 |
| msdstrong | **pooled** |  |  | 35.5 |  |  |  |  |
| pend | m1.55 | 0.676 | 0.514 | 23.9 | 0.202/0.177 | 0.02/0.01 | 0.00/0.00 | 0 |
| pend | m1.4+fric | 0.539 | 0.492 | 8.7 | 0.180/0.173 | 0.01/0.01 | 0.00/0.00 | 0 |
| pend | m0.7,g1.2 | 0.330 | 0.311 | 5.9 | 0.149/0.135 | 0.00/0.00 | 0.00/0.00 | 0 |
| pend | m2.0 | 2.116 | 0.635 | 70.0 | 0.359/0.196 | 0.12/0.03 | 0.00/0.00 | 0 |
| pend | m2.2+fric | 2.191 | 0.760 | 65.3 | 0.371/0.218 | 0.11/0.05 | 0.00/0.00 | 0 |
| pend | **pooled** |  |  | 53.7 |  |  |  |  |
| twomass | hard+ | 2.894 | 0.453 | 84.3 | 0.382/0.178 | 0.10/0.00 | 0.00/0.00 | 0 |
| twomass | hard+fric | 1.023 | 0.467 | 54.4 | 0.242/0.180 | 0.03/0.00 | 0.00/0.00 | 0 |
| twomass | soft,m0.6,g1.5 | 0.474 | 0.424 | 10.7 | 0.191/0.172 | 0.00/0.00 | 0.00/0.00 | 0 |
| twomass | hard,gs+ | 1.581 | 0.475 | 69.9 | 0.346/0.180 | 0.02/0.00 | 0.00/0.00 | 0 |
| twomass | hard,gs,fric | 1.102 | 0.493 | 55.3 | 0.310/0.183 | 0.00/0.00 | 0.00/0.00 | 0 |
| twomass | **pooled** |  |  | 67.3 |  |  |  |  |
| cartpole | m1.7,l1.05 | 0.666 | 0.460 | 31.0 | 0.218/0.168 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | m1.5,l1.0,fric | 0.625 | 0.468 | 25.1 | 0.213/0.172 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | l0.3,ks-4,g1.3 | 0.526 | 0.404 | 23.2 | 0.169/0.149 | 0.00/0.00 | 0.00/0.00 | 0 |
| cartpole | fric3.4,g0.7 | 0.872 | 0.545 | 37.5 | 0.261/0.177 | 0.00/0.01 | 0.00/0.00 | 0 |
| cartpole | fric3,g0.7,m1 | 0.895 | 0.602 | 32.8 | 0.264/0.188 | 0.00/0.02 | 0.00/0.00 | 0 |
| cartpole | **pooled** |  |  | 30.9 |  |  |  |  |

### Separation of the novelty contexts
RMS difference of the noise-free residual from context A, in weak-noise sd per output, on 2000 excitation inputs logged in A (divide by 4 for strong noise):

| plant | split | Anear | Arel | D |
|---|---|---|---|---|
| msdstrong | dev | 1.9 | 11.0 | 23.7 |
| msdstrong | heldout | 2.6 | 15.8 | 46.4 |
| pend | dev | 2.2 | 2.6 | 31.3 |
| pend | heldout | 1.5 | 1.6 | 9.6 |
| twomass | dev | 0.8 | 3.6 | 12.2 |
| twomass | heldout | 1.4 | 3.6 | 15.7 |
| cartpole | dev | 2.4 | 9.5 | 39.2 |
| cartpole | heldout | 2.0 | 8.9 | 32.4 |

## Changes after the freeze (still oracle and nominal only, no learner result seen)
1. Twomass development novelty context D was `soft,gs-` (a -0.5, s -0.5, gs -1.2). The post-freeze table showed that it is not controllable in this task: the ORACLE failed in 56 % of
   episodes and nominal in 100 %. It was replaced by `soft,m0.6,g1.5`. Held-out contexts and all other numbers are unchanged.
2. Two misleading labels were renamed: `-2.5q3` to `-0.6q3-1.5tanh3q` (msdstrong) and `m1.4,g-` to `m0.7,g1.2` (pend). Parameters are unchanged.

## Ambiguity cases
msdamb (boost, stall): identical for |u| <= 3; at u_max they differ by 51 weak-noise sd in one step. While tracking a sine, the two oracles' actions differ by 1.5 on average (u_max 6), and
by 1.7 on the 51 % of steps where the applied action is still uninformative. Knowing the context saves 10 / 14 % (step) and 35 / 86 % (sine) of the cost of planning with the other one.
A single strong action therefore resolves the ambiguity; it persists only while |u| <= 3.
msdnosep: no admissible action separates the pair. The dynamics are then identical on everything reachable, so the best actions are identical too and headroom is 0. A case that is both
inseparable under every admissible action and has different best actions cannot exist for a fixed context with a fully observed state, up to noise. This case is a null control.

## Low headroom, kept on purpose
msdstrong 2.5q3 (6.7 %), pend m0.6 and m1.0+fric (1 to 6 %), twomass drag,g0.6 (6 %). Held-out: pend except m2.2 (1 to 6 %), cartpole cub-3,g1.3 (-2 %, i.e. none).
Pooled headroom on twomass and pend is dominated by contexts where nominal MPC oscillates (hard, sat, m1.8+fric), so report per-context values too.

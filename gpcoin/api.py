"""Constructors for the common cases. Everything here is assembled from public parts; see docs/gpcoin.md."""
import numpy as np
from .models.kernels import Kernel
from .models.gp import Prior
from .models.repertoire import IndependentRepertoire
from .models.coin_memory import Retention, StateSpacePrior, constant_kernel
from .inference.coin import GPCOIN


def make_gpcoin(input_dim, noise, kernel=None, long_run=None, retention=None, bias_var=0.0, scale=1.0, stationary=False,
                capacity=256, gamma=1.0, alpha=2.0, kappa=1.0, n_histories=16, max_contexts=12, seed=0, **options):
    """GP-COIN with one evolving function per context and learned retention and drift.

    Parameters
    ----------
    input_dim : int
        Dimension d of the input xi (for dynamics: state and action, scaled to order 1).
    noise : float or array_like, shape (p,)
        Observation-noise variance of each output. Its length sets the number of outputs p.
    kernel : Kernel, optional
        Prior covariance of the part of each memory that is forgotten. Default: linear + RBF with unit variances and length scales.
        Fit it to your data scale (gpcoin.fit_prior); the defaults are only a starting point.
    long_run : Kernel, optional
        Prior covariance of the part that is kept, the function each memory decays to. Default: the same as `kernel`.
    retention : Retention, optional
        Prior of the retention per trial. Default: learned, time constants of 2 to 500 trials.
    bias_var, scale : see StateSpacePrior.
    stationary : bool
        True gives fixed functions that are never forgotten (`kernel` only); then long_run, retention and bias_var must not be given.
    capacity : int
        Samples kept per memory.
    gamma, alpha, kappa : float
        Sticky HDP: tendency to create contexts, concentration of the transitions, extra weight on staying in the same context.
    n_histories, max_contexts, seed, **options
        Passed to GPCOIN (approximation budget, cues, ablations). alpha_cue (default 25, COIN's value) sets how slowly a context's cues
        are learned: use a small value such as 0.5 if each context is expected to have one reliable cue.

    Returns
    -------
    GPCOIN
    """
    kernel = Kernel("add", input_dim) if kernel is None else kernel
    if kernel.d != input_dim: raise ValueError(f"kernel has input dimension {kernel.d}, expected {input_dim}")
    if stationary:
        if long_run is not None or retention is not None or bias_var: raise ValueError("stationary=True takes no long_run, retention or bias_var")
        prior = Prior(kernel, noise, scale)
    else:
        prior = StateSpacePrior(kernel, noise, kernel if long_run is None else long_run, retention, scale, bias_var=bias_var)
    return GPCOIN(IndependentRepertoire(prior, capacity), gamma=gamma, alpha=alpha, kappa=kappa, n_hist=n_histories,
                  max_contexts=max_contexts, seed=seed, **options)


def coin_equivalent(gamma_context=0.1, alpha_context=8.955, rho_context=0.2501, gamma_cue=0.1, alpha_cue=25.0,
                    prior_mean_retention=0.9425, prior_precision_retention=837.1 ** 2, prior_precision_drift=1.2227e3 ** 2,
                    prior_precision_bias=70.0 ** 2, sigma_process_noise=0.0089, sigma_sensory_noise=0.03, sigma_motor_noise=0.0,
                    infer_bias=False, max_contexts=10, n_retention=3, n_histories=50, seed=0, **options):
    """GP-COIN set up as the original scalar COIN model: a constant kernel, so each memory is one number.

    The parameters have the names, meaning and defaults of realtimecoin.RealTimeCOIN (prior means of drift and bias are 0).
    n_retention: grid points for the truncated-normal retention prior. Use one sample per trial:
        model.learn_trial([[0.0]], [[y]], cue=q)          no feedback: model.learn_trial([], [], cue=q)
    predict([[0.0]]) after begin_trial() is COIN's motor output (the mean) and its uncertainty.
    """
    prior = StateSpacePrior(constant_kernel(1, sigma_process_noise ** 2), sigma_sensory_noise ** 2 + sigma_motor_noise ** 2,
                            constant_kernel(1, 1 / prior_precision_drift),
                            Retention.truncated_normal(prior_mean_retention, prior_precision_retention, n_retention),
                            form="coin", bias_var=1 / prior_precision_bias if infer_bias else 0.0)
    return GPCOIN(IndependentRepertoire(prior, 10 ** 9), gamma=gamma_context, alpha=alpha_context,
                  kappa=alpha_context * rho_context / (1 - rho_context), n_hist=n_histories, max_contexts=max_contexts, seed=seed,
                  alpha_cue=alpha_cue, gamma_cue=gamma_cue, realtimecoin_start=True, **options)

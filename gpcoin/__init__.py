"""GP-COIN: contextual inference (COIN) over memories that are Gaussian processes.

Quick start
-----------
>>> import gpcoin
>>> model = gpcoin.make_gpcoin(input_dim=3, noise=[0.01])       # learned retention and drift in every context
>>> model.begin_trial(cue="red")                                 # the cue is optional
>>> mean, var = model.predict(Xs)                                # averaged over contexts
>>> model.observe(xi, y); model.end_trial()
>>> model.responsibilities(), model.memories[0].retention()

Main objects (all importable from here): GPCOIN, make_gpcoin, coin_equivalent, StateSpacePrior, Retention, COINMemory, Kernel, Prior,
IndependentRepertoire, JointRepertoire, fit_prior. Guide: docs/gpcoin.md. Names are loaded on first use, so importing gpcoin alone
does not import NumPy or numba. The matrices are small: set OMP_NUM_THREADS=1 (and OPENBLAS_/MKL_NUM_THREADS) before importing
NumPy if you run several models at once.
"""
from importlib import import_module

_WHERE = {
    "gpcoin.api": ["make_gpcoin", "coin_equivalent"],
    "gpcoin.inference.coin": ["GPCOIN"],
    "gpcoin.models.coin_memory": ["Retention", "StateSpacePrior", "COINMemory", "constant_kernel", "add_constant"],
    "gpcoin.models": ["Kernel", "zero_kernel", "Prior", "ExactMemory", "LinearMemory", "make_memory", "fast_mean", "IndependentRepertoire",
                      "JointRepertoire", "fit_prior", "fit_body_head", "fit_latent", "LatentMemory"],
    "gpcoin.control.mpc": ["Controller"],
    "gpcoin.envs.plants": ["PLANTS"],
}
_HOME = {n: m for m, names in _WHERE.items() for n in names}
__all__ = sorted(_HOME)
__version__ = "0.3.0"


def __getattr__(name):
    if name not in _HOME: raise AttributeError(f"module 'gpcoin' has no attribute {name!r}")
    try:
        value = getattr(import_module(_HOME[name]), name)
    except ModuleNotFoundError as e:
        if e.name == "numba": raise ImportError('gpcoin needs numba: pip install "realtimecoin[gp]"') from e
        raise
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

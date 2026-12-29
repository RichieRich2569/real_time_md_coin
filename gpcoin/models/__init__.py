"""Memories: kernels, GP and state-space memories, repertoires and hyperparameter fits."""
from .kernels import Kernel, zero_kernel
from .gp import Prior, ExactMemory, LinearMemory, make_memory, fast_mean, fast_mean_var
from .repertoire import IndependentRepertoire, JointRepertoire, CutMemory
from .coin_memory import Retention, StateSpacePrior, COINMemory, constant_kernel, add_constant
from .baselines import rls, pooled, RLSMemory, PooledMemory, WindowGP, ZeroMemory
from .hyper import fit_prior, fit_body_head
from .latent import fit_latent, LatentModel, LatentMemory

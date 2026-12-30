"""
inference
=========

Inference engines for WPPM.

This subpackage provides different strategies for fitting model parameters
to data and returning posterior objects.

Implementations
---------------
- MAPOptimizer : maximum a posteriori fit with Optax optimizers.
- NUTSSampler : full posterior sampling via NUTS (requires blackjax).
- BlackJAXSampler : full posterior sampling with a BlackJAX MCMC algorithm,
  e.g. HMC or MALA, at fixed settings (requires blackjax).
- LaplaceApproximation : MAP fit, then a Gaussian around it (a LaplacePosterior).
- LangevinSampler : skeleton for Langevin-based sampling (stub).

Optional dependencies
---------------------
- NUTSSampler and BlackJAXSampler require blackjax: pip install 'psyphy[sampling]'
"""

from .base import InferenceEngine
from .blackjax_sampler import BlackJAXSampler
from .langevin import LangevinSampler
from .laplace import LaplaceApproximation
from .map_optimizer import MAPOptimizer

# NUTSSampler and BlackJAXSampler import blackjax inside fit, so both classes import
# without it. A missing blackjax raises at .fit() time, with a message naming the extra.
from .nuts import NUTSSampler

__all__ = [
    "InferenceEngine",
    "MAPOptimizer",
    "NUTSSampler",
    "BlackJAXSampler",
    "LangevinSampler",
    "LaplaceApproximation",
]

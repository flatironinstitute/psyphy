"""
Noise models for the observer's internal representations.

Implements:
- GaussianNoise: default (ellipsoidal isoperformance contours)
- StudentTNoise: heavier-tailed observer variability

A noise object plugs into WPPM and draws the standard noise that the likelihood scales.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.random as jr


@dataclass
class GaussianNoise:
    """
    Standard Gaussian noise, N(0, 1) in every coordinate.

    It has no scale setting. The size of the observer's noise at a stimulus x is the
    covariance Sigma(x) of the WPPM, which the fit learns.
    """

    def log_prob(self, residual: float) -> float:
        _ = residual
        return -0.5

    def sample_standard(self, key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
        """Sample from standard Gaussian (mean=0, var=1)."""
        return jr.normal(key, shape)


@dataclass
class StudentTNoise:
    """
    Standard Student-t noise with ``df`` degrees of freedom.

    It has no scale setting. The size of the observer's noise at a stimulus x is the
    covariance Sigma(x) of the WPPM, which the fit learns.

    Parameters
    ----------
    df : float
        Degrees of freedom. Smaller values give heavier tails.
    """

    df: float = 3.0

    def log_prob(self, residual: float) -> float:
        _ = residual
        return -0.5

    def sample_standard(self, key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
        """Sample from standard Student-t (df=self.df)."""
        return jr.t(key, self.df, shape)

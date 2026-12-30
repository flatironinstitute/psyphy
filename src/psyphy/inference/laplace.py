"""
laplace.py
----------

LaplaceApproximation: a MAP fit, then a Gaussian around it.

`fit` runs a :class:`MAPOptimizer` and takes the curvature of the negative log
posterior at its result, over the same trials. It returns a
:class:`~psyphy.posterior.LaplacePosterior`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.flatten_util import ravel_pytree

from psyphy.inference.base import InferenceEngine
from psyphy.inference.map_optimizer import MAPOptimizer
from psyphy.model.likelihood.base import _P_EPS, BernoulliTaskLikelihood
from psyphy.posterior.laplace_posterior import LaplacePosterior


def _check_likelihood(likelihood) -> None:
    """Raise for a likelihood whose Gauss-Newton matrix we can't take."""
    name = type(likelihood).__name__
    if not isinstance(likelihood, BernoulliTaskLikelihood):
        raise NotImplementedError(
            "LaplaceApproximation needs a BernoulliTaskLikelihood (binary "
            f"responses), got {name}. Use NUTSSampler."
        )
    if likelihood.is_monte_carlo:
        raise NotImplementedError(
            f"LaplaceApproximation does not support {name}, a Monte Carlo "
            "likelihood (is_monte_carlo=True). In place of OddityTask use "
            "FastOddityTask, or fit with NUTSSampler."
        )


def _gauss_newton(model, params: dict, stimuli: jnp.ndarray) -> jnp.ndarray:
    """Gauss-Newton matrix of the Bernoulli likelihood, (n_params, n_params).

    G = sum over trials of w_i ∇p_i ∇p_iᵀ, with p_i = P(correct) on trial i and
    w_i = 1 / (p_i (1 - p_i)) the Fisher weight of one Bernoulli trial. This is
    the Fisher information of the responses at ``params``, so it doesn't read
    the responses themselves.
    """
    flat, unravel = ravel_pytree(dict(params))  # (n_params,)
    # the same per-trial keys as BernoulliTaskLikelihood.loglik with no key
    trial_keys = jr.split(jr.PRNGKey(0), stimuli.shape[0])  # (N, 2)

    def log_probs(v, stim, k):
        return model.likelihood.predict(unravel(v), stim, model, key=k)

    def p_correct(v, stim, k):
        return jnp.exp(log_probs(v, stim, k)[0])  # ()

    log_p, log_1mp = jax.vmap(log_probs, in_axes=(None, 0, 0))(
        flat, stimuli, trial_keys
    )  # each (N,)
    J = jax.vmap(jax.grad(p_correct), in_axes=(None, 0, 0))(
        flat, stimuli, trial_keys
    )  # (N, n_params), ∇p per trial
    # 1 / (p (1 - p)) from the logs, since 1 - p rounds badly near p = 1.
    # 0 where loglik's clip to [1e-6, 1 - 1e-6] cuts the gradient
    inside = (log_p > jnp.log(_P_EPS)) & (log_1mp > jnp.log(_P_EPS))  # (N,)
    w = jnp.where(inside, jnp.exp(-log_p - log_1mp), 0.0)  # (N,)
    return (J * w[:, None]).T @ J


def _prior_precision(model, params: dict) -> jnp.ndarray:
    """Hessian of the negative log prior, (n_params, n_params). Constant and diagonal for WPPM."""
    flat, unravel = ravel_pytree(dict(params))
    return jax.hessian(lambda v: -model.prior.log_prob(unravel(v)))(flat)


class LaplaceApproximation(InferenceEngine):
    """
    Laplace approximation: a Gaussian around the MAP.

    A psyphy :class:`InferenceEngine`. :meth:`fit` runs ``map_optimizer`` and
    returns a :class:`~psyphy.posterior.LaplacePosterior` centered on its
    result. Its precision is the Gauss-Newton matrix of the trials plus the
    prior's precision, both at the MAP.

    Parameters
    ----------
    map_optimizer : MAPOptimizer, optional
        Fits the MAP. None means ``MAPOptimizer()`` with its defaults, a new
        one per engine.

    Attributes
    ----------
    map_optimizer : MAPOptimizer
        The optimizer ``fit`` runs. After a fit it holds that fit's
        ``loss_history``.

    Notes
    -----
    Binary responses only, through a :class:`BernoulliTaskLikelihood` such as
    :class:`FastOddityTask`. ``fit`` raises ``NotImplementedError`` for a
    Monte Carlo likelihood, one with ``is_monte_carlo`` True such as
    :class:`OddityTask`, whose noise would make the posterior too narrow. Use
    :class:`FastOddityTask`, or :class:`NUTSSampler` for an OddityTask fit.

    Examples
    --------
    With ``model`` a WPPM with :class:`FastOddityTask` and ``data`` its trials:

    >>> import jax.random as jr
    >>> import psyphy as psy
    >>> engine = psy.LaplaceApproximation(map_optimizer=psy.MAPOptimizer(steps=1500))
    >>> post = engine.fit(model, data, seed=0)  # doctest: +SKIP
    >>> draws = post.sample(500, key=jr.PRNGKey(0))  # doctest: +SKIP
    >>> draws["W"].shape  # (500, *W_shape)  # doctest: +SKIP
    >>> field = psy.WPPMCovarianceField(
    ...     post, n_samples=500, key=jr.PRNGKey(1)
    ... )  # doctest: +SKIP
    """

    def __init__(self, map_optimizer: MAPOptimizer | None = None):
        if map_optimizer is None:
            map_optimizer = MAPOptimizer()  # a new one per engine
        self.map_optimizer = map_optimizer

    def fit(
        self,
        model,
        data,
        init_params: dict | None = None,
        seed: int | None = None,
    ) -> LaplacePosterior:
        """
        Fit the MAP, then a Gaussian around it over the same trials.

        Parameters
        ----------
        model : WPPM
            Model instance, with a Bernoulli task likelihood such as
            :class:`FastOddityTask`.
        data : TrialData
            Observed trials. Both the MAP fit and the curvature use them.
        init_params : dict | None, optional
            Starting parameter PyTree for the MAP fit, for example
            ``last_posterior.params`` after a new block of trials. If None,
            the MAP fit draws one from the prior with the seed.
        seed : int | None, optional
            Seed for the MAP fit. None means 0.

        Returns
        -------
        LaplacePosterior
            Mean the MAP, precision the Gauss-Newton matrix plus the prior's
            precision, ``(n_params, n_params)``.

        Raises
        ------
        NotImplementedError
            For a Monte Carlo likelihood such as :class:`OddityTask` (use
            :class:`FastOddityTask`), and for a likelihood that is not a
            :class:`BernoulliTaskLikelihood`, such as a
            :class:`GaussianTaskLikelihood`. Raised before the MAP fit runs.
        """
        _check_likelihood(model.likelihood)
        map_posterior = self.map_optimizer.fit(
            model, data, init_params=init_params, seed=seed
        )
        params = map_posterior.params
        stimuli = jnp.asarray(data.stimuli)  # (N, 2, d): slot 0 ref, slot 1 comparison
        precision = _gauss_newton(model, params, stimuli) + _prior_precision(
            model, params
        )  # (n_params, n_params)
        return LaplacePosterior(model, params, precision)

"""
laplace_posterior.py
--------------------

LaplacePosterior: a Gaussian around the MAP, returned by
:class:`~psyphy.inference.LaplaceApproximation`.
"""

from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.flatten_util import ravel_pytree


def _rotation_directions(params: Mapping) -> np.ndarray:
    """Directions in which W moves while Σ(x) stays the same.

    Rotating the embedding axis of W, U(x) -> U(x) R, leaves U Uᵀ unchanged.
    Each pair of embedding columns gives one such direction at W, so m
    embedding dimensions give m (m - 1) / 2 of them.

    Parameters
    ----------
    params : dict
        A WPPM parameter set, ``{"W": (..., d, m)}``, with no leading samples axis.

    Returns
    -------
    np.ndarray, shape (k, n_params)
        Orthonormal rows in the flattened layout of ``ravel_pytree(params)``.
        ``n_params`` is the number of entries of W. ``k`` is m (m - 1) / 2,
        less any direction that is 0 at this W (all of them at W = 0).
    """
    W = np.asarray(params["W"], np.float64)  # (..., d, m)
    m = W.shape[-1]
    zeros = jax.tree.map(jnp.zeros_like, dict(params))
    gens = []
    for a in range(m):
        for b in range(a + 1, m):
            A = np.zeros((m, m))
            A[a, b], A[b, a] = 1.0, -1.0
            step, _ = ravel_pytree({**zeros, "W": jnp.asarray(W @ A)})
            gens.append(np.asarray(step, np.float64))  # (n_params,)
    n_params = ravel_pytree(dict(params))[0].size
    if not gens:
        return np.zeros((0, n_params))
    # orthonormal basis of their span. A generator that is 0 at this W drops out
    _, s, Vt = np.linalg.svd(np.stack(gens), full_matrices=False)  # Vt (k, n_params)
    keep = s > 1e-8 * max(s.max(), 1e-300)
    return Vt[keep]


class LaplacePosterior:
    """
    Gaussian approximation of the posterior at the MAP (the Laplace approximation).

    The mean is the MAP ``params``. The precision, the inverse covariance, is a
    matrix over the flattened parameters. :meth:`sample` draws from this
    Gaussian, with no spread along the rotations of the embedding axis of W.
    These rotations leave Σ(x) unchanged only to first order, and a straight
    step along them makes every Σ(x) larger.

    Returned by ``LaplaceApproximation().fit(model, data)``, which takes the
    precision as the Gauss-Newton matrix of the trials plus the prior's
    precision.

    Parameters
    ----------
    model : WPPM
        The model the MAP was fitted to.
    params : dict
        The MAP parameter set, for WPPM ``{"W": (*W_shape)}``.
    precision : jnp.ndarray, shape (n_params, n_params)
        Inverse covariance over the parameters, in the order of
        ``jax.flatten_util.ravel_pytree(params)``. For W ``(5, 5, 2, 3)``
        (degree 0 to 4 in :math:`x_1`, the same in :math:`x_2`, :math:`d = 2`
        stimulus dimensions, :math:`m = 3` embedding dimensions), ``n_params``
        is 150. Symmetric and positive definite.

    Raises
    ------
    TypeError
        If ``model`` is a dict or ``params`` is not one, as when the two
        arguments are swapped. Pass ``LaplacePosterior(model, params, precision)``.
    ValueError
        If ``precision`` is not ``(n_params, n_params)``, or has an eigenvalue
        <= 0.

    Notes
    -----
    Implements the ParameterPosterior protocol.

    The samples don't spread along the rotations, so their covariance is not
    ``inv(precision)``.

    It stores no samples, so ``WPPMCovarianceField(posterior)`` needs
    ``n_samples`` and a key:
    ``WPPMCovarianceField(posterior, n_samples=500, key=key)``.

    Σ = U Uᵀ + λI is quadratic in W, so symmetric noise around the MAP makes Σ
    larger on average. The mean of the covariance field over the samples lies
    above Σ at the MAP.
    """

    def __init__(self, model, params, precision):
        if isinstance(model, Mapping) or not isinstance(params, Mapping):
            raise TypeError(
                "LaplacePosterior takes the model first: "
                "LaplacePosterior(model, params, precision)"
            )
        self._model = model
        self._params = params
        flat, self._unravel = ravel_pytree(dict(params))  # (n_params,)
        self._flat = flat
        n = flat.size
        precision = jnp.asarray(precision)
        if precision.shape != (n, n):
            raise ValueError(
                f"precision must have shape ({n}, {n}), one row per parameter, "
                f"got {precision.shape}."
            )
        self._precision = precision

        P = np.asarray(precision, np.float64)
        lam, V = np.linalg.eigh((P + P.T) / 2)  # ascending, (n,) and (n, n)
        if lam[0] <= 0:
            raise ValueError(
                f"precision must be positive definite, its smallest eigenvalue is "
                f"{lam[0]:.3g}."
            )
        # a step is V z / sqrt(lambda), so we keep the scaled columns of V, (n, n)
        self._scale = jnp.asarray(V / np.sqrt(lam), flat.dtype)
        Q = _rotation_directions(params) if "W" in params else np.zeros((0, n))
        self._rotations = jnp.asarray(Q, flat.dtype)  # (k, n), orthonormal rows

    @property
    def model(self):
        """The model the MAP was fitted to."""
        return self._model

    @property
    def params(self) -> dict:
        """The MAP parameter set, the mean of the Gaussian.

        Pass it as ``init_params`` to the next fit, e.g. after a new block of
        trials.
        """
        return self._params

    def sample(self, n: int, key) -> dict:
        """Draw n parameter sets from the Gaussian.

        Each draw is ``params + V z / sqrt(lambda)``, with ``lambda`` and ``V``
        the eigenvalues and eigenvectors of the precision and ``z`` standard
        normal. The component along the rotations of the embedding axis is
        then removed.

        Parameters
        ----------
        n : int
            Number of draws.
        key : jax.Array
            PRNG key for the draw.

        Returns
        -------
        dict
            Parameter PyTree with a leading axis of n.
            For WPPM: ``{"W": (n, *W_shape)}``.
        """
        z = jr.normal(key, (n, self._flat.size), self._flat.dtype)  # (n, n_params)
        steps = z @ self._scale.T  # (n, n_params)
        steps = steps - (steps @ self._rotations.T) @ self._rotations
        flat = self._flat[None] + steps  # (n, n_params)
        return jax.vmap(self._unravel)(flat)

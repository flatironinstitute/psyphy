"""
Tests for LaplaceApproximation and the LaplacePosterior it returns.

`LaplaceApproximation.fit` fits a MAP and approximates the posterior there by a
Gaussian: mean the MAP, precision the Gauss-Newton matrix G of the trials plus
the prior's precision. Its samples get no spread along the rotations of the
embedding axis of W, since Σ(x) = U Uᵀ + λI doesn't change along them.

What these pin:

1. the precision is G plus the prior, computed here a second way
2. the samples have the covariance of that Gaussian, rotations removed
3. sample shapes, and the MAP is the mean
4. the 3 raises: OddityTask, a Gaussian-response task, and a covariance field
   with no n_samples
5. every consumer of ParameterPosterior accepts a LaplacePosterior

The small model is a 2-D WPPM of basis degree 1:
W (2, 2, 2, 3) is degree 0 to 1 in x1, the same in x2, d = 2 stimulus
dimensions, m = 3 embedding dimensions, 24 numbers.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from psyphy.data import TrialData
from psyphy.inference import LaplaceApproximation, MAPOptimizer
from psyphy.model import (
    WPPM,
    FastOddityTask,
    GaussianNoise,
    OddityTask,
    Prior,
    WPPMCovarianceField,
)
from psyphy.model.likelihood import GaussianTaskLikelihood
from psyphy.posterior import (
    LaplacePosterior,
    MAPPosterior,
    ParameterPosterior,
    WPPMPredictivePosterior,
)


@pytest.fixture(autouse=True)
def _full_matmul_precision():
    """Full float32 matmuls: TF32 on Ampere+ GPUs would blur exact comparisons."""
    with jax.default_matmul_precision("float32"):
        yield


def _model(likelihood=None):
    return WPPM(
        prior=Prior(input_dim=2, basis_degree=1),
        likelihood=likelihood or FastOddityTask(),
        noise=GaussianNoise(),
    )


@pytest.fixture
def data():
    """60 trials on a grid, from arithmetic only, so CI's older JAX builds the same."""
    i = jnp.arange(60.0)
    refs = jnp.stack([jnp.cos(0.7 * i), jnp.sin(1.3 * i)], axis=1) * 0.5  # (60, 2)
    # (60, 2) unit directions
    step = jnp.stack([jnp.cos(2.1 * i), jnp.sin(2.1 * i)], axis=1)
    comps = refs + (0.02 + 0.002 * i)[:, None] * step  # (60, 2)
    # (60, 2, 2): slot 0 ref, slot 1 comparison
    stimuli = jnp.stack([refs, comps], axis=1)
    responses = (i % 3 != 0).astype(jnp.int32)[:, None]  # (60, 1), 2 of every 3 correct
    return TrialData(stimuli=stimuli, responses=responses)


@pytest.fixture
def init():
    """A start with all 3 embedding columns nonzero, from arithmetic"""
    return {"W": 0.05 * jnp.cos(jnp.arange(24.0)).reshape(2, 2, 2, 3)}


@pytest.fixture
def posterior(data, init):
    engine = LaplaceApproximation(map_optimizer=MAPOptimizer(steps=50))
    return engine.fit(_model(), data, init_params=init, seed=0)


def _precision_by_hand(model, params, data):
    """G plus the prior's precision, (24, 24), by the other form of a Bernoulli's Fisher
    information: E over the response of the outer product of the score."""
    W = params["W"]

    def log_probs(w_flat):
        p = {"W": w_flat.reshape(W.shape)}
        return jax.vmap(lambda s: model.likelihood.predict(p, s, model))(
            data.stimuli
        )  # each (60,)

    log_p, log_1mp = log_probs(W.ravel())
    J_p, J_1mp = jax.jacfwd(log_probs)(W.ravel())  # each (60, 24), ∇log p and ∇log(1-p)
    # trials where loglik's clip at 1e-6 cuts the gradient carry no information
    inside = (log_p > np.log(1e-6)) & (log_1mp > np.log(1e-6))  # (60,)
    assert 10 < int(inside.sum()) < 60  # both kinds of trial occur
    w1 = jnp.where(inside, jnp.exp(log_p), 0.0)[:, None]  # (60, 1) p
    w0 = jnp.where(inside, jnp.exp(log_1mp), 0.0)[:, None]  # (60, 1) 1 - p
    G = (J_p * w1).T @ J_p + (J_1mp * w0).T @ J_1mp  # (24, 24)
    # prior: W[i, j, :, :] ~ N(0, variance[i, j] I), so its precision is 1 / variance
    variances = model.prior._compute_W_prior_variances()  # (2, 2)
    prior_diag = jnp.broadcast_to(1.0 / variances[:, :, None, None], W.shape).ravel()
    return np.asarray(G + jnp.diag(prior_diag))


def _rotation_basis(W):
    """Orthonormal rows spanning the 3 rotations of the embedding axis, (3, 24)."""
    gens = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        A = np.zeros((3, 3))
        A[a, b], A[b, a] = 1.0, -1.0
        gens.append((np.asarray(W, np.float64) @ A).ravel())  # (24,)
    Q, _ = np.linalg.qr(np.stack(gens, axis=1))  # (24, 3)
    return Q.T


# ==============================================================================
# The Gaussian
# ==============================================================================


def test_precision_is_gauss_newton_plus_prior(posterior, data):
    """A wrong Fisher weight or a dropped prior term changes every band."""
    expected = _precision_by_hand(posterior.model, posterior.params, data)
    # entries run up to ca. 2e4. float32 reassociation leaves 4e-3 (measured),
    # and a dropped prior term moves the diagonal by >= 250, 5000 times atol
    np.testing.assert_allclose(np.asarray(posterior._precision), expected, atol=0.05)


def test_precision_is_symmetric_and_positive_definite(posterior):
    P = np.asarray(posterior._precision, np.float64)
    np.testing.assert_allclose(P, P.T, atol=1e-3)
    assert np.linalg.eigvalsh(P).min() > 0


def test_sample_covariance_is_the_inverse_precision_without_rotations(posterior):
    """The draws come from N(params, P G^-1 P), P removing the rotation directions."""
    W = posterior.params["W"]
    Q = _rotation_basis(W)  # (3, 24)
    proj = np.eye(24) - Q.T @ Q  # (24, 24)
    expected = proj @ np.linalg.inv(np.asarray(posterior._precision, np.float64)) @ proj

    draws = posterior.sample(40_000, key=jr.PRNGKey(3))["W"]  # (40000, 2, 2, 2, 3)
    steps = np.asarray(draws, np.float64).reshape(40_000, 24) - np.asarray(W).ravel()
    empirical = steps.T @ steps / 40_000  # (24, 24), mean known to be params

    rel = np.linalg.norm(empirical - expected) / np.linalg.norm(expected)
    # Monte Carlo error at 40,000 draws: 0.021 (measured). Rotations kept give 0.75,
    # sqrt(lambda) where 1 / sqrt(lambda) belongs gives ca. 6e6
    assert rel < 0.2, rel


def test_samples_do_not_move_along_the_rotations(posterior):
    """A straight step along a rotation inflates U Uᵀ, so it is projected out."""
    W = posterior.params["W"]
    Q = _rotation_basis(W)  # (3, 24)
    draws = posterior.sample(200, key=jr.PRNGKey(4))["W"]  # (200, 2, 2, 2, 3)
    steps = np.asarray(draws).reshape(200, 24) - np.asarray(W).ravel()
    along = steps @ Q.T  # (200, 3)
    spread = np.abs(steps).max()
    # float32 residue, 2.5e-7 of the largest step (measured). Kept rotations give 0.85
    assert np.abs(along).max() < 1e-5 * spread


# ==============================================================================
# Shapes and the MAP
# ==============================================================================


def test_sample_shape(posterior):
    draws = posterior.sample(500, key=jr.PRNGKey(0))
    assert draws["W"].shape == (500, 2, 2, 2, 3)
    assert draws["W"].dtype == posterior.params["W"].dtype


def test_same_key_gives_same_draws(posterior):
    a = posterior.sample(5, key=jr.PRNGKey(1))["W"]
    b = posterior.sample(5, key=jr.PRNGKey(1))["W"]
    assert jnp.array_equal(a, b)


def test_params_are_the_map_fit(data, init):
    """fit passes init_params and seed to the MAP fit and keeps its result."""
    model = _model()
    expected = MAPOptimizer(steps=50).fit(model, data, init_params=init, seed=2)
    engine = LaplaceApproximation(map_optimizer=MAPOptimizer(steps=50))
    post = engine.fit(model, data, init_params=init, seed=2)
    assert jnp.array_equal(post.params["W"], expected.params["W"])
    assert post.model is model


def test_mean_of_samples_is_the_map(posterior):
    draws = posterior.sample(20_000, key=jr.PRNGKey(5))["W"]  # (20000, 2, 2, 2, 3)
    W = posterior.params["W"]
    sd = jnp.std(draws, axis=0)  # (2, 2, 2, 3)
    # the mean is within 5 standard errors of the MAP in every entry
    assert jnp.all(jnp.abs(draws.mean(axis=0) - W) < 5 * sd / jnp.sqrt(20_000) + 1e-7)


def test_default_map_optimizer():
    engine = LaplaceApproximation()
    assert isinstance(engine.map_optimizer, MAPOptimizer)
    # 2 engines don't share one MAPOptimizer, whose loss history fit overwrites
    assert LaplaceApproximation().map_optimizer is not engine.map_optimizer


# ==============================================================================
# The 3 raises
# ==============================================================================


def test_fit_raises_for_oddity_task(data):
    """Monte Carlo noise in G makes the band too narrow, with no error."""
    with pytest.raises(NotImplementedError, match="FastOddityTask"):
        LaplaceApproximation().fit(_model(OddityTask()), data)


class _MonteCarloTask(FastOddityTask):
    """A task that says it is Monte Carlo, with no OddityTask in its ancestry"""

    is_monte_carlo = True


def test_fit_reads_the_flag_not_the_class(data):
    """A new Monte Carlo task is refused once it sets is_monte_carlo."""
    with pytest.raises(NotImplementedError, match="is_monte_carlo"):
        LaplaceApproximation().fit(_model(_MonteCarloTask()), data)


class _ContinuousTask(GaussianTaskLikelihood):
    def predict(self, params, stimuli, model, key=None):
        return jnp.sum(stimuli), jnp.array(1.0)


def test_fit_raises_for_gaussian_task_likelihood(data):
    with pytest.raises(NotImplementedError, match="BernoulliTaskLikelihood"):
        LaplaceApproximation().fit(_model(_ContinuousTask()), data)


def test_covariance_field_without_n_samples_raises(posterior):
    """The scientist picks how many samples a band is built from."""
    with pytest.raises(ValueError, match="n_samples"):
        WPPMCovarianceField(posterior)


# ==============================================================================
# Consumers of ParameterPosterior
# ==============================================================================


def test_conforms(posterior):
    assert isinstance(posterior, LaplacePosterior)
    assert isinstance(posterior, ParameterPosterior)


def test_constructor_raises_for_swapped_arguments_and_a_bad_precision(posterior):
    model, params = posterior.model, posterior.params
    with pytest.raises(TypeError, match="model first"):
        LaplacePosterior(params, model, posterior._precision)
    with pytest.raises(ValueError, match="shape"):
        LaplacePosterior(model, params, jnp.eye(3))
    with pytest.raises(ValueError, match="positive definite"):
        LaplacePosterior(model, params, -jnp.eye(24))


def test_covariance_field_from_samples(posterior):
    key = jr.PRNGKey(0)
    points = jnp.array([[0.0, 0.0], [0.5, -0.3]])  # (n_points=2, d=2)
    field = WPPMCovarianceField(posterior, n_samples=4, key=key)
    covs = field(points)  # (4, 2, 2, 2): samples, points, d, d
    assert covs.shape == (4, 2, 2, 2)

    # the same 4 draws, through the field's own entry point
    draws = posterior.sample(4, key=key)
    expected = jax.vmap(
        lambda W: jax.vmap(lambda x: posterior.model.local_covariance({"W": W}, x))(
            points
        )
    )(draws["W"])  # (4, 2, 2, 2)
    np.testing.assert_allclose(covs, expected, atol=1e-6)


def test_predictive_posterior(posterior):
    points = jnp.array([[0.0, 0.0], [0.5, -0.3]])  # (n_points=2, d=2)
    X = jnp.stack([points, points + 0.1], axis=1)  # (n_test=2, 2: ref, comparison, d=2)
    pred = WPPMPredictivePosterior(posterior, X, n_samples=3, key=jr.PRNGKey(0))
    assert pred.mean.shape == (2,)
    assert jnp.all((pred.mean > 0) & (pred.mean < 1))


def test_map_posterior_is_not_a_laplace_posterior(posterior):
    """2 classes: a MAPPosterior has no spread, a LaplacePosterior has no stored samples."""
    assert not isinstance(posterior, MAPPosterior)
    assert not hasattr(posterior, "samples")

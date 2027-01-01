"""
test_noise_models.py
--------------------

Tests for different noise models (Gaussian vs Student-t) in WPPM.
"""

import jax.numpy as jnp
import jax.random as jr
import pytest

from psyphy.data import ResponseData
from psyphy.model import (
    WPPM,
    GaussianNoise,
    OddityTask,
    OddityTaskConfig,
    Prior,
    StudentTNoise,
)


class TestNoiseModels:
    """Test that different noise models affect MC likelihood."""

    @pytest.fixture
    def model_gaussian(self):
        return WPPM(
            prior=Prior(input_dim=2, basis_degree=3),
            likelihood=OddityTask(
                config=OddityTaskConfig(num_samples=2000, bandwidth=1e-2)
            ),
            noise=GaussianNoise(),
        )

    @pytest.fixture
    def model_student_t(self):
        return WPPM(
            prior=Prior(input_dim=2, basis_degree=3),
            likelihood=OddityTask(
                config=OddityTaskConfig(num_samples=2000, bandwidth=1e-2)
            ),
            noise=StudentTNoise(df=3.0),
        )

    def test_noise_models_give_different_results(self, model_gaussian, model_student_t):
        """
        Test that Gaussian and Student-t noise produce different likelihoods.

        Student-t has heavier tails, so it should behave differently, especially
        for outliers or when discriminability is marginal.
        """
        params = model_gaussian.init_params(jr.PRNGKey(42))

        # Create a trial
        data = ResponseData()
        data.add_trial(input=(jnp.array([0.0, 0.0]), jnp.array([0.1, 0.1])), resp=1)

        # Compute likelihood with Gaussian noise
        ll_gaussian = model_gaussian.likelihood.loglik(
            params=params,
            data=data,
            model=model_gaussian,
            key=jr.PRNGKey(0),
        )

        # Compute likelihood with Student-t noise
        ll_student = model_student_t.likelihood.loglik(
            params=params,
            data=data,
            model=model_student_t,
            key=jr.PRNGKey(0),
        )

        # They should be different
        # Note: We use a large sample size to ensure difference isn't just MC noise
        assert not jnp.isclose(ll_gaussian, ll_student, rtol=1e-3), (
            f"Gaussian ({ll_gaussian}) and Student-t ({ll_student}) gave same likelihood!"
        )

    def test_student_t_heavy_tails(self, model_student_t):
        """
        Test that Student-t noise works and produces finite likelihoods.
        """
        params = model_student_t.init_params(jr.PRNGKey(0))
        data = ResponseData()
        data.add_trial(input=(jnp.array([0.0, 0.0]), jnp.array([0.5, 0.5])), resp=1)

        # Override MC fidelity for this test via task config.
        model_student_t = WPPM(
            prior=model_student_t.prior,
            likelihood=OddityTask(
                config=OddityTaskConfig(num_samples=500, bandwidth=1e-2)
            ),
            noise=model_student_t.noise,
        )
        ll = model_student_t.likelihood.loglik(
            params=params,
            data=data,
            model=model_student_t,
            key=jr.PRNGKey(0),
        )

        assert jnp.isfinite(ll)
        assert ll <= 0.0


def test_wppm_default_noise_is_gaussian():
    from psyphy.model import WPPM, GaussianNoise, OddityTask, Prior

    a = WPPM(prior=Prior(input_dim=2, basis_degree=3), likelihood=OddityTask())
    b = WPPM(prior=Prior(input_dim=2, basis_degree=3), likelihood=OddityTask())
    assert isinstance(a.noise, GaussianNoise)
    assert a.noise is not b.noise


def test_default_noise_loglik_matches_explicit_gaussian():
    import jax.numpy as jnp
    import jax.random as jr

    from psyphy.data import TrialData
    from psyphy.model import WPPM, GaussianNoise, OddityTask, Prior

    prior = Prior(input_dim=2, basis_degree=3)
    default = WPPM(prior=prior, likelihood=OddityTask())
    explicit = WPPM(prior=prior, likelihood=OddityTask(), noise=GaussianNoise())
    params = default.init_params(jr.PRNGKey(42))
    references = jnp.array([[0.0, 0.0]])  # (1, d=2)
    comparisons = jnp.array([[0.2, 0.1]])  # (1, d=2)
    data = TrialData(
        stimuli=jnp.stack([references, comparisons], axis=1),  # (1, 2, d=2)
        responses=jnp.array([1], dtype=jnp.int32),  # (1,)
    )
    ll_default = default.likelihood.loglik(
        params=params, data=data, model=default, key=jr.PRNGKey(0)
    )
    ll_explicit = explicit.likelihood.loglik(
        params=params, data=data, model=explicit, key=jr.PRNGKey(0)
    )
    assert jnp.array_equal(ll_default, ll_explicit)


def test_noise_scale_arguments_raise_type_error():
    """GaussianNoise has no sigma and StudentTNoise no scale, so each call raises."""
    with pytest.raises(TypeError):
        GaussianNoise(sigma=0.03)
    with pytest.raises(TypeError):
        StudentTNoise(df=3.0, scale=0.03)

"""
tests/test_blackjax_sampler.py
------------------------------

Tests for BlackJAXSampler, the engine that runs a BlackJAX MCMC kernel the
caller picks on psyphy's chain loop (``psyphy.inference.mcmc``).

The caller passes the algorithm and its settings, psyphy builds the kernel on
its own log density. We run 4 kernels through it: HMC, MALA, a random walk and
MCLMC. MCLMC needs a key at ``kernel.init``, so it fails if the loop drops it.
The draws go through the same downstream path as NUTS draws: ArviZ diagnostics
on Σ, the covariance field over the samples, and the ellipse plot.

Requires blackjax (``pip install 'psyphy[sampling]'``).
"""

from __future__ import annotations

import inspect
import sys

import jax.numpy as jnp
import numpy as np
import pytest

blackjax = pytest.importorskip("blackjax", reason="blackjax not installed")

from psyphy.data.dataset import TrialData  # noqa: E402
from psyphy.inference import BlackJAXSampler, NUTSSampler  # noqa: E402
from psyphy.model import WPPM, GaussianNoise, OddityTask, Prior  # noqa: E402
from psyphy.model.likelihood import OddityTaskConfig  # noqa: E402
from psyphy.posterior.mcmc_posterior import MCMCPosterior  # noqa: E402

NUM_CHAINS = 2
NUM_SAMPLES = 10
N_PARAMS = 24  # entries in W (2, 2, 2, 3)

# settings that run each kernel on the tiny model, step sizes in prior-std units
SETTINGS = {
    "hmc": {"step_size": 0.01, "num_integration_steps": 5},
    "mala": {"step_size": 0.01},
    "normal_random_walk": {"sigma": 0.05},
    "mclmc": {"L": 1.0, "step_size": 0.1},
    "nuts": {"step_size": 0.01},
}


@pytest.fixture(scope="module")
def tiny_model():
    """Degree-1 2D WPPM with 1 extra embedding dim: W (2, 2, 2, 3)."""
    return WPPM(
        prior=Prior(input_dim=2, basis_degree=1, extra_embedding_dims=1),
        likelihood=OddityTask(config=OddityTaskConfig(num_samples=5)),
        noise=GaussianNoise(),
    )


@pytest.fixture(scope="module")
def tiny_data():
    """5 trials, comparisons 0.05 from their references along the diagonal."""
    references = jnp.array(
        [[-0.4, -0.2], [-0.1, 0.3], [0.0, 0.0], [0.2, -0.3], [0.4, 0.1]]
    )  # (5, d=2)
    return TrialData(
        stimuli=jnp.stack(
            [references, references + 0.05], axis=1
        ),  # (5, K=2, d): ref, comparison
        responses=jnp.array([1, 0, 1, 1, 0], dtype=jnp.int32),
    )


def _sampler(name, **settings):
    return BlackJAXSampler(
        getattr(blackjax, name),
        settings={**SETTINGS[name], **settings},
        num_warmup=20,
        num_samples=NUM_SAMPLES,
        num_chains=NUM_CHAINS,
        show_progress=False,
    )


@pytest.fixture(scope="module")
def posterior(tiny_model, tiny_data):
    """One MALA fit shared by the module."""
    return _sampler("mala").fit(tiny_model, tiny_data, seed=3)


@pytest.mark.parametrize("name", ["hmc", "mala", "normal_random_walk", "mclmc"])
def test_kernel_returns_mcmc_posterior_with_nuts_layout(tiny_model, tiny_data, name):
    """Each kernel's draws come back (n_chains, n_samples, *W_shape), finite."""
    post = _sampler(name).fit(tiny_model, tiny_data, seed=0)
    assert isinstance(post, MCMCPosterior)
    assert post.n_chains == NUM_CHAINS
    assert post.n_draws == NUM_SAMPLES
    # (n_chains, n_samples, degree 0-1 in x1, same in x2, d=2, m=3)
    assert post.samples["W"].shape == (NUM_CHAINS, NUM_SAMPLES, 2, 2, 2, 3)
    assert bool(jnp.all(jnp.isfinite(post.samples["W"])))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("hmc", {"acceptance_rate", "is_accepted", "diverging", "energy", "n_steps"}),
        ("nuts", {"acceptance_rate", "diverging", "energy", "n_steps"}),
        ("mala", {"acceptance_rate", "is_accepted"}),
        ("normal_random_walk", {"acceptance_rate", "is_accepted"}),
        ("mclmc", set()),
    ],
)
def test_sampler_stats_keep_what_the_kernel_reports(
    tiny_model, tiny_data, name, expected
):
    """Stats are the kernel's own fields under ArviZ's names, nothing invented."""
    post = _sampler(name).fit(tiny_model, tiny_data, seed=0)
    assert set(post.sampler_stats) == expected
    for v in post.sampler_stats.values():
        assert v.shape == (NUM_CHAINS, NUM_SAMPLES)


@pytest.mark.parametrize("name", ["hmc", "nuts"])
def test_missing_inverse_mass_matrix_is_ones(tiny_model, tiny_data, monkeypatch, name):
    """HMC and NUTS get an identity mass matrix, one entry per parameter."""
    seen = {}
    real = getattr(blackjax, name)

    def spy(logdensity_fn, **settings):
        seen.update(settings)
        return real(logdensity_fn, **settings)

    monkeypatch.setattr(blackjax, name, spy)
    BlackJAXSampler(spy, SETTINGS[name], 5, 5, NUM_CHAINS, show_progress=False).fit(
        tiny_model, tiny_data
    )
    np.testing.assert_array_equal(seen["inverse_mass_matrix"], np.ones(N_PARAMS))


def test_passed_inverse_mass_matrix_is_kept(tiny_model, tiny_data, monkeypatch):
    seen = {}
    real = blackjax.hmc

    def spy(logdensity_fn, **settings):
        seen.update(settings)
        return real(logdensity_fn, **settings)

    monkeypatch.setattr(blackjax, "hmc", spy)
    imm = jnp.full(N_PARAMS, 2.0)  # (24,)
    settings = {**SETTINGS["hmc"], "inverse_mass_matrix": imm}
    BlackJAXSampler(spy, settings, 5, 5, NUM_CHAINS, show_progress=False).fit(
        tiny_model, tiny_data
    )
    np.testing.assert_array_equal(seen["inverse_mass_matrix"], imm)


def test_settings_are_not_changed_in_place(tiny_model, tiny_data):
    """Filling the mass matrix leaves the caller's dict as it was."""
    settings = dict(SETTINGS["hmc"])
    BlackJAXSampler(blackjax.hmc, settings, 5, 5, NUM_CHAINS, show_progress=False).fit(
        tiny_model, tiny_data
    )
    assert settings == SETTINGS["hmc"]


def test_unknown_setting_raises_at_fit(tiny_model, tiny_data):
    """A misspelled setting builds fine and raises from BlackJAX at fit."""
    sampler = BlackJAXSampler(
        blackjax.mala, settings={"step_sise": 0.01}, show_progress=False
    )
    with pytest.raises(TypeError, match="step_sise"):
        sampler.fit(tiny_model, tiny_data)


def test_settings_must_be_a_dict():
    """A count passed second, NUTSSampler-style, lands on settings and raises."""
    with pytest.raises(TypeError, match="settings"):
        BlackJAXSampler(blackjax.mala, 500)


@pytest.mark.parametrize("step_size", [0.0, -0.1])
def test_nonpositive_step_size_raises(step_size):
    """BlackJAX's MALA at step_size=-0.1 never moves and reports acceptance 0, no error."""
    with pytest.raises(ValueError, match="step_size must be > 0"):
        BlackJAXSampler(blackjax.mala, {"step_size": step_size})


def test_argument_order_matches_nuts_sampler():
    """num_warmup, num_samples, num_chains come in NUTSSampler's order and kind."""
    params = inspect.signature(BlackJAXSampler).parameters
    assert list(params)[:5] == [
        "algorithm",
        "settings",
        "num_warmup",
        "num_samples",
        "num_chains",
    ]
    nuts = inspect.signature(NUTSSampler).parameters
    for name in [
        "num_warmup",
        "num_samples",
        "num_chains",
        "logdensity_key_seed",
        "prior_preconditioning",
        "show_progress",
    ]:
        assert params[name].kind == nuts[name].kind, name
        assert params[name].default == nuts[name].default, name


def test_import_error_without_blackjax(tiny_model, tiny_data, monkeypatch):
    """Without blackjax, fit names the extra to install."""
    sampler = _sampler("mala")
    monkeypatch.setitem(sys.modules, "blackjax", None)
    with pytest.raises(ImportError, match="BlackJAXSampler.*psyphy\\[sampling\\]"):
        sampler.fit(tiny_model, tiny_data)


def test_same_seed_gives_same_draws(tiny_model, tiny_data, posterior):
    """seed is the only source of randomness in a fit."""
    again = _sampler("mala").fit(tiny_model, tiny_data, seed=3)
    np.testing.assert_array_equal(posterior.samples["W"], again.samples["W"])


def test_acceptance_rate_is_a_probability(posterior):
    acc = np.asarray(posterior.sampler_stats["acceptance_rate"])  # (2, 10)
    assert np.all((acc >= 0) & (acc <= 1))


def test_downstream_path_end_to_end(posterior):
    """fit -> covariance_to_arviz -> WPPMCovarianceField -> plot_ellipses.

    The same calls the NUTS tutorial makes on a NUTS posterior.
    """
    pytest.importorskip("arviz", reason="arviz not installed")
    pytest.importorskip("matplotlib", reason="psyphy[viz] not installed")
    import matplotlib.pyplot as plt

    from psyphy.model import WPPMCovarianceField, covariance_to_arviz
    from psyphy.viz import plot_ellipses

    points = jnp.array([[-0.3, -0.3], [0.0, 0.0], [0.3, 0.3]])  # (3, d=2)

    dt = covariance_to_arviz(posterior, points)
    sigma = dt["posterior"]["Sigma"]
    assert sigma.dims[:3] == ("chain", "draw", "point")
    assert sigma.shape[:3] == (NUM_CHAINS, NUM_SAMPLES, 3)
    assert "acceptance_rate" in dt["sample_stats"]

    mean_covs = WPPMCovarianceField(posterior).mean(points)  # (3, 2, 2)
    assert mean_covs.shape == (3, 2, 2)

    ax = plot_ellipses(np.asarray(points), np.asarray(mean_covs))
    assert len(ax.collections) == 1  # one field
    plt.close(ax.figure)


def test_mclmc_posterior_goes_to_arviz_without_stats(tiny_model, tiny_data):
    """A kernel that reports no stats still gives an ArviZ tree, with no sample_stats."""
    pytest.importorskip("arviz", reason="arviz not installed")
    from psyphy.model import covariance_to_arviz

    post = _sampler("mclmc").fit(tiny_model, tiny_data, seed=0)
    dt = covariance_to_arviz(post, jnp.zeros((1, 2)))  # 1 point at the origin
    assert dt["posterior"]["Sigma"].shape[:3] == (NUM_CHAINS, NUM_SAMPLES, 1)

"""
blackjax_sampler.py
-------------------

Run a BlackJAX MCMC kernel of the caller's choice on psyphy's chain loop.

The caller names the BlackJAX algorithm and its settings. psyphy builds the
kernel on the model's log density and runs it with the loop every psyphy MCMC
engine shares, in ``psyphy.inference.mcmc``: the fixed Monte Carlo key in the
log density, prior preconditioning, vmapped chains, and the returned
:class:`MCMCPosterior`.

Requires
--------
blackjax >= 1.0  (install with: pip install 'psyphy[sampling]')
"""

from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp

from psyphy.inference.base import InferenceEngine
from psyphy.inference.mcmc import (
    _fit_chains,
    _import_blackjax,
    _make_pbar,
    _run_fixed_kernel,
)
from psyphy.posterior.mcmc_posterior import MCMCPosterior

# field on a BlackJAX step's info -> ArviZ sample_stats name
_STAT_NAMES = {
    "acceptance_rate": "acceptance_rate",
    "is_accepted": "is_accepted",
    "is_divergent": "diverging",
    "energy": "energy",
    "num_integration_steps": "n_steps",
}


class BlackJAXSampler(InferenceEngine):
    r"""
    Run a BlackJAX MCMC algorithm on a psyphy model.

    Draws samples from the full posterior p(θ | data) with the BlackJAX
    algorithm passed in, e.g. HMC, MALA or a random walk, and returns an
    :class:`MCMCPosterior` with the same layout as :class:`NUTSSampler`. So
    ``covariance_to_arviz``, :class:`WPPMCovarianceField` and the plotting
    functions take its result.

    psyphy builds the kernel as ``algorithm(logdensity_fn, **settings)`` on
    the model's log posterior. The settings stay fixed for the whole run,
    burn-in included: there is no tuning. For a step size and mass matrix
    tuned during warmup, use :class:`NUTSSampler`. For another kernel, tune
    first and pass the result in ``settings``, e.g. from
    ``blackjax.mclmc_find_L_and_step_size`` for MCLMC.

    Any BlackJAX algorithm with an ``init`` and a ``step`` runs here:
    ``blackjax.hmc``, ``blackjax.nuts``, ``blackjax.mala``,
    ``blackjax.normal_random_walk``, ``blackjax.barker_proposal``,
    ``blackjax.mclmc``. Sequential Monte Carlo, variational inference,
    stochastic-gradient MCMC and elliptical slice sampling have a different
    shape and don't.

    Parameters
    ----------
    algorithm : blackjax algorithm
        The BlackJAX object itself, not called, e.g. ``blackjax.hmc``.
    settings : dict | None, default=None
        BlackJAX's arguments to ``algorithm`` other than the log density,
        spelled as in BlackJAX's docs, e.g. ``{"step_size": 0.01,
        "num_integration_steps": 10}`` for HMC. With
        ``prior_preconditioning=True`` a step size is in units of each
        parameter's prior standard deviation. For ``blackjax.hmc`` and
        ``blackjax.nuts`` a missing ``inverse_mass_matrix`` is filled with
        ones, one per parameter (24 for a ``W`` of shape (2, 2, 2, 3)). A
        setting the algorithm doesn't take raises ``TypeError`` at ``fit``.
    num_warmup : int, default=500
        Burn-in steps per chain. Their samples are thrown away.
    num_samples : int, default=1000
        Number of posterior samples per chain (after burn-in).
    num_chains : int, default=4
        Number of independent chains, run together.
    logdensity_key_seed : int, default=0
        Seed for the fixed Monte Carlo key baked into the log density. See
        :class:`NUTSSampler`.
    prior_preconditioning : bool, default=True
        If True and the model exposes ``model.prior.param_scales()`` (WPPM
        does), sample z = W / prior_std instead of W. Every coordinate then
        has the same scale a priori, and ones are a sensible mass matrix.
        The posterior holds W either way.
    show_progress : bool, default=True
        Display a tqdm progress bar. Requires `tqdm`, from the ``progress``
        extra (``pip install 'psyphy[progress]'``). Skipped without a message
        if tqdm is not installed.

    Raises
    ------
    TypeError
        If ``settings`` is not a dict.
    ValueError
        If ``settings["step_size"]`` is 0 or negative.

    Notes
    -----
    ``sampler_stats`` keeps the per-step fields the kernel reports, each shaped
    (num_chains, num_samples), under ArviZ's names:

    - ``acceptance_rate``: probability of accepting each proposed step
    - ``is_accepted``: whether the step was accepted
    - ``diverging``: whether the trajectory diverged (HMC, NUTS)
    - ``energy``: Hamiltonian energy, for ArviZ's energy plot (HMC, NUTS)
    - ``n_steps``: integration steps per sample (HMC, NUTS)

    MALA and the random walk report the first 2, MCLMC none of them. R-hat and
    effective sample size work for every kernel.

    Examples
    --------
    HMC, with the mass matrix filled in:

    >>> import blackjax  # doctest: +SKIP
    >>> from psyphy.inference import BlackJAXSampler
    >>> hmc = BlackJAXSampler(
    ...     blackjax.hmc,
    ...     settings={"step_size": 0.005, "num_integration_steps": 10},
    ...     num_warmup=500,
    ...     num_samples=1000,
    ... )  # doctest: +SKIP
    >>> hmc_posterior = hmc.fit(
    ...     model, data, init_params=map_posterior.params
    ... )  # doctest: +SKIP

    MALA and MCLMC take only their own settings:

    >>> mala = BlackJAXSampler(blackjax.mala, {"step_size": 3e-4})  # doctest: +SKIP
    >>> mclmc = BlackJAXSampler(
    ...     blackjax.mclmc, {"L": 1.0, "step_size": 0.1}
    ... )  # doctest: +SKIP
    """

    def __init__(
        self,
        algorithm,
        settings: dict | None = None,
        num_warmup: int = 500,
        num_samples: int = 1000,
        num_chains: int = 4,
        *,
        logdensity_key_seed: int = 0,
        prior_preconditioning: bool = True,
        show_progress: bool = True,
    ):
        if settings is None:
            settings = {}
        if not isinstance(settings, Mapping):
            raise TypeError(
                "settings must be a dict of BlackJAX arguments, got "
                f"{type(settings).__name__} {settings!r}. Pass num_warmup, "
                "num_samples and num_chains by name or after settings."
            )
        if "step_size" in settings and float(settings["step_size"]) <= 0:
            raise ValueError(f"step_size must be > 0, got {settings['step_size']}")
        self.algorithm = algorithm
        self.settings = dict(settings)
        self.num_warmup = int(num_warmup)
        self.num_samples = int(num_samples)
        self.num_chains = int(num_chains)
        self.logdensity_key_seed = int(logdensity_key_seed)
        self.prior_preconditioning = bool(prior_preconditioning)
        self.show_progress = bool(show_progress)

    def fit(
        self,
        model,
        data,
        init_params: dict | None = None,
        seed: int | None = None,
    ) -> MCMCPosterior:
        """
        Run the algorithm and return a posterior over model parameters.

        Parameters
        ----------
        model : WPPM
            Model instance providing log_posterior_from_data.
        data : TrialData
            Observed trials.
        init_params : dict | None, optional
            Initial parameter PyTree, shared by all chains. If None, one draw
            from the model prior with the seed. Starting from the MAP
            (``map_posterior.params``) shortens the burn-in needed.
        seed : int | None, optional
            Seed for chain initialization and sampling. None means 0.

        Returns
        -------
        MCMCPosterior
            Samples shaped (num_chains, num_samples, *param_shape), and the
            ``sampler_stats`` the kernel reports.
        """
        blackjax = _import_blackjax("BlackJAXSampler")

        def run_chains(logdensity_fn, init_position, chain_keys):
            settings = dict(self.settings)
            if (
                self.algorithm is blackjax.hmc or self.algorithm is blackjax.nuts
            ) and "inverse_mass_matrix" not in settings:
                # one entry per parameter: W (2, 2, 2, 3) -> (24,)
                n_params = sum(leaf.size for leaf in jax.tree.leaves(init_position))
                settings["inverse_mass_matrix"] = jnp.ones(n_params)
            kernel = self.algorithm(logdensity_fn, **settings)
            return _run_fixed_kernel(
                kernel,
                init_position,
                chain_keys,  # (num_chains, 2)
                num_warmup=self.num_warmup,
                num_samples=self.num_samples,
                stats_fn=_kernel_stats,
                pbar=_make_pbar(
                    self.show_progress,
                    total=1,
                    desc=f"BlackJAXSampler ({self.num_chains} chains, vmapped)",
                ),
            )

        return _fit_chains(
            model,
            data,
            init_params,
            seed,
            num_chains=self.num_chains,
            logdensity_key_seed=self.logdensity_key_seed,
            precondition=self.prior_preconditioning,
            run_chains=run_chains,
        )


def _kernel_stats(info) -> dict:
    """The per-step fields this kernel reports, under ArviZ's names."""
    return {
        arviz_name: getattr(info, field)
        for field, arviz_name in _STAT_NAMES.items()
        if hasattr(info, field)
    }

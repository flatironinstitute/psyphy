"""psyphy.model.likelihood.oddity

The three-alternative oddity task, estimated by Monte Carlo simulation.

The observer sees three stimuli, two drawn from the reference distribution and
one from the comparison, and reports the odd one out. Chance is therefore 1/3.
``OddityTaskConfig`` holds the Monte Carlo controls; it is the single source of
truth for them, so ``WPPM.predict_prob`` takes no task-specific keyword
arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import jax.random as jr

from .base import BernoulliTaskLikelihood, log_probs_from_logit


@dataclass(frozen=True, slots=True)
class OddityTaskConfig:
    """Configuration for :class:`OddityTask`.

    This is the single source of truth for MC likelihood controls.

    Attributes
    ----------
    num_samples : int
        Number of Monte Carlo samples per trial.
    bandwidth : float
        Logistic CDF smoothing bandwidth.
    default_key_seed : int
        Seed used when no key is provided (keeps behavior deterministic by
        default while allowing reproducibility control upstream).
    """

    num_samples: int = 1000
    bandwidth: float = 1e-2
    default_key_seed: int = 0

    def __post_init__(self) -> None:
        if int(self.num_samples) <= 0:
            raise ValueError(f"num_samples must be > 0, got {self.num_samples}")
        if float(self.bandwidth) <= 0:
            raise ValueError(f"bandwidth must be > 0, got {self.bandwidth}")


class OddityTask(BernoulliTaskLikelihood):
    """
    Three-alternative forced-choice oddity task (MC-based only).

    Implements the full 3-stimulus oddity task using Monte Carlo simulation:
        - Samples three internal representations per trial (z0, z1, z2)
        - Uses proper oddity decision rule with three pairwise distances

    Notes
    -----
    MC simulation in loglik() (full 3-stimulus oddity):
        1. Sample three internal representations: z_ref, z_refprime ~ N(ref, Σ_ref), z_comparison ~ N(comparison, Σ_comparison)
        2. Compute average covariance: Σ_avg = (2/3) Σ_ref + (1/3) Σ_comparison
        3. Compute three pairwise Mahalanobis distances:
           - d^2(z_ref, z_refprime) = distance between two reference samples
           - d^2(z_ref, z_comparison) = distance from ref to comparison
           - d^2(z_refprime, z_comparison) = distance from reference_prime to comparison
        4. Apply oddity decision rule: delta = min(d^2(z_ref,z_comparison), d^2(z_refprime,z_comparison)) - d^2(z_ref,z_refprime)
        5. Logistic smoothing: P(correct) ~ logistic.cdf(delta / bandwidth)
        6. Average over samples, in log space

    Examples
    --------
    >>> from psyphy.model.likelihood import OddityTask
    >>> from psyphy.model.likelihood import OddityTaskConfig
    >>> from psyphy.model import WPPM, Prior
    >>> from psyphy.model.noise import GaussianNoise
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>>
    >>> # Create task and model (task-owned MC controls)
    >>> likelihood = OddityTask(
    ...     config=OddityTaskConfig(num_samples=1000, bandwidth=1e-2)
    ... )
    >>> model = WPPM(
    ...     prior=Prior(input_dim=2),
    ...     likelihood=likelihood,
    ...     noise=GaussianNoise(),
    ... )
    >>> params = model.init_params(jr.PRNGKey(0))

    >>> # MC simulation, one trial
    >>> from psyphy.data.dataset import ResponseData
    >>> ref = jnp.array([0.0, 0.0])  # (2,)
    >>> comparison = jnp.array([0.1, 0.0])  # (2,)
    >>> data = ResponseData()
    >>> data.add_trial((ref, comparison), resp=1)
    >>> ll_mc = likelihood.loglik(params, data, model, key=jr.PRNGKey(42))
    >>> ll_mc.shape
    ()
    """

    #: ``predict`` averages over simulated samples, so its value depends on the key.
    is_monte_carlo: ClassVar[bool] = True

    def __init__(self, config: OddityTaskConfig | None = None) -> None:
        # No analytical parameters in MC-only mode.
        self.config = config or OddityTaskConfig()

    def predict(
        self,
        params: Any,
        stimuli: jnp.ndarray,  # (k_stimuli, dimensions)
        model: Any,
        key: Any = None,
    ) -> tuple[jnp.ndarray, ...]:
        """Return log p(correct) and log p(incorrect) for a single (ref, comparison)
        trial, via MC simulation.

        MC controls (``num_samples``, ``bandwidth``) are read from
        :class:`OddityTaskConfig`. Pass ``key`` to control randomness; when
        None, ``config.default_key_seed`` is used.
        """
        num_samples = int(self.config.num_samples)
        bandwidth = float(self.config.bandwidth)
        if key is None:
            key = jr.PRNGKey(int(self.config.default_key_seed))

        ref = stimuli[0, :]
        comparison = stimuli[1, :]

        return self._simulate_trial_mc(
            params=params,
            ref=ref,
            comparison=comparison,
            model=model,
            num_samples=num_samples,
            bandwidth=bandwidth,
            key=key,
        )

    def _simulate_trial_mc(
        self,
        params: Any,
        ref: jnp.ndarray,
        comparison: jnp.ndarray,
        model: Any,
        num_samples: int,
        bandwidth: float,
        key: Any,
    ) -> tuple[jnp.ndarray, ...]:
        """
        Simulate a single 3-stimulus oddity trial via Monte Carlo.

        This implements the FULL oddity task where the observer sees three stimuli:
        two identical references and one comparison. The task is to identify which
        stimulus is the "odd one out" (the comparison).

        Parameters
        ----------
        params : Any
            Model parameters as expected by ``model._compute_sqrt``.
        ref : jnp.ndarray, shape (input_dim,)
            Reference stimulus (2 samples represented)
        comparison : jnp.ndarray, shape (input_dim,)
            Probe stimulus (1 sample represented, the "odd one out")
        model : WPPM
            Model instance providing covariance structure and ``model.noise``.
        num_samples : int
            Number of Monte Carlo samples for estimating P(correct)
        bandwidth : float
            Logistic smoothing parameter (controls decision sharpness)
        key : PRNGKey
            JAX random key for sampling

        Returns
        -------
        log_p : jnp.ndarray, shape ()
            log of the estimated P(correct) for this trial
        log_1mp : jnp.ndarray, shape ()
            log of the estimated P(incorrect)

        Notes
        -----
        **Full 3-stimulus oddity task algorithm:**

        1. Sample three internal representations:
           - z_ref, z_refprime ~ N(ref, Σ_ref)     [two samples from reference]
           - z_comparison ~ N(comparison, Σ_comparison)        [one sample from comparison]

        2. Compute covariance for distance metric:
           - Σ_avg = (2/3) * Σ_ref + (1/3) * Σ_comparison
           - Weighted by stimulus frequency (2 references, 1 comparison)

        3. Compute three pairwise Mahalanobis distances:
           - d^2(z_ref, z_refprime) = (z_ref - z_refprime).T @ Σ_avg^{-1} @ (z_ref - z_refprime)  [ref vs reference_prime]
           - d^2(z_ref, z_comparison) = (z_ref - z_comparison).T @ Σ_avg^{-1} @ (z_ref - z_comparison)  [ref vs comparison]
           - d^2(z_refprime, z_comparison) = (z_refprime - z_comparison).T @ Σ_avg^{-1} @ (z_refprime - z_comparison)  [reference_prime vs comparison]

        4. Decision rule (correct response):
           - The comparison (z_comparison) is the odd one if it's farther from BOTH ref and reference_prime
             than ref and reference_prime are from each other
           - delta = min(d^2(z_ref,z_comparison), d^2(z_refprime,z_comparison)) - d^2(z_ref,z_refprime)
           - delta > 0 indicates correct identification of comparison as odd

        5. Smooth decision with logistic CDF:
           - P(correct | sample) \approx sigmoid(delta / bandwidth)
           - Approximates noisy threshold decision

        6. Monte Carlo average:
           - P(correct) \approx mean over num_samples
           - in log space: log P(correct) = logsumexp(log sigmoid(delta / bandwidth)) - log(num_samples),
             and the same with -delta for log P(incorrect)

        """
        input_dim = ref.shape[0]

        # ========================================================================
        # STEP 1: Compute covariance structures at ref and comparison locations
        # ========================================================================

        # Spatially-varying covariance
        # Compute U matrices that define covariances at each location
        # These U matrices define the two distributions:

        # U_ref defines DISTRIBUTION 1 covariance: Σ_ref = U_ref @ U_ref.T + diag_term * I
        U_ref = model._compute_sqrt(params, ref)  # (input_dim, embedding_dim)

        # U_comparison defines DISTRIBUTION 2 covariance: Σ_comparison = U_comparison @ U_comparison.T + diag_term * I
        U_comparison = model._compute_sqrt(
            params, comparison
        )  # (input_dim, embedding_dim)

        # Diagonal noise term (small regularization, same for both distributions)
        diag_term = model.diag_term
        sqrt_diag = jnp.sqrt(diag_term)

        # ========================================================================
        # STEP 2: Sample internal representations (3 samples from 2 distributions)
        # ========================================================================
        # Split random key: 3 for embedding samples + 3 for diagonal noise
        keys = jr.split(key, 6)

        # manual sampling using reparameterization trick
        # Covariance structure: Σ = U @ U.T + diag_term * I
        # Reparameterization: z = n_embed @ U.T + mean + sqrt(diag_term) * n_diag

        embed_dim = U_ref.shape[1]  # type: ignore

        # Samples from standard normal  (will be transformed to our target distributions 1 and 2)
        n_ref_embed = model.noise.sample_standard(keys[0], (num_samples, embed_dim))
        n_refprime_embed = model.noise.sample_standard(
            keys[1], (num_samples, embed_dim)
        )
        n_comparison_embed = model.noise.sample_standard(
            keys[2], (num_samples, embed_dim)
        )

        # Sample diagonal noise (independent across dimensions)
        n_ref_diag = model.noise.sample_standard(keys[3], (num_samples, input_dim))
        n_refprime_diag = model.noise.sample_standard(keys[4], (num_samples, input_dim))
        n_comparison_diag = model.noise.sample_standard(
            keys[5], (num_samples, input_dim)
        )

        # =================================================================
        # SAMPLING: Transform standard normals to samples from our 2 distributions
        # =================================================================

        # SAMPLE 1 & 2: From DISTRIBUTION 1 (Reference), z_ref ~ N(ref, Σ_ref)
        # Both z_ref and z_refprime sampled from N(ref, Σ_ref)
        # where Σ_ref = U_ref @ U_ref.T + diag_term * I
        z_ref = n_ref_embed @ U_ref.T + ref[None, :] + sqrt_diag * n_ref_diag  # type: ignore
        #       ^^^^^^        ^^^^^       ^^^^^^^
        #       |                |          |
        #       |                |          +--- MEAN: ref (same for z_ref and z_refprime)
        #       |                +--- COVARIANCE: Uses U_ref (defines Σ_ref)
        #       +--- Independent noise (different from z_refprime, but same distribution)

        #  z_refprime ~ N(ref, Σ_ref)
        z_refprime = (
            n_refprime_embed @ U_ref.T + ref[None, :] + sqrt_diag * n_refprime_diag
        )  # type: ignore
        #              ^^^^^                   ^^^^      ^^^^^^^^^^
        #              |                     |          |
        #              |                     |          +--- MEAN: ref (SAME as z_ref!)
        #              |                     +--- COVARIANCE: Uses U_ref (SAME as z_ref!)
        #              +--- Independent noise (different from z_ref)

        # SAMPLE 3: From DISTRIBUTION 2 (Probe), z_comparison ~ N(comparison, Σ_comparison)
        # z_comparison sampled from N(comparison, Σ_comparison)
        # where Σ_comparison = U_comparison @ U_comparison.T + diag_term * I
        z_comparison = (
            n_comparison_embed @ U_comparison.T
            + comparison[None, :]
            + sqrt_diag * n_comparison_diag
        )  # type: ignore
        #         ^^^^^^^^        ^^^^^^        ^^^^^^^^^^
        #         |               |             |
        #         |               |             +--- MEAN: comparison (DIFFERENT from ref!)
        #         |               +--- COVARIANCE: Uses U_comparison (DIFFERENT from U_ref!)
        #         +--- independent noise (different distribution from z_ref and z_refprime)

        # ========================================================================
        # STEP 3: Compute average covariance for Mahalanobis distance
        # ========================================================================
        # we need a single covariance matrix for computing Mahalanobis distances
        # Weight by frequency: we sampled 2 times from N(ref, Σ_ref) and 1 time from N(comparison, Σ_comparison)
        # -> so we use weights (2/3) for reference distribution and (1/3) for comparison distribution

        # Construct full covariances from U matrices
        # Σ_ref = U_ref @ U_ref.T + diag_term * I  (covariance of DISTRIBUTION 1)
        Sigma_ref_full = U_ref @ U_ref.T + diag_term * jnp.eye(input_dim)  # type: ignore

        # Σ_comparison = U_comparison @ U_comparison.T + diag_term * I  (covariance of DISTRIBUTION 2)
        Sigma_comparison_full = U_comparison @ U_comparison.T + diag_term * jnp.eye(
            input_dim
        )  # type: ignore

        # Weighted average: (2/3) * Σ_ref + (1/3) * Σ_comparison
        Sigma_avg = (2.0 / 3.0) * Sigma_ref_full + (1.0 / 3.0) * Sigma_comparison_full
        #           ^^^^^^^                         ^^^^^^^
        #           2 samples from ref               1 sample from comparison

        # ========================================================================
        # STEP 4: Compute three pairwise Mahalanobis distances
        # ========================================================================
        # difference vectors for all sample pairs, all of shape (num_samples, input_dim)
        diff_ref_refprime = z_ref - z_refprime  # distance ref to reference_prime
        diff_ref_comparison = z_ref - z_comparison  # distance ref to comparison
        diff_refprime_comparison = (
            z_refprime - z_comparison
        )  # distance reference_prime to comparison

        # Mahalanobis distance formula: d^2(x) = x^T @ Σ^{-1} @ x, where x is the difference vector, e.g., (z_ref - z_refprime)
        # We compute this efficiently without explicit matrix inversion.

        # Mathematical trick:
        # 1. Let y = Σ^{-1} @ x
        # 2. Then Σ @ y = x  (linear system)
        # 3. We find y using jnp.linalg.solve(Σ, x), which is O(D^3) but numerically stable.
        # 4. then, d^2 = x^T @ y = dot(x, y)

        # Stack differences for batch processing: (3, num_samples, input_dim)
        diffs_stacked = jnp.stack(
            [diff_ref_refprime, diff_ref_comparison, diff_refprime_comparison], axis=0
        )

        # Vectorized Solve via vmap:
        # We apply solve(Sigma_avg, d.T) to each of the 3 difference sets.
        # - Input d: (num_samples, input_dim)
        # - d.T: (input_dim, num_samples) -> acts as a batch of column vectors
        # - solve(Sigma, d.T): Solves Σ y_i = x_i for all i simultaneously.
        # - Result 'solved': (3, input_dim, num_samples) containing the vectors Σ^{-1} x
        solved = jax.vmap(lambda d: jnp.linalg.solve(Sigma_avg, d.T))(diffs_stacked)

        # Compute Dot Products: x^T @ y
        # We perform element-wise multiplication and sum over dimensions.
        # - diff_ref_refprime: x (num_samples, input_dim)
        # - solved[0].T: y (num_samples, input_dim)
        # - sum(x * y, axis=1): equivalent to dot product for each sample
        d_sq_ref_reference_prime = jnp.sum(
            diff_ref_refprime * solved[0].T, axis=1
        )  # (num_samples,)
        d_sq_ref_comparison = jnp.sum(
            diff_ref_comparison * solved[1].T, axis=1
        )  # (num_samples,)
        d_sq_refprime_comparison = jnp.sum(
            diff_refprime_comparison * solved[2].T, axis=1
        )  # (num_samples,)

        # ========================================================================
        # STEP 5: apply oddity decision rule
        # ========================================================================
        # Correct response: comparison (z_comparison) is farther from BOTH ref and reference_prime than they are from each other
        # delta > 0 means: min[d(z_ref,z_comparison), d(z_refprime,z_comparison)] > d(z_ref,z_refprime)
        # -> z_comparison is the outlier

        #
        delta = (
            jnp.minimum(d_sq_ref_comparison, d_sq_refprime_comparison)
            - d_sq_ref_reference_prime
        )  # (num_samples,)

        # ========================================================================
        # STEP 6: Smooth decision with logistic CDF
        # ========================================================================
        # Logistic CDF approximates a noisy threshold decision
        # bandwidth controls decision noise:
        #   - small bandwidth (~1e-3): sharp threshold (nearly deterministic)
        #   - large bandwidth (~5e-2): smooth, gradual transition
        # P(correct | delta) \approx sigmoid(delta / bandwidth)
        # we keep the log of both outcomes: log sigmoid(z) and log sigmoid(-z)

        log_p_per_sample, log_1mp_per_sample = log_probs_from_logit(
            delta / bandwidth
        )  # each (num_samples,)

        # ========================================================================
        # STEP 7: Monte Carlo average
        # ========================================================================
        # by law of large numbers: mean(samples) -> E[P(correct)]
        # in log space: log mean(p_i) = logsumexp(log p_i) - log(num_samples)
        # no P(correct) is formed, so log P(incorrect) stays exact near P = 1
        log_n = jnp.log(num_samples)
        log_p = jax.scipy.special.logsumexp(log_p_per_sample) - log_n
        log_1mp = jax.scipy.special.logsumexp(log_1mp_per_sample) - log_n
        return (log_p, log_1mp)

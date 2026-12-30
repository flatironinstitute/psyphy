"""
psyphy
======

Psychophysical modeling and adaptive trial placement.

This package implements the Wishart Process Psychophysical Model (WPPM)
with modular components for priors, task likelihoods, and noise models,
which can be fitted to incoming subject data and used to adaptively
select new trials to present to the subject next.
This is useful for efficiently estimating psychophysical parameters
(e.g. threshold contours) with minimal trials.

----------------------------------------------------------------------
Workflow
----------------------------------------------------------------------

Core design
-----------
1. WPPM (model/wppm.py):
   - Structural definition of the psychophysical model.
   - Maintains parameterization of local covariance fields.
   - Computes discriminability between stimuli.
   - Delegates trial likelihoods and predictions to the task.

2. Prior (model/prior.py):
   - Defines the distribution over model parameters.
   - WPPM: structured prior over basis weights and
     decay_rate-controlled covariance fields.

3. TaskLikelihood (model/likelihood/):
   - Encodes the psychophysical decision rule.
   - WPPM: loglik and predict implemented via Monte Carlo
     observer simulations, using the noise model explicitly.
   - FastOddityTask: the same quantity from a network fitted
     to that simulation, the same value for every PRNG key.

4. NoiseModel (model/noise.py):
   - Defines the distribution of internal representation noise.
   - WPPM: GaussianNoise or StudentTNoise option.

Unified import style
--------------------
Every public name is at the top level:
  import psyphy as psy
  model = psy.WPPM(prior=psy.Prior(), likelihood=psy.OddityTask(), noise=psy.GaussianNoise())
  map_estimate = psy.MAPOptimizer(steps=600).fit(model=model, data=data, seed=4)
  sampler = psy.NUTSSampler(num_warmup=200, num_samples=500, num_chains=4)
  psy.plot_ellipses(centers=centers, covs=covs, ax=ax)

The subpackage paths (psyphy.model, psyphy.inference, psyphy.posterior,
psyphy.viz, ...) reach the same objects.

Data flow
---------
- A ResponseData object (psyphy.data) contains trial stimuli and responses.
- WPPM.init_params(prior) samples parameter initialization.
- Inference engines optimize the log posterior:
      log_posterior = task.loglik(params, data, model=WPPM, noise=NoiseModel)
                    + prior.log_prob(params)
- Posterior predictions (p(correct), threshold ellipses) are always obtained
  through WPPM delegating to TaskLikelihood.

Extensibility
-------------
- To add a new task: subclass TaskLikelihood, implement predict/loglik.
- To add a new noise model: subclass NoiseModel, implement logpdf/sample.



----------------------------------------------------------------------
"""

from . import data as data
from . import inference as inference
from . import model as model
from . import posterior as posterior
from . import trial_placement as trial_placement
from . import utils as utils
from . import viz as viz
from .data import ResponseData, TrialBatch, TrialData
from .inference import (
    BlackJAXSampler,
    InferenceEngine,
    LangevinSampler,
    LaplaceApproximation,
    MAPOptimizer,
    NUTSSampler,
)
from .model import (
    WPPM,
    CredibleBand,
    FastOddityTask,
    GaussianNoise,
    Model,
    OddityTask,
    OddityTaskConfig,
    Prior,
    StudentTNoise,
    TaskLikelihood,
    WPPMCovarianceField,
    contour_radii,
    covariance_to_arviz,
)
from .model.likelihood import (
    BernoulliTaskLikelihood,
    GaussianTaskLikelihood,
    TrainedNetwork,
    align_displacement_2d,
    log_probs_from_logit,
    normalize_by_noise,
    oddity_features,
    save_network,
)
from .posterior import (
    LaplacePosterior,
    MAPPosterior,
    MCMCPosterior,
    ParameterPosterior,
    ParameterSource,
    PredictivePosterior,
    ThresholdConfig,
    WPPMPredictivePosterior,
)
from .trial_placement import GridPlacement, SobolPlacement
from .utils import chebyshev_basis
from .viz import auto_scale, ellipse_segments, plot_ellipses

__all__ = [
    # Model
    "WPPM",
    "Model",
    "Prior",
    "WPPMCovarianceField",
    "CredibleBand",
    "contour_radii",
    "covariance_to_arviz",
    "GaussianNoise",
    "StudentTNoise",
    # Task likelihoods
    "TaskLikelihood",
    "BernoulliTaskLikelihood",
    "GaussianTaskLikelihood",
    "OddityTask",
    "OddityTaskConfig",
    "FastOddityTask",
    "TrainedNetwork",
    "save_network",
    "log_probs_from_logit",
    "normalize_by_noise",
    "align_displacement_2d",
    "oddity_features",
    # Inference
    "InferenceEngine",
    "MAPOptimizer",
    "NUTSSampler",
    "BlackJAXSampler",
    "LangevinSampler",
    "LaplaceApproximation",
    # Posteriors
    "ParameterSource",
    "ParameterPosterior",
    "MAPPosterior",
    "MCMCPosterior",
    "LaplacePosterior",
    "PredictivePosterior",
    "WPPMPredictivePosterior",
    "ThresholdConfig",
    # Data
    "ResponseData",
    "TrialBatch",
    "TrialData",
    # Plotting
    "plot_ellipses",
    "ellipse_segments",
    "auto_scale",
    # Trial placement and utilities
    "GridPlacement",
    "SobolPlacement",
    "chebyshev_basis",
    # Subpackages
    "model",
    "inference",
    "posterior",
    "trial_placement",
    "utils",
    "data",
    "viz",
]

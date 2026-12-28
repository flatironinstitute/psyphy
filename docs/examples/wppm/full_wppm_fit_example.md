# Full WPPM fit (end-to-end): simulated 2D data

This tutorial explains how to use the Wishart Psychophysical Process Model (WPPM) end to end:
> You can treat this as a ``recipe'' for using the Wishart Psychophysical Process Model (WPPM) in your own project: build a model, initialize parameters, fit the model, and visualize the fitted covariance field.

This tutorial explains the example that can be found and run
 [`full_wppm_fit_example.py`](https://github.com/flatironinstitute/psyphy/blob/main/docs/examples/wppm/full_wppm_fit_example.py) and exposes key code snippets.



### Notes on runtime, hardware, and key hyperparameters

Runtime depends heavily on your device and on a few computation-driving hyperparameters (see below).
- GPU (A100 40GB): With the default settings below, the script runs in ~3 minutes.
- CPU: To make the script practical on CPU, reduce `MC_SAMPLES` aggressively (e.g., to 5-20) and `NUM_TRIALS_Per_Ref` and shorten the **optimizer** run (reduce `num_steps`). These two knobs usually give the biggest speedups.
- Apple Silicon / MPS: With the current configuration, the script takes 1h 45 min on CPU (M5 Max, 64 GB)

#### Default compute settings (GPU)
```python
NUM_GRID_PTS = 10  # Number of reference points over stimulus space.
MC_SAMPLES = 500  # Number of Monte Carlo samples per trial in the likelihood.
NUM_TRIALS_Per_Ref = 4000  # Total number of trials in the simulated dataset per Grid/ref point.
# optimizer:
num_steps = 2000
```


### What the [script](https://github.com/flatironinstitute/psyphy/blob/main/docs/examples/wppm/full_wppm_fit_example.py) does in a nutshell
- **Task:** Fit a *spatially varying covariance field* $\Sigma(x)$ over a 2D stimulus space $x \in [-1,1]^2$ using the **Wishart Process Psychophysical Model (WPPM)**.
- **Data:** synthetic oddity-task responses simulated from a ``ground-truth'' WPPM.
- **Inference:** MAP (maximum a posteriori) optimization of the WPPM parameters.



---

## What the Wishart Psychophysical Process Model (WPPM) is in a nutshell

WPPM defines a *covariance matrix field* $\Sigma(x)$ over stimulus space (e.g. color represented in RGB). Intuitively, $\Sigma(x)$ describes the observer's internal noise around stimulus $x$, and we draw it as its 1-standard-deviation ellipse. A comparison on that ellipse is picked out in the oddity task ca. 40% of the time (chance is 33%). So the threshold at 66.7% correct lies about 2.5 times further out.


The model represents $\Sigma(x)$ as

$$
\Sigma(x) = U(x)U(x)^\top + \varepsilon I,
$$

where $U(x)$ is a smooth, basis-expanded matrix-valued function and $\varepsilon$ is a small diagonal "jitter" (`diag_term`) to avoid numerical issues. Alternatively, in Gaussian Process (GP) terms, you can think of $U(x)$ defining a GP in weight space, i.e., a "Bayesian linear model".

A psychophysical task model (here: `OddityTask`) uses $\Sigma$ to compute probability of a correct response on each trial, and [`MAPOptimizer`](../../reference/inference.md#psyphy.inference.MAPOptimizer) fits WPPM parameters by maximizing

\[
\log p(W \mid \mathcal{D}) = \log p(\mathcal{D} \mid W) + \log p(W).
\]

For more details on the psychophysical task used in this example as well as some more details on the model, please check out the paper by [Hong et al. (2025)](https://elifesciences.org/reviewed-preprints/108943).

>The most important thing to keep in mind is that the **task** used in the experiment (with humans) implicitly defines the **likelihood**. So, in this context, you can think of task and likelihood as interchangeable.

---
## Step 0 -- Load data

For OddityTask, we store trials as (ref, comparison) even though the task involves three items, since the assumed stimulus triplet is (ref, ref, comparison), i.e., ref, ref represent two samples from the distribution over ref.

```python title="Load data"
--8<-- "docs/examples/wppm/full_wppm_fit_example.py:data"
```

Note on data used in this script: here, we simulate data (and hence have a ground truth to compare against). To see how to conveniently simulate data yourself, check out the [script](https://github.com/flatironinstitute/psyphy/blob/main/docs/examples/wppm/full_wppm_fit_example.py)

### 2 ways of representing data in `psyphy` (important)
`psyphy` provides two containers for trial data (defined in [`src/psyphy/data/dataset.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/data/dataset.py)):

**[`TrialData`](../../reference/data.md#psyphy.data.TrialData) (compute-first; used for fitting):**

- The batched input likelihood evaluation and optimizers (e.g., MAPOptimizer.fit(...)) expect.
It holds JAX arrays:

   - stimuli: (N, K, d)
   - responses: (N, R)
   - context: (N, C) (optional)

where $N$ is the number of trials, $K$ is the number of distinct stimuli per trial (e.g. K=2 in the Oddity task: reference and comparison), $d$ is the stimulus space dimensionality, $R$ is the number of response channels, and $C$ is the number of context channels.

Context is an optional attribute which is intended to track task-wide features that vary across trials which might condition likelihoods. For example, physiological metrics like pupil dilation could be included as context. psyphy does not yet have inbuilt uses for context.

**[`ResponseData`](../../reference/data.md#psyphy.data.ResponseData) (collection/I/O-first; convenient for experiments):**
- A Python-friendly log (stores trials in lists) designed for incremental collection, saving/loading (e.g., CSV), and adaptive experiments but expensive for computation

#### Typical workflow:
Avoid repeatedly converting Python lists -> JAX arrays inside tight loops.

- If you're doing online fitting with adaptive trial placement, it's usually better to:
- collect trials in ResponseData (easy incremental updates).
- then convert to `TrialData` with `to_trial_data()` when you're ready to fit/evaluate a model once or in batches (e.g. every K trials) before running expensive optimization.


Note that here, we simulate data, for details check out [`full_wppm_fit_example.py`](full_wppm_fit_example.py) directly resulting in a `TrialData` object.


---

## Step 1: Define the prior (how weights are distributed initially)

The WPPM parameters are basis weights stored as a dict:

- `params = {"W": W}`

where `W` is a tensor of Chebyshev-basis coefficients.


### Prior distribution over weights:

`Prior.sample_params(key)` samples weights `W` from a **zero-mean Gaussian** with a *degree-dependent variance*.

For 2D, the weight tensor shape is

\[
W \in \mathbb{R}^{(d+1) \times (d+1) \times D \times E},
\]

where:

- $d$ = `basis_degree`

      - -> we're representing a function using a Chebyshev expansion with terms up to degree `basis_degree`, which is 4 here

      - T_0(x), T_1(x), T_2(x), T_3(x), T_4(x)
- $D$ = `input_dim` (here 2)
- $E$ = `embedding_dim = input_dim + extra_embedding_dims`

The prior variance decays with basis "total degree". In code:

- `Prior._compute_basis_degree_grid()` constructs degrees $i+j$ (2D) or $i+j+k$ (3D).
- `Prior._compute_W_prior_variances()` returns

\[
\sigma^2_{ij} = \texttt{variance_scale} \cdot (\texttt{decay_rate})^{(i+j)}.
\]

- `Prior.sample_params(...)` then samples

\[
W_{ijde} \sim \mathcal{N}(0, \sigma^2_{ij}).
\]

This is the state of the WPPM: **before any data**, WPPM draws smooth random fields because high-frequency coefficients are shrunk by the decay.


---


```python title="Ground-truth model + prior sample"
--8<-- "docs/examples/wppm/full_wppm_fit_example.py:truth_model"
```



### A convenient way to evaluate the covariance field $\Sigma(x)$

```python title="Covariance field evaluation, here Prior"
--8<-- "docs/examples/wppm/full_wppm_fit_example.py:prior"
```
<div align="center">
    <picture>
    <img align="center" src="../plots/prior_sample.png" width="600"/>
    </picture>
    <p><em>A sample from the prior</em></p>
</div>
To see how we generate the covariance field figures, check out the plotting code in this [script](https://github.com/flatironinstitute/psyphy/blob/main/docs/examples/wppm/full_wppm_fit_example.py), which reproduces the figures in this tutorial.

---

## Step 2: Build the model (WPPM + task + noise)

Like good Bayesians, we build a model by combining a **prior** and a **likelihood**.


In `psyphy`, `model` acts as a container for both

- Prior-specific hyperparameters, owned by the [`Prior`](../../reference/model.md#psyphy.model.Prior).

- Likelihood-specific hyperparameters are owned by the `Task`

- The `model` also takes compute-specific arguments such as diag_term, which improves numerical stability by encouraging positive-definite matrices.

```python title="Model definition"
--8<-- "docs/examples/wppm/full_wppm_fit_example.py:build_model"
```

---

## Step 3: Fit with MAP optimization

We obtain a MAP estimate over weights $W$ by computing the negative log likelihood using
SGD + momentum:


```python title="Fitting with psyphy (MAPOptimizer)"
--8<-- "docs/examples/wppm/full_wppm_fit_example.py:fit_map"
```

### What is being optimized

We compute a MAP estimate of weights $W$:

\[
W_\text{MAP} = \arg\max_{W} \big[\log p(\mathcal{D}\mid W) + \log p(W)\big].
\]

- $\log p(W)$ is from `Prior.log_prob(params)` (see `prior.py`).
- $\log p(\mathcal{D}\mid W)$ is computed by the task's log-likelihood (here via Monte Carlo inside `OddityTask.loglik`).

The result in this example is a [`MAPPosterior`](../../reference/posterior.md#psyphy.posterior.MAPPosterior) object that contains a point estimate `map_posterior.params`.
It also stores that estimate the way an MCMC fit stores its samples: `map_posterior.samples["W"]` has shape `(1, 1, ...)`, 1 chain and 1 sample per chain before the axes of $W$, and `n_chains` and `n_draws` are both 1. No sampler ran, though. It's just the layout, so `WPPMCovarianceField(map_posterior)` takes the fit without a key, and its results start with a sample axis of length 1.


---

## Step 4: Visualize fit vs. truth vs. prior sample
To see how we generate the covariance field figures, check out the plotting code in this [script](https://github.com/flatironinstitute/psyphy/blob/main/docs/examples/wppm/full_wppm_fit_example.py), which reproduces the figures in this tutorial.
<div align="center">
    <picture>
    <img align="center" src="../plots/ellipses.png" width="600"/>
    </picture>
    <p><em>Fitted ellipsoids (red) overlaid with ground truth (gray) and model initialization (blue), a sample from the prior. The fitted ellipsoids (red) are very close to the ground truth (gray). Note the top left or bottom right corner, where they diverge.</em></p>
</div>
---

```python title="Access learning curve"
--8<-- "docs/examples/wppm/full_wppm_fit_example.py:plot_learning_curve"
```
<div align="center">
    <picture>
    <img align="center" src="../plots/learning_curve.png" width="600"/>
    </picture>
    <p><em>Learning curve.</em></p>
</div>

---

For a minimal code setup that doesn't require a GPU but will run on your CPU in < 1 min, you may find [`quickstart`](https://flatironinstitute.github.io/psyphy/examples/wppm/quick_start/) helpful.

---

## Notes and pitfalls

- **CPU vs GPU:** this example can be heavy because the oddity likelihood uses Monte Carlo. A GPU can help a lot, see [`quickstart`](https://flatironinstitute.github.io/psyphy/examples/wppm/quick_start/) for a CPU friendly version.
- **Positive definiteness:** `diag_term` is important. If you ever see a non-PD covariance, increase `diag_term` slightly.
- **MC variance:** optimization stability depends on `MC_SAMPLES`. Too small means noisy gradients.
- **Objective scaling:** `MAPOptimizer` defaults to `reduction="mean"`, so the reported loss is a *per-trial* negative log posterior and `learning_rate` transfers across dataset sizes. `WPPM.log_posterior_from_data` still returns the true summed log posterior: the scaling lives in the optimizer. Pass `reduction="sum"` to recover the unnormalized objective, but note that `max_grad_norm=1.0` then saturates on nearly every step (the raw gradient norm grows with the number of trials), which silently turns SGD into fixed-step normalized descent. If you are matching a reference implementation that does no clipping, pass `max_grad_norm=None`.


---
## Next places to explore

- Read the API docs in `docs/reference/` (especially model + inference sections).
- Inspect `src/psyphy/model/prior.py` if you want to change smoothness/regularization.
- Inspect `src/psyphy/model/covariance_field.py` if you want faster / vmapped field evaluation patterns.



## If you're curious about some of the implementation details, check out these files:

<!--
Note on links:
MkDocs warns when a Markdown link points outside the `docs/` tree.
For source files under `src/`, we therefore link to the repository (GitHub)
instead of using relative filesystem paths.
-->

- Example script: [`docs/examples/wppm/full_wppm_fit_example.py`](full_wppm_fit_example.py)
- Prior (how weights are initialized / regularized): [`src/psyphy/model/prior.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/prior.py)
- Model definition: [`src/psyphy/model/wppm.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/wppm.py) (see [`WPPM`](../../reference/model.md#psyphy.model.WPPM))
- Covariance field wrapper: [`src/psyphy/model/covariance_field.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/covariance_field.py) (see [`WPPMCovarianceField`](../../reference/model.md#psyphy.model.WPPMCovarianceField))
- Task / likelihood: [`src/psyphy/model/likelihood/oddity.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/likelihood/oddity.py) (see [`OddityTask`](../../reference/model.md#psyphy.model.OddityTask))
- Noise model: [`src/psyphy/model/noise.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/noise.py) (see [`GaussianNoise`](../../reference/model.md#psyphy.model.GaussianNoise))
- MAP fitting: [`src/psyphy/inference/map_optimizer.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/inference/map_optimizer.py) (see `MAPOptimizer`)
- Data container: [`src/psyphy/data/dataset.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/data/dataset.py) (see `ResponseData`)

If you want to "follow the call graph":

1. `WPPM.init_params(...)` (defined in [`src/psyphy/model/wppm.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/wppm.py)) -> delegates to the prior's `Prior.sample_params(...)` (defined in [`src/psyphy/model/prior.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/prior.py)).
2. `OddityTask.predict_with_kwargs(...)` / `OddityTask.loglik(...)` (defined in [`src/psyphy/model/likelihood/oddity.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/likelihood/oddity.py)) -> calls into the model to get $\Sigma(x)$ and then runs the task's decision rule (Monte Carlo in the full model).
3. `WPPMCovarianceField(posterior)` or `WPPMCovarianceField.from_params(model, params)` (defined in [`src/psyphy/model/covariance_field.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/model/covariance_field.py)) -> provides a callable `field(x)` that returns $\Sigma(x)$ for single points or batches, sample axis first.
4. `MAPOptimizer.fit(...)` (defined in [`src/psyphy/inference/map_optimizer.py`](https://github.com/flatironinstitute/psyphy/blob/main/src/psyphy/inference/map_optimizer.py)) -> runs gradient-based optimization of the negative log likelihood.

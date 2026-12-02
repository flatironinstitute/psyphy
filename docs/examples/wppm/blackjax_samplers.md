# Sampling with other BlackJAX algorithms

[`NUTSSampler`](../../reference/inference.md#psyphy.inference.NUTSSampler) tunes its step
size and mass matrix during warmup. [`BlackJAXSampler`](../../reference/inference.md#psyphy.inference.BlackJAXSampler)
runs other Markov chain Monte Carlo (MCMC) algorithms from
[BlackJAX](https://blackjax-devs.github.io/blackjax/) at settings we choose. Here we run 3 of
them on the model and data of the [NUTS tutorial](nuts_inference_example.md): the
Metropolis-adjusted Langevin algorithm (MALA), Hamiltonian Monte Carlo (HMC) and a random
walk. Each one returns the same [`MCMCPosterior`](../../reference/posterior.md#psyphy.posterior.MCMCPosterior)
as `NUTSSampler`, so the [ArviZ checks](mcmc_diagnostics.md) and the plots take it unchanged.

The companion script is
[`blackjax_samplers.py`](https://github.com/flatironinstitute/psyphy/blob/main/docs/examples/wppm/blackjax_samplers.py).

??? note "How to run the script"

    ```bash
    pip install 'psyphy[sampling]'
    python blackjax_samplers.py               # ca. 1 min on a laptop CPU
    python blackjax_samplers.py --mode full   # more trials and samples, for a GPU
    ```

    The default `--mode quick` takes 150 samples per chain. That's enough to see each call
    run and to read its acceptance rate, not enough to interpret the posterior.

## Setup

The model, the simulated trials and the MAP (maximum a posteriori) starting point are those
of the NUTS tutorial, Steps 1 to 3. BlackJAX comes in with the imports:

```python title="Imports"
--8<-- "docs/examples/wppm/blackjax_samplers.py:imports"
```

```python title="A MAP fit to start the chains from"
--8<-- "docs/examples/wppm/blackjax_samplers.py:map"
```

Every sampler below takes 2 things from BlackJAX:

- `algorithm`: the BlackJAX object itself, not called, e.g. `blackjax.mala`
- `settings`: its arguments other than the log density, spelled as in BlackJAX's docs

psyphy builds the sampler on the model's log posterior and runs the chains. The settings
stay fixed for the whole run, burn-in included.

## Step 1: MALA

MALA moves every parameter along the gradient of the log posterior, adds noise, then accepts
or rejects the move ([BlackJAX's MALA](https://blackjax-devs.github.io/blackjax/autoapi/blackjax/mcmc/mala/index.html)).
Its one setting is the step size.

```python title="MALA"
--8<-- "docs/examples/wppm/blackjax_samplers.py:mala"
```

The script prints the mean of `mala_posterior.sampler_stats["acceptance_rate"]`. For MALA,
aim for about 0.57. Lower the step size when the rate is below that, raise it when it's
near 1.

## Step 2: HMC

HMC follows the gradient for `num_integration_steps` steps before it accepts or rejects
([BlackJAX's HMC](https://blackjax-devs.github.io/blackjax/autoapi/blackjax/mcmc/hmc/index.html)).
BlackJAX also needs an `inverse_mass_matrix` here. When we leave it out, psyphy fills in
ones, 1 per entry of $W$ (54 for a $W$ of shape `(3, 3, 2, 3)`).

```python title="HMC"
--8<-- "docs/examples/wppm/blackjax_samplers.py:hmc"
```

For HMC, aim for an acceptance rate between 0.65 and 0.8.

## Step 3: A random walk

A random walk proposes a Gaussian step and doesn't need the gradient
([BlackJAX's random walk](https://blackjax-devs.github.io/blackjax/autoapi/blackjax/mcmc/random_walk/index.html)).
`sigma` is the standard deviation of that step.

```python title="Random walk"
--8<-- "docs/examples/wppm/blackjax_samplers.py:random_walk"
```

Aim for about 0.23. In 54 dimensions a random walk mixes far more slowly than MALA or HMC,
so check its effective sample size before using its samples.

## Step sizes are in units of the prior

`BlackJAXSampler` samples $z = W / \sigma_\text{prior}$, where $\sigma_\text{prior}$ is the
prior standard deviation of each entry of $W$, and returns $W$. So a step size of 0.005
means the same move for a degree-0 coefficient and a degree-2 one, and ones are a sensible
mass matrix. Pass `prior_preconditioning=False` to sample $W$ directly. Step sizes then
have to be much smaller.

## Sampler statistics

`sampler_stats` keeps the fields each algorithm reports, under the names ArviZ reads:

```python title="What each algorithm reports"
--8<-- "docs/examples/wppm/blackjax_samplers.py:stats"
```

| algorithm | `acceptance_rate` | `is_accepted` | `diverging`, `energy`, `n_steps` |
|---|---|---|---|
| HMC, NUTS | yes | HMC only | yes |
| MALA, random walk | yes | yes | no |
| MCLMC | no | no | no |

Without `diverging` and `energy`, ArviZ's divergence marks and energy plot have nothing to
draw. R-hat and effective sample size need only the samples, so they work for every
algorithm.

## Which algorithms run

Any BlackJAX algorithm with an `init` and a `step`: besides the 3 above,
`blackjax.nuts` at a fixed step size, `blackjax.barker_proposal` and `blackjax.mclmc`.
Sequential Monte Carlo, variational inference, stochastic-gradient MCMC and elliptical slice
sampling have a different shape and don't run here.

`BlackJAXSampler` doesn't tune. For a step size and mass matrix tuned during warmup, use
`NUTSSampler`. For another algorithm, tune before and pass the result in `settings`. MCLMC,
for instance, takes `L` and `step_size`, which BlackJAX tunes with
`blackjax.mclmc_find_L_and_step_size`.

## Next steps

- [Checking MCMC samples with ArviZ](mcmc_diagnostics.md), for any of the 3 posteriors here
- [Sampling the posterior with NUTS](nuts_inference_example.md), for plotting the samples
- [BlackJAX's sampling book](https://blackjax-devs.github.io/sampling-book/), for more on each algorithm

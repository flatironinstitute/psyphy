"""
Other BlackJAX samplers on a WPPM
---------------------------------

Runs 3 BlackJAX MCMC algorithms on the model and data of the NUTS tutorial
(nuts_inference_example.py) through psyphy's BlackJAXSampler: MALA, HMC and
a random walk. Each one starts from the same MAP fit, and the script prints each
kernel's mean acceptance rate and wall time.

Requirements
------------
    pip install 'psyphy[sampling]'
    # sampling -> blackjax>=1.4,<2   (requires Python >= 3.11)

Usage
-----
    python blackjax_samplers.py                 # quick: laptop smoke test, ca. 2 min on a CPU
    python blackjax_samplers.py --mode full     # more data and samples, for a GPU

`quick` keeps the docs build fast. Its samples are too few to interpret, so
check any run you intend to read with the ArviZ page (mcmc_diagnostics.md).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import jax.numpy as jnp
import jax.random as jr

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../src"))
)

# --8<-- [start:imports]
import blackjax

from psyphy.data import TrialData
from psyphy.inference import BlackJAXSampler, MAPOptimizer
from psyphy.model import (
    WPPM,
    GaussianNoise,
    OddityTask,
    OddityTaskConfig,
    Prior,
    WPPMCovarianceField,
)

# --8<-- [end:imports]

_parser = argparse.ArgumentParser(description="BlackJAX samplers on a WPPM")
_parser.add_argument(
    "--mode",
    choices=("quick", "full"),
    default="quick",
    help="compute preset; see MODES below (default: quick)",
)
MODE = _parser.parse_args().mode

# ---------------------------------------------------------------------------
# Model and data: the NUTS tutorial's, at its quick preset
# ---------------------------------------------------------------------------
INPUT_DIM = 2
BASIS_DEGREE = 2
EXTRA_DIMS = 1
DECAY_RATE = 0.4
VARIANCE_SCALE = 4e-3
DIAG_TERM = 1e-4
BANDWIDTH = 1e-2

MODES = {
    "quick": {
        "mc_samples": 50,
        "trials_per_ref": 50,
        "n_ref_grid": 3,
        "warmup": 100,
        "samples": 150,
        "chains": 2,
    },
    "full": {
        "mc_samples": 500,
        "trials_per_ref": 100,
        "n_ref_grid": 5,
        "warmup": 2000,
        "samples": 2000,
        "chains": 4,
    },
}
_cfg = MODES[MODE]
NUM_WARMUP = _cfg["warmup"]
NUM_SAMPLES = _cfg["samples"]
NUM_CHAINS = _cfg["chains"]

task = OddityTask(
    config=OddityTaskConfig(num_samples=_cfg["mc_samples"], bandwidth=BANDWIDTH)
)
truth_model = WPPM(
    prior=Prior(
        input_dim=INPUT_DIM,
        basis_degree=BASIS_DEGREE,
        extra_embedding_dims=EXTRA_DIMS,
        decay_rate=DECAY_RATE,
        variance_scale=VARIANCE_SCALE,
    ),
    likelihood=task,
    noise=GaussianNoise(),
    diag_term=DIAG_TERM,
)
# {"W": (3, 3, 2, 3)}: degree 0 to 2 in x1, the same in x2, d=2, m=3
truth_params = truth_model.init_params(jr.PRNGKey(123))
truth_field = WPPMCovarianceField.from_params(model=truth_model, params=truth_params)

ref_grid = jnp.linspace(-0.8, 0.8, _cfg["n_ref_grid"])  # (n_ref_grid,)
# (n_ref, 2)
ref_points = jnp.stack(jnp.meshgrid(ref_grid, ref_grid), axis=-1).reshape(-1, 2)
# (n_total, 2), n_total = n_ref * trials_per_ref
refs = jnp.repeat(ref_points, _cfg["trials_per_ref"], axis=0)
n_total = refs.shape[0]

# comparisons at a fixed Mahalanobis radius from each reference
k_dir, k_sim = jr.split(jr.PRNGKey(3))
angles = jr.uniform(k_dir, (n_total,), minval=0.0, maxval=2 * jnp.pi)  # radians
unit_dirs = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)  # (n_total, 2)
L = jnp.linalg.cholesky(truth_field(refs)[0])  # (n_total, 2, 2)
deltas = 2.8 * jnp.einsum("nij,nj->ni", L, unit_dirs)  # (n_total, 2)
comparisons = jnp.clip(refs + deltas, -1.0, 1.0)  # (n_total, 2)

stimuli = jnp.stack([refs, comparisons], axis=1)  # (n_total, K=2, d): ref, comparison
ys, _ = task.simulate(truth_params, stimuli, truth_model, key=k_sim)  # (n_total,)
data = TrialData(stimuli=stimuli, responses=ys)

model = WPPM(
    prior=Prior(
        input_dim=INPUT_DIM,
        basis_degree=BASIS_DEGREE,
        extra_embedding_dims=EXTRA_DIMS,
        decay_rate=DECAY_RATE,
        variance_scale=VARIANCE_SCALE,
    ),
    likelihood=task,
    noise=GaussianNoise(),
    diag_term=DIAG_TERM,
)
print(f"[1/4] {n_total} trials simulated, mode {MODE}")

# --8<-- [start:map]
map_posterior = MAPOptimizer(
    steps=300, learning_rate=5e-5, momentum=0.9, show_progress=False
).fit(model=model, data=data, seed=0)
# --8<-- [end:map]
print("[2/4] MAP done")


def report(name, posterior, seconds):
    """Mean acceptance over all chains and samples, and the wall time."""
    acc = posterior.sampler_stats.get("acceptance_rate")
    acc_text = "n/a" if acc is None else f"{float(jnp.mean(acc)):.2f}"
    W = posterior.samples["W"]  # (n_chains, n_samples, 3, 3, 2, 3)
    print(f"  {name:6s} W {tuple(W.shape)}  acceptance {acc_text:>4s}  {seconds:.0f} s")


print("[3/4] Sampling")

# --8<-- [start:mala]
mala = BlackJAXSampler(
    algorithm=blackjax.mala,
    settings={"step_size": 3e-4},  # in prior-std units
    num_warmup=NUM_WARMUP,
    num_samples=NUM_SAMPLES,
    num_chains=NUM_CHAINS,
)
t0 = time.perf_counter()
mala_posterior = mala.fit(
    model=model, data=data, init_params=map_posterior.params, seed=7
)
# --8<-- [end:mala]
report("MALA", mala_posterior, time.perf_counter() - t0)

# --8<-- [start:hmc]
hmc = BlackJAXSampler(
    blackjax.hmc,
    settings={"step_size": 0.005, "num_integration_steps": 10},
    num_warmup=NUM_WARMUP,
    num_samples=NUM_SAMPLES,
    num_chains=NUM_CHAINS,
)
t0 = time.perf_counter()
hmc_posterior = hmc.fit(model, data, init_params=map_posterior.params, seed=7)
# --8<-- [end:hmc]
report("HMC", hmc_posterior, time.perf_counter() - t0)

# --8<-- [start:random_walk]
random_walk = BlackJAXSampler(
    blackjax.normal_random_walk,
    settings={"sigma": 0.1},  # proposal std, in prior-std units
    num_warmup=NUM_WARMUP,
    num_samples=NUM_SAMPLES,
    num_chains=NUM_CHAINS,
)
t0 = time.perf_counter()
rw_posterior = random_walk.fit(model, data, init_params=map_posterior.params, seed=7)
# --8<-- [end:random_walk]
report("walk", rw_posterior, time.perf_counter() - t0)

# --8<-- [start:stats]
print(sorted(hmc_posterior.sampler_stats))
# ['acceptance_rate', 'diverging', 'energy', 'is_accepted', 'n_steps']
print(sorted(mala_posterior.sampler_stats))
# ['acceptance_rate', 'is_accepted']
# --8<-- [end:stats]
print("[4/4] Done")

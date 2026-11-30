"""Tests for psyphy.model.likelihood.neural: the network container and its file format.

A network given the wrong weights returns a probability in (0, 1) with no error.
Oddity weights fed features built with the 2AFC pooling weight give 0.3469 where
the right answer is 0.3627, and a 2-D oddity network and a 2-D 2AFC network have
identical shapes. These tests pin the metadata check at load that tells them apart.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")

from psyphy.model.likelihood import TrainedNetwork, save_network  # noqa: E402
from psyphy.model.likelihood.neural import SCHEMA_VERSION, forward_pass  # noqa: E402

ODDITY_REQUIRE = {
    "task": "oddity",
    "input_dim": 2,
    "feature_map": "noise_normalized_aligned",
    "feature_map_version": 1,
    "pooling_weight": 2.0 / 3.0,
}


@pytest.fixture(autouse=True)
def _full_matmul_precision():
    """Full float32 matmuls: TF32 on Ampere+ GPUs would blur exact comparisons."""
    with jax.default_matmul_precision("float32"):
        yield


# --------------------------------------------------------------------------
# fixtures: a small, well-formed network written to a temp file
# --------------------------------------------------------------------------


def _toy_params(rng, widths=(4, 8, 8, 1)):
    out = []
    for i in range(len(widths) - 1):
        out.append(
            (
                jnp.asarray(rng.normal(size=(widths[i], widths[i + 1])) * 0.3),
                jnp.asarray(rng.normal(size=(widths[i + 1],)) * 0.1),
            )
        )
    return out


@pytest.fixture
def toy_file(tmp_path):
    rng = np.random.default_rng(0)
    params = _toy_params(rng)
    path = tmp_path / "oddity_2d_toy.npz"
    save_network(
        path,
        params=params,
        input_mean=jnp.zeros(4),
        input_std=jnp.ones(4),
        metadata=dict(ODDITY_REQUIRE, n_features=4),
    )
    return path


# --------------------------------------------------------------------------
# the forward pass
# --------------------------------------------------------------------------


def test_forward_pass_returns_one_finite_logit_per_row():
    rng = np.random.default_rng(1)
    params = _toy_params(rng)
    x = jnp.asarray(rng.normal(size=(7, 4)))
    z = forward_pass(params, x)
    assert z.shape == (7,), "one logit per row, with the trailing axis squeezed"
    assert bool(jnp.all(jnp.isfinite(z)))


def test_forward_pass_is_batch_polymorphic():
    """A single feature vector and a batch must both work; loglik vmaps this."""
    rng = np.random.default_rng(2)
    params = _toy_params(rng)
    x = jnp.asarray(rng.normal(size=4))
    assert forward_pass(params, x).shape == ()
    assert forward_pass(params, x[None, :]).shape == (1,)


def test_forward_pass_reads_depth_from_the_params_list():
    """Depth is whatever the file holds; 3 layers is not assumed."""
    rng = np.random.default_rng(3)
    for widths in [(4, 5, 1), (4, 5, 6, 1), (4, 5, 6, 7, 1)]:
        p = forward_pass(_toy_params(rng, widths), jnp.zeros(4))
        assert jnp.isfinite(p)


# --------------------------------------------------------------------------
# round trip
# --------------------------------------------------------------------------


def test_round_trip(toy_file):
    s = TrainedNetwork.from_npz(toy_file, require=ODDITY_REQUIRE)
    assert s.metadata["task"] == "oddity"
    assert s.metadata["input_dim"] == 2
    assert s.metadata["psyphy_network_version"] == SCHEMA_VERSION
    out = s(jnp.zeros(4))
    assert out.shape == () and bool(jnp.isfinite(out)), "a finite logit"


def test_standardization_is_applied(toy_file, tmp_path):
    """The network standardizes before the forward pass.

    Weights without their standardization give wrong p with no error.
    """
    rng = np.random.default_rng(4)
    params = _toy_params(rng)
    shifted = tmp_path / "shifted.npz"
    save_network(
        shifted,
        params=params,
        input_mean=jnp.full(4, 3.0),
        input_std=jnp.full(4, 2.0),
        metadata=dict(ODDITY_REQUIRE, n_features=4),
    )
    plain = tmp_path / "plain.npz"
    save_network(
        plain,
        params=params,
        input_mean=jnp.zeros(4),
        input_std=jnp.ones(4),
        metadata=dict(ODDITY_REQUIRE, n_features=4),
    )
    x = jnp.asarray([1.0, 2.0, 3.0, 4.0])
    a = TrainedNetwork.from_npz(shifted, require=ODDITY_REQUIRE)(x)
    b = TrainedNetwork.from_npz(plain, require=ODDITY_REQUIRE)(x)
    assert abs(float(a) - float(b)) > 1e-6, "input_mean/std were ignored"


def test_weights_are_cast_to_the_ambient_dtype(toy_file):
    """Shipped weights are float64; psyphy runs float32 and must not be forced up."""
    s = TrainedNetwork.from_npz(toy_file, require=ODDITY_REQUIRE)
    want = jnp.zeros(()).dtype
    assert all(W.dtype == want and b.dtype == want for W, b in s.params)
    assert s.input_mean.dtype == want


# --------------------------------------------------------------------------
# verification: every one of these is a silent failure if unchecked
# --------------------------------------------------------------------------


def test_refuses_a_file_with_no_metadata(tmp_path):
    """A file without metadata, like the original reference weights, must not load."""
    path = tmp_path / "bare.npz"
    rng = np.random.default_rng(5)
    params = _toy_params(rng)
    np.savez(
        path,
        **{f"W_{i}": np.asarray(W) for i, (W, _) in enumerate(params)},
        **{f"b_{i}": np.asarray(b) for i, (_, b) in enumerate(params)},
        n_layers=np.array(len(params)),
        input_mean=np.zeros(4),
        input_std=np.ones(4),
    )
    with pytest.raises(ValueError, match="task"):
        TrainedNetwork.from_npz(path, require=ODDITY_REQUIRE)


def test_refuses_the_wrong_task_and_names_both_sides(toy_file):
    """The headline case: identical shapes, different task."""
    with pytest.raises(ValueError) as e:
        TrainedNetwork.from_npz(
            toy_file, require=dict(ODDITY_REQUIRE, task="2afc", pooling_weight=0.5)
        )
    msg = str(e.value)
    assert "oddity" in msg and "2afc" in msg, (
        f"the error must name both what the file is and what was wanted; got: {msg}"
    )


def test_refuses_the_wrong_dimension(toy_file):
    with pytest.raises(ValueError, match="input_dim"):
        TrainedNetwork.from_npz(toy_file, require=dict(ODDITY_REQUIRE, input_dim=3))


def test_refuses_a_stale_feature_map_version(toy_file):
    """Same task, same shapes, changed feature definition."""
    with pytest.raises(ValueError, match="feature_map_version"):
        TrainedNetwork.from_npz(
            toy_file, require=dict(ODDITY_REQUIRE, feature_map_version=2)
        )


def test_pooling_weight_is_compared_with_a_tolerance(toy_file):
    """2/3 is not exact in binary; a naive == would reject a correct file."""
    TrainedNetwork.from_npz(
        toy_file,
        require=dict(ODDITY_REQUIRE, pooling_weight=float(np.float32(2.0 / 3.0))),
    )


def test_refuses_when_n_features_disagrees_with_the_weights(tmp_path):
    """Declared width vs the width the network actually accepts.

    Checked against W_0, not against 2 * input_dim. A different feature map may
    use a different count.
    """
    rng = np.random.default_rng(6)
    path = tmp_path / "inconsistent.npz"
    save_network(
        path,
        params=_toy_params(rng),  # W_0 is (4, 8), so the real width is 4
        input_mean=jnp.zeros(4),
        input_std=jnp.ones(4),
        metadata=dict(ODDITY_REQUIRE, n_features=6),  # claims 6
    )
    with pytest.raises(ValueError, match="n_features"):
        TrainedNetwork.from_npz(path, require=ODDITY_REQUIRE)


def test_refuses_a_future_schema_version(tmp_path):
    rng = np.random.default_rng(7)
    path = tmp_path / "future.npz"
    save_network(
        path,
        params=_toy_params(rng),
        input_mean=jnp.zeros(4),
        input_std=jnp.ones(4),
        metadata=dict(ODDITY_REQUIRE, n_features=4),
    )
    with np.load(path) as f:
        arrays = dict(f)
    arrays["psyphy_network_version"] = np.array(SCHEMA_VERSION + 1)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="version"):
        TrainedNetwork.from_npz(path, require=ODDITY_REQUIRE)


def test_params_are_a_tuple_that_cannot_be_reassigned(toy_file):
    """A list in params would let s.params[0] = ... change a network in use."""
    s = TrainedNetwork.from_npz(toy_file, require=ODDITY_REQUIRE)
    assert isinstance(s.params, tuple)
    with pytest.raises(TypeError):
        s.params[0] = s.params[1]
    listed = TrainedNetwork(
        params=[(w, b) for w, b in s.params],
        input_mean=s.input_mean,
        input_std=s.input_std,
    )
    assert isinstance(listed.params, tuple)


# --------------------------------------------------------------------------
# optional fields: absent means unknown, not unbounded
# --------------------------------------------------------------------------


def test_optional_fields_round_trip(tmp_path):
    rng = np.random.default_rng(8)
    path = tmp_path / "with_optional.npz"
    save_network(
        path,
        params=_toy_params(rng),
        input_mean=jnp.zeros(4),
        input_std=jnp.ones(4),
        metadata=dict(
            ODDITY_REQUIRE,
            n_features=4,
            domain_lo=np.array([0.0, 0.2, -0.5, 0.2]),
            domain_hi=np.array([20.0, 1.5, 0.5, 1.5]),
            label_mc_samples=200_000,
            val_max_err=0.019,
        ),
    )
    s = TrainedNetwork.from_npz(path, require=ODDITY_REQUIRE)
    assert s.metadata["label_mc_samples"] == 200_000
    assert np.allclose(s.metadata["domain_hi"], [20.0, 1.5, 0.5, 1.5])


def test_absent_optional_fields_are_absent_not_defaulted(toy_file):
    """An absent training domain stays absent, not a default box.

    A caller can warn about extrapolation only for a file with a measured range.
    """
    s = TrainedNetwork.from_npz(toy_file, require=ODDITY_REQUIRE)
    assert "domain_lo" not in s.metadata
    assert s.domain is None, (
        "an unknown training domain must not become a fabricated box"
    )

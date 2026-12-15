"""Pytest tests for ``fiber_mosaic.generation.generate``."""

from __future__ import annotations

import numpy as np

from fiber_mosaic.core.base import (
    FiberPhotometryMixin,
    FiberPhotometryRecordingGroup,
    recording_from_traces,
)
from fiber_mosaic.generation import (
    bleaching_baseline,
    fluorescence_from_baseline,
    simulate_bands,
    simulate_group,
)

_NUM_SAMPLES = 500
_NUM_FIBERS = 2


def _mean_correlation(first, second):
    """Return the per-fiber Pearson correlation, averaged over fibers."""
    return np.mean(
        [
            np.corrcoef(first[:, fiber], second[:, fiber])[0, 1]
            for fiber in range(first.shape[1])
        ]
    )


def test_bleaching_baseline():
    times = np.array([0.0, 100.0])

    f0 = bleaching_baseline(times, 10.0, [(5.0, 100.0), (-2.0, 50.0)])

    np.testing.assert_allclose(f0, [13.0, 10 + 5 / np.e - 2 / np.e**2])
    np.testing.assert_array_equal(bleaching_baseline(times, 10.0, []), 10.0)


def test_fluorescence_from_baseline():
    rng = np.random.default_rng(0)
    f0 = np.full((100_000, 2), 100.0)
    calcium = np.full(f0.shape, 0.5)
    motion = np.full(f0.shape, 0.1)

    clean = fluorescence_from_baseline(f0, calcium, 0.0, rng)
    moved = fluorescence_from_baseline(
        f0, calcium, 0.0, rng, motion, coupling=np.array([0.0, 2.0])
    )
    noisy = fluorescence_from_baseline(f0, calcium, 0.01, rng)

    np.testing.assert_allclose(clean, 150.0)
    # coupling is per fiber: fiber 0 ignores the motion, fiber 1 follows it
    np.testing.assert_allclose(moved, np.full(f0.shape, [150.0, 180.0]))
    # the noise is relative to f0
    np.testing.assert_allclose(np.std(noisy - clean), 1.0, rtol=0.05)


def test_simulate_bands():
    signal, reference, calcium = simulate_bands(
        num_samples=_NUM_SAMPLES, num_fibers=_NUM_FIBERS
    )

    expected_shape = (_NUM_SAMPLES, _NUM_FIBERS)
    assert signal.shape == reference.shape == calcium.shape == expected_shape

    # fluorescence sits on a positive baseline so "divide" methods are safe
    assert signal.min() > 0.0
    assert reference.min() > 0.0

    # the signal model: both bands share the bleach and motion artifacts,
    # while the calcium transients live in the signal band only
    assert _mean_correlation(signal, reference) > 0.8
    assert abs(_mean_correlation(calcium, reference)) < 0.2
    assert calcium.max() > 0.0

    # the seed is a documented reproducibility guarantee
    repeated, _, _ = simulate_bands(
        num_samples=_NUM_SAMPLES, num_fibers=_NUM_FIBERS
    )
    np.testing.assert_array_equal(signal, repeated)


def test_simulate_group_and_recording_from_traces():
    group, calcium = simulate_group(
        num_samples=_NUM_SAMPLES, num_fibers=_NUM_FIBERS
    )

    assert isinstance(group, FiberPhotometryRecordingGroup)
    assert group.names == ["green", "iso"]
    assert group.get_num_fibers() == _NUM_FIBERS
    assert calcium.shape == (_NUM_SAMPLES, _NUM_FIBERS)
    green = group["green"]
    assert isinstance(green, FiberPhotometryMixin)
    assert green.name == "green"
    assert green.get_num_samples() == _NUM_SAMPLES

    # a sequence of arrays becomes one segment each, with explicit fiber ids
    multi = recording_from_traces(
        [np.ones((10, 2)), np.zeros((4, 2))],
        name="red",
        sampling_frequency=30.0,
        fiber_ids=["a", "b"],
    )
    assert multi.get_num_segments() == 2
    assert multi.get_num_samples(1) == 4
    np.testing.assert_array_equal(multi.get_fiber_ids(), ["a", "b"])


def test_simulate_group_uses_explicit_sampling_frequency():
    """A non-default rate reaches both recordings, not just simulate_bands."""
    rate = 100.0
    group, _ = simulate_group(
        num_samples=_NUM_SAMPLES,
        num_fibers=_NUM_FIBERS,
        sampling_frequency=rate,
    )

    assert group["green"].get_sampling_frequency() == rate
    assert group["iso"].get_sampling_frequency() == rate


def test_simulate_group_custom_names():
    """Custom names key the group and label each recording."""
    group, _ = simulate_group(
        signal_name="gcamp",
        reference_name="isos",
        num_samples=_NUM_SAMPLES,
        num_fibers=_NUM_FIBERS,
    )

    assert group.names == ["gcamp", "isos"]
    assert group["gcamp"].name == "gcamp"
    assert group["isos"].name == "isos"

"""Pytest tests for ``fiber_mosaic.core.base``."""

from __future__ import annotations

import numpy as np
import pytest
from spikeinterface.core import BaseRecording
from spikeinterface.core.numpyextractors import NumpyRecordingSegment

from fiber_mosaic.core.base import (
    BaseFiberPhotometryRecording,
    FiberPhotometryMixin,
    FiberPhotometryRecordingGroup,
    recording_from_traces,
)


def _make_recording(
    fiber_ids=("f0", "f1", "f2"),
    name="green",
    n_samples=10,
    sampling_frequency=100.0,
    dtype="float32",
):
    """Build a single-segment recording with deterministic ramp traces."""
    rec = BaseFiberPhotometryRecording(
        sampling_frequency=sampling_frequency,
        fiber_ids=list(fiber_ids),
        name=name,
        dtype=dtype,
    )
    n_fibers = len(fiber_ids)
    traces = np.arange(n_samples * n_fibers, dtype=dtype).reshape(
        n_samples, n_fibers
    )
    rec.add_segment(
        NumpyRecordingSegment(
            traces=traces,
            sampling_frequency=sampling_frequency,
            t_start=None,
        )
    )
    return rec, traces


@pytest.fixture
def recording():
    """Default 10x3 recording reused across extractor tests."""
    return _make_recording()


@pytest.fixture
def group():
    """green+red recording group sharing the default fiber set."""
    green, _ = _make_recording(name="green")
    red, _ = _make_recording(name="red")
    grp = FiberPhotometryRecordingGroup({"green": green, "red": red})
    return grp, green, red


# ---------------- BaseFiberPhotometryRecording ----------------


def test_construction_sets_color_and_fibers(recording):
    """Name, fiber count, and fiber_ids are wired through __init__."""
    rec, _ = recording
    assert rec.name == "green"
    assert rec.get_num_fibers() == 3
    np.testing.assert_array_equal(rec.fiber_ids, np.array(["f0", "f1", "f2"]))
    np.testing.assert_array_equal(rec.get_fiber_ids(), rec.fiber_ids)


def test_kwargs_round_trip_metadata(recording):
    """``_kwargs`` carries name and fiber_ids for serialization."""
    rec, _ = recording
    assert rec._kwargs["name"] == "green"
    assert rec._kwargs["fiber_ids"] == ["f0", "f1", "f2"]


def test_get_fluorescence_full(recording):
    """No-arg call returns the entire (n_samples, n_fibers) array."""
    rec, traces = recording
    np.testing.assert_array_equal(rec.get_fluorescence(), traces)


def test_get_fluorescence_frame_range(recording):
    """``start_frame``/``end_frame`` slice along the time axis."""
    rec, traces = recording
    np.testing.assert_array_equal(
        rec.get_fluorescence(start_frame=2, end_frame=5),
        traces[2:5],
    )


def test_get_fluorescence_fiber_subset(recording):
    """``fiber_ids`` selects columns by fiber label."""
    rec, traces = recording
    np.testing.assert_array_equal(
        rec.get_fluorescence(fiber_ids=["f0", "f2"]),
        traces[:, [0, 2]],
    )


def test_get_fluorescence_matches_get_traces(recording):
    """``get_fluorescence`` and inherited ``get_traces`` agree."""
    rec, _ = recording
    np.testing.assert_array_equal(rec.get_fluorescence(), rec.get_traces())


def test_repr_includes_name_and_fiber_count(recording):
    """``repr`` surfaces name and fiber count."""
    rec, _ = recording
    r = repr(rec)
    assert "name=green" in r
    assert "3 fiber" in r


def test_multi_segment():
    """Multiple segments are addressable via ``segment_index``."""
    rec = BaseFiberPhotometryRecording(
        sampling_frequency=100.0,
        fiber_ids=["f0", "f1"],
        name="red",
        dtype="float32",
    )
    rec.add_segment(
        NumpyRecordingSegment(
            traces=np.zeros((4, 2), dtype="float32"),
            sampling_frequency=100.0,
            t_start=None,
        )
    )
    rec.add_segment(
        NumpyRecordingSegment(
            traces=np.ones((6, 2), dtype="float32"),
            sampling_frequency=100.0,
            t_start=None,
        )
    )
    assert rec.get_num_segments() == 2
    assert rec.get_fluorescence(segment_index=0).shape == (4, 2)
    assert rec.get_fluorescence(segment_index=1).shape == (6, 2)


# ---------------- FiberPhotometryMixin ----------------


class _PlainFiberRecording(FiberPhotometryMixin, BaseRecording):
    """A non-extractor host for the mixin, standing in for a preprocessor.

    Mirrors what a SpikeInterface preprocessor looks like from the mixin's
    point of view: a plain ``BaseRecording`` that never runs
    ``BaseFiberPhotometryRecording.__init__``, so it sets its own name and
    has none of the extractor's source-side machinery.
    """

    def __init__(self, sampling_frequency, fiber_ids, name, dtype):
        BaseRecording.__init__(
            self,
            sampling_frequency=sampling_frequency,
            channel_ids=list(fiber_ids),
            dtype=dtype,
        )
        self.name = name


def _make_plain_recording(n_samples=10, fiber_ids=("f0", "f1", "f2")):
    """Build a mixin-only recording with deterministic ramp traces."""
    sampling_frequency = 100.0
    rec = _PlainFiberRecording(
        sampling_frequency=sampling_frequency,
        fiber_ids=fiber_ids,
        name="green",
        dtype="float32",
    )
    traces = np.arange(n_samples * len(fiber_ids), dtype="float32").reshape(
        n_samples, len(fiber_ids)
    )
    segment = NumpyRecordingSegment(
        traces=traces,
        sampling_frequency=sampling_frequency,
        t_start=None,
    )
    rec.add_segment(segment)
    return rec, traces


def test_mixin_provides_fiber_api_off_a_plain_recording():
    """The fiber API works on a host that is not an extractor.

    This is the point of the split: a preprocessor cannot inherit from
    BaseFiberPhotometryRecording, so the fiber-native surface has to work
    when mixed into a plain BaseRecording.
    """
    rec, traces = _make_plain_recording()

    assert rec.name == "green"
    assert rec.get_num_fibers() == 3
    np.testing.assert_array_equal(rec.fiber_ids, np.array(["f0", "f1", "f2"]))
    np.testing.assert_array_equal(rec.get_fiber_ids(), rec.fiber_ids)
    np.testing.assert_array_equal(rec.get_fluorescence(), traces)
    assert "name=green" in repr(rec)


def test_name_survives_copy_metadata(recording):
    """The name rides on an annotation, so copy_metadata carries it.

    SpikeInterface's BasePreprocessor propagates metadata with
    ``copy_metadata(only_main=False)``, which copies annotations but not
    attributes -- so the name has to be an annotation to reach a
    preprocessor at all.
    """
    rec, _ = recording
    other = BaseFiberPhotometryRecording(
        sampling_frequency=rec.get_sampling_frequency(),
        fiber_ids=list(rec.get_channel_ids()),
        name="placeholder",
        dtype=rec.get_dtype(),
    )

    rec.copy_metadata(other, only_main=False)

    assert other.get_annotation("name") == "green"
    assert other.name == "green"


# ---------------- recording_from_traces ----------------


def test_recording_from_traces_without_timestamps():
    """No ``timestamps`` -> nominal times, from ``sampling_frequency``."""
    traces = np.ones((10, 2), dtype="float32")
    rec = recording_from_traces(traces, name="green", sampling_frequency=100.0)

    assert isinstance(rec, FiberPhotometryMixin)
    assert rec.name == "green"
    assert not rec.has_time_vector()


@pytest.mark.parametrize(
    "as_type",
    [np.asarray, list],
    ids=["ndarray", "plain_list"],
)
def test_recording_from_traces_with_1d_timestamps(as_type):
    """A bare 1-D ``timestamps`` sets real times, single segment --
    whether given as an ``np.ndarray`` or a plain list."""
    traces = np.ones((10, 2), dtype="float32")
    times = np.linspace(0.0, 0.09, 10) + 0.001  # offset, not nominal

    rec = recording_from_traces(
        traces,
        name="green",
        sampling_frequency=100.0,
        timestamps=as_type(times),
    )

    assert rec.has_time_vector()
    np.testing.assert_allclose(rec.get_times(), times)


def test_recording_from_traces_with_per_segment_timestamps():
    """A list of ``timestamps`` sets real times per segment."""
    traces = [np.ones((5, 2)), np.zeros((4, 2))]
    times = [np.linspace(1.0, 1.04, 5), np.linspace(2.0, 2.03, 4)]

    rec = recording_from_traces(
        traces, name="red", sampling_frequency=100.0, timestamps=times
    )

    for segment_index, segment_times in enumerate(times):
        np.testing.assert_allclose(
            rec.get_times(segment_index=segment_index), segment_times
        )


@pytest.mark.parametrize("container", [list, tuple])
def test_recording_from_traces_with_sequence_traces(container):
    """A sequence of per-segment arrays works as a list or a tuple."""
    traces = container([np.ones((5, 2)), np.zeros((4, 2))])

    rec = recording_from_traces(traces, name="red", sampling_frequency=100.0)

    assert rec.get_num_segments() == 2
    assert rec.get_num_samples(1) == 4


def test_recording_from_traces_timestamps_segment_count_mismatch():
    """Too few/many ``timestamps`` arrays raises rather than silently
    leaving segments on nominal times."""
    traces = [np.ones((5, 2)), np.zeros((4, 2))]
    times = [np.linspace(0.0, 0.04, 5)]  # only 1 array for 2 segments

    with pytest.raises(ValueError, match="one array per segment"):
        recording_from_traces(
            traces, name="red", sampling_frequency=100.0, timestamps=times
        )


# ---------------- FiberPhotometryRecordingGroup ----------------


def test_empty_recordings_raises():
    """Passing an empty mapping is rejected."""
    with pytest.raises(ValueError):
        FiberPhotometryRecordingGroup({})


def test_mismatched_fiber_sets_raises():
    """Recordings with differing fiber IDs are rejected at construction."""
    g, _ = _make_recording(fiber_ids=["a", "b"])
    r, _ = _make_recording(fiber_ids=["a", "c"])
    with pytest.raises(ValueError):
        FiberPhotometryRecordingGroup({"green": g, "red": r})


def test_group_colors_and_fiber_ids(group):
    """``names``, ``fiber_ids``, ``get_num_fibers`` reflect inputs."""
    grp, *_ = group
    assert grp.names == ["green", "red"]
    np.testing.assert_array_equal(grp.fiber_ids, np.array(["f0", "f1", "f2"]))
    assert grp.get_num_fibers() == 3


def test_group_indexing_and_lookup(group):
    """``__getitem__``, ``get_recording``, ``in``, ``len``, ``iter``."""
    grp, green, red = group
    assert grp["green"] is green
    assert grp.get_recording("red") is red
    assert "green" in grp
    assert "blue" not in grp
    assert len(grp) == 2
    assert list(iter(grp)) == ["green", "red"]


def test_group_dict_like_methods(group):
    """``keys``, ``values``, ``items`` mirror the underlying dict."""
    grp, green, red = group
    assert list(grp.keys()) == ["green", "red"]
    assert list(grp.values()) == [green, red]
    assert list(grp.items()) == [("green", green), ("red", red)]


def test_group_repr(group):
    """``repr`` lists the fiber count and each named recording."""
    grp, *_ = group
    r = repr(grp)
    assert "3 fiber(s)" in r
    assert "[green]" in r
    assert "[red]" in r


def test_core_annotations_default_none():
    rec, _ = _make_recording()
    assert rec.fiber_locations is None
    assert rec.indicator is None
    assert rec.excitation_nm is None
    assert rec.emission_nm is None


def test_core_annotations_roundtrip():
    rec, _ = _make_recording()
    rec.fiber_locations = np.array(["DMS", "NAc", "VTA"])
    rec.excitation_nm = 470
    rec.emission_nm = 525
    assert list(rec.fiber_locations) == ["DMS", "NAc", "VTA"]
    assert rec.excitation_nm == 470
    assert rec.emission_nm == 525


def test_indicator_global_and_per_fiber():
    rec, _ = _make_recording()
    rec.indicator = "GCaMP6f"
    assert list(rec.indicator) == ["GCaMP6f"] * 3
    rec.indicator = np.array(["a", "b", "c"])
    assert list(rec.indicator) == ["a", "b", "c"]


def test_core_annotations_survive_slicing():
    rec, _ = _make_recording()
    rec.indicator = "GCaMP6f"
    rec.excitation_nm = 470
    sub = rec.select_channels(["f0", "f1"])
    assert list(sub.get_property("__indicator__")) == ["GCaMP6f"] * 2
    assert sub.get_annotation("__excitation_nm__") == 470

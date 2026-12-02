"""Pytest tests for ``fiber_mosaic.core.from_spikeinterface`` (issue #29)."""

from __future__ import annotations

import gc
import pickle

import numpy as np
import pytest
from spikeinterface.core import load

from fiber_mosaic.core import (
    FiberPhotometryMixin,
    append_recordings,
    concatenate_recordings,
    recording_from_traces,
)
from fiber_mosaic.core import load as fiber_load
from fiber_mosaic.processing import bandpass_filter

OPERATIONS = {
    "frame_slice": lambda rec: rec.frame_slice(0, 500),
    "time_slice": lambda rec: rec.time_slice(1.0, 10.0),
    "select_channels": lambda rec: rec.select_channels(["fiber_0"]),
    "remove_channels": lambda rec: rec.remove_channels(["fiber_1"]),
    "rename_channels": lambda rec: rec.rename_channels(["a", "b", "c"]),
    "select_segments": lambda rec: rec.select_segments([0]),
    "astype": lambda rec: rec.astype("float32"),
    "add": lambda rec: rec + rec,
    "subtract": lambda rec: rec - rec,
    "append_recordings": lambda rec: append_recordings([rec, rec]),
    "concatenate_recordings": lambda rec: concatenate_recordings([rec, rec]),
}


@pytest.fixture
def filtered():
    """A ported step's output: the starting point of the issue."""
    rng = np.random.default_rng(0)
    source = recording_from_traces(rng.normal(size=(2000, 3)), "green", 20.0)
    return bandpass_filter(source)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_operation_keeps_fiber_api(filtered, operation):
    result = OPERATIONS[operation](filtered)

    assert isinstance(result, FiberPhotometryMixin)
    np.testing.assert_array_equal(
        result.get_fluorescence(segment_index=0),
        result.get_traces(segment_index=0),
    )
    # SI's operator recordings don't copy metadata, so no name to keep
    if operation not in ("add", "subtract"):
        assert result.name == "green"


def test_chained_slices_keep_fiber_api(filtered):
    result = filtered.frame_slice(0, 500).select_channels(["fiber_0"])

    assert isinstance(result, FiberPhotometryMixin)
    assert result.get_fluorescence().shape == (500, 1)


def test_remove_unknown_channel_still_raises(filtered):
    with pytest.raises(ValueError):
        filtered.remove_channels(["not_a_fiber"])


@pytest.mark.parametrize(
    "operation", ["frame_slice", "concatenate_recordings"]
)
def test_round_trip_keeps_fiber_class(filtered, operation):
    result = OPERATIONS[operation](filtered)

    assert type(pickle.loads(pickle.dumps(result))) is type(result)
    assert type(load(result.to_dict())) is type(result)


SAVE_FORMATS = {
    "binary": lambda tmp_path: {"format": "binary", "folder": tmp_path / "b"},
    "zarr": lambda tmp_path: {"format": "zarr", "folder": tmp_path / "r.zarr"},
    "numpy": lambda tmp_path: {"format": "memory", "sharedmem": False},
    "sharedmem": lambda tmp_path: {"format": "memory", "sharedmem": True},
}


@pytest.fixture
def timed():
    """An unfiltered recording with non-uniform timestamps.

    Unfiltered so traces compare exactly: ``save()`` filters chunk by chunk,
    which differs slightly from one ``get_traces()`` over the whole trace.
    """
    rng = np.random.default_rng(0)
    times = 3.0 + np.cumsum(rng.uniform(0.04, 0.06, size=2000))
    return recording_from_traces(
        rng.normal(size=(2000, 3)), "green", 20.0, timestamps=times
    )


@pytest.mark.parametrize("save_format", SAVE_FORMATS)
def test_save_keeps_fiber_api(timed, tmp_path, save_format):
    saved = timed.save(**SAVE_FORMATS[save_format](tmp_path))

    assert isinstance(saved, FiberPhotometryMixin)
    assert saved.name == "green"
    assert list(saved.fiber_ids) == list(timed.fiber_ids)
    np.testing.assert_array_equal(saved.get_fluorescence(), timed.get_traces())
    np.testing.assert_allclose(saved.get_times(), timed.get_times())


@pytest.mark.parametrize("save_format", ["binary", "zarr"])
def test_load_saved_folder_keeps_fiber_api(timed, tmp_path, save_format):
    kwargs = SAVE_FORMATS[save_format](tmp_path)
    timed.save(**kwargs)

    loaded = fiber_load(kwargs["folder"])

    assert isinstance(loaded, FiberPhotometryMixin)
    assert loaded.name == "green"
    np.testing.assert_array_equal(
        loaded.get_fluorescence(), timed.get_traces()
    )
    np.testing.assert_allclose(loaded.get_times(), timed.get_times())
    # the folder is still plain SpikeInterface
    assert not isinstance(load(kwargs["folder"]), FiberPhotometryMixin)


def test_load_passes_other_objects_through(filtered):
    loaded = fiber_load(filtered.frame_slice(0, 100).to_dict())

    assert type(loaded).__name__ == "FiberFrameSliceRecording"


def test_shared_memory_buffers_outlive_the_plain_copy(timed):
    saved = timed.save(format="memory", sharedmem=True)
    gc.collect()  # drops SI's plain SharedMemoryRecording

    np.testing.assert_array_equal(saved.get_fluorescence(), timed.get_traces())

"""Pytest tests for ``fiber_mosaic.io.neuroconv``."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ndx_fiber_photometry import FiberPhotometryResponseSeries
from pynwb import NWBHDF5IO
from pynwb.testing.mock.file import mock_NWBFile
from spikeinterface.preprocessing import bandpass_filter

import fiber_mosaic
from fiber_mosaic.io.neuroconv import FiberMosaicPhotometryInterface
from fiber_mosaic.io.nwb import dump_recording

PIPELINE = [
    {"name": "bandpass_filter", "params": {"freq_min": 0.1, "freq_max": 5.0}}
]


@pytest.fixture
def processed(two_fiber_recording):
    """The two-fiber green recording after one processing step."""
    return bandpass_filter(
        two_fiber_recording,
        freq_min=0.1,
        freq_max=5.0,
        ignore_low_freq_error=True,
    )


def _interface(recording, tmp_path, pipeline=None):
    """Dump ``recording`` and open it with the interface."""
    return FiberMosaicPhotometryInterface(
        dump_recording(recording, tmp_path / "recording.json"),
        pipeline=pipeline,
    )


def _write(recording, tmp_path, pipeline=None):
    """Dump ``recording`` and write it through the interface."""
    nwbfile = mock_NWBFile()
    _interface(recording, tmp_path, pipeline).add_to_nwbfile(nwbfile)
    return nwbfile


def _read_back(nwbfile, tmp_path):
    """Write ``nwbfile`` to disk; return its green raw and processed series.

    Only the series' text fields are read after the file closes.
    """
    path = tmp_path / "recording.nwb"
    with NWBHDF5IO(path, "w") as io:
        io.write(nwbfile)
    with NWBHDF5IO(path, "r") as io:
        read = io.read()
        return (
            read.acquisition["FiberPhotometryResponseSeriesGreen"],
            read.processing["ophys"][
                "FiberPhotometryResponseSeriesGreenProcessed"
            ],
        )


def test_source_schema_takes_a_path():
    schema = FiberMosaicPhotometryInterface.get_source_schema()

    assert set(schema["properties"]) == {"file_path", "pipeline", "verbose"}


def test_raw_recording_goes_to_acquisition_only(recording, tmp_path):
    nwbfile = _write(recording, tmp_path)

    assert list(nwbfile.acquisition) == ["FiberPhotometryResponseSeriesGreen"]
    assert not nwbfile.processing


def test_processed_two_fiber_recording_adds_its_raw_reader(
    two_fiber_recording, processed, tmp_path
):
    nwbfile = _write(processed, tmp_path)

    raw_series = nwbfile.acquisition["FiberPhotometryResponseSeriesGreen"]
    processed_series = nwbfile.processing["ophys"][
        "FiberPhotometryResponseSeriesGreenProcessed"
    ]
    np.testing.assert_allclose(
        raw_series.data, two_fiber_recording.get_traces()
    )
    np.testing.assert_allclose(processed_series.data, processed.get_traces())


def test_pipeline_is_written_on_the_processed_series(processed, tmp_path):
    raw_series, processed_series = _read_back(
        _write(processed, tmp_path, pipeline=PIPELINE), tmp_path
    )

    assert processed_series.processing_parameters is not None
    assert json.loads(processed_series.processing_parameters) == PIPELINE
    assert processed_series.processing_software == "fiber-mosaic"
    assert (
        processed_series.processing_software_version
        == fiber_mosaic.__version__
    )
    assert processed_series.processing_parameters_schema is None
    assert raw_series.processing_parameters is None


def test_dict_pipeline_is_written_whole(processed, tmp_path):
    pipeline = {"green": PIPELINE, "iso": PIPELINE[:0]}

    _, processed_series = _read_back(
        _write(processed, tmp_path, pipeline=pipeline), tmp_path
    )

    assert json.loads(processed_series.processing_parameters) == pipeline


def test_pipeline_without_processing_step_raises(recording, tmp_path):
    interface = _interface(recording, tmp_path, pipeline=PIPELINE)
    nwbfile = mock_NWBFile()

    with pytest.raises(RuntimeError, match="no processing step"):
        interface.add_to_nwbfile(nwbfile)
    assert not nwbfile.acquisition
    assert not nwbfile.processing


def test_pipeline_needs_the_processing_parameters_field(
    processed, tmp_path, monkeypatch
):
    monkeypatch.delattr(FiberPhotometryResponseSeries, "processing_parameters")
    interface = _interface(processed, tmp_path, pipeline=PIPELINE)
    nwbfile = mock_NWBFile()

    with pytest.raises(RuntimeError, match="#63"):
        interface.add_to_nwbfile(nwbfile)
    assert not nwbfile.acquisition
    assert not nwbfile.processing


def test_no_pipeline_needs_no_processing_parameters_field(
    processed, tmp_path, monkeypatch
):
    monkeypatch.delattr(FiberPhotometryResponseSeries, "processing_parameters")

    nwbfile = _write(processed, tmp_path)

    assert list(nwbfile.processing["ophys"].data_interfaces) == [
        "FiberPhotometryResponseSeriesGreenProcessed"
    ]


def test_no_pipeline_writes_no_processing_fields(processed, tmp_path):
    _, processed_series = _read_back(_write(processed, tmp_path), tmp_path)

    assert processed_series.processing_parameters is None
    assert processed_series.processing_software is None

"""NeuroConv interface writing a fiber-mosaic recording to NWB.

Developed here first, to be moved into NeuroConv later. Covers flat
processing (one raw reader per recording) of any number of fibers so far.
"""

import json

import numpy as np
import spikeinterface
from ndx_fiber_photometry import FiberPhotometryResponseSeries
from neuroconv.basedatainterface import BaseDataInterface
from neuroconv.datainterfaces.fiber_photometry import (
    basefiberphotometryinterface,
)
from neuroconv.utils import dict_deep_update
from pydantic import FilePath
from pynwb import NWBFile
from spikeinterface.core import BaseRecording

import fiber_mosaic


def _camel(name: str) -> str:
    """Return ``name`` as CamelCase, so ``green_corr`` reads GreenCorr."""
    return "".join(part.capitalize() for part in str(name).split("_") if part)


class _RecordingPhotometryInterface(
    basefiberphotometryinterface.BaseFiberPhotometryInterface
):
    """Write one live recording as one ``FiberPhotometryResponseSeries``."""

    def __init__(
        self, recording: BaseRecording, metadata_key: str, series_name: str
    ) -> None:
        self._recording = recording
        self._series_name = series_name
        super().__init__(
            stream_names=recording.name,
            metadata_key=metadata_key,
        )

    def _get_stream_data(self, *, stream_name: str) -> np.ndarray:
        return self._recording.get_traces()

    def _get_stream_timestamps(self, *, stream_name: str) -> np.ndarray:
        return self._recording.get_times()

    def get_metadata(self) -> dict:
        """Return the base metadata with this series' name filled in."""
        metadata = super().get_metadata()
        metadata["FiberPhotometry"][self.metadata_key]["name"] = (
            self._series_name
        )
        return metadata


def _raw_reader(recording: BaseRecording) -> BaseRecording:
    """Return the reader at the root of ``recording``'s processing chain."""
    while recording.get_parent() is not None:
        recording = recording.get_parent()
    return recording


def _writer(
    recording: BaseRecording, role: str, name_suffix: str = ""
) -> _RecordingPhotometryInterface:
    """Build the single-series writer for ``recording``.

    One series per recording, one column per fiber, so series name and key
    carry the recording's ``name`` only. ``role`` ("raw" or "processed")
    ends the metadata key, so the raw and processed series of one recording
    read separate metadata entries.
    """
    label = recording.name
    return _RecordingPhotometryInterface(
        recording,
        metadata_key=f"fiber_photometry_{label}_{role}",
        series_name=f"FiberPhotometryResponseSeries{_camel(label)}{name_suffix}",
    )


class FiberMosaicPhotometryInterface(BaseDataInterface):
    """Write a recording saved as SpikeInterface JSON to NWB.

    The raw reader at the root of the recording's processing chain goes to
    ``acquisition``; the processed recording, if the chain has a step, goes
    to ``processing/ophys``.

    Parameters
    ----------
    file_path : FilePath
        JSON file written by ``BaseRecording.dump_to_json``, e.g. through
        ``fiber_mosaic.io.nwb.dump_recording``.
    pipeline : list of dict, dict of str to list of dict, or None
        The pipeline the recording was processed with, in either form
        ``apply_processing_pipeline`` takes. Written unchanged, as JSON, on
        the processed series; not checked against the recording.
    verbose : bool, default: False
        Whether to print status messages.
    """

    def __init__(
        self,
        file_path: FilePath,
        pipeline: list[dict] | dict[str, list[dict]] | None = None,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            verbose=verbose, file_path=file_path, pipeline=pipeline
        )
        self._pipeline = pipeline
        processed = spikeinterface.load(file_path)
        raw = _raw_reader(processed)
        self._writers = {"acquisition": _writer(raw, "raw")}
        if processed is not raw:
            self._writers["processing/ophys"] = _writer(
                processed, "processed", name_suffix="Processed"
            )

    def get_metadata(self) -> dict:
        """Return NWBFile metadata plus one entry per written series."""
        metadata = super().get_metadata()
        for writer in self._writers.values():
            metadata = dict_deep_update(metadata, writer.get_metadata())
        return metadata

    def _check_pipeline_can_be_written(self) -> None:
        """Raise before writing anything if the pipeline would be lost.

        Without the field, setting it on the series writes nothing and raises
        nothing. The field is looked up on the class, not by version number:
        ndx-fiber-photometry 0.3.0 exists both with and without it.
        """
        if not hasattr(FiberPhotometryResponseSeries, "processing_parameters"):
            raise RuntimeError(
                "writing a pipeline needs ndx-fiber-photometry with "
                "processing_parameters (PR #63, branch processing_parameters)"
            )
        if "processing/ophys" not in self._writers:
            raise RuntimeError(
                "a pipeline was given, but the recording has no processing "
                "step: there is no processed series to write it on"
            )

    def add_to_nwbfile(
        self,
        nwbfile: NWBFile,
        metadata: dict | None = None,
        **conversion_options,
    ) -> None:
        """Add the raw and processed series to ``nwbfile``.

        With a ``pipeline``, the processed series also gets
        ``processing_parameters`` (the pipeline as JSON),
        ``processing_software`` and ``processing_software_version``.
        NeuroConv builds the series without these fields, so they are set
        afterwards; the extension then checks the JSON only when the file
        is read.
        """
        if self._pipeline is not None:
            self._check_pipeline_can_be_written()
        metadata = self.get_metadata() if metadata is None else metadata
        for container, writer in self._writers.items():
            writer.add_to_nwbfile(
                nwbfile,
                metadata=metadata,
                parent_container=container,
                **conversion_options,
            )
        if self._pipeline is not None:
            key = self._writers["processing/ophys"].metadata_key
            name = metadata["FiberPhotometry"][key]["name"]
            series = nwbfile.processing["ophys"][name]
            series.processing_parameters = json.dumps(self._pipeline)
            series.processing_software = "fiber-mosaic"
            series.processing_software_version = fiber_mosaic.__version__

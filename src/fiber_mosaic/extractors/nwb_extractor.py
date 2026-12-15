"""
NWB file extractor for fiber photometry data.

Reads NWB files containing FiberPhotometryResponseSeries objects.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from fiber_mosaic.core.base import BaseFiberPhotometryRecording

logger = logging.getLogger(__name__)

# Check for pynwb availability
try:
    from pynwb import NWBHDF5IO

    HAVE_PYNWB = True
except ImportError:  # pragma: no cover
    HAVE_PYNWB = False


def _check_pynwb():
    """Raise ImportError if pynwb is not available."""
    if not HAVE_PYNWB:
        raise ImportError(
            "pynwb is required to read NWB files. "
            "Install it with: pip install pynwb"
        )


def _discover_fiber_photometry_series(nwbfile) -> dict[str, Any]:
    """
    Discover all FiberPhotometryResponseSeries in an NWB file.

    Returns a dict mapping series name to the series object.
    """
    series_dict = {}
    for obj in nwbfile.objects.values():
        if (
            getattr(obj, "neurodata_type", None)
            == "FiberPhotometryResponseSeries"
        ):
            series_dict[obj.name] = obj
    return series_dict


def _resolve_timing(series, n_samples: int) -> tuple[float, np.ndarray]:
    """
    Resolve timestamps and sampling rate from an NWB series.

    Parameters
    ----------
    series : pynwb.TimeSeries
        NWB time series object with either explicit ``timestamps`` or a
        ``rate`` attribute.
    n_samples : int
        Number of samples in the series; used to synthesise timestamps
        when only ``rate`` is available.

    Returns
    -------
    sampling_rate : float
        Sampling rate in Hz.
    timestamps : np.ndarray
        1-D array of timestamps in seconds.

    Raises
    ------
    ValueError
        If neither ``timestamps`` nor ``rate`` is available on the series.
    """
    if series.timestamps is not None:
        timestamps = np.array(series.timestamps[:])
        if len(timestamps) > 1:
            dt = timestamps[-1] - timestamps[0]
            sampling_rate = (len(timestamps) - 1) / dt
        else:
            has_rate = hasattr(series, "rate") and series.rate
            sampling_rate = series.rate if has_rate else 1.0
    elif hasattr(series, "rate") and series.rate:
        sampling_rate = float(series.rate)
        has_t_start = hasattr(series, "starting_time")
        t_start = series.starting_time if has_t_start else 0.0
        timestamps = np.arange(n_samples) / sampling_rate + (t_start or 0.0)
    else:
        raise ValueError(
            f"Series {series.name} has neither timestamps nor rate"
        )
    return sampling_rate, timestamps


def _resolve_nwb_series(
    series_dict: dict[str, Any],
    series_name: str | None,
) -> str:
    """Resolve a series name, auto-selecting when only one series exists."""
    if series_name is None:
        if len(series_dict) == 1:
            return list(series_dict.keys())[0]
        raise ValueError(
            f"Multiple series found: {list(series_dict.keys())}. "
            "Please specify series_name."
        )
    if series_name not in series_dict:
        raise ValueError(
            f"Series '{series_name}' not found. "
            f"Available: {list(series_dict.keys())}"
        )
    return series_name


# recording attribute <- FiberPhotometryTable column
# (ndx-fiber-photometry v0.2)
_FIBER_TABLE_COLUMNS = {
    "fiber_locations": "location",
    "indicator": "indicator",
    "excitation_nm": "excitation_wavelength_in_nm",
    "emission_nm": "emission_wavelength_in_nm",
}
_GLOBAL_ATTRIBUTES = ("excitation_nm", "emission_nm")


def _fiber_table_properties(series) -> dict[str, list]:
    """Read per-fiber metadata from the fiber-table rows of ``series``.

    The series' ``fiber_photometry_table_region`` names one table row per
    data column, in column order. Returns plain values, so the result stays
    valid after the file is closed. Columns the table lacks are skipped; a
    series without a region gives an empty dict.

    Returns
    -------
    dict
        Recording attribute name to one value per fiber, for
        :func:`_apply_fiber_table_properties`.
    """
    region = getattr(series, "fiber_photometry_table_region", None)
    if region is None:
        return {}
    rows = list(region.data[:])
    table = region.table
    properties = {}
    for key, column in _FIBER_TABLE_COLUMNS.items():
        if column in table.colnames:
            values = [table[column][row] for row in rows]
            if column == "indicator":
                values = [indicator.label for indicator in values]
            properties[key] = values
    return properties


def _apply_fiber_table_properties(recording, properties: dict) -> None:
    """Set the values from :func:`_fiber_table_properties` on ``recording``.

    ``excitation_nm`` and ``emission_nm`` are global, so they are only set
    when every fiber shares one value; otherwise a warning is logged.
    """
    for key, values in properties.items():
        if key in _GLOBAL_ATTRIBUTES:
            unique = set(values)
            if len(unique) != 1:
                logger.warning(
                    "Fibers differ in %s (%s); not set.", key, unique
                )
                continue
            values = unique.pop()
        setattr(recording, key, values)


class NwbFiberPhotometryExtractor(BaseFiberPhotometryRecording):
    """
    Extractor for NWB fiber photometry files.

    Reads FiberPhotometryResponseSeries objects from NWB files. Multi-channel
    series (2D data arrays) produce one fiber per column.

    Parameters
    ----------
    file_path : str or Path
        Path to the NWB file.
    series_name : str, optional
        Name of the FiberPhotometryResponseSeries to read. If None and only
        one series exists, it will be used automatically.
    name : str
        Free-text label for this recording (e.g. ``"green"``, ``"415nm"``).
        Must be provided explicitly; NWB series names encode the
        experimental signal, not illumination color.

    Examples
    --------
    >>> # Read from a single-series NWB file
    >>> recording = NwbFiberPhotometryExtractor("session.nwb")

    >>> # Read a specific series
    >>> recording = NwbFiberPhotometryExtractor(
    ...     "session.nwb",
    ...     series_name="GCaMP_signal",
    ...     name="green"
    ... )
    """

    def __init__(
        self,
        file_path: str | Path,
        series_name: str | None = None,
        name: str | None = None,
    ):
        _check_pynwb()

        nwb_path = Path(file_path)
        if not nwb_path.exists():
            raise FileNotFoundError(f"File not found: {nwb_path}")

        with NWBHDF5IO(str(nwb_path), "r") as io:
            nwbfile = io.read()

            # Discover available series
            series_dict = _discover_fiber_photometry_series(nwbfile)

            if not series_dict:
                raise ValueError(
                    f"No FiberPhotometryResponseSeries found in {nwb_path}"
                )

            series_name = _resolve_nwb_series(series_dict, series_name)
            series = series_dict[series_name]
            properties = _fiber_table_properties(series)

            # Read data
            data = np.array(series.data[:])
            n_samples = data.shape[0]

            # Handle multi-channel data
            if data.ndim == 1:
                data = data[:, np.newaxis]
                fiber_ids = [series_name]
            else:
                n_channels = data.shape[1]
                fiber_ids = [f"{series_name}_{i}" for i in range(n_channels)]

            # Get timing via pynwb convenience method (handles both
            # explicit timestamps and rate+starting_time cases)
            timestamps = series.get_timestamps()
            if timestamps is None:
                raise ValueError(
                    f"Series '{series_name}' has neither timestamps "
                    "nor rate. Cannot determine timing."
                )
            timestamps = np.asarray(timestamps)
            if series.rate is not None:
                sampling_rate = float(series.rate)
            elif len(timestamps) > 1:
                sampling_rate = (len(timestamps) - 1) / (
                    timestamps[-1] - timestamps[0]
                )
            else:
                sampling_rate = 1.0

        if name is None:
            raise ValueError(
                "name must be provided explicitly (e.g. name='green'). "
                "NWB series names encode the experimental signal "
                "(e.g. 'GCaMP_signal'), not illumination color."
            )

        # Initialize base class
        super().__init__(
            sampling_frequency=sampling_rate,
            fiber_ids=fiber_ids,
            name=name,
            dtype=data.dtype,
        )

        self._add_numpy_segment(data, timestamps)
        _apply_fiber_table_properties(self, properties)

        # Store kwargs for serialization
        self._kwargs = {
            "file_path": str(nwb_path),
            "series_name": series_name,
            "name": name,
        }

        logger.info(
            "Loaded NWB file %s, series '%s': %d fibers, %d samples, %.2f Hz",
            nwb_path.name,
            series_name,
            len(fiber_ids),
            n_samples,
            sampling_rate,
        )

    @classmethod
    def get_streams(cls, file_path: str | Path) -> tuple[list[str], list[str]]:
        """
        Discover available FiberPhotometryResponseSeries in an NWB file.

        Parameters
        ----------
        file_path : str or Path
            Path to the NWB file.

        Returns
        -------
        stream_names : list of str
            Names of available series.
        stream_ids : list of str
            Same as stream_names for NWB files.
        """
        _check_pynwb()

        nwb_path = Path(file_path)

        with NWBHDF5IO(str(nwb_path), "r") as io:
            nwbfile = io.read()
            series_dict = _discover_fiber_photometry_series(nwbfile)

        series_names = list(series_dict.keys())
        return series_names, series_names


def read_nwb_fiber_photometry(
    file_path: str | Path,
    series_name: str | None = None,
    name: str | None = None,
) -> NwbFiberPhotometryExtractor:
    """
    Read fiber photometry data from an NWB file.

    Convenience function that creates an NwbFiberPhotometryExtractor.

    Parameters
    ----------
    file_path : str or Path
        Path to the NWB file or folder.
    series_name : str, optional
        Name of the FiberPhotometryResponseSeries to read.
    name : str, optional
        Free-text label for this recording.

    Returns
    -------
    NwbFiberPhotometryExtractor
        The loaded recording.
    """
    return NwbFiberPhotometryExtractor(
        file_path=file_path,
        series_name=series_name,
        name=name,
    )

"""
Core classes for fiber photometry data handling.

This module provides the base classes that form the foundation of fiber-mosaic:

- FiberPhotometryMixin: The fiber-native API, mixable into any SI recording
- BaseFiberPhotometryRecording: A single named recording (wraps SI
  BaseRecording)
- FiberPhotometryRecordingGroup: Named recordings sharing fibers
- recording_from_traces: General-purpose constructor for wrapping plain numpy
  arrays as a fiber-native recording (a FiberNumpyRecording, SI's own
  NumpyRecording with FiberPhotometryMixin -- used by
  :mod:`fiber_mosaic.generation` but not specific to synthetic data)
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike
from spikeinterface.core import BaseRecording
from spikeinterface.core.numpyextractors import NumpyRecordingSegment


class FiberPhotometryMixin:
    """
    Fiber-native API for fiber photometry recordings.

    Provides fiber-photometry vocabulary on top of a SpikeInterface
    recording:

    - Channels are called "fibers"
    - `get_fluorescence()` wraps `get_traces()` with fiber-native naming

    This is deliberately separate from BaseFiberPhotometryRecording, which
    adds the source-side concerns (construction, stream discovery, segment
    loading). Keeping the API in a mixin lets recording-to-recording classes
    -- notably SpikeInterface preprocessors, which cannot inherit from an
    extractor -- expose the same fiber-native surface.

    Notes
    -----
    Must be mixed into a SpikeInterface ``BaseRecording``, on whose
    ``get_channel_ids``, ``get_num_channels``, ``get_num_segments``,
    ``get_traces``, ``get_sampling_frequency``, ``get_dtype`` and
    ``get_annotation`` it relies. It defines no ``__init__``, so it never
    interferes with the host class's construction.

    The recording's label is SpikeInterface's own ``name``, stored as the
    ``"name"`` annotation rather than an attribute, because ``copy_metadata``
    propagates annotations but not attributes -- so the name survives
    SpikeInterface preprocessing steps.

    SpikeInterface operations that build their own result class are
    overridden to return a fiber version (see
    :mod:`fiber_mosaic.core.from_spikeinterface`): ``frame_slice``
    (``time_slice`` goes through it), ``select_channels``,
    ``remove_channels``, ``rename_channels``, ``select_segments``,
    ``astype``, ``save``, ``+``
    and ``-``. Reload saved folders with :func:`fiber_mosaic.load`:
    ``spikeinterface.load`` always returns a plain recording for them. The
    output of upstream steps that fiber-mosaic does not port is still a
    plain SpikeInterface recording (issue #29).
    """

    # Some upstream classes (e.g. AstypeRecording) shadow SI's ``name``
    # property with a class attribute; restore it so the annotation wins.
    name = BaseRecording.name

    # Imports are local, as in SpikeInterface: the ports import this mixin.
    def frame_slice(
        self, start_frame: int | None, end_frame: int | None
    ) -> BaseRecording:
        """Return a frame slice that keeps the fiber API."""
        from fiber_mosaic.core.from_spikeinterface import (
            FiberFrameSliceRecording,
        )

        return FiberFrameSliceRecording(
            self, start_frame=start_frame, end_frame=end_frame
        )

    def select_channels(self, channel_ids: Sequence) -> BaseRecording:
        """Return a channel subset that keeps the fiber API."""
        from fiber_mosaic.core.from_spikeinterface import (
            FiberChannelSliceRecording,
        )

        return FiberChannelSliceRecording(self, channel_ids)

    def remove_channels(self, remove_channel_ids: Sequence) -> BaseRecording:
        """Return the recording without some channels, keeping the API."""
        # upstream validates the ids; keep its channel order, add the API
        kept = super().remove_channels(remove_channel_ids).channel_ids
        return self.select_channels(kept)

    def rename_channels(self, new_channel_ids: Sequence) -> BaseRecording:
        """Return the recording with renamed channels, keeping the API."""
        from fiber_mosaic.core.from_spikeinterface import (
            FiberChannelSliceRecording,
        )

        assert len(new_channel_ids) == self.get_num_channels(), (
            "new_channel_ids must have the same length as the number of "
            "channels in the recording"
        )
        return FiberChannelSliceRecording(
            self, renamed_channel_ids=new_channel_ids
        )

    def select_segments(
        self, segment_indices: int | list[int]
    ) -> BaseRecording:
        """Select segments, with the arguments of ``BaseRecording``."""
        from fiber_mosaic.core.from_spikeinterface import (
            FiberSelectSegmentRecording,
        )

        return FiberSelectSegmentRecording(
            self, segment_indices=segment_indices
        )

    def astype(
        self, dtype: str | np.dtype, round: bool | None = None
    ) -> BaseRecording:
        """Cast to ``dtype``, with the arguments of ``BaseRecording``."""
        from fiber_mosaic.processing.from_spikeinterface import astype

        return astype(self, dtype=dtype, round=round)

    def save(
        self, format: str = "binary", verbose: bool = False, **save_kwargs
    ) -> BaseRecording:
        """Save like SpikeInterface, returning a recording with the API."""
        from fiber_mosaic.core.from_spikeinterface import _reopen_as_fiber

        return _reopen_as_fiber(
            super().save(format=format, verbose=verbose, **save_kwargs)
        )

    def __add__(self, other: BaseRecording) -> BaseRecording:
        """Return ``self + other``, keeping the fiber API."""
        from fiber_mosaic.core.from_spikeinterface import FiberAddRecordings

        return FiberAddRecordings(self, other)

    def __sub__(self, other: BaseRecording) -> BaseRecording:
        """Return ``self - other``, keeping the fiber API."""
        from fiber_mosaic.core.from_spikeinterface import (
            FiberSubtractRecordings,
        )

        return FiberSubtractRecordings(self, other)

    @property
    def fiber_ids(self) -> np.ndarray:
        """Return the fiber identifiers (alias for channel_ids)."""
        return self.get_channel_ids()

    @property
    def fiber_locations(self) -> np.ndarray | None:
        """Return the fiber locations (i.e., brain area)."""
        if "__fiber_location__" not in self.get_property_keys():
            return None
        return self.get_property("__fiber_location__")

    @fiber_locations.setter
    def fiber_locations(self, value: np.ndarray) -> None:
        """Set the fiber locations (i.e., brain area)."""
        self.set_property("__fiber_location__", value)

    @property
    def indicator(self) -> np.ndarray | None:
        """Return the indicator used in each fiber (e.g., GCaMP)."""
        if "__indicator__" not in self.get_property_keys():
            return None
        return self.get_property("__indicator__")

    @indicator.setter
    def indicator(self, value: str | np.ndarray) -> None:
        """Set the indicator used in each fiber (e.g., GCaMP)."""
        if isinstance(value, str):
            value = np.array([value] * self.get_num_fibers())
        self.set_property("__indicator__", value)

    @property
    def excitation_nm(self) -> float | None:
        """Return the excitation wavelength in nm."""
        if "__excitation_nm__" not in self.get_annotation_keys():
            return None
        return self.get_annotation("__excitation_nm__")

    @excitation_nm.setter
    def excitation_nm(self, value: float) -> None:
        """Set the excitation wavelength in nm."""
        self.set_annotation("__excitation_nm__", value)

    @property
    def emission_nm(self) -> float | None:
        """Return the emission wavelength in nm."""
        if "__emission_nm__" not in self.get_annotation_keys():
            return None
        return self.get_annotation("__emission_nm__")

    @emission_nm.setter
    def emission_nm(self, value: float) -> None:
        """Set the emission wavelength in nm."""
        self.set_annotation("__emission_nm__", value)

    def get_fiber_ids(self) -> np.ndarray:
        """Return the fiber identifiers (alias for get_channel_ids)."""
        return self.get_channel_ids()

    def get_num_fibers(self) -> int:
        """Return the number of fibers (alias for get_num_channels)."""
        return self.get_num_channels()

    def get_fluorescence(
        self,
        segment_index: int | None = None,
        start_frame: int | None = None,
        end_frame: int | None = None,
        fiber_ids: Sequence | None = None,
    ) -> np.ndarray:
        """
        Get fluorescence traces for specified fibers and time range.

        This is a fiber-native wrapper around `get_traces()` that uses
        fiber-photometry vocabulary.

        Parameters
        ----------
        segment_index : int, optional
            The segment index. If None and only one segment exists,
            defaults to 0.
        start_frame : int, optional
            The start frame. If None, starts from the beginning.
        end_frame : int, optional
            The end frame (exclusive). If None, reads to the end.
        fiber_ids : list or array-like, optional
            The fiber IDs to retrieve. If None, returns all fibers.

        Returns
        -------
        traces : np.ndarray
            Array of shape (n_samples, n_fibers) containing the
            fluorescence data.
        """
        return self.get_traces(
            segment_index=segment_index,
            start_frame=start_frame,
            end_frame=end_frame,
            channel_ids=fiber_ids,
        )

    def __repr__(self) -> str:
        """Return a one-line summary: class, name, fiber/segment count."""
        n_seg = self.get_num_segments()
        n_fib = self.get_num_fibers()
        sf = self.get_sampling_frequency()
        dtype = self.get_dtype()
        return (
            f"{self.__class__.__name__} | name={self.name} | "
            f"{n_fib} fiber(s) | {n_seg} segment(s) | "
            f"{sf:.1f} Hz | dtype: {dtype}"
        )


class BaseFiberPhotometryRecording(FiberPhotometryMixin, BaseRecording):
    """
    Base class for fiber photometry recordings.

    This class represents a single recording from a fiber photometry
    experiment, one excitation/emission band. It wraps SpikeInterface's
    BaseRecording, takes its fiber-native API from FiberPhotometryMixin,
    and adds the source-side concerns: construction, `get_streams()` for
    format-specific discovery of available data streams, and segment
    loading.

    Each illumination band in an experiment (e.g. signal and isosbestic) should
    be its own BaseFiberPhotometryRecording instance, grouped together via
    FiberPhotometryRecordingGroup.

    Parameters
    ----------
    sampling_frequency : float
        The nominal sampling frequency in Hz.
    fiber_ids : list or array-like
        Identifiers for each fiber (will be used as channel_ids internally).
    name : str
        Free-text label for this recording (e.g. "470nm", "GCaMP6f",
        "iso"), stored as SpikeInterface's ``name``.
    dtype : dtype, optional
        The data type of the traces. Default is float64.

    Notes
    -----
    Metadata for the NWB fiber table lives in special annotations and
    properties, but are accessible through attributes:

    - ``fiber_locations``: brain area, e.g. ``["DMS", "NAc"]``.
        Set this with:
        ``rec.fiber_locations = ["DMS", "NAc"]``
    - ``indicator``: indicator label, e.g. ``["GCaMP6f", "dLight1.3b"]``.
        The ``indicator`` can be either global or per fiber, so it accepts both
        a single value or a list of values matching the number of fibers.
        Set this with:
        ``rec.indicator = ["GCaMP6f", "dLight1.3b"]`` (per-fiber assignment)
        ``rec.indicator = "GCaMP6f"`` (for global assignment)
    - ``excitation_nm`` and ``emission_nm``: wavelengths in nanometres.
        These values are global and not per fiber.
        Set these with:
        ``rec.excitation_nm = 470``
        ``rec.emission_nm = 525``

    All of them survive processing steps. A JSON file keeps
    them only when written with ``dump_to_json(..., include_properties=True)``;
    readers that take them from the file restore them when the JSON is loaded.
    """

    def __init__(
        self,
        sampling_frequency: float,
        fiber_ids: Sequence,
        name: str,
        dtype: np.dtype = np.float64,
    ):
        # Pass fiber_ids as channel_ids to SI's BaseRecording
        BaseRecording.__init__(
            self,
            sampling_frequency=sampling_frequency,
            channel_ids=list(fiber_ids),
            dtype=dtype,
        )
        # SpikeInterface stores the name as an annotation, not an attribute,
        # so copy_metadata carries it across preprocessing steps.
        self.name = name
        # Store kwargs for serialization
        self._kwargs = {
            "sampling_frequency": sampling_frequency,
            "fiber_ids": list(fiber_ids),
            "name": name,
            "dtype": str(dtype),
        }

    @classmethod
    def get_streams(
        cls, file_path: str, **kwargs
    ) -> tuple[list[str], list[str]]:
        """
        Discover available streams in a file.

        This is a discovery hook that file-format-specific readers should
        override. Returns the available stream names and IDs so users can
        choose which to load.

        Parameters
        ----------
        file_path : str
            Path to the file or folder to inspect.
        **kwargs
            Format-specific discovery options. Most readers ignore these;
            some accept keywords that mirror their constructor (e.g. the CSV
            reader accepts ``time_column`` so discovery excludes the same
            column the loader will). Overrides should declare the options
            they support explicitly.

        Returns
        -------
        stream_names : list of str
            Human-readable names of available streams.
        stream_ids : list of str
            Identifiers to pass to the reader's constructor.

        Raises
        ------
        NotImplementedError
            If the subclass does not implement this method.
        """
        raise NotImplementedError(
            f"{cls.__name__}.get_streams() must be implemented by file readers"
        )

    def _add_numpy_segment(
        self,
        traces: np.ndarray,
        timestamps: np.ndarray,
    ) -> None:
        """
        Add an in-memory segment and set its timestamps.

        Convenience method used by all file-format extractors that load
        data into NumPy arrays. Calls :meth:`add_segment` and
        :meth:`set_times` so subclasses do not repeat the boilerplate.

        Parameters
        ----------
        traces : np.ndarray
            2-D array of shape ``(n_samples, n_fibers)``. Cast to float64
            before storing.
        timestamps : np.ndarray
            1-D array of timestamps in seconds, length ``n_samples``.
        """
        t_start = float(timestamps[0]) if len(timestamps) > 0 else 0.0
        segment = NumpyRecordingSegment(
            traces=traces.astype(np.float64),
            sampling_frequency=self.get_sampling_frequency(),
            t_start=t_start,
        )
        self.add_segment(segment)
        self.set_times(timestamps, with_warning=False)


def _timestamps_per_segment(
    timestamps: ArrayLike | Sequence[ArrayLike], num_segments: int
) -> list[np.ndarray]:
    """Split ``timestamps`` into one array per segment.

    With a single segment, ``timestamps`` is that segment's 1-D array-like
    (plain list or ``np.ndarray``); with more than one, a sequence with one
    1-D array-like per segment. Deciding from ``num_segments`` rather than
    from ``timestamps``' shape keeps a plain list of floats one segment.
    """
    if num_segments == 1:
        segments = [np.asarray(timestamps)]
    else:
        segments = [np.asarray(times) for times in timestamps]

    if len(segments) != num_segments:
        raise ValueError(
            "timestamps must provide one array per segment "
            f"({num_segments} segments, got {len(segments)})"
        )
    return segments


def recording_from_traces(
    traces: np.ndarray | Sequence[np.ndarray],
    name: str,
    sampling_frequency: float,
    fiber_ids: Sequence | None = None,
    timestamps: ArrayLike | Sequence[ArrayLike] | None = None,
) -> BaseRecording:
    """Wrap traces arrays as a fiber photometry recording.

    A general-purpose constructor for building a fiber-native recording
    straight from in-memory arrays -- useful for synthetic data, quick
    scripts, or wrapping real data that arrives as arrays plus timestamps,
    without writing a dedicated file-reading subclass.

    Parameters
    ----------
    traces : np.ndarray or sequence of np.ndarray
        One ``(num_samples, num_fibers)`` array for a single segment, or one
        array per segment.
    name : str
        Free-text label for the recording, e.g. ``"green"`` or ``"iso"``,
        stored as SpikeInterface's ``name``.
    sampling_frequency : float
        Nominal acquisition rate in Hz, used for the SI time base, also
        when ``timestamps`` is given.
    fiber_ids : sequence or None, default: None
        Fiber IDs; defaults to ``"fiber_0" ... "fiber_n"``.
    timestamps : array-like or sequence of array-like, optional
        Per-sample timestamps in seconds, shared by all fibers: one 1-D
        array per segment matching ``traces`` (a bare array-like for a
        single segment; a plain list is fine too). Stored with SI's
        ``set_times``, so ``get_times()`` returns them. Raises
        :exc:`ValueError` if the number of arrays doesn't match ``traces``'
        segment count. Omit to use nominal times from
        ``sampling_frequency``, starting at 0.

    Returns
    -------
    BaseRecording
        A recording with the fiber-native API mixed in (``name``,
        ``fiber_ids``, ``get_fluorescence()``, ...).

    Notes
    -----
    Returns a
    :class:`~fiber_mosaic.core.from_spikeinterface.FiberNumpyRecording`,
    spikeinterface's own ``NumpyRecording`` (multi-segment traces, dtype
    consistency) with :class:`FiberPhotometryMixin` mixed in, rather than
    reimplementing that segment-handling here.
    """
    from fiber_mosaic.core.from_spikeinterface import FiberNumpyRecording

    first = traces if isinstance(traces, np.ndarray) else traces[0]
    if fiber_ids is None:
        fiber_ids = [f"fiber_{index}" for index in range(first.shape[1])]
    if not isinstance(traces, np.ndarray):
        # SI's NumpyRecording requires an actual list, not e.g. a tuple
        traces = list(traces)
    num_segments = 1 if isinstance(traces, np.ndarray) else len(traces)

    segments = None
    if timestamps is not None:
        segments = _timestamps_per_segment(timestamps, num_segments)

    recording = FiberNumpyRecording(
        traces_list=traces,
        sampling_frequency=sampling_frequency,
        channel_ids=list(fiber_ids),
    )
    recording.name = name

    if segments is not None:
        for segment_index, times in enumerate(segments):
            recording.set_times(times, segment_index=segment_index)

    return recording


class FiberPhotometryRecordingGroup:
    """
    A container for multiple fiber photometry recordings sharing fibers.

    This class groups several named recordings
    (BaseFiberPhotometryRecording instances) that share the same fiber
    layout but may have different timebases or sample counts.

    This is NOT a BaseRecording because the recordings can have different
    timebases, so there's no single trace matrix to return.

    Parameters
    ----------
    recordings : dict
        A dictionary mapping names to
        BaseFiberPhotometryRecording instances. All recordings must have
        identical fiber_ids in the same order.

    Examples
    --------
    >>> green = CsvFiberPhotometryExtractor("green.csv", name="green")
    >>> iso = CsvFiberPhotometryExtractor("iso.csv", name="iso")
    >>> group = FiberPhotometryRecordingGroup({"green": green, "iso": iso})
    >>> group.names
    ['green', 'iso']
    >>> group["green"].get_fluorescence()
    """

    def __init__(self, recordings: dict[str, BaseRecording]):
        if not recordings:
            raise ValueError("recordings dict cannot be empty")

        self._recordings = dict(recordings)
        self._validate_fiber_ids()

    def _validate_fiber_ids(self) -> None:
        """Validate that all recordings have identical fiber_ids."""
        fiber_ids_list = [
            tuple(rec.get_channel_ids()) for rec in self._recordings.values()
        ]
        reference = fiber_ids_list[0]
        for name, fiber_ids in zip(
            self._recordings.keys(), fiber_ids_list, strict=True
        ):
            if fiber_ids != reference:
                raise ValueError(
                    f"Recording '{name}' has different fiber_ids "
                    f"than the first recording. All recordings must "
                    f"share identical fiber_ids in the same order."
                )

    @property
    def names(self) -> list[str]:
        """Return the list of names in this group."""
        return list(self._recordings.keys())

    @property
    def fiber_ids(self) -> np.ndarray:
        """Return the shared fiber identifiers."""
        first_rec = next(iter(self._recordings.values()))
        return first_rec.get_channel_ids()

    def get_num_fibers(self) -> int:
        """Return the number of fibers shared by all recordings."""
        return len(self.fiber_ids)

    def get_recording(self, name: str) -> BaseRecording:
        """
        Get the recording for a specific name.

        Parameters
        ----------
        name : str
            The recording's key in the group.

        Returns
        -------
        BaseRecording
            The recording for the specified name.
        """
        return self._recordings[name]

    # Dict-like access
    def __getitem__(self, name: str) -> BaseRecording:
        """Return the recording for a specific name."""
        return self._recordings[name]

    def __contains__(self, name: str) -> bool:
        """Check if a name exists in this group."""
        return name in self._recordings

    def __len__(self) -> int:
        """Return the number of recordings in this group."""
        return len(self._recordings)

    def __iter__(self) -> Iterable[str]:
        """Iterate over the names in this group."""
        return iter(self._recordings)

    def keys(self):
        """Return the names in this group."""
        return self._recordings.keys()

    def values(self):
        """Return the recordings in this group."""
        return self._recordings.values()

    def items(self):
        """Return (name, recording) pairs in this group."""
        return self._recordings.items()

    def __repr__(self) -> str:
        """Return a multi-line summary listing each named recording."""
        lines = [
            f"{self.__class__.__name__} | "
            f"{self.get_num_fibers()} fiber(s), {len(self)} recording(s)"
        ]
        for name, rec in self._recordings.items():
            lines.append(f"  [{name}] {rec!r}")
        return "\n".join(lines)

"""
Core classes for fiber photometry data handling.

This module provides the base classes that form the foundation of fiber-mosaic:

- FiberPhotometryMixin: The fiber-native API, mixable into any SI recording
- BaseFiberPhotometryRecording: A single named recording (wraps SI
  BaseRecording)
- FiberPhotometryRecordingGroup: Named recordings sharing fibers
- recording_from_traces: General-purpose constructor for wrapping plain numpy
  arrays as a fiber-native recording (mixes FiberPhotometryMixin into SI's
  own NumpyRecording -- used by :mod:`fiber_mosaic.generation` but not
  specific to synthetic data)
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike
from spikeinterface.core import BaseRecording
from spikeinterface.core.numpyextractors import (
    NumpyRecording,
    NumpyRecordingSegment,
)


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
    """

    @property
    def fiber_ids(self) -> np.ndarray:
        """Return the fiber identifiers (alias for channel_ids)."""
        return self.get_channel_ids()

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

    def stages(self) -> dict[str, BaseRecording]:
        """
        Return this recording and what it was computed from, raw first.

        Keys are step names as in ``processor_dict`` (``"raw"`` for the
        input, ``"<step>_2"`` for a repeated step). Another recording a step
        used, such as a baseline or a reference, comes before the step as
        ``"<step>.<argument>"``.

        Returns
        -------
        dict of str to BaseRecording
            For ``dff`` then ``motion_correction``: ``"raw"``,
            ``"dff.baseline_recording"``, ``"dff"``,
            ``"motion_correction.reference_recording"`` and
            ``"motion_correction"``.
        """
        from fiber_mosaic.processing import processor_dict  # avoids a cycle

        parents = ("recording", "parent_recording")
        chain = [self]
        while any(key in chain[-1]._kwargs for key in parents):
            key = next(key for key in parents if key in chain[-1]._kwargs)
            chain.append(chain[-1]._kwargs[key])

        stages = {"raw": chain.pop()}
        for recording in reversed(chain):
            function = processor_dict.get(type(recording).__name__)
            step = function.__name__ if function else type(recording).__name__
            name, count = step, 1
            while name in stages:
                count += 1
                name = f"{step}_{count}"
            for key, value in recording._kwargs.items():
                if key not in parents and isinstance(value, BaseRecording):
                    stages[f"{name}.{key}"] = value
            stages[name] = recording
        return stages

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
    Metadata for the NWB fiber table lives in per-fiber SpikeInterface
    properties, one value per fiber, set with ``rec.set_property(name,
    values)``:

    - ``fiber_location``: brain area, e.g. ``["DMS", "NAc"]``. The name
      ``location`` is reserved by SpikeInterface for probe coordinates.
    - ``indicator``: indicator label, e.g. ``["GCaMP6f", "dLight1.3b"]``.
    - ``excitation_nm`` and ``emission_nm``: wavelengths in nanometres.

    All of them survive SpikeInterface processing steps. A JSON file keeps
    them only when written with ``dump_to_json(..., include_properties=True)``
    (SpikeInterface >= 0.106); readers that take them from the file restore
    them when the JSON is loaded.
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


class _FiberNumpyRecording(FiberPhotometryMixin, NumpyRecording):
    """SpikeInterface's ``NumpyRecording`` with the fiber-native API mixed in.

    Not part of the public API -- constructed only by
    :func:`recording_from_traces`, which also sets the ``name``.
    """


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
    Built on spikeinterface's own :class:`~spikeinterface.core.NumpyRecording`
    (multi-segment traces, dtype consistency) with
    :class:`FiberPhotometryMixin` mixed in, rather than reimplementing that
    segment-handling here.
    """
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

    recording = _FiberNumpyRecording(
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

"""
Ported SpikeInterface core recordings.

SpikeInterface's slicing methods (``frame_slice``, ``select_channels``, ...),
the ``+`` and ``-`` operators, ``append_recordings`` /
``concatenate_recordings``, ``save()`` and ``load()`` build plain SI classes,
which lack the fiber API.
Each class here adds :class:`~fiber_mosaic.core.base.FiberPhotometryMixin`
to one of them, and the mixin's overrides build these instead.

Each port is a plain class statement, so SpikeInterface can find it again by
``__module__`` and ``__name__`` when it reloads or unpickles a recording.
"""

from __future__ import annotations

from pathlib import Path

from spikeinterface.core import BaseRecording
from spikeinterface.core import load as si_load
from spikeinterface.core.binaryfolder import BinaryFolderRecording
from spikeinterface.core.channelslice import ChannelSliceRecording
from spikeinterface.core.frameslicerecording import FrameSliceRecording
from spikeinterface.core.numpyextractors import (
    NumpyRecording,
    SharedMemoryRecording,
)
from spikeinterface.core.operatorrecordings import (
    AddRecordings,
    SubtractRecordings,
)
from spikeinterface.core.segmentutils import (
    AppendSegmentRecording,
    ConcatenateSegmentRecording,
    SelectSegmentRecording,
)
from spikeinterface.core.zarrextractors import ZarrRecordingExtractor

from fiber_mosaic.core.base import FiberPhotometryMixin


class FiberFrameSliceRecording(FiberPhotometryMixin, FrameSliceRecording):
    """``FrameSliceRecording`` with the fiber API."""


class FiberChannelSliceRecording(FiberPhotometryMixin, ChannelSliceRecording):
    """``ChannelSliceRecording`` with the fiber API."""


class FiberSelectSegmentRecording(
    FiberPhotometryMixin, SelectSegmentRecording
):
    """``SelectSegmentRecording`` with the fiber API."""


class FiberAppendSegmentRecording(
    FiberPhotometryMixin, AppendSegmentRecording
):
    """``AppendSegmentRecording`` with the fiber API."""


class FiberConcatenateSegmentRecording(
    FiberPhotometryMixin, ConcatenateSegmentRecording
):
    """``ConcatenateSegmentRecording`` with the fiber API."""


class FiberAddRecordings(FiberPhotometryMixin, AddRecordings):
    """``AddRecordings`` with the fiber API."""


class FiberSubtractRecordings(FiberPhotometryMixin, SubtractRecordings):
    """``SubtractRecordings`` with the fiber API."""


class FiberBinaryFolderRecording(FiberPhotometryMixin, BinaryFolderRecording):
    """``BinaryFolderRecording`` with the fiber API."""


class FiberZarrRecordingExtractor(
    FiberPhotometryMixin, ZarrRecordingExtractor
):
    """``ZarrRecordingExtractor`` with the fiber API."""


class FiberNumpyRecording(FiberPhotometryMixin, NumpyRecording):
    """``NumpyRecording`` with the fiber API.

    Built by :func:`~fiber_mosaic.core.base.recording_from_traces` and by
    ``save(format="memory", sharedmem=False)``.
    """


class FiberSharedMemoryRecording(FiberPhotometryMixin, SharedMemoryRecording):
    """``SharedMemoryRecording`` with the fiber API."""


# Plain classes that save() and load() return, mapped to their fiber versions.
_FIBER_CLASSES = {
    BinaryFolderRecording: FiberBinaryFolderRecording,
    ZarrRecordingExtractor: FiberZarrRecordingExtractor,
    NumpyRecording: FiberNumpyRecording,
    SharedMemoryRecording: FiberSharedMemoryRecording,
}


def _reopen_as_fiber(
    recording: BaseRecording | dict,
) -> BaseRecording | dict:
    """Rebuild a saved or loaded recording as its fiber class.

    The folder classes reopen the same files from their kwargs, which also
    restores metadata and times from disk. The in-memory classes reuse the
    same buffers but don't store channel IDs, metadata or time vectors in
    their kwargs, so those are copied over. Anything else (already fiber,
    not a recording, a dict of recordings) is returned unchanged.
    """
    fiber_class = _FIBER_CLASSES.get(type(recording))
    if fiber_class is None:
        return recording

    kwargs = dict(recording._kwargs)
    in_memory = isinstance(recording, (NumpyRecording, SharedMemoryRecording))
    if in_memory:
        kwargs["channel_ids"] = recording.channel_ids
    if isinstance(recording, SharedMemoryRecording):
        # hand the duty of unlinking the buffers over to the fiber copy
        kwargs["main_shm_owner"] = recording.main_shm_owner
        recording.main_shm_owner = False

    fiber = fiber_class(**kwargs)
    if in_memory:
        recording.copy_metadata(fiber)
        for segment_index in range(recording.get_num_segments()):
            if recording.has_time_vector(segment_index):
                fiber.set_times(
                    recording.get_times(segment_index),
                    segment_index=segment_index,
                )
    return fiber


def load(
    file_or_folder_or_dict: str | Path | dict, **kwargs
) -> BaseRecording | dict:
    """Load like ``spikeinterface.load``, keeping the fiber API.

    ``si.load`` returns a plain ``BinaryFolderRecording`` or
    ``ZarrRecordingExtractor`` for a saved folder, whatever class was saved:
    the class is fixed by SpikeInterface. This reopens those with the fiber
    API. JSON and pickle dumps already come back as the class that was
    dumped. Folders stay plain SpikeInterface on disk, so they still load
    without fiber-mosaic.

    Parameters
    ----------
    file_or_folder_or_dict : str | Path | dict
        Path to a saved folder, JSON or pickle file, or a dict dump.
    **kwargs
        Passed to ``spikeinterface.load``.

    Returns
    -------
    BaseRecording | dict
        The loaded recording with the fiber API (a dict of recordings is
        returned unchanged).
    """
    return _reopen_as_fiber(si_load(file_or_folder_or_dict, **kwargs))


# SpikeInterface's define_function_from_class returns the class unchanged.
append_recordings = FiberAppendSegmentRecording
concatenate_recordings = FiberConcatenateSegmentRecording

__all__ = [
    "FiberAddRecordings",
    "FiberAppendSegmentRecording",
    "FiberBinaryFolderRecording",
    "FiberChannelSliceRecording",
    "FiberConcatenateSegmentRecording",
    "FiberFrameSliceRecording",
    "FiberNumpyRecording",
    "FiberSelectSegmentRecording",
    "FiberSharedMemoryRecording",
    "FiberSubtractRecordings",
    "FiberZarrRecordingExtractor",
    "append_recordings",
    "concatenate_recordings",
    "load",
]

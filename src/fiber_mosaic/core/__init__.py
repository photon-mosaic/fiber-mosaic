"""
Core module for fiber-mosaic.

Contains base classes for fiber photometry data handling:
- FiberPhotometryMixin: Fiber-native API, mixable into any SI recording
- BaseFiberPhotometryRecording: Single named recording
- FiberPhotometryRecordingGroup: Container for named recordings
- recording_from_traces: General-purpose constructor from in-memory arrays
- append_recordings, concatenate_recordings, load: SI's, keeping the fiber API
- Fiber* classes (e.g. FiberFrameSliceRecording): SI's recording classes
  with the fiber API, returned by the operations above
"""

from .base import (
    BaseFiberPhotometryRecording,
    FiberPhotometryMixin,
    FiberPhotometryRecordingGroup,
    recording_from_traces,
)
from .from_spikeinterface import (
    FiberAddRecordings,
    FiberAppendSegmentRecording,
    FiberBinaryFolderRecording,
    FiberChannelSliceRecording,
    FiberConcatenateSegmentRecording,
    FiberFrameSliceRecording,
    FiberNumpyRecording,
    FiberSelectSegmentRecording,
    FiberSharedMemoryRecording,
    FiberSubtractRecordings,
    FiberZarrRecordingExtractor,
    append_recordings,
    concatenate_recordings,
    load,
)

__all__ = [
    "BaseFiberPhotometryRecording",
    "FiberAddRecordings",
    "FiberAppendSegmentRecording",
    "FiberBinaryFolderRecording",
    "FiberChannelSliceRecording",
    "FiberConcatenateSegmentRecording",
    "FiberFrameSliceRecording",
    "FiberNumpyRecording",
    "FiberPhotometryMixin",
    "FiberPhotometryRecordingGroup",
    "FiberSelectSegmentRecording",
    "FiberSharedMemoryRecording",
    "FiberSubtractRecordings",
    "FiberZarrRecordingExtractor",
    "append_recordings",
    "concatenate_recordings",
    "load",
    "recording_from_traces",
]

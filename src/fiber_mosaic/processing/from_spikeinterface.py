"""
Ported SpikeInterface preprocessing steps.

One place to declare which upstream preprocessors fiber-mosaic offers, and
with which defaults. Each entry gives two things:

- a fiber-aware class (``Fiber...Recording``), for subclassing and isinstance
  checks;
- the public function, which dispatches over a recording, a dict of
  recordings, or a FiberPhotometryRecordingGroup.

Each port is a plain class statement, so SpikeInterface can find it again by
``__module__`` and ``__name__`` when it reloads or unpickles a step. One rule
decides whether a step belongs here:

**Its defaults must make sense for photometry.** Upstream defaults are chosen
for electrophysiology at tens of kilohertz. A port replaces them by
redeclaring ``__init__`` with new defaults; callers still override
explicitly, and the new defaults show up in `help()` and `inspect.signature`.

Where no value is right at every photometry sampling rate, a port either
derives the default from the sampling rate (``bandpass_filter``) or has no
default at all (``notch_filter``). A cutoff at or above the Nyquist frequency
is rejected with a message that names both numbers.

``common_reference`` is deliberately not ported. It subtracts a reference
computed across channels, which suits the contacts of one probe sharing one
noise source. Fibers usually sit in different brain regions, so the same
operation removes signal: one fiber comes out all zeros and two come out as
plus and minus half their difference.
"""

from __future__ import annotations

from spikeinterface.core import BaseRecording
from spikeinterface.preprocessing.preprocessing_classes import (
    BandpassFilterRecording,
    CenterRecording,
    GaussianFilterRecording,
    HighpassFilterRecording,
    NormalizeByQuantileRecording,
    NotchFilterRecording,
    ScaleRecording,
    ZScoreRecording,
)

from fiber_mosaic.core.base import FiberPhotometryMixin
from fiber_mosaic.core.core_tools import (
    define_function_handling_group_from_class,
)

#: Upper bandpass edge used when the sampling rate allows it, in Hz.
DEFAULT_BANDPASS_FREQ_MAX = 5.0


def _check_below_nyquist(
    recording: BaseRecording, freq: float, name: str
) -> None:
    """Raise if a filter frequency is not below the Nyquist frequency.

    Parameters
    ----------
    recording : BaseRecording
        The recording about to be filtered.
    freq : float
        The filter frequency to check, in Hz.
    name : str
        Parameter name to use in the error message.

    Raises
    ------
    ValueError
        If ``freq`` is at or above half the sampling frequency.
    """
    sampling_frequency = recording.get_sampling_frequency()
    nyquist = sampling_frequency / 2
    if freq >= nyquist:
        raise ValueError(
            f"{name}={freq} Hz must be below the Nyquist frequency "
            f"({nyquist} Hz at a sampling rate of {sampling_frequency} Hz)."
        )


class FiberBandpassFilterRecording(
    FiberPhotometryMixin, BandpassFilterRecording
):
    """``BandpassFilterRecording`` with photometry defaults.

    Upstream defaults are 300 Hz / 6 kHz, chosen for spike-band ephys and
    meaningless above the Nyquist frequency of a photometry rig. These are
    conventional starting points, not the right answer for any given
    experiment: 0.1 Hz removes slow drift while leaving calcium transient
    decay (~0.5-2 s) intact, and 5 Hz sits above the fastest calcium kinetics.
    Analyses should state the band they used.

    ``freq_max=None`` means 5 Hz, or a quarter of the sampling rate if that
    is lower. A fixed 5 Hz equals the Nyquist frequency at 10 Hz per band and
    would raise there; the cap only takes effect below 20 Hz. The value
    actually used is recorded in ``_kwargs["freq_max"]``.

    SpikeInterface rejects freq_min below an absolute 100 Hz threshold,
    warning about chunking artifacts. The threshold is not relative to the
    sampling rate, so it fires for every useful photometry band; the margin
    that actually prevents those artifacts is sized from freq_min separately
    (margin_ms="auto") and still applies. ``ignore_low_freq_error`` therefore
    defaults to True.
    """

    def __init__(
        self,
        recording: BaseRecording,
        freq_min: float = 0.1,
        freq_max: float | None = None,
        margin_ms: float | str = "auto",
        dtype=None,
        ignore_low_freq_error: bool = True,
        _skip_margin_warning_for_old_version: bool = False,
        **filter_kwargs,
    ) -> None:
        if freq_max is None:
            freq_max = min(
                DEFAULT_BANDPASS_FREQ_MAX,
                recording.get_sampling_frequency() / 4,
            )
        _check_below_nyquist(recording, freq_max, "freq_max")
        BandpassFilterRecording.__init__(
            self,
            recording,
            freq_min=freq_min,
            freq_max=freq_max,
            margin_ms=margin_ms,
            dtype=dtype,
            ignore_low_freq_error=ignore_low_freq_error,
            _skip_margin_warning_for_old_version=(
                _skip_margin_warning_for_old_version
            ),
            **filter_kwargs,
        )


class FiberHighpassFilterRecording(
    FiberPhotometryMixin, HighpassFilterRecording
):
    """``HighpassFilterRecording`` with photometry defaults.

    See :class:`FiberBandpassFilterRecording` for why ``freq_min`` defaults
    to 0.1 Hz and ``ignore_low_freq_error`` to True.
    """

    def __init__(
        self,
        recording: BaseRecording,
        freq_min: float = 0.1,
        margin_ms: float | str = "auto",
        dtype=None,
        ignore_low_freq_error: bool = True,
        _skip_margin_warning_for_old_version: bool = False,
        **filter_kwargs,
    ) -> None:
        HighpassFilterRecording.__init__(
            self,
            recording,
            freq_min=freq_min,
            margin_ms=margin_ms,
            dtype=dtype,
            ignore_low_freq_error=ignore_low_freq_error,
            _skip_margin_warning_for_old_version=(
                _skip_margin_warning_for_old_version
            ),
            **filter_kwargs,
        )


class FiberNotchFilterRecording(FiberPhotometryMixin, NotchFilterRecording):
    """``NotchFilterRecording`` with no default frequency.

    Upstream defaults to 3 kHz, which raises at every photometry sampling
    rate. No replacement is right everywhere: mains hum is 50 or 60 Hz
    depending on the country, and both are above the Nyquist frequency of a
    camera system (20-40 Hz per band), where there is nothing to notch out.
    ``freq`` is therefore required, and must be below the Nyquist frequency.
    """

    def __init__(
        self,
        recording: BaseRecording,
        freq: float,
        q: float = 30,
        margin_ms: float | str = "auto",
        dtype=None,
        **filter_kwargs,
    ) -> None:
        _check_below_nyquist(recording, freq, "freq")
        NotchFilterRecording.__init__(
            self,
            recording,
            freq=freq,
            q=q,
            margin_ms=margin_ms,
            dtype=dtype,
            **filter_kwargs,
        )


class FiberGaussianFilterRecording(
    FiberPhotometryMixin, GaussianFilterRecording
):
    """``GaussianFilterRecording`` with photometry defaults.

    Upstream defaults to a 300-5000 Hz band. The default here is a 0.1 Hz
    high-pass (``freq_max=None``), which behaves the same at every sampling
    rate; pass ``freq_max`` to get a band, or ``freq_min=None`` with a
    ``freq_max`` to get a low-pass.

    ``freq_max`` must be below the Nyquist frequency. Upstream accepts
    higher values and then amplifies the signal without warning: white noise
    comes out about 1.25 times larger at ``freq_max`` equal to Nyquist, and
    several times larger above it.
    """

    def __init__(
        self,
        recording: BaseRecording,
        freq_min: float | None = 0.1,
        freq_max: float | None = None,
        margin_sd: float = 5.0,
    ) -> None:
        if freq_max is not None:
            _check_below_nyquist(recording, freq_max, "freq_max")
        GaussianFilterRecording.__init__(
            self,
            recording,
            freq_min=freq_min,
            freq_max=freq_max,
            margin_sd=margin_sd,
        )
        # upstream leaves margin_sd out, so a reload would lose it
        self._kwargs["margin_sd"] = margin_sd


class FiberCenterRecording(FiberPhotometryMixin, CenterRecording):
    """``CenterRecording`` with the fiber API."""


class FiberScaleRecording(FiberPhotometryMixin, ScaleRecording):
    """``ScaleRecording`` with the fiber API."""


class FiberZScoreRecording(FiberPhotometryMixin, ZScoreRecording):
    """``ZScoreRecording`` with the fiber API."""


class FiberNormalizeByQuantileRecording(
    FiberPhotometryMixin, NormalizeByQuantileRecording
):
    """``NormalizeByQuantileRecording`` with the fiber API."""


bandpass_filter = define_function_handling_group_from_class(
    FiberBandpassFilterRecording, "bandpass_filter"
)
highpass_filter = define_function_handling_group_from_class(
    FiberHighpassFilterRecording, "highpass_filter"
)
notch_filter = define_function_handling_group_from_class(
    FiberNotchFilterRecording, "notch_filter"
)
gaussian_filter = define_function_handling_group_from_class(
    FiberGaussianFilterRecording, "gaussian_filter"
)
center = define_function_handling_group_from_class(
    FiberCenterRecording, "center"
)
scale = define_function_handling_group_from_class(FiberScaleRecording, "scale")
zscore = define_function_handling_group_from_class(
    FiberZScoreRecording, "zscore"
)
normalize_by_quantile = define_function_handling_group_from_class(
    FiberNormalizeByQuantileRecording, "normalize_by_quantile"
)

__all__ = [
    "FiberBandpassFilterRecording",
    "FiberCenterRecording",
    "FiberGaussianFilterRecording",
    "FiberHighpassFilterRecording",
    "FiberNormalizeByQuantileRecording",
    "FiberNotchFilterRecording",
    "FiberScaleRecording",
    "FiberZScoreRecording",
    "bandpass_filter",
    "center",
    "gaussian_filter",
    "highpass_filter",
    "normalize_by_quantile",
    "notch_filter",
    "scale",
    "zscore",
]

"""Signal conditioning, detrending, filtering, and respiratory waveform extraction."""

from shwaas.signals.processing import (
    detrend_signal,
    bandpass_filter,
    estimate_rate_peaks,
    estimate_rate_fft,
    process_motion_signal,
)

__all__ = [
    "detrend_signal",
    "bandpass_filter",
    "estimate_rate_peaks",
    "estimate_rate_fft",
    "process_motion_signal",
]

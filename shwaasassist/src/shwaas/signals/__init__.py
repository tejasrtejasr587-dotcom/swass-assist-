"""Signal conditioning, detrending, filtering, and respiratory waveform extraction."""

from shwaas.signals.processing import (
    bandpass_filter,
    detrend_signal,
    estimate_rate_fft,
    estimate_rate_peaks,
    process_motion_signal,
    resample_uniform,
)

__all__ = [
    "resample_uniform",
    "detrend_signal",
    "bandpass_filter",
    "estimate_rate_peaks",
    "estimate_rate_fft",
    "process_motion_signal",
]

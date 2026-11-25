"""Respiratory signal conditioning, detrending, filtering, and rate estimation.

Provides bandpass filtering, detrending, and dual-estimator respiratory rate
calculation (peak-to-peak and FFT spectral analysis) with disagreement detection.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import scipy.signal as sig

from shwaas.domain.types import (
    ProcessingConfig,
    QualityAssessment,
    LOW_SIGNAL_QUALITY,
    ESTIMATORS_DISAGREE,
    OUT_OF_SUPPORTED_RANGE,
)


def detrend_signal(signal: np.ndarray) -> np.ndarray:
    """Remove linear and low-frequency baseline drift from the raw motion signal.

    Args:
        signal: 1D array of motion magnitudes.

    Returns:
        Detrended 1D array with zero mean.
    """
    if len(signal) < 2:
        return signal.copy()
    return sig.detrend(signal, type="linear")


def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    lowcut_hz: float = 0.15,
    highcut_hz: float = 2.0,
    order: int = 2,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter to isolate paediatric breathing frequencies.

    Typical paediatric breathing rate is 15-80 bpm (0.25 - 1.33 Hz).
    Bandpass range 0.15 - 2.0 Hz corresponds to 9 - 120 bpm.

    Args:
        signal: 1D motion signal array.
        fs: Sampling frequency in Hz.
        lowcut_hz: Lower cutoff frequency in Hz.
        highcut_hz: Upper cutoff frequency in Hz.
        order: Filter order.

    Returns:
        Filtered signal array.
    """
    if len(signal) < 3 * order:
        return signal.copy()

    nyquist = 0.5 * fs
    low = max(0.01, lowcut_hz / nyquist)
    high = min(0.99, highcut_hz / nyquist)

    if low >= high:
        return signal.copy()

    b, a = sig.butter(order, [low, high], btype="bandpass")
    # Use zero-phase forward-backward filter
    try:
        filtered = sig.filtfilt(b, a, signal)
    except Exception:
        filtered = signal.copy()
    return filtered


def estimate_rate_peaks(
    signal: np.ndarray,
    timestamps: list[float],
    min_distance_s: float = 0.5,
) -> tuple[Optional[float], list[float], int]:
    """Estimate respiratory rate by detecting cycle peaks in time domain.

    Args:
        signal: Conditioned respiratory waveform.
        timestamps: Frame timestamps in seconds.
        min_distance_s: Minimum interval between peaks (0.5s = max 120 bpm).

    Returns:
        Tuple of (rate_bpm, peak_timestamps, cycle_count).
    """
    if len(signal) < 5 or len(timestamps) < 5:
        return None, [], 0

    duration = timestamps[-1] - timestamps[0]
    if duration <= 0:
        return None, [], 0

    fs = len(timestamps) / duration
    min_dist_samples = max(1, int(min_distance_s * fs))

    # Standardize signal to find prominent peaks
    std = float(np.std(signal))
    if std < 1e-6:
        return None, [], 0

    norm_sig = (signal - np.mean(signal)) / std
    peaks, _ = sig.find_peaks(norm_sig, height=0.2, distance=min_dist_samples)

    if len(peaks) < 2:
        return None, [], 0

    peak_times = [timestamps[i] for i in peaks]
    intervals = np.diff(peak_times)

    if len(intervals) == 0:
        return None, [], 0

    median_interval = float(np.median(intervals))
    if median_interval <= 0:
        return None, [], 0

    rate_bpm = 60.0 / median_interval
    cycle_count = len(peaks)

    return rate_bpm, peak_times, cycle_count


def estimate_rate_fft(
    signal: np.ndarray,
    fs: float,
    lowcut_hz: float = 0.15,
    highcut_hz: float = 2.0,
) -> tuple[Optional[float], float, np.ndarray, np.ndarray]:
    """Estimate respiratory rate using FFT spectral peak and compute SNR proxy.

    Args:
        signal: Conditioned 1D signal.
        fs: Sampling rate in Hz.
        lowcut_hz: Lower bound of search window in Hz.
        highcut_hz: Upper bound of search window in Hz.

    Returns:
        Tuple of (rate_bpm, snr_score, frequencies, power_spectrum).
    """
    n = len(signal)
    if n < 10 or fs <= 0:
        return None, 0.0, np.array([]), np.array([])

    # Compute FFT
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    fft_vals = np.abs(np.fft.rfft(signal * np.hamming(n))) ** 2

    # Bandpass mask
    mask = (freqs >= lowcut_hz) & (freqs <= highcut_hz)
    if not np.any(mask):
        return None, 0.0, freqs, fft_vals

    band_freqs = freqs[mask]
    band_power = fft_vals[mask]

    peak_idx = int(np.argmax(band_power))
    peak_freq = band_freqs[peak_idx]
    rate_bpm = float(peak_freq * 60.0)

    # Compute peak prominence / SNR proxy
    total_power = float(np.sum(band_power))
    peak_power = float(band_power[peak_idx])
    snr_score = float(peak_power / (total_power + 1e-9))

    return rate_bpm, snr_score, freqs[mask], band_power


def process_motion_signal(
    raw_signal: np.ndarray,
    timestamps: list[float],
    config: Optional[ProcessingConfig] = None,
) -> dict:
    """Full signal processing pipeline: detrend, bandpass, dual rate estimation, quality check.

    Args:
        raw_signal: Raw optical flow displacement signal.
        timestamps: List of timestamps in seconds.
        config: Optional processing configuration.

    Returns:
        Dict with conditioned signal, estimated rate, peaks, quality assessment, and method details.
    """
    if len(raw_signal) < 10 or len(timestamps) < 10:
        return {
            "conditioned_signal": raw_signal,
            "rate_bpm": None,
            "peak_rate_bpm": None,
            "fft_rate_bpm": None,
            "peak_times": [],
            "cycle_count": 0,
            "quality": QualityAssessment(
                acceptable=False,
                score=0.0,
                reason_codes=frozenset({LOW_SIGNAL_QUALITY}),
            ),
        }

    duration = timestamps[-1] - timestamps[0]
    fs = len(timestamps) / max(duration, 1e-6)

    detrended = detrend_signal(raw_signal)
    conditioned = bandpass_filter(detrended, fs=fs, lowcut_hz=0.15, highcut_hz=2.0)

    # Dual rate estimation
    peak_rate, peak_times, cycle_count = estimate_rate_peaks(conditioned, timestamps)
    fft_rate, snr_score, freqs, spectrum = estimate_rate_fft(conditioned, fs=fs)

    reason_codes = set()
    disagreement_bpm = 0.0

    if peak_rate is not None and fft_rate is not None:
        disagreement_bpm = abs(peak_rate - fft_rate)
        max_tol = config.estimator_disagreement_tolerance_bpm if config else 8.0
        if disagreement_bpm > max_tol:
            reason_codes.add(ESTIMATORS_DISAGREE)
        # Use average of both if reasonably close, or fft_rate if robust
        chosen_rate = float((peak_rate + fft_rate) / 2.0)
    elif fft_rate is not None:
        chosen_rate = float(fft_rate)
    elif peak_rate is not None:
        chosen_rate = float(peak_rate)
    else:
        chosen_rate = None
        reason_codes.add(LOW_SIGNAL_QUALITY)

    # Sanity check paediatric boundaries (10 - 100 bpm)
    if chosen_rate is not None and not (12.0 <= chosen_rate <= 110.0):
        reason_codes.add(OUT_OF_SUPPORTED_RANGE)

    # Overall quality score
    base_score = float(np.clip(snr_score * 2.5, 0.0, 1.0))
    if ESTIMATORS_DISAGREE in reason_codes:
        base_score = min(base_score, 0.4)
    if OUT_OF_SUPPORTED_RANGE in reason_codes:
        base_score = 0.0

    quality = QualityAssessment(
        acceptable=len(reason_codes) == 0 and base_score >= 0.4,
        score=base_score,
        reason_codes=frozenset(reason_codes),
        details={
            "peak_rate_bpm": peak_rate,
            "fft_rate_bpm": fft_rate,
            "disagreement_bpm": disagreement_bpm,
            "snr_score": snr_score,
            "duration_s": duration,
        },
    )

    return {
        "conditioned_signal": conditioned,
        "rate_bpm": chosen_rate if quality.acceptable else None,
        "peak_rate_bpm": peak_rate,
        "fft_rate_bpm": fft_rate,
        "peak_times": peak_times,
        "cycle_count": cycle_count,
        "quality": quality,
        "freqs": freqs,
        "spectrum": spectrum,
    }

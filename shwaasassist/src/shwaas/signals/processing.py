"""Respiratory signal conditioning, VFR resampling, filtering, and rate estimation.

Provides PCHIP uniform resampling for variable-frame-rate video timestamps,
zero-phase SOS Butterworth bandpass filtering, and dual-estimator respiratory
rate calculation (prominence peak-to-peak and zero-padded parabolic FFT) with
disagreement and quality gating.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import scipy.signal as sig
from scipy.interpolate import PchipInterpolator

from shwaas.domain.types import (
    ESTIMATORS_DISAGREE,
    LOW_SIGNAL_QUALITY,
    OUT_OF_SUPPORTED_RANGE,
    TIMESTAMP_ERROR,
    ProcessingConfig,
    QualityAssessment,
)


def resample_uniform(
    signal: np.ndarray,
    timestamps: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample a possibly variable-frame-rate signal onto a uniform grid.

    Uses `scipy.interpolate.PchipInterpolator` at `fs = round(1 / median(dt))`
    so downstream Butterworth filtering and FFT operate on evenly spaced samples.

    Args:
        signal: 1D signal array.
        timestamps: Monotonically increasing frame timestamps in seconds.

    Returns:
        Tuple of (resampled_signal, uniform_timestamps, fs_hz).

    Raises:
        ValueError: If inputs are empty, mismatched, or timestamps are non-monotonic.
    """
    arr = np.asarray(signal, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)

    if len(arr) < len(ts) and len(arr) >= 2:
        ts = ts[-len(arr):]

    if len(arr) < 2 or len(ts) != len(arr):
        raise ValueError(
            f"Signal length ({len(arr)}) and timestamp length ({len(ts)}) must match and be >= 2"
        )

    if not np.all(np.isfinite(ts)) or not np.all(np.isfinite(arr)):
        raise ValueError("Signal and timestamps must contain only finite values")

    dts = np.diff(ts)
    if np.any(dts <= 0):
        raise ValueError("Timestamps must be strictly monotonically increasing")

    median_dt = float(np.median(dts))
    fs = float(max(1, int(round(1.0 / median_dt))))

    duration = float(ts[-1] - ts[0])
    n_uniform = max(2, int(np.floor(duration * fs + 1e-9)) + 1)
    t_uniform = ts[0] + np.arange(n_uniform, dtype=np.float64) / fs
    t_eval = np.clip(t_uniform, ts[0], ts[-1])

    interpolator = PchipInterpolator(ts, arr)
    resampled = np.asarray(interpolator(t_eval), dtype=np.float64)
    return resampled, t_uniform, fs


def detrend_signal(signal: np.ndarray) -> np.ndarray:
    """Remove linear baseline drift from the motion signal."""
    arr = np.asarray(signal, dtype=np.float64)
    if len(arr) < 2:
        return arr.copy()
    return sig.detrend(arr, type="linear")


def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    lowcut_hz: float = 0.15,
    highcut_hz: float = 2.0,
    order: int = 2,
) -> np.ndarray:
    """Apply a zero-phase SOS Butterworth bandpass filter for paediatric breathing.

    Bandpass range 0.15 - 2.0 Hz corresponds to 9 - 120 bpm.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if len(arr) < 4 or fs <= 0:
        return arr.copy()

    nyquist = 0.5 * fs
    low = max(1e-4, lowcut_hz / nyquist)
    high = min(0.99, highcut_hz / nyquist)
    if low >= high:
        return arr.copy()

    sos = sig.butter(order, [low, high], btype="bandpass", output="sos")
    default_padlen = 3 * (2 * sos.shape[0] + 1)
    padlen = min(default_padlen, len(arr) - 1)
    try:
        return sig.sosfiltfilt(sos, arr, padlen=padlen)
    except Exception:
        return arr.copy()


def estimate_rate_peaks(
    signal: np.ndarray,
    timestamps: list[float] | np.ndarray,
    min_distance_s: float = 0.5,
    min_prominence: float = 0.5,
) -> tuple[Optional[float], list[float], int]:
    """Estimate respiratory rate by detecting prominent cycle peaks in time domain."""
    arr = np.asarray(signal, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    if len(arr) < 5 or len(ts) < 5 or len(arr) != len(ts):
        return None, [], 0

    dts = np.diff(ts)
    if len(dts) == 0 or np.any(dts <= 0):
        return None, [], 0

    median_dt = float(np.median(dts))
    fs = 1.0 / median_dt
    min_dist_samples = max(1, int(round(min_distance_s * fs)))

    std = float(np.std(arr))
    if std < 1e-6:
        return None, [], 0

    norm_sig = (arr - np.mean(arr)) / std
    peaks, _ = sig.find_peaks(
        norm_sig,
        prominence=min_prominence,
        distance=min_dist_samples,
    )

    if len(peaks) < 2:
        return None, [], 0

    peak_times: list[float] = []
    for idx in peaks:
        t_peak = float(ts[idx])
        if 0 < idx < len(norm_sig) - 1:
            y_m1 = float(norm_sig[idx - 1])
            y_0 = float(norm_sig[idx])
            y_p1 = float(norm_sig[idx + 1])
            denom = y_m1 - 2.0 * y_0 + y_p1
            if denom < 0.0:
                delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))
                local_dt = 0.5 * float(ts[idx + 1] - ts[idx - 1])
                t_peak += delta * local_dt
        peak_times.append(t_peak)

    intervals = np.diff(peak_times)
    if len(intervals) == 0:
        return None, [], 0

    median_interval = float(np.median(intervals))
    if median_interval <= 0:
        return None, [], 0

    rate_bpm = 60.0 / median_interval
    return float(rate_bpm), peak_times, int(len(peaks))


def estimate_rate_fft(
    signal: np.ndarray,
    fs: float,
    lowcut_hz: float = 0.15,
    highcut_hz: float = 2.0,
) -> tuple[Optional[float], float, np.ndarray, np.ndarray]:
    """Estimate respiratory rate using zero-padded Hamming FFT + parabolic interpolation."""
    arr = np.asarray(signal, dtype=np.float64)
    n = len(arr)
    if n < 10 or fs <= 0 or float(np.std(arr)) < 1e-9:
        return None, 0.0, np.array([]), np.array([])

    n_fft = max(4096, 1 << (n - 1).bit_length())
    windowed = (arr - np.mean(arr)) * np.hamming(n)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    fft_vals = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2

    mask = (freqs >= lowcut_hz) & (freqs <= highcut_hz)
    if not np.any(mask):
        return None, 0.0, np.array([]), np.array([])

    band_freqs = freqs[mask]
    band_power = fft_vals[mask]
    total_power = float(np.sum(band_power))
    if total_power <= 1e-12:
        return None, 0.0, band_freqs, band_power

    local_idx = int(np.argmax(band_power))
    global_idx = int(np.flatnonzero(mask)[local_idx])

    delta = 0.0
    if 0 < global_idx < len(fft_vals) - 1:
        y_m1 = float(fft_vals[global_idx - 1])
        y_0 = float(fft_vals[global_idx])
        y_p1 = float(fft_vals[global_idx + 1])
        denom = y_m1 - 2.0 * y_0 + y_p1
        if denom < 0.0:
            delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))

    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
    peak_freq = float(np.clip(freqs[global_idx] + delta * df, lowcut_hz, highcut_hz))
    rate_bpm = float(peak_freq * 60.0)

    # Resolution-invariant SNR proxy: energy in main lobe (+/- fs/n) vs total in-band power
    lobe_halfwidth_hz = 1.0 * fs / n
    lobe_mask = mask & (np.abs(freqs - peak_freq) <= lobe_halfwidth_hz)
    lobe_power = float(np.sum(fft_vals[lobe_mask]))
    snr_score = float(np.clip(lobe_power / (total_power + 1e-12), 0.0, 1.0))

    return rate_bpm, snr_score, band_freqs, band_power


def process_motion_signal(
    raw_signal: np.ndarray,
    timestamps: list[float] | np.ndarray,
    config: Optional[ProcessingConfig] = None,
) -> dict:
    """Full pipeline: VFR resample, detrend, SOS bandpass, dual estimation, quality check."""
    if len(raw_signal) < 10 or len(timestamps) < 10:
        return {
            "conditioned_signal": np.asarray(raw_signal, dtype=np.float64),
            "signal_timestamps": np.asarray(timestamps, dtype=np.float64),
            "fs": 0.0,
            "rate_bpm": None,
            "peak_rate_bpm": None,
            "fft_rate_bpm": None,
            "peak_times": [],
            "cycle_count": 0,
            "snr_proxy": 0.0,
            "quality": QualityAssessment(
                acceptable=False,
                score=0.0,
                reason_codes=frozenset({LOW_SIGNAL_QUALITY}),
            ),
            "freqs": np.array([]),
            "spectrum": np.array([]),
        }

    try:
        uniform_signal, uniform_ts, fs = resample_uniform(raw_signal, timestamps)
    except ValueError:
        return {
            "conditioned_signal": np.asarray(raw_signal, dtype=np.float64),
            "signal_timestamps": np.asarray(timestamps, dtype=np.float64),
            "fs": 0.0,
            "rate_bpm": None,
            "peak_rate_bpm": None,
            "fft_rate_bpm": None,
            "peak_times": [],
            "cycle_count": 0,
            "snr_proxy": 0.0,
            "quality": QualityAssessment(
                acceptable=False,
                score=0.0,
                reason_codes=frozenset({TIMESTAMP_ERROR}),
            ),
            "freqs": np.array([]),
            "spectrum": np.array([]),
        }

    lowcut = config.bandpass_low_hz if config else 0.15
    highcut = config.bandpass_high_hz if config else 2.0
    qual_thresh = config.quality_threshold if config else 0.45
    max_tol = config.estimator_disagreement_tolerance_bpm if config else 8.0

    detrended = detrend_signal(uniform_signal)
    conditioned = bandpass_filter(detrended, fs=fs, lowcut_hz=lowcut, highcut_hz=highcut)

    peak_rate, peak_times, cycle_count = estimate_rate_peaks(conditioned, uniform_ts)
    fft_rate, snr_score, freqs, spectrum = estimate_rate_fft(
        conditioned, fs=fs, lowcut_hz=lowcut, highcut_hz=highcut
    )

    reason_codes: set[str] = set()
    disagreement_bpm = 0.0

    if peak_rate is not None and fft_rate is not None:
        disagreement_bpm = abs(peak_rate - fft_rate)
        if disagreement_bpm > max_tol:
            reason_codes.add(ESTIMATORS_DISAGREE)
        chosen_rate = float(0.5 * (peak_rate + fft_rate))
    elif fft_rate is not None:
        chosen_rate = float(fft_rate)
    elif peak_rate is not None:
        chosen_rate = float(peak_rate)
    else:
        chosen_rate = None
        reason_codes.add(LOW_SIGNAL_QUALITY)

    if chosen_rate is not None and not (12.0 <= chosen_rate <= 110.0):
        reason_codes.add(OUT_OF_SUPPORTED_RANGE)

    base_score = float(np.clip(snr_score, 0.0, 1.0))
    if ESTIMATORS_DISAGREE in reason_codes:
        base_score = min(base_score, 0.4)
    if OUT_OF_SUPPORTED_RANGE in reason_codes:
        base_score = 0.0
    if base_score < qual_thresh:
        reason_codes.add(LOW_SIGNAL_QUALITY)

    duration = float(uniform_ts[-1] - uniform_ts[0])
    quality = QualityAssessment(
        acceptable=len(reason_codes) == 0 and base_score >= qual_thresh,
        score=base_score,
        reason_codes=frozenset(reason_codes),
        details={
            "peak_rate_bpm": peak_rate,
            "fft_rate_bpm": fft_rate,
            "disagreement_bpm": disagreement_bpm,
            "snr_score": snr_score,
            "duration_s": duration,
            "fs_hz": fs,
        },
    )

    return {
        "conditioned_signal": conditioned,
        "signal_timestamps": uniform_ts,
        "fs": fs,
        "rate_bpm": chosen_rate if quality.acceptable else None,
        "peak_rate_bpm": peak_rate,
        "fft_rate_bpm": fft_rate,
        "peak_times": peak_times,
        "cycle_count": cycle_count,
        "snr_proxy": snr_score,
        "quality": quality,
        "freqs": freqs,
        "spectrum": spectrum,
    }

"""Deterministic synthetic respiratory-video generator for ShwaasAssist 2.0.

Generates controlled synthetic grayscale videos with independently measurable
ground truth respiratory motion. Used for engineering evaluation of the
respiratory-rate estimation engine.

All generated videos are non-identifying and suitable for development testing
only. This module does not process or contain real patient data.
"""

from __future__ import annotations

import numpy as np

from shwaas.domain.types import (
    QualityAssessment,
    LOW_SIGNAL_QUALITY,
    INSUFFICIENT_DURATION,
)


def generate_synthetic_respiratory_video(
    target_rate_bpm: float,
    duration_s: float,
    fps: float,
    frame_width: int = 64,
    frame_height: int = 64,
    motion_amplitude_px: float = 5.0,
    seed: int | None = None,
) -> dict:
    """Generate a controlled synthetic video with known respiratory motion."""
    if seed is not None:
        np.random.seed(seed)

    fps = float(fps)
    duration_s = float(duration_s)
    n_frames = int(duration_s * fps)

    if n_frames < 3:
        raise ValueError(f"Too few frames: {n_frames}; need at least 3")

    dominant_hz = target_rate_bpm / 60.0
    t = np.linspace(0, duration_s, n_frames, endpoint=False)
    ideal_signal = motion_amplitude_px * np.sin(2 * np.pi * dominant_hz * t)

    background = np.random.randint(0, 255, (frame_height, frame_width), dtype=np.uint8)
    video = np.zeros((n_frames, frame_height, frame_width), dtype=np.uint8)

    roi_y1 = int(frame_height * 0.25)
    roi_y2 = int(frame_height * 0.75)
    roi_x1 = int(frame_width * 0.3)
    roi_x2 = int(frame_width * 0.7)

    roi_y1 = max(0, min(roi_y1, frame_height - 1))
    roi_y2 = max(roi_y1 + 1, min(roi_y2, frame_height))
    roi_x1 = max(0, min(roi_x1, frame_width - 1))
    roi_x2 = max(roi_x1 + 1, min(roi_x2, frame_width))

    for frame_idx in range(n_frames):
        frame = background.copy()
        displacement = ideal_signal[frame_idx]
        shift_px = int(displacement)
        gradient = np.linspace(0, 255, roi_x2 - roi_x1, dtype=np.uint8)
        roi_frame = np.tile(gradient, (roi_y2 - roi_y1, 1))
        rolled = np.roll(roi_frame, shift_px, axis=1)
        frame[roi_y1:roi_y2, roi_x1:roi_x2] = rolled
        video[frame_idx] = frame

    timestamps = [i / fps for i in range(n_frames)]

    peaks_indices = []
    for i in range(1, len(ideal_signal) - 1):
        if ideal_signal[i] > ideal_signal[i - 1] and ideal_signal[i] > ideal_signal[i + 1]:
            peaks_indices.append(i)
    ground_truth_peaks_s = [timestamps[i] for i in peaks_indices]

    quality_score = 1.0
    reason_codes = frozenset()
    if motion_amplitude_px < 1.0:
        quality_score = 0.3
        reason_codes |= frozenset({LOW_SIGNAL_QUALITY})
    if duration_s < 15.0:
        quality_score = min(quality_score, 0.5)
        reason_codes |= frozenset({INSUFFICIENT_DURATION})

    quality = QualityAssessment(
        acceptable=quality_score >= 0.5,
        score=quality_score,
        reason_codes=reason_codes,
    )

    return {
        "video": video,
        "timestamps": timestamps,
        "ground_truth_rate_bpm": float(target_rate_bpm),
        "ground_truth_signal": ideal_signal,
        "ground_truth_peaks_s": ground_truth_peaks_s,
        "quality": quality,
        "config": {
            "target_rate_bpm": target_rate_bpm,
            "duration_s": duration_s,
            "fps": fps,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "motion_amplitude_px": motion_amplitude_px,
            "seed": seed,
        },
    }

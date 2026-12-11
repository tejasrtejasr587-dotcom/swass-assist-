"""Deterministic synthetic respiratory-video generator for ShwaasAssist 2.0.

Generates controlled synthetic grayscale videos with independently measurable
ground truth respiratory motion. Used for engineering evaluation of the
respiratory-rate estimation engine.

All generated videos are non-identifying and suitable for development testing
only. This module does not process or contain real patient data.
"""

from __future__ import annotations

import cv2
import numpy as np

from shwaas.domain.types import (
    INSUFFICIENT_DURATION,
    LOW_SIGNAL_QUALITY,
    QualityAssessment,
)


def _make_textured_patch(
    height: int,
    width: int,
    rng: np.random.RandomState,
    contrast: float = 45.0,
) -> np.ndarray:
    """Create a 2D-textured uint8 patch suitable for Shi-Tomasi corner tracking."""
    noise = rng.normal(0.0, contrast, (height, width)).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (5, 5), 1.1)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    grid = 30.0 * np.sin(2.0 * np.pi * xx / 10.0) * np.cos(2.0 * np.pi * yy / 10.0)
    patch = np.clip(128.0 + smooth + grid, 20.0, 235.0)
    return patch.astype(np.uint8)


def generate_synthetic_respiratory_video(
    target_rate_bpm: float,
    duration_s: float,
    fps: float,
    frame_width: int = 64,
    frame_height: int = 64,
    motion_amplitude_px: float = 5.0,
    seed: int | None = None,
    timestamps: list[float] | None = None,
    region: str = "torso",
) -> dict:
    """Generate a controlled synthetic video with known sub-pixel respiratory motion."""
    rng = np.random.RandomState(seed)

    fps = float(fps)
    if timestamps is not None:
        t = np.asarray(timestamps, dtype=np.float64)
        n_frames = len(t)
        ts_list = [float(x) for x in t]
        effective_duration = float(t[-1] - t[0]) if n_frames >= 2 else 0.0
    else:
        effective_duration = float(duration_s)
        n_frames = int(round(effective_duration * fps))
        t = np.linspace(0.0, effective_duration, n_frames, endpoint=False)
        ts_list = [float(x) for x in t]

    if n_frames < 3:
        raise ValueError(f"Too few frames: {n_frames}; need at least 3")

    dominant_hz = target_rate_bpm / 60.0
    ideal_signal = motion_amplitude_px * np.sin(2.0 * np.pi * dominant_hz * t)

    background = _make_textured_patch(frame_height, frame_width, rng, contrast=40.0)
    video = np.zeros((n_frames, frame_height, frame_width), dtype=np.uint8)

    if region == "chest":
        y_fracs = (0.08, 0.52)
        x_fracs = (0.28, 0.72)
    elif region == "abdomen":
        y_fracs = (0.56, 0.96)
        x_fracs = (0.25, 0.75)
    else:
        y_fracs = (0.08, 0.95)
        x_fracs = (0.25, 0.75)

    roi_y1 = max(0, min(int(frame_height * y_fracs[0]), frame_height - 1))
    roi_y2 = max(roi_y1 + 1, min(int(frame_height * y_fracs[1]), frame_height))
    roi_x1 = max(0, min(int(frame_width * x_fracs[0]), frame_width - 1))
    roi_x2 = max(roi_x1 + 1, min(int(frame_width * x_fracs[1]), frame_width))

    patch_h = roi_y2 - roi_y1
    patch_w = roi_x2 - roi_x1
    pad = int(np.ceil(abs(motion_amplitude_px))) + 4
    padded_patch = _make_textured_patch(patch_h + 2 * pad, patch_w + 2 * pad, rng, contrast=55.0)

    for frame_idx in range(n_frames):
        frame = background.copy()
        dy = float(ideal_signal[frame_idx])
        warp_mat = np.float32([[1.0, 0.0, -float(pad)], [0.0, 1.0, -float(pad) + dy]])
        shifted = cv2.warpAffine(
            padded_patch,
            warp_mat,
            (patch_w, patch_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        frame[roi_y1:roi_y2, roi_x1:roi_x2] = shifted
        video[frame_idx] = frame

    peaks_indices = [
        i
        for i in range(1, len(ideal_signal) - 1)
        if ideal_signal[i] > ideal_signal[i - 1] and ideal_signal[i] > ideal_signal[i + 1]
    ]
    ground_truth_peaks_s = [ts_list[i] for i in peaks_indices]

    quality_score = 1.0
    reason_codes = frozenset()
    if motion_amplitude_px < 1.0:
        quality_score = 0.3
        reason_codes |= frozenset({LOW_SIGNAL_QUALITY})
    if effective_duration < 15.0:
        quality_score = min(quality_score, 0.5)
        reason_codes |= frozenset({INSUFFICIENT_DURATION})

    quality = QualityAssessment(
        acceptable=quality_score >= 0.5,
        score=quality_score,
        reason_codes=reason_codes,
    )

    return {
        "video": video,
        "timestamps": ts_list,
        "ground_truth_rate_bpm": float(target_rate_bpm),
        "ground_truth_signal": ideal_signal,
        "ground_truth_peaks_s": ground_truth_peaks_s,
        "quality": quality,
        "config": {
            "target_rate_bpm": target_rate_bpm,
            "duration_s": effective_duration,
            "fps": fps,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "motion_amplitude_px": motion_amplitude_px,
            "seed": seed,
            "region": region,
        },
    }

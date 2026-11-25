"""Input validation for the respiratory-rate estimation engine.

Validates frame sequences, timestamps, ROI bounds, age ranges, and
processing configuration. Never invents missing timestamps or silently
assumes nominal frame rate is exact.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from shwaas.domain.types import ROI, ProcessingConfig


class ValidationError(Exception):
    """Raised when input validation fails."""


def validate_frames(frames: list[np.ndarray]) -> None:
    """Validate a non-empty sequence of frames with consistent dimensions.

    Args:
        frames: List of grayscale frame arrays.

    Raises:
        ValidationError: If frames are empty, have inconsistent dimensions,
            or have unsupported data types.
    """
    if not frames:
        raise ValidationError("Frame sequence is empty")

    first_shape = frames[0].shape
    for i, frame in enumerate(frames):
        if frame is None:
            raise ValidationError(f"Frame {i} is None")
        if not isinstance(frame, np.ndarray):
            raise ValidationError(f"Frame {i} is not a numpy array")
        if frame.shape != first_shape:
            raise ValidationError(
                f"Frame {i} shape {frame.shape} does not match "
                f"first frame shape {first_shape}"
            )
        if frame.dtype not in (np.uint8, np.float32, np.float64):
            raise ValidationError(
                f"Frame {i} has unsupported dtype {frame.dtype}; "
                "expected uint8, float32, or float64"
            )


def validate_timestamps(
    timestamps: Optional[list[float]], num_frames: int
) -> list[float]:
    """Validate timestamps are finite, monotonically increasing, and match frame count.

    Never invents missing timestamps or assumes nominal frame rate.

    Args:
        timestamps: List of timestamps in seconds, or None.
        num_frames: Number of frames in the sequence.

    Returns:
        Validated list of timestamps.

    Raises:
        ValidationError: If timestamps are missing, wrong length, not finite,
            or not monotonically increasing.
    """
    if timestamps is None:
        raise ValidationError(
            "Timestamps are required; nominal frame rate is not assumed"
        )

    if len(timestamps) != num_frames:
        raise ValidationError(
            f"Timestamp count ({len(timestamps)}) does not match "
            f"frame count ({num_frames})"
        )

    for i, t in enumerate(timestamps):
        if t is None or not np.isfinite(t):
            raise ValidationError(f"Timestamp at index {i} is not finite: {t}")
        if i > 0 and t <= timestamps[i - 1]:
            raise ValidationError(
                f"Timestamps must be monotonically increasing; "
                f"index {i} ({t}) <= index {i-1} ({timestamps[i-1]})"
            )

    return list(timestamps)


def validate_roi(roi: ROI, frame_width: int, frame_height: int) -> None:
    """Validate ROI bounds are within frame dimensions and have adequate size.

    Args:
        roi: Region of interest to validate.
        frame_width: Width of the video frame in pixels.
        frame_height: Height of the video frame in pixels.

    Raises:
        ValidationError: If ROI is out of bounds or too small.
    """
    if not roi.is_within(frame_width, frame_height):
        raise ValidationError(
            f"ROI ({roi.x}, {roi.y}, {roi.width}x{roi.height}) is outside "
            f"frame dimensions ({frame_width}x{frame_height})"
        )

    if roi.area < 100:
        raise ValidationError(
            f"ROI area {roi.area} is too small (minimum 100 pixels)"
        )


def validate_age(age_months: int, config: ProcessingConfig) -> None:
    """Validate that the child's age is within the supported range.

    Args:
        age_months: Child's age in completed months.
        config: Processing configuration with supported age range.

    Raises:
        ValidationError: If age is outside the supported range.
    """
    if age_months < config.supported_age_min_months:
        raise ValidationError(
            f"Age {age_months} months is below supported minimum of "
            f"{config.supported_age_min_months} months"
        )
    if age_months > config.supported_age_max_months:
        raise ValidationError(
            f"Age {age_months} months is above supported maximum of "
            f"{config.supported_age_max_months} months"
        )


def validate_duration(
    timestamps: list[float], config: ProcessingConfig
) -> float:
    """Validate that the observation duration is adequate.

    Args:
        timestamps: Validated timestamps in seconds.
        config: Processing configuration.

    Returns:
        Effective duration in seconds.

    Raises:
        ValidationError: If duration is insufficient.
    """
    if len(timestamps) < 2:
        raise ValidationError("At least two timestamps are required")

    duration = timestamps[-1] - timestamps[0]
    if duration < config.min_duration_seconds:
        raise ValidationError(
            f"Observation duration {duration:.2f}s is below minimum "
            f"{config.min_duration_seconds}s"
        )
    if duration > config.max_duration_seconds:
        raise ValidationError(
            f"Observation duration {duration:.2f}s exceeds maximum "
            f"{config.max_duration_seconds}s"
        )

    return duration
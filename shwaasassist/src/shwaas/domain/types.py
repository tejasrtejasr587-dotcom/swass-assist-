"""Domain models for ShwaasAssist measurement results and quality assessment.

All models are immutable dataclasses to ensure controlled state transitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


class MeasurementStatus:
    """Permitted measurement states.

    These states keep measurement output separate from clinical interpretation.
    No state implies clinical validation or diagnosis.
    """

    ESTIMATE_AVAILABLE = "ESTIMATE_AVAILABLE"
    UNABLE_TO_MEASURE = "UNABLE_TO_MEASURE"
    INCOMPLETE_OBSERVATION = "INCOMPLETE_OBSERVATION"
    UNSUPPORTED_AGE = "UNSUPPORTED_AGE"
    INVALID_INPUT = "INVALID_INPUT"


VALID_STATUSES = frozenset({
    MeasurementStatus.ESTIMATE_AVAILABLE,
    MeasurementStatus.UNABLE_TO_MEASURE,
    MeasurementStatus.INCOMPLETE_OBSERVATION,
    MeasurementStatus.UNSUPPORTED_AGE,
    MeasurementStatus.INVALID_INPUT,
})


@dataclass(frozen=True)
class ROI:
    """Region of interest coordinates for chest/abdomen motion tracking.

    Coordinates are in pixel space: (x, y) top-left corner, width, height.
    All values must be non-negative; width and height must be positive.
    """

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.x < 0 or self.y < 0:
            raise ValueError(
                f"ROI origin must be non-negative, got x={self.x}, y={self.y}"
            )
        if self.width <= 0:
            raise ValueError(f"ROI width must be positive, got {self.width}")
        if self.height <= 0:
            raise ValueError(f"ROI height must be positive, got {self.height}")

    @property
    def area(self) -> int:
        return self.width * self.height

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px < self.x + self.width and self.y <= py < self.y + self.height

    def is_within(self, frame_width: int, frame_height: int) -> bool:
        return (
            self.x >= 0
            and self.y >= 0
            and self.x + self.width <= frame_width
            and self.y + self.height <= frame_height
        )


@dataclass(frozen=True)
class QualityAssessment:
    """Signal-quality assessment result with explicit reason codes.

    Reason codes describe why a measurement was accepted or refused.
    A quality score is an engineering heuristic, not a calibrated probability
    of clinical correctness.
    """

    acceptable: bool
    score: float
    reason_codes: frozenset[str] = field(default=frozenset())
    details: dict = field(default=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Quality score must be in [0, 1], got {self.score}")


# Quality reason codes
LOW_LIGHT = "LOW_LIGHT"
ROI_OCCLUDED = "ROI_OCCLUDED"
EXCESSIVE_CAMERA_MOTION = "EXCESSIVE_CAMERA_MOTION"
SUBJECT_MOVEMENT = "SUBJECT_MOVEMENT"
INSUFFICIENT_DURATION = "INSUFFICIENT_DURATION"
TIMESTAMP_ERROR = "TIMESTAMP_ERROR"
LOW_SIGNAL_QUALITY = "LOW_SIGNAL_QUALITY"
ESTIMATORS_DISAGREE = "ESTIMATORS_DISAGREE"
OUT_OF_SUPPORTED_RANGE = "OUT_OF_SUPPORTED_RANGE"


@dataclass(frozen=True)
class ProcessingConfig:
    """Explicit processing configuration for the respiratory-rate engine.

    All fields are required; no defaults are invented.
    """

    min_duration_seconds: float
    max_duration_seconds: float
    bandpass_low_hz: float
    bandpass_high_hz: float
    min_roi_width_px: int
    min_roi_height_px: int
    max_camera_motion_px: float
    quality_threshold: float
    supported_age_min_months: int
    supported_age_max_months: int
    fast_breathing_threshold_2_to_11_months: float
    fast_breathing_threshold_12_to_59_months: float
    estimator_disagreement_tolerance_bpm: float

    def __post_init__(self) -> None:
        if self.min_duration_seconds <= 0:
            raise ValueError("min_duration_seconds must be positive")
        if self.max_duration_seconds < self.min_duration_seconds:
            raise ValueError("max_duration_seconds must be >= min_duration_seconds")
        if not 0 < self.bandpass_low_hz < self.bandpass_high_hz:
            raise ValueError("bandpass frequencies must satisfy 0 < low < high")
        if self.quality_threshold < 0 or self.quality_threshold > 1:
            raise ValueError("quality_threshold must be in [0, 1]")


@dataclass(frozen=True)
class MeasurementResult:
    """Typed result of respiratory-rate estimation.

    Measurement output is kept separate from clinical interpretation.
    A result with ESTIMATE_AVAILABLE does not imply clinical validation.
    """

    status: str
    rate_bpm: Optional[float] = None
    effective_duration_seconds: float = 0.0
    cycle_count: int = 0
    quality: Optional[QualityAssessment] = None
    failure_reasons: frozenset[str] = field(default=frozenset())
    processing_method: str = "unspecified"
    config_version: str = "0.1.0"
    timestamps_s: Optional[np.ndarray] = None
    respiratory_signal: Optional[np.ndarray] = None
    cycle_peaks_s: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid measurement status: {self.status}")
        if self.status == MeasurementStatus.ESTIMATE_AVAILABLE and self.rate_bpm is None:
            raise ValueError("ESTIMATE_AVAILABLE requires a rate_bpm value")
        if self.rate_bpm is not None and (
            self.rate_bpm != self.rate_bpm or self.rate_bpm == float("inf")
        ):
            raise ValueError("rate_bpm must not be NaN or infinite")
        if self.effective_duration_seconds < 0:
            raise ValueError("effective_duration_seconds must be non-negative")
        if self.cycle_count < 0:
            raise ValueError("cycle_count must be non-negative")

    @property
    def has_rate(self) -> bool:
        return self.rate_bpm is not None and self.status == MeasurementStatus.ESTIMATE_AVAILABLE

    @property
    def is_usable(self) -> bool:
        return (
            self.status == MeasurementStatus.ESTIMATE_AVAILABLE
            and self.quality is not None
            and self.quality.acceptable
        )
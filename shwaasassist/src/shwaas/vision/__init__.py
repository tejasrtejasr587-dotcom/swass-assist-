"""Video input, ROI handling, optical flow, and motion extraction."""

from shwaas.vision.camera_motion import estimate_global_motion
from shwaas.vision.motion_extraction import extract_lk_motion
from shwaas.vision.roi_selection import (
    estimate_respiratory_rate,
    select_abdomen_roi,
    select_chest_roi,
    validate_roi_visibility,
)
from shwaas.vision.validation import validate_frames, validate_timestamps

__all__ = [
    "validate_frames",
    "validate_timestamps",
    "select_chest_roi",
    "select_abdomen_roi",
    "validate_roi_visibility",
    "estimate_respiratory_rate",
    "extract_lk_motion",
    "estimate_global_motion",
]

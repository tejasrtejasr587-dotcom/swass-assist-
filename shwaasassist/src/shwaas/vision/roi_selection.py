"""Region of interest selection and stabilization for chest/abdomen motion tracking.

Allows selecting the chest or abdomen as the region of interest. Tracks or
stabilizes the selected region when feasible. Validates ROI size, visibility,
texture and trackability.
"""

from __future__ import annotations

import numpy as np

from shwaas.domain.types import ROI, QualityAssessment, LOW_LIGHT, ROI_OCCLUDED


def select_chest_roi(
    frame_width: int,
    frame_height: int,
    chest_fraction: float = 0.3,
) -> ROI:
    """Select a default chest ROI positioned at the upper middle of the frame.

    Args:
        frame_width: Width of the video frame in pixels.
        frame_height: Height of the video frame in pixels.
        chest_fraction: Fraction of frame width/height to allocate to the ROI.

    Returns:
        Validated ROI for chest motion tracking.
    """
    roi_width = max(int(frame_width * chest_fraction), 50)
    roi_height = max(int(frame_height * 0.4), 50)
    roi_x = (frame_width - roi_width) // 2
    roi_y = max(int(frame_height * 0.1), 0)

    roi = ROI(x=roi_x, y=roi_y, width=roi_width, height=roi_height)
    return roi


def select_abdomen_roi(
    frame_width: int,
    frame_height: int,
    abdomen_fraction: float = 0.4,
) -> ROI:
    """Select a default abdomen ROI positioned at the lower middle of the frame.

    Args:
        frame_width: Width of the video frame in pixels.
        frame_height: Height of the video frame in pixels.
        abdomen_fraction: Fraction of frame width to allocate to the ROI.

    Returns:
        Validated ROI for abdominal motion tracking.
    """
    roi_width = max(int(frame_width * abdomen_fraction), 60)
    roi_height = max(int(frame_height * 0.4), 50)
    roi_x = (frame_width - roi_width) // 2
    roi_y = max(int(frame_height * 0.6), 0)

    roi = ROI(x=roi_x, y=roi_y, width=roi_width, height=roi_height)
    return roi


def validate_roi_visibility(
    frame: np.ndarray,
    roi: ROI,
    threshold: float = 0.1,
) -> QualityAssessment:
    """Validate that the ROI has adequate texture and is not overexposed/underexposed.

    Uses simple local variance and mean intensity checks as a proxy for visibility.

    Args:
        frame: Grayscale frame array.
        roi: Region of interest to validate.
        threshold: Minimum acceptable local variance threshold.

    Returns:
        Quality assessment indicating if ROI is usable.
    """
    y1, y2 = roi.y, roi.y + roi.height
    x1, x2 = roi.x, roi.x + roi.width

    if y2 > frame.shape[0] or x2 > frame.shape[1]:
        return QualityAssessment(
            acceptable=False, score=0.0, reason_codes=frozenset({ROI_OCCLUDED})
        )

    roi_frame = frame[y1:y2, x1:x2]

    if roi_frame.size == 0:
        return QualityAssessment(
            acceptable=False, score=0.0, reason_codes=frozenset({ROI_OCCLUDED})
        )

    mean_intensity = float(np.mean(roi_frame))
    local_variance = float(np.var(roi_frame))

    # Lighting check: adequate illumination but not overexposed/underexposed
    lighting_ok = 0.1 <= mean_intensity <= 0.9

    # Texture check: adequate local variance
    texture_ok = local_variance > threshold ** 2

    acceptable = lighting_ok and texture_ok

    reason_codes = frozenset()
    if not lighting_ok:
        reason_codes |= frozenset({LOW_LIGHT})
    if not texture_ok:
        reason_codes |= frozenset({ROI_OCCLUDED})

    score = float(np.clip((1 if lighting_ok else 0) + (1 if texture_ok else 0), 0, 2) / 2)

    return QualityAssessment(
        acceptable=acceptable,
        score=score,
        reason_codes=reason_codes,
        details={
            "mean_intensity": mean_intensity,
            "local_variance": local_variance,
        },
    )
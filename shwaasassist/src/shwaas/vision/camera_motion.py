"""Camera-motion compensation using features outside the respiratory ROI.

Estimates global image movement using features outside the respiratory ROI
where reliable background features are available.

Accounts for:
- Translation.
- Moderate rotation.
- Changes in viewing angle.
- Unreliable background tracking.

If motion compensation is inadequate, reports poor signal quality.
"""

from __future__ import annotations

import numpy as np
import cv2

from shwaas.domain.types import ROI, QualityAssessment
from shwaas.domain.types import LOW_LIGHT, ROI_OCCLUDED, EXCESSIVE_CAMERA_MOTION, SUBJECT_MOVEMENT


def estimate_global_motion(
    frames,
    timestamps,
    roi: ROI,
) -> dict:
    """Estimate global camera motion using sparse feature tracking.

    Args:
        frames: List of grayscale video frames.
        timestamps: Timestamp for each frame in seconds.
        roi: Region of interest (chest or abdomen).

    Returns:
        Dictionary with per-frame motion estimates and quality assessment.
    """
    if len(frames) < 3:
        return {
            "per_frame_translation_px": [],
            "per_frame_rotation_deg": [],
            "quality": QualityAssessment(acceptable=False, score=0.0),
            "failure_reason": "INSUFFICIENT_DURATION",
        }

    first_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY) if frames[0].ndim == 3 else frames[0]
    h, w = first_gray.shape

    roi_y1, y2 = roi.y, roi.y + roi.height
    x1, x2 = roi.x, roi.x + roi.width

    mask = np.ones((h, w), dtype=np.uint8)
    mask[roi_y1:y2, x1:x2] = 0
    mask = cv2.dilate(mask, np.ones((15, 15), dtype=np.uint8), iterations=2)

    outer_region = first_gray * mask
    prev_pts = cv2.goodFeaturesToTrack(
        outer_region,
        maxCorners=100,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=5,
    )

    if prev_pts is None or len(prev_pts) < 5:
        return {
            "per_frame_translation_px": [],
            "per_frame_rotation_deg": [],
            "quality": QualityAssessment(
                acceptable=False,
                score=0.0,
                reason_codes=frozenset({LOW_LIGHT, ROI_OCCLUDED}),
            ),
        }

    gray_prev = None
    translations_px = []
    rotations_deg = []

    for frame_idx in range(1, len(frames)):
        frame = frames[frame_idx]
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        prev_gray_for_lk = first_gray if frame_idx == 1 else gray_prev
        kp1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray_for_lk, gray, prev_pts, None)

        if st is None or len(st) == 0 or kp1 is None:
            translations_px.append(0.0)
            rotations_deg.append(0.0)
            gray_prev = gray.copy()
            continue

        good_new = prev_pts[st.ravel() == 1]
        good_old = prev_pts[st.ravel() == 1]

        if len(good_new) >= 3:
            displacements = good_new - good_old
            magnitudes = np.sqrt(np.sum(displacements ** 2, axis=1))
            mean_mag = float(np.median(magnitudes))
            dx, dy = displacements.T
            angles = np.arctan2(dy, dx)
            mean_angle = float(np.median(angles)) if len(angles) > 0 else 0.0
            rotation_deg = mean_angle * 180.0 / np.pi
        else:
            mean_mag = 0.0
            rotation_deg = 0.0

        translations_px.append(mean_mag)
        rotations_deg.append(rotation_deg)

        gray_prev = gray.copy()

    if len(translations_px) > 0:
        mean_translation = float(np.mean(translations_px))
        max_translation = float(np.max(translations_px))
        mean_rotation = float(np.mean(rotations_deg))
    else:
        mean_translation = 0.0
        max_translation = 0.0
        mean_rotation = 0.0

    EXCESSIVE_TRANSLATION_PX = 3.0
    EXCESSIVE_ROTATION_DEG = 2.0

    acceptable = (
        mean_translation <= EXCESSIVE_TRANSLATION_PX
        and max_translation <= EXCESSIVE_TRANSLATION_PX * 2
        and abs(mean_rotation) <= EXCESSIVE_ROTATION_DEG
    )

    reason_codes = frozenset()
    if mean_translation > EXCESSIVE_TRANSLATION_PX:
        reason_codes |= frozenset({EXCESSIVE_CAMERA_MOTION})
    if abs(mean_rotation) > EXCESSIVE_ROTATION_DEG:
        reason_codes |= frozenset({SUBJECT_MOVEMENT})

    score = float(
        np.clip(
            1.0 - mean_translation / EXCESSIVE_TRANSLATION_PX
            if mean_translation > 0
            else 1.0,
            0,
            1,
        )
    )

    return {
        "per_frame_translation_px": translations_px,
        "per_frame_rotation_deg": rotations_deg,
        "mean_translation_px": mean_translation,
        "max_translation_px": max_translation,
        "mean_rotation_deg": mean_rotation,
        "quality": QualityAssessment(
            acceptable=acceptable,
            score=score,
            reason_codes=reason_codes,
            details={
                "mean_translation_px": mean_translation,
                "max_translation_px": max_translation,
                "mean_rotation_deg": mean_rotation,
            },
        ),
    }
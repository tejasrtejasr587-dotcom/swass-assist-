"""Camera-motion compensation using features outside the respiratory ROI.

Estimates global image movement using features outside the respiratory ROI
where reliable background features are available.

Accounts for:
- Frame-to-frame translation (dx, dy).
- Moderate rotation.
- Automatic corner re-detection on track loss.
- Unreliable background tracking.
"""

from __future__ import annotations

import cv2
import numpy as np

from shwaas.domain.types import (
    EXCESSIVE_CAMERA_MOTION,
    INSUFFICIENT_DURATION,
    LOW_LIGHT,
    ROI,
    ROI_OCCLUDED,
    SUBJECT_MOVEMENT,
    QualityAssessment,
)


def _to_gray_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR or grayscale frame of any numeric dtype to 2D uint8."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if gray.dtype == np.uint8:
        return gray
    max_val = float(np.max(gray)) if gray.size > 0 else 0.0
    if max_val <= 1.0:
        return (np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.clip(gray, 0.0, 255.0).astype(np.uint8)


def _build_background_mask(height: int, width: int, roi: ROI) -> np.ndarray:
    """Build a uint8 mask (255 outside dilated ROI, 0 inside)."""
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    y1 = max(0, min(roi.y, height))
    y2 = max(0, min(roi.y + roi.height, height))
    x1 = max(0, min(roi.x, width))
    x2 = max(0, min(roi.x + roi.width, width))
    roi_mask[y1:y2, x1:x2] = 255

    margin = max(3, min(height, width) // 32)
    if margin % 2 == 0:
        margin += 1
    kernel = np.ones((margin, margin), dtype=np.uint8)
    dilated_roi = cv2.dilate(roi_mask, kernel, iterations=1)
    bg_mask = cv2.bitwise_not(dilated_roi)

    if int(np.count_nonzero(bg_mask)) < 50:
        bg_mask = cv2.bitwise_not(roi_mask)
    return bg_mask


def _detect_background_corners(gray: np.ndarray, bg_mask: np.ndarray) -> np.ndarray | None:
    """Detect Shi-Tomasi corners strictly inside the background mask."""
    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=100,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=5,
        mask=bg_mask,
    )


def estimate_global_motion(
    frames: list[np.ndarray],
    timestamps: list[float],
    roi: ROI,
    lk_params: dict | None = None,
) -> dict:
    """Estimate global camera motion using sparse feature tracking outside the ROI.

    Args:
        frames: List of grayscale or BGR video frames.
        timestamps: Timestamp for each frame in seconds.
        roi: Region of interest (chest or abdomen).
        lk_params: Optional Lucas-Kanade parameters.

    Returns:
        Dictionary with per-frame translation (magnitude and signed dx/dy),
        rotation estimates, and quality assessment.
    """
    if lk_params is None:
        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

    if len(frames) < 3:
        return {
            "per_frame_translation_px": [],
            "per_frame_dx_px": [],
            "per_frame_dy_px": [],
            "per_frame_rotation_deg": [],
            "quality": QualityAssessment(
                acceptable=False,
                score=0.0,
                reason_codes=frozenset({INSUFFICIENT_DURATION}),
            ),
            "failure_reason": INSUFFICIENT_DURATION,
        }

    gray_frames = [_to_gray_uint8(f) for f in frames]
    h, w = gray_frames[0].shape
    bg_mask = _build_background_mask(h, w, roi)

    prev_pts = _detect_background_corners(gray_frames[0], bg_mask)
    if prev_pts is None or len(prev_pts) < 5:
        return {
            "per_frame_translation_px": [],
            "per_frame_dx_px": [],
            "per_frame_dy_px": [],
            "per_frame_rotation_deg": [],
            "quality": QualityAssessment(
                acceptable=False,
                score=0.0,
                reason_codes=frozenset({LOW_LIGHT, ROI_OCCLUDED}),
            ),
        }

    initial_count = len(prev_pts)
    gray_prev = gray_frames[0]
    translations_px: list[float] = []
    dx_list: list[float] = []
    dy_list: list[float] = []
    rotations_deg: list[float] = []

    for frame_idx in range(1, len(gray_frames)):
        gray = gray_frames[frame_idx]
        kp1, st, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray, prev_pts, None, **lk_params)

        valid_mask = np.zeros(len(prev_pts), dtype=bool)
        if st is not None and kp1 is not None:
            pts_new = kp1.reshape(-1, 2)
            in_bounds = (
                np.isfinite(pts_new[:, 0])
                & np.isfinite(pts_new[:, 1])
                & (pts_new[:, 0] >= 0.0)
                & (pts_new[:, 0] < float(w))
                & (pts_new[:, 1] >= 0.0)
                & (pts_new[:, 1] < float(h))
            )
            valid_mask = (st.ravel() == 1) & in_bounds

        if int(np.count_nonzero(valid_mask)) >= 3:
            good_old = prev_pts[valid_mask].reshape(-1, 2)
            good_new = kp1[valid_mask].reshape(-1, 2)
            displacements = good_new - good_old

            dx_bg = float(np.median(displacements[:, 0]))
            dy_bg = float(np.median(displacements[:, 1]))
            magnitudes = np.hypot(displacements[:, 0], displacements[:, 1])
            med_mag = float(np.median(magnitudes))

            rotation_deg = 0.0
            if len(good_old) >= 4:
                affine_mat, _ = cv2.estimateAffinePartial2D(good_old, good_new)
                if affine_mat is not None:
                    rotation_deg = float(np.degrees(np.arctan2(affine_mat[1, 0], affine_mat[0, 0])))

            prev_pts = good_new.reshape(-1, 1, 2)
            if len(prev_pts) < max(5, int(0.5 * initial_count)):
                refreshed = _detect_background_corners(gray, bg_mask)
                if refreshed is not None and len(refreshed) >= 5:
                    prev_pts = refreshed
                    initial_count = len(prev_pts)
        else:
            dx_bg = 0.0
            dy_bg = 0.0
            med_mag = 0.0
            rotation_deg = 0.0
            refreshed = _detect_background_corners(gray, bg_mask)
            if refreshed is not None and len(refreshed) >= 5:
                prev_pts = refreshed
                initial_count = len(prev_pts)

        dx_list.append(dx_bg)
        dy_list.append(dy_bg)
        translations_px.append(med_mag)
        rotations_deg.append(rotation_deg)
        gray_prev = gray

    if translations_px:
        mean_translation = float(np.mean(translations_px))
        max_translation = float(np.max(translations_px))
        mean_rotation = float(np.mean(np.abs(rotations_deg)))
    else:
        mean_translation = 0.0
        max_translation = 0.0
        mean_rotation = 0.0

    excessive_translation_px = 3.0
    excessive_rotation_deg = 2.0

    acceptable = (
        mean_translation <= excessive_translation_px
        and max_translation <= excessive_translation_px * 2.0
        and mean_rotation <= excessive_rotation_deg
    )

    reason_codes = frozenset()
    if (
        mean_translation > excessive_translation_px
        or max_translation > excessive_translation_px * 2.0
    ):
        reason_codes |= frozenset({EXCESSIVE_CAMERA_MOTION})
    if mean_rotation > excessive_rotation_deg:
        reason_codes |= frozenset({SUBJECT_MOVEMENT})

    score = float(
        np.clip(
            1.0 - mean_translation / excessive_translation_px if mean_translation > 0 else 1.0,
            0.0,
            1.0,
        )
    )

    return {
        "per_frame_translation_px": translations_px,
        "per_frame_dx_px": dx_list,
        "per_frame_dy_px": dy_list,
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

"""Respiratory motion extraction using signed sparse Lucas-Kanade optical flow.

Tracks feature points inside the respiratory ROI across consecutive frames,
subtracts background camera translation estimated outside the ROI, integrates
frame-to-frame median (dx, dy) cumulatively, detrends, and projects onto the
first PCA component (with deterministic sign) to recover signed respiratory motion.
"""

from __future__ import annotations

import cv2
import numpy as np
import scipy.signal as sig

from shwaas.domain.types import (
    INSUFFICIENT_DURATION,
    LOW_SIGNAL_QUALITY,
    ROI,
    ROI_OCCLUDED,
    QualityAssessment,
)
from shwaas.vision.camera_motion import _to_gray_uint8, estimate_global_motion


def _lk_track_pyramidal(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    prev_pts: np.ndarray,
    **lk_params,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Track sparse feature points using pyramidal Lucas-Kanade optical flow."""
    kp1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None, **lk_params)
    return kp1, st, err


def _detect_roi_corners(gray: np.ndarray, roi: ROI) -> np.ndarray | None:
    """Detect Shi-Tomasi corners inside the ROI and return full-frame coordinates."""
    h, w = gray.shape[:2]
    y1 = max(0, min(roi.y, h))
    y2 = max(y1, min(roi.y + roi.height, h))
    x1 = max(0, min(roi.x, w))
    x2 = max(x1, min(roi.x + roi.width, w))
    if y2 <= y1 or x2 <= x1:
        return None

    roi_patch = gray[y1:y2, x1:x2]
    pts = cv2.goodFeaturesToTrack(
        roi_patch,
        maxCorners=100,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=5,
    )
    if pts is None or len(pts) == 0:
        return None

    offset = np.array([[[float(x1), float(y1)]]], dtype=np.float32)
    return pts.astype(np.float32) + offset


def _failure_result(reason_code: str, signal: np.ndarray | None = None) -> dict:
    """Construct a standardized failure result for graceful abstention."""
    return {
        "respiratory_signal": np.array([], dtype=np.float64) if signal is None else signal,
        "cycle_count": 0,
        "quality": QualityAssessment(
            acceptable=False,
            score=0.0,
            reason_codes=frozenset({reason_code}),
        ),
        "failure_reason": reason_code,
        "method": "lk_sparse",
    }


def _count_respiratory_cycles(signal: np.ndarray, timestamps: list[float]) -> int:
    """Count respiratory cycles via prominence-based peak detection on signed signal."""
    if len(signal) < 5 or len(timestamps) < 5:
        return 0
    std = float(np.std(signal))
    if std < 1e-6:
        return 0
    duration = float(timestamps[-1] - timestamps[0])
    if duration <= 0:
        return 0

    fs = (len(timestamps) - 1) / duration
    min_distance = max(1, int(0.5 * fs))
    norm_sig = (signal - np.mean(signal)) / std
    peaks, _ = sig.find_peaks(norm_sig, prominence=0.5, distance=min_distance)
    return int(len(peaks))


def extract_lk_motion(
    frames: list[np.ndarray],
    timestamps: list[float],
    roi: ROI,
    lk_params: dict | None = None,
    global_motion: dict | None = None,
) -> dict:
    """Extract signed respiratory motion using sparse Lucas-Kanade feature tracking.

    Tracks feature points within the ROI across consecutive frames, subtracts
    background median translation from camera_motion, integrates cumulatively,
    detrends, and takes the deterministic-sign first PCA component as s(t).

    Args:
        frames: List of grayscale or BGR video frames.
        timestamps: Timestamp for each frame in seconds.
        roi: Region of interest (chest or abdomen).
        lk_params: Lucas-Kanade parameters; defaults provided if None.
        global_motion: Optional precomputed result from `estimate_global_motion`.

    Returns:
        Dictionary with signed motion signal, cycle count, quality, and metadata.
    """
    if lk_params is None:
        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

    if len(frames) < 3:
        return _failure_result(INSUFFICIENT_DURATION)

    gray_frames = [_to_gray_uint8(f) for f in frames]
    h, w = gray_frames[0].shape

    if global_motion is None:
        global_motion = estimate_global_motion(gray_frames, timestamps, roi, lk_params=lk_params)

    bg_dx = global_motion.get("per_frame_dx_px", [])
    bg_dy = global_motion.get("per_frame_dy_px", [])
    has_bg = len(bg_dx) == len(gray_frames) - 1 and len(bg_dy) == len(gray_frames) - 1

    prev_pts = _detect_roi_corners(gray_frames[0], roi)
    if prev_pts is None or len(prev_pts) < 10:
        return _failure_result(LOW_SIGNAL_QUALITY)

    initial_count = len(prev_pts)
    re_detections = 0
    net_deltas: list[tuple[float, float]] = []
    gray_prev = gray_frames[0]

    for frame_idx in range(1, len(gray_frames)):
        gray = gray_frames[frame_idx]
        kp1, st, _ = _lk_track_pyramidal(gray_prev, gray, prev_pts, **lk_params)

        if st is None or kp1 is None:
            return _failure_result(ROI_OCCLUDED)

        pts_new = kp1.reshape(-1, 2)
        in_bounds = (
            np.isfinite(pts_new[:, 0])
            & np.isfinite(pts_new[:, 1])
            & (pts_new[:, 0] >= 0.0)
            & (pts_new[:, 0] < float(w))
            & (pts_new[:, 1] >= 0.0)
            & (pts_new[:, 1] < float(h))
        )
        valid = (st.ravel() == 1) & in_bounds

        if int(np.count_nonzero(valid)) < 10:
            return _failure_result(ROI_OCCLUDED)

        good_old = prev_pts[valid].reshape(-1, 2)
        good_new = kp1[valid].reshape(-1, 2)
        displacements = good_new - good_old

        dx_roi = float(np.median(displacements[:, 0]))
        dy_roi = float(np.median(displacements[:, 1]))

        if has_bg:
            dx_net = dx_roi - float(bg_dx[frame_idx - 1])
            dy_net = dy_roi - float(bg_dy[frame_idx - 1])
        else:
            dx_net = dx_roi
            dy_net = dy_roi

        net_deltas.append((dx_net, dy_net))
        prev_pts = good_new.reshape(-1, 1, 2)

        if len(prev_pts) < max(10, int(0.5 * initial_count)):
            refreshed = _detect_roi_corners(gray, roi)
            if refreshed is None or len(refreshed) < 10:
                return _failure_result(ROI_OCCLUDED)
            prev_pts = refreshed
            initial_count = len(prev_pts)
            re_detections += 1

        gray_prev = gray

    if len(net_deltas) < 2:
        return _failure_result(INSUFFICIENT_DURATION)

    deltas_arr = np.asarray(net_deltas, dtype=np.float64)
    xy_traj = np.vstack([np.zeros((1, 2), dtype=np.float64), np.cumsum(deltas_arr, axis=0)])
    xy_detrended = sig.detrend(xy_traj, axis=0, type="linear")
    xy_detrended = xy_detrended - np.mean(xy_detrended, axis=0)

    if np.allclose(xy_detrended, 0.0, atol=1e-12):
        signal = np.zeros(len(xy_detrended), dtype=np.float64)
        pca_axis = np.array([1.0, 0.0], dtype=np.float64)
    else:
        _, _, vt = np.linalg.svd(xy_detrended, full_matrices=False)
        pca_axis = vt[0].copy()
        dom_idx = int(np.argmax(np.abs(pca_axis)))
        if pca_axis[dom_idx] < 0.0:
            pca_axis = -pca_axis
        signal = xy_detrended @ pca_axis

    if len(signal) < 10:
        return {
            "respiratory_signal": signal,
            "cycle_count": 0,
            "quality": QualityAssessment(
                acceptable=False,
                score=0.0,
                reason_codes=frozenset({INSUFFICIENT_DURATION}),
            ),
            "method": "lk_sparse",
            "pca_axis": pca_axis,
            "re_detections": re_detections,
            "global_motion": global_motion,
        }

    sig_std = float(np.std(signal))
    has_motion = sig_std > 0.01
    cycle_count = _count_respiratory_cycles(signal, timestamps)

    reason_codes = frozenset() if has_motion else frozenset({LOW_SIGNAL_QUALITY})
    quality_score = float(np.clip(sig_std / 0.1, 0.0, 1.0)) if has_motion else 0.0

    return {
        "respiratory_signal": signal,
        "cycle_count": cycle_count,
        "quality": QualityAssessment(
            acceptable=has_motion,
            score=quality_score,
            reason_codes=reason_codes,
        ),
        "method": "lk_sparse",
        "pca_axis": pca_axis,
        "re_detections": re_detections,
        "global_motion": global_motion,
    }

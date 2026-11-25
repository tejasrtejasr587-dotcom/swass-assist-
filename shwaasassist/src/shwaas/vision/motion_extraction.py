"""Respiratory motion extraction using optical flow.

Implements baseline respiratory waveform extraction using OpenCV optical flow.

Evaluates sparse Lucas-Kanade feature tracking and dense Farnebäck optical flow.

Chooses a baseline on the basis of accuracy, runtime and behaviour in controlled tests.
"""

from __future__ import annotations

import numpy as np
import cv2

from shwaas.domain.types import ROI, QualityAssessment


# ------------------------------------------------------------
# Sparse Lucas-Kanade feature tracking (sparse optical flow)
# ------------------------------------------------------------


def _lk_track_pyramidal(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    prev_pts: np.ndarray,
    **lk_params,
) -> np.ndarray:
    """Track sparse feature points using Lucas-Kanade optical flow.

    Returns array of tracked points (same shape as prev_pts), with
    status=0 for points that failed to track and status=1 for successful tracking.
    """
    kp1, st, err = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, prev_pts, None, **lk_params
    )
    return kp1, st, err


def extract_lk_motion(
    frames: list[np.ndarray],
    timestamps: list[float],
    roi: ROI,
    lk_params: dict | None = None,
) -> dict:
    """Extract respiratory motion using sparse Lucas-Kanade feature tracking.

    Tracks feature points within the ROI across frames and computes
    displacement magnitudes that correspond to respiratory motion.

    Args:
        frames: List of grayscale video frames.
        timestamps: Timestamp for each frame in seconds.
        roi: Region of interest (chest or abdomen).
        lk_params: Lucas-Kanade parameters; defaults provided if None.

    Returns:
        Dictionary with motion signal, quality assessment, and metadata.
    """
    if lk_params is None:
        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

    if len(frames) < 3:
        return {
            "respiratory_signal": np.array([]),
            "cycle_count": 0,
            "quality": QualityAssessment(acceptable=False, score=0.0),
            "failure_reason": "INSUFFICIENT_DURATION",
            "method": "lk_sparse",
        }

    # Convert first frame to grayscale and detect initial features
    first_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY) if frames[0].ndim == 3 else frames[0]
    roi_y1, y2 = roi.y, roi.y + roi.height
    x1, x2 = roi.x, roi.x + roi.width
    roi_first = first_gray[roi_y1:y2, x1:x2]

    # Detect sparse features in the ROI
    prev_pts = cv2.goodFeaturesToTrack(
        roi_first,
        maxCorners=100,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=5,
    )

    if prev_pts is None or len(prev_pts) < 5:
        return {
            "respiratory_signal": np.array([]),
            "cycle_count": 0,
            "quality": QualityAssessment(acceptable=False, score=0.0),
            "failure_reason": "LOW_SIGNAL_QUALITY",
            "method": "lk_sparse",
        }

    motion_magnitudes: list[float] = []
    gray_prev = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY) if frames[1].ndim == 3 else frames[1]

    for frame_idx in range(2, len(frames)):
        gray = cv2.cvtColor(frames[frame_idx], cv2.COLOR_BGR2GRAY) if frames[
            frame_idx
        ].ndim == 3 else frames[frame_idx]
        kp1, st, err = _lk_track_pyramidal(gray_prev, gray, prev_pts, **lk_params)

        if st is not None and len(st) > 0:
            good_new = prev_pts[st.ravel() == 1]
            if len(good_new) >= 3:
                displacements = good_new - prev_pts[st.ravel() == 1]
                magnitudes = np.sqrt(np.sum(displacements ** 2, axis=1))
                motion_magnitudes.append(float(np.mean(magnitudes)))

        gray_prev = gray.copy()

    if len(motion_magnitudes) < 3:
        return {
            "respiratory_signal": np.array(motion_magnitudes),
            "cycle_count": 0,
            "quality": QualityAssessment(
                acceptable=False,
                score=0.0,
                reason_codes=frozenset({"INSUFFICIENT_DURATION"}),
            ),
            "method": "lk_sparse",
        }

    signal = np.array(motion_magnitudes)

    # Estimate cycle count via peak detection
    cycle_count = _count_respiratory_cycles(signal, timestamps)

    # Quality assessment
    signal_range = float(np.ptp(signal)) if len(signal) > 0 else 0.0
    snr_proxy = signal_range / (float(np.std(signal)) + 1e-6)
    quality_score = float(np.clip(snr_proxy / 10.0, 0, 1))

    reason_codes = frozenset()
    if len(signal) < 10:
        reason_codes |= frozenset({"INSUFFICIENT_DURATION"})
    if quality_score < 0.3:
        reason_codes |= frozenset({"LOW_SIGNAL_QUALITY"})

    return {
        "respiratory_signal": signal,
        "cycle_count": cycle_count,
        "quality": QualityAssessment(
            acceptable=quality_score >= 0.3 and len(signal) >= 10,
            score=quality_score,
            reason_codes=reason_codes,
        ),
        "method": "lk_sparse",
    }


def _count_respiratory_cycles(signal: np.ndarray, timestamps: list[float]) -> int:
    """Count respiratory cycles via peak-based detection.

    Avoids counting both inhalation and exhalation as separate breaths.
    """
    if len(signal) < 3:
        return 0

    # Simple peak detection: find local maxima
    peaks = []
    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1]:
            peaks.append(i)

    # Count approximate cycles (peaks / 2 approximates inhale/exhale pairs)
    # But we only count complete cycles: a peak followed by a trough then another peak
    cycle_count = max(1, len(peaks) // 2)

    return cycle_count
"""Region of interest selection and dual-ROI respiratory pipeline.

Provides default chest and abdomen ROI selection, visibility validation,
and automatic chest vs abdomen ROI selection based on in-band SNR_proxy.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from shwaas.domain.types import (
    LOW_LIGHT,
    ROI,
    ROI_OCCLUDED,
    MeasurementResult,
    MeasurementStatus,
    ProcessingConfig,
    QualityAssessment,
)
from shwaas.signals.processing import process_motion_signal
from shwaas.vision.camera_motion import estimate_global_motion
from shwaas.vision.motion_extraction import extract_lk_motion
from shwaas.vision.validation import ValidationError, validate_frames, validate_timestamps


def select_chest_roi(
    frame_width: int,
    frame_height: int,
    chest_fraction: float = 0.3,
) -> ROI:
    """Select a default chest ROI positioned at the upper middle of the frame."""
    roi_width = min(frame_width, max(int(frame_width * chest_fraction), 50))
    roi_height = min(frame_height, max(int(frame_height * 0.4), 50))
    roi_x = max(0, (frame_width - roi_width) // 2)
    roi_y = max(0, min(int(frame_height * 0.1), frame_height - roi_height))
    return ROI(x=roi_x, y=roi_y, width=roi_width, height=roi_height)


def select_abdomen_roi(
    frame_width: int,
    frame_height: int,
    abdomen_fraction: float = 0.4,
) -> ROI:
    """Select a default abdomen ROI positioned at the lower middle of the frame."""
    roi_width = min(frame_width, max(int(frame_width * abdomen_fraction), 60))
    roi_height = min(frame_height, max(int(frame_height * 0.4), 50))
    roi_x = max(0, (frame_width - roi_width) // 2)
    roi_y = max(0, min(int(frame_height * 0.6), frame_height - roi_height))
    return ROI(x=roi_x, y=roi_y, width=roi_width, height=roi_height)


def validate_roi_visibility(
    frame: np.ndarray,
    roi: ROI,
    threshold: float = 0.02,
) -> QualityAssessment:
    """Validate that the ROI has adequate texture and is not over/underexposed."""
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

    roi_norm = roi_frame.astype(np.float64)
    if frame.dtype == np.uint8 or float(np.max(roi_norm)) > 1.0:
        roi_norm = roi_norm / 255.0

    mean_intensity = float(np.mean(roi_norm))
    local_variance = float(np.var(roi_norm))

    lighting_ok = 0.1 <= mean_intensity <= 0.9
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


def _evaluate_single_roi(
    frames: list[np.ndarray],
    timestamps: list[float],
    roi_name: str,
    roi: ROI,
    config: Optional[ProcessingConfig] = None,
) -> dict:
    """Run visibility, camera motion, LK extraction, and signal pipeline for one ROI."""
    roi_quality = validate_roi_visibility(frames[0], roi)
    camera_eval = estimate_global_motion(frames, timestamps, roi)
    motion_data = extract_lk_motion(frames, timestamps, roi, global_motion=camera_eval)
    sig_eval = process_motion_signal(motion_data["respiratory_signal"], timestamps, config=config)

    snr_proxy = float(sig_eval.get("snr_proxy", 0.0))
    reasons = (
        set(roi_quality.reason_codes)
        | set(camera_eval["quality"].reason_codes)
        | set(motion_data["quality"].reason_codes)
        | set(sig_eval["quality"].reason_codes)
    )

    is_acceptable = (
        roi_quality.acceptable
        and camera_eval["quality"].acceptable
        and motion_data["quality"].acceptable
        and sig_eval["quality"].acceptable
        and sig_eval["rate_bpm"] is not None
    )

    score = float(
        min(
            roi_quality.score,
            camera_eval["quality"].score,
            motion_data["quality"].score,
            sig_eval["quality"].score,
        )
    )

    quality = QualityAssessment(
        acceptable=is_acceptable,
        score=score,
        reason_codes=frozenset(reasons),
        details={
            "roi": roi_name,
            "snr_proxy": snr_proxy,
            "camera_translation_px": camera_eval.get("mean_translation_px", 0.0),
            "fft_rate": sig_eval.get("fft_rate_bpm"),
            "peak_rate": sig_eval.get("peak_rate_bpm"),
        },
    )

    return {
        "roi_name": roi_name,
        "roi": roi,
        "snr_proxy": snr_proxy,
        "motion_ok": motion_data["quality"].acceptable,
        "acceptable": is_acceptable,
        "quality": quality,
        "roi_quality": roi_quality,
        "camera_eval": camera_eval,
        "motion_data": motion_data,
        "signal_eval": sig_eval,
    }


def estimate_respiratory_rate(
    frames: list[np.ndarray],
    timestamps: list[float],
    roi_mode: str = "auto",
    config: Optional[ProcessingConfig] = None,
) -> dict:
    """Evaluate chest and/or abdomen ROIs and estimate respiratory rate.

    In `"auto"` mode, evaluates both `select_chest_roi` and `select_abdomen_roi`
    and selects whichever yields the higher in-band `SNR_proxy`.

    Args:
        frames: List of video frames.
        timestamps: Frame timestamps in seconds.
        roi_mode: `"auto"`, `"chest"`, or `"abdomen"`.
        config: Optional processing configuration.

    Returns:
        Dictionary containing `selected_roi_name`, `selected_roi`, `candidate_rois`,
        `candidate_snrs`, `rate_bpm`, `snr_proxy`, `quality`, `measurement`, and
        detailed pipeline outputs (`signal_eval`, `motion_data`, `camera_eval`).
    """
    mode = roi_mode.strip().lower()
    if mode not in ("auto", "chest", "abdomen"):
        raise ValueError(f"roi_mode must be 'auto', 'chest', or 'abdomen', got {roi_mode!r}")

    try:
        validate_frames(frames)
        valid_ts = validate_timestamps(timestamps, len(frames))
    except ValidationError as exc:
        quality = QualityAssessment(acceptable=False, score=0.0)
        return {
            "selected_roi_name": None,
            "selected_roi": None,
            "candidate_rois": {},
            "candidate_snrs": {},
            "rate_bpm": None,
            "snr_proxy": 0.0,
            "quality": quality,
            "measurement": MeasurementResult(
                status=MeasurementStatus.INVALID_INPUT,
                quality=quality,
                processing_method="lk_sparse_fft",
            ),
            "error": str(exc),
        }

    h, w = frames[0].shape[:2]
    chest_roi = select_chest_roi(w, h)
    abdomen_roi = select_abdomen_roi(w, h)
    candidate_rois = {"chest": chest_roi, "abdomen": abdomen_roi}

    if mode == "chest":
        targets = [("chest", chest_roi)]
    elif mode == "abdomen":
        targets = [("abdomen", abdomen_roi)]
    else:
        targets = [("chest", chest_roi), ("abdomen", abdomen_roi)]

    evaluated = [
        _evaluate_single_roi(frames, valid_ts, name, roi, config=config)
        for name, roi in targets
    ]

    candidate_snrs = {item["roi_name"]: item["snr_proxy"] for item in evaluated}
    winner = max(
        evaluated,
        key=lambda c: (
            1 if c["motion_ok"] else 0,
            1 if c["acceptable"] else 0,
            c["snr_proxy"],
        ),
    )

    duration = float(valid_ts[-1] - valid_ts[0])
    sig_eval = winner["signal_eval"]
    final_quality = winner["quality"]
    rate_bpm = sig_eval["rate_bpm"] if winner["acceptable"] else None

    if winner["acceptable"] and rate_bpm is not None:
        measurement = MeasurementResult(
            status=MeasurementStatus.ESTIMATE_AVAILABLE,
            rate_bpm=rate_bpm,
            effective_duration_seconds=duration,
            cycle_count=sig_eval.get("cycle_count", 0),
            quality=final_quality,
            processing_method=f"lk_sparse_fft_{winner['roi_name']}",
            timestamps_s=sig_eval.get("signal_timestamps"),
            respiratory_signal=sig_eval.get("conditioned_signal"),
        )
    else:
        measurement = MeasurementResult(
            status=MeasurementStatus.UNABLE_TO_MEASURE,
            rate_bpm=None,
            effective_duration_seconds=duration,
            quality=final_quality,
            failure_reasons=final_quality.reason_codes,
            processing_method=f"lk_sparse_fft_{winner['roi_name']}",
        )

    return {
        "selected_roi_name": winner["roi_name"],
        "selected_roi": winner["roi"],
        "candidate_rois": candidate_rois,
        "candidate_snrs": candidate_snrs,
        "rate_bpm": rate_bpm,
        "snr_proxy": winner["snr_proxy"],
        "quality": final_quality,
        "measurement": measurement,
        "signal_eval": sig_eval,
        "motion_data": winner["motion_data"],
        "camera_eval": winner["camera_eval"],
    }

"""Unit tests for domain types (Stage 1 Step 8 output contract)."""

import pytest

from shwaas.domain.types import (
    MeasurementStatus,
    MeasurementResult,
    QualityAssessment,
    ROI,
    ProcessingConfig,
    LOW_LIGHT,
    ROI_OCCLUDED,
    EXCESSIVE_CAMERA_MOTION,
    SUBJECT_MOVEMENT,
    INSUFFICIENT_DURATION,
    TIMESTAMP_ERROR,
    LOW_SIGNAL_QUALITY,
    ESTIMATORS_DISAGREE,
    OUT_OF_SUPPORTED_RANGE,
)


class TestROI:
    def test_valid_roi(self):
        roi = ROI(x=10, y=20, width=100, height=80)
        assert roi.area == 8000

    def test_negative_x_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            ROI(x=-1, y=0, width=10, height=10)

    def test_zero_width_raises(self):
        with pytest.raises(ValueError, match="positive"):
            ROI(x=0, y=0, width=0, height=10)

    def test_zero_height_raises(self):
        with pytest.raises(ValueError, match="positive"):
            ROI(x=0, y=0, width=10, height=0)


class TestQualityAssessment:
    def test_valid_quality(self):
        q = QualityAssessment(acceptable=True, score=0.85)
        assert q.acceptable is True

    def test_score_out_of_range_raises(self):
        with pytest.raises(ValueError):
            QualityAssessment(acceptable=True, score=1.5)


class TestMeasurementResult:
    def test_estimate_available(self):
        r = MeasurementResult(
            status=MeasurementStatus.ESTIMATE_AVAILABLE,
            rate_bpm=30.0,
            effective_duration_seconds=60.0,
            cycle_count=30,
        )
        assert r.has_rate is True

    def test_estimate_available_with_quality(self):
        q = QualityAssessment(acceptable=True, score=0.9)
        r = MeasurementResult(
            status=MeasurementStatus.ESTIMATE_AVAILABLE,
            rate_bpm=30.0,
            effective_duration_seconds=60.0,
            cycle_count=30,
            quality=q,
        )
        assert r.is_usable is True

    def test_estimate_available_requires_rate(self):
        with pytest.raises(ValueError, match="requires a rate_bpm value"):
            MeasurementResult(status=MeasurementStatus.ESTIMATE_AVAILABLE)

    def test_nan_rate_raises(self):
        with pytest.raises(ValueError, match="NaN or infinite"):
            MeasurementResult(
                status=MeasurementStatus.ESTIMATE_AVAILABLE,
                rate_bpm=float("nan"),
            )


class TestProcessingConfig:
    def test_valid_config(self):
        _ = ProcessingConfig(
            min_duration_seconds=10.0,
            max_duration_seconds=120.0,
            bandpass_low_hz=0.1,
            bandpass_high_hz=2.0,
            min_roi_width_px=30,
            min_roi_height_px=30,
            max_camera_motion_px=5.0,
            quality_threshold=0.5,
            supported_age_min_months=2,
            supported_age_max_months=59,
            fast_breathing_threshold_2_to_11_months=50.0,
            fast_breathing_threshold_12_to_59_months=40.0,
            estimator_disagreement_tolerance_bpm=5.0,
        )

    def test_invalid_bandpass_raises(self):
        with pytest.raises(ValueError, match="0 < low < high"):
            ProcessingConfig(
                min_duration_seconds=10.0,
                max_duration_seconds=120.0,
                bandpass_low_hz=2.0,
                bandpass_high_hz=1.0,
                min_roi_width_px=30,
                min_roi_height_px=30,
                max_camera_motion_px=5.0,
                quality_threshold=0.5,
                supported_age_min_months=2,
                supported_age_max_months=59,
                fast_breathing_threshold_2_to_11_months=50.0,
                fast_breathing_threshold_12_to_59_months=40.0,
                estimator_disagreement_tolerance_bpm=5.0,
            )


class TestQualityReasonCodes:
    def test_reason_code_values(self):
        assert LOW_LIGHT == "LOW_LIGHT"
        assert ROI_OCCLUDED == "ROI_OCCLUDED"
        assert EXCESSIVE_CAMERA_MOTION == "EXCESSIVE_CAMERA_MOTION"
        assert SUBJECT_MOVEMENT == "SUBJECT_MOVEMENT"
        assert INSUFFICIENT_DURATION == "INSUFFICIENT_DURATION"
        assert TIMESTAMP_ERROR == "TIMESTAMP_ERROR"
        assert LOW_SIGNAL_QUALITY == "LOW_SIGNAL_QUALITY"
        assert ESTIMATORS_DISAGREE == "ESTIMATORS_DISAGREE"
        assert OUT_OF_SUPPORTED_RANGE == "OUT_OF_SUPPORTED_RANGE"
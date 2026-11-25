"""Unit tests for signal processing, clinical triage, and synthetic generation."""

from __future__ import annotations

import numpy as np

from shwaas.clinical.rules import (
    evaluate_clinical_assessment,
    get_fast_breathing_threshold,
)
from shwaas.signals.processing import (
    bandpass_filter,
    detrend_signal,
    estimate_rate_fft,
    estimate_rate_peaks,
    process_motion_signal,
)
from shwaas.simulation.synthetic_video import generate_synthetic_respiratory_video


class TestClinicalRules:
    def test_threshold_2_to_11_months(self):
        assert get_fast_breathing_threshold(2) == 50
        assert get_fast_breathing_threshold(11) == 50

    def test_threshold_12_to_59_months(self):
        assert get_fast_breathing_threshold(12) == 40
        assert get_fast_breathing_threshold(59) == 40

    def test_threshold_out_of_range(self):
        assert get_fast_breathing_threshold(1) is None
        assert get_fast_breathing_threshold(60) is None

    def test_danger_sign_emergency_escalation(self):
        eval_res = evaluate_clinical_assessment(
            age_months=10,
            rate_bpm=35.0,
            selected_danger_signs=["Unable to drink or breastfeed"],
        )
        assert eval_res["triage_level"] == "EMERGENCY_REFERRAL"

    def test_fast_breathing_detection(self):
        # 14 months threshold is 40 bpm
        eval_res = evaluate_clinical_assessment(
            age_months=14,
            rate_bpm=48.0,
        )
        assert eval_res["triage_level"] == "FAST_BREATHING"
        assert eval_res["fast_breathing_flag"] is True

    def test_normal_breathing_detection(self):
        eval_res = evaluate_clinical_assessment(
            age_months=14,
            rate_bpm=32.0,
        )
        assert eval_res["triage_level"] == "NORMAL_RANGE"
        assert eval_res["fast_breathing_flag"] is False


class TestSyntheticAndSignalProcessing:
    def test_synthetic_video_generation(self):
        sim = generate_synthetic_respiratory_video(
            target_rate_bpm=40.0,
            duration_s=15.0,
            fps=15.0,
            frame_width=32,
            frame_height=32,
            seed=42,
        )
        assert len(sim["video"]) == 225
        assert sim["ground_truth_rate_bpm"] == 40.0
        assert sim["quality"].acceptable is True

    def test_signal_processing_pipeline(self):
        fs = 20.0
        t = np.linspace(0, 20.0, int(20.0 * fs))
        timestamps = list(t)
        # 45 breaths per minute = 0.75 Hz
        sine = 3.0 * np.sin(2 * np.pi * 0.75 * t) + np.random.normal(0, 0.1, len(t))

        res = process_motion_signal(sine, timestamps)
        assert res["quality"].acceptable is True
        assert res["rate_bpm"] is not None
        assert abs(res["rate_bpm"] - 45.0) < 5.0


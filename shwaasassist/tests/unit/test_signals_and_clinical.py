"""Unit tests for signal processing, clinical triage, and synthetic generation."""

from __future__ import annotations

import numpy as np

from shwaas.clinical.rules import (
    evaluate_clinical_assessment,
    get_fast_breathing_threshold,
)
from shwaas.signals.processing import process_motion_signal
from shwaas.simulation.synthetic_video import generate_synthetic_respiratory_video
from shwaas.vision.roi_selection import estimate_respiratory_rate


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
        rng = np.random.default_rng(42)
        fs = 20.0
        t = np.linspace(0.0, 20.0, int(20.0 * fs), endpoint=False)
        timestamps = list(t)
        # 45 breaths per minute = 0.75 Hz
        sine = 3.0 * np.sin(2.0 * np.pi * 0.75 * t) + rng.normal(0.0, 0.1, len(t))

        res = process_motion_signal(sine, timestamps)
        assert res["quality"].acceptable is True
        assert res["rate_bpm"] is not None
        assert abs(res["rate_bpm"] - 45.0) < 2.0

    def test_synthetic_videos_no_frequency_doubling(self):
        for target_rr in (20.0, 30.0, 40.0, 50.0, 60.0):
            sim = generate_synthetic_respiratory_video(
                target_rate_bpm=target_rr,
                duration_s=12.0,
                fps=15.0,
                frame_width=96,
                frame_height=96,
                motion_amplitude_px=3.0,
                seed=42,
            )
            frames = [f for f in sim["video"]]
            res = estimate_respiratory_rate(frames, sim["timestamps"], roi_mode="auto")

            assert res["quality"].acceptable is True, (
                f"Expected acceptable quality at {target_rr} bpm, got {res['quality']}"
            )
            assert res["selected_roi_name"] in ("chest", "abdomen")
            assert res["rate_bpm"] is not None
            assert abs(res["rate_bpm"] - target_rr) <= 2.0, (
                f"Expected {target_rr} +/- 2 bpm, got {res['rate_bpm']}"
            )

    def test_vfr_timestamps_match_cfr_estimate(self):
        target_rr = 42.0
        sim_cfr = generate_synthetic_respiratory_video(
            target_rate_bpm=target_rr,
            duration_s=15.0,
            fps=25.0,
            frame_width=96,
            frame_height=96,
            motion_amplitude_px=3.0,
            seed=42,
        )
        res_cfr = estimate_respiratory_rate(
            [f for f in sim_cfr["video"]],
            sim_cfr["timestamps"],
            roi_mode="auto",
        )

        rng = np.random.default_rng(7)
        dts = rng.uniform(0.02, 0.06, size=450)
        ts_vfr = np.concatenate([[0.0], np.cumsum(dts)])
        ts_vfr = ts_vfr[ts_vfr <= 15.0].tolist()

        sim_vfr = generate_synthetic_respiratory_video(
            target_rate_bpm=target_rr,
            duration_s=15.0,
            fps=25.0,
            frame_width=96,
            frame_height=96,
            motion_amplitude_px=3.0,
            seed=42,
            timestamps=ts_vfr,
        )
        res_vfr = estimate_respiratory_rate(
            [f for f in sim_vfr["video"]],
            sim_vfr["timestamps"],
            roi_mode="auto",
        )

        assert res_cfr["quality"].acceptable is True
        assert res_vfr["quality"].acceptable is True
        assert res_cfr["rate_bpm"] is not None and res_vfr["rate_bpm"] is not None
        assert abs(res_vfr["rate_bpm"] - res_cfr["rate_bpm"]) <= 1.5

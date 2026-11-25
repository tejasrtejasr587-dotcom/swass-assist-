"""ShwaasAssist 2.0 — Desktop Research Prototype (Streamlit).

An offline-first, quality-aware paediatric respiratory-rate assessment assistant
intended for evaluation with frontline community healthcare workers.

RESEARCH PROTOTYPE — NOT A CLINICALLY VALIDATED MEDICAL DEVICE.
Does not diagnose pneumonia or recommend medication.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

# Add src to sys.path so shwaas package is discoverable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from shwaas.clinical.rules import (  # noqa: E402
    IMNCI_DANGER_SIGNS,
    PROTOCOL_VERSION,
    evaluate_clinical_assessment,
    get_fast_breathing_threshold,
)
from shwaas.domain.types import (  # noqa: E402
    QualityAssessment,
    MeasurementResult,
    MeasurementStatus,
)
from shwaas.signals.processing import process_motion_signal  # noqa: E402
from shwaas.simulation.synthetic_video import generate_synthetic_respiratory_video  # noqa: E402
from shwaas.vision.camera_motion import estimate_global_motion  # noqa: E402
from shwaas.vision.motion_extraction import extract_lk_motion  # noqa: E402
from shwaas.vision.roi_selection import (  # noqa: E402
    select_abdomen_roi,
    select_chest_roi,
    validate_roi_visibility,
)

# Page Configuration
st.set_page_config(
    page_title="ShwaasAssist 2.0 | Paediatric Assessment Prototype",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .disclaimer-banner {
        background-color: #fef2f2;
        border: 2px solid #ef4444;
        border-radius: 8px;
        padding: 12px 18px;
        color: #991b1b;
        font-size: 0.92rem;
        font-weight: 600;
        margin-bottom: 1.5rem;
    }
    .triage-card {
        padding: 16px 20px;
        border-radius: 8px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    .card-emergency {
        background-color: #fee2e2;
        border-left: 6px solid #dc2626;
        color: #991b1b;
    }
    .card-warning {
        background-color: #ffedd5;
        border-left: 6px solid #ea580c;
        color: #9a3412;
    }
    .card-normal {
        background-color: #dcfce7;
        border-left: 6px solid #16a34a;
        color: #166534;
    }
    .card-unreliable {
        background-color: #fef3c7;
        border-left: 6px solid #d97706;
        color: #92400e;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
    }
    .metric-sub {
        font-size: 0.88rem;
        color: #4b5563;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.image(
        "https://api.iconify.design/lucide:lungs.svg?color=%231e3a8a",
        width=50,
    )
    st.title("ShwaasAssist 2.0")
    st.caption("Paediatric Respiratory Assessment Prototype")
    st.markdown(f"**Protocol Version:** `{PROTOCOL_VERSION}`")
    st.markdown("**Target Age:** 2–59 completed months")
    st.markdown("**Engine:** Sparse Lucas-Kanade Optical Flow + Quality Gate")
    st.divider()

    st.subheader("Frontline Workflow Guide")
    st.markdown(
        """
        1. **Emergency Triage** — Check danger signs first
        2. **Patient Info** — Enter age (months) & verify consent
        3. **Observation** — Synthetic test, video upload, or manual tap
        4. **Summary** — Review non-diagnostic IMNCI guidance
        """
    )
    st.divider()
    st.caption(
        "Privacy Notice: All processing runs 100% locally on this device. "
        "No video or biometric data is uploaded to any cloud service."
    )

# Top Disclaimer Banner (Strict Research Prototype Constraint)
st.markdown(
    """
    <div class="disclaimer-banner">
        ⚠️ <strong>RESEARCH PROTOTYPE — NOT A CLINICALLY VALIDATED MEDICAL DEVICE</strong><br>
        This software is an engineering research prototype intended for evaluation with community healthcare workers.
        It does <strong>NOT</strong> diagnose pneumonia, does <strong>NOT</strong> prescribe treatment, and does <strong>NOT</strong>
        replace professional clinical judgment.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">Paediatric Respiratory Rate Assessment</div>', unsafe_allow_html=True)
st.write("Quality-aware, offline-first assistive assessment according to IMNCI guidelines.")

# Session State Initialization
if "manual_taps" not in st.session_state:
    st.session_state.manual_taps = []
if "manual_active" not in st.session_state:
    st.session_state.manual_active = False
if "manual_start_time" not in st.session_state:
    st.session_state.manual_start_time = 0.0

# -------------------------------------------------------------
# STEP 1: Emergency Danger Signs Checklist (Triage First)
# -------------------------------------------------------------
st.subheader("Step 1: Emergency Danger Signs Check (IMNCI Triage)")
st.info("Check for any worker-reported emergency danger signs BEFORE proceeding with camera measurement.")

danger_cols = st.columns(2)
selected_danger_signs = []
with danger_cols[0]:
    for ds in IMNCI_DANGER_SIGNS[:3]:
        if st.checkbox(ds, key=f"ds_{ds}"):
            selected_danger_signs.append(ds)
with danger_cols[1]:
    for ds in IMNCI_DANGER_SIGNS[3:]:
        if st.checkbox(ds, key=f"ds_{ds}"):
            selected_danger_signs.append(ds)

if selected_danger_signs:
    st.markdown(
        f"""
        <div class="triage-card card-emergency">
            <h3>🚨 EMERGENCY DANGER SIGN DETECTED</h3>
            <p><strong>Signs reported:</strong> {', '.join(selected_danger_signs)}</p>
            <p><strong>Action:</strong> <strong>Immediate emergency referral to hospital required.</strong>
            Do NOT delay transport to conduct respiratory rate assessment or camera capture.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# -------------------------------------------------------------
# STEP 2: Child Information & Consent
# -------------------------------------------------------------
st.subheader("Step 2: Child Information & Caregiver Consent")

col_age, col_indraw, col_consent = st.columns([1.2, 1.2, 1.6])

with col_age:
    age_months = st.number_input(
        "Child's Age (completed months)",
        min_value=1,
        max_value=72,
        value=14,
        step=1,
        help="IMNCI paediatric fast-breathing protocol covers 2–59 completed months.",
    )
    threshold = get_fast_breathing_threshold(age_months)
    if threshold:
        st.caption(f"Fast-breathing threshold for {age_months} months: **>= {threshold} breaths/min**")
    elif age_months < 2:
        st.warning("⚠️ Child is < 2 months. Directed to Neonatal Clinical Pathway.")
    else:
        st.warning("⚠️ Child is >= 60 months. Outside paediatric IMNCI criteria.")

with col_indraw:
    indrawing = st.radio(
        "Lower Chest-Wall Indrawing",
        options=["Not Observed", "Observed", "Unsure"],
        index=0,
        help="Worker visual observation of chest wall indrawing when the child breathes in.",
    )

with col_consent:
    consent_obtained = st.checkbox(
        "Informed Caregiver Consent Obtained",
        value=False,
        help="Mandatory confirmation that caregiver consented to assessment. Unchecked by default.",
    )
    if not consent_obtained:
        st.caption("🔒 Caregiver consent required to record or display official assessment.")

st.divider()

# -------------------------------------------------------------
# STEP 3: Respiratory Rate Assessment
# -------------------------------------------------------------
st.subheader("Step 3: Respiratory Rate Assessment Method")

assessment_tabs = st.tabs([
    "🔬 Synthetic Video Simulation (Live Testing)",
    "📁 Upload Video File",
    "⏱️ 60-Second Manual Breath Counter",
])

# Variable to hold measurement result across modes
measurement_result: MeasurementResult | None = None
effective_rate: float | None = None
effective_quality: QualityAssessment | None = None
method_used = "None"

# -------------------------------------------------------------
# TAB 1: Synthetic Simulator
# -------------------------------------------------------------
with assessment_tabs[0]:
    st.markdown(
        "Generate controlled synthetic respiratory video to verify the mathematical "
        "optical-flow engine and quality-gate thresholds directly on localhost."
    )
    sim_col1, sim_col2 = st.columns([1, 1])

    with sim_col1:
        target_rr = st.slider("Target Breathing Rate (breaths/min)", 20, 80, 44, step=1)
        sim_duration = st.slider("Video Duration (seconds)", 10, 60, 25, step=5)
        sim_fps = st.selectbox("Video Frame Rate (fps)", [15, 30], index=1)
        motion_amp = st.slider("Chest Motion Amplitude (pixels)", 0.5, 10.0, 4.0, step=0.5)

    with sim_col2:
        add_camera_shake = st.checkbox("Simulate Handheld Camera Shake", value=False)
        random_seed = st.number_input("Reproducibility Seed", value=42, step=1)
        run_sim = st.button("🚀 Generate & Analyze Synthetic Video", type="primary")

    if run_sim:
        with st.spinner("Generating synthetic respiratory video and extracting optical flow..."):
            sim_data = generate_synthetic_respiratory_video(
                target_rate_bpm=float(target_rr),
                duration_s=float(sim_duration),
                fps=float(sim_fps),
                frame_width=128,
                frame_height=128,
                motion_amplitude_px=float(motion_amp),
                seed=int(random_seed),
            )

            frames = [f for f in sim_data["video"]]
            timestamps = sim_data["timestamps"]

            # If camera shake requested, add random displacement to background
            if add_camera_shake:
                for idx in range(1, len(frames)):
                    dx = np.random.randint(-4, 5)
                    dy = np.random.randint(-4, 5)
                    frames[idx] = np.roll(frames[idx], (dy, dx), axis=(0, 1))

            # Step 1: Select ROI
            h, w = frames[0].shape[:2]
            roi = select_chest_roi(w, h, chest_fraction=0.45)

            # Step 2: Validate ROI Visibility
            roi_quality = validate_roi_visibility(frames[0], roi)

            # Step 3: Camera Motion Check
            camera_eval = estimate_global_motion(frames, timestamps, roi)

            # Step 4: Extract LK Motion
            motion_data = extract_lk_motion(frames, timestamps, roi)
            raw_signal = motion_data["respiratory_signal"]

            # Step 5: Process signal (filtering + FFT + peak counting)
            sig_eval = process_motion_signal(raw_signal, timestamps)

            # Combine quality assessments
            reasons = set(roi_quality.reason_codes) | set(camera_eval["quality"].reason_codes) | set(sig_eval["quality"].reason_codes)
            if not camera_eval["quality"].acceptable:
                is_acceptable = False
            else:
                is_acceptable = sig_eval["quality"].acceptable and roi_quality.acceptable

            final_quality = QualityAssessment(
                acceptable=is_acceptable,
                score=float(min(roi_quality.score, camera_eval["quality"].score, sig_eval["quality"].score)),
                reason_codes=frozenset(reasons),
                details={
                    "camera_translation_px": camera_eval.get("mean_translation_px", 0.0),
                    "fft_rate": sig_eval.get("fft_rate_bpm"),
                    "peak_rate": sig_eval.get("peak_rate_bpm"),
                },
            )

            effective_rate = sig_eval["rate_bpm"]
            effective_quality = final_quality
            method_used = "Synthetic Optical Flow Simulation"

            # Create MeasurementResult
            if is_acceptable and effective_rate is not None:
                measurement_result = MeasurementResult(
                    status=MeasurementStatus.ESTIMATE_AVAILABLE,
                    rate_bpm=effective_rate,
                    effective_duration_seconds=float(sim_duration),
                    cycle_count=sig_eval.get("cycle_count", 0),
                    quality=final_quality,
                    processing_method="lk_sparse_fft",
                )
            else:
                measurement_result = MeasurementResult(
                    status=MeasurementStatus.UNABLE_TO_MEASURE,
                    rate_bpm=None,
                    effective_duration_seconds=float(sim_duration),
                    quality=final_quality,
                    failure_reasons=final_quality.reason_codes,
                    processing_method="lk_sparse_fft",
                )

            # Display visual plots
            st.success("Simulation & optical-flow extraction complete!")
            plot_col1, plot_col2 = st.columns(2)

            with plot_col1:
                st.markdown("**1. Extracted Respiratory Waveform**")
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.plot(timestamps[2:], sig_eval["conditioned_signal"], label="Conditioned Waveform", color="#1e40af")
                ax.set_xlabel("Time (seconds)")
                ax.set_ylabel("Displacement Magnitude (px)")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend(loc="upper right")
                st.pyplot(fig)

            with plot_col2:
                st.markdown("**2. FFT Power Spectrum Density**")
                fig2, ax2 = plt.subplots(figsize=(6, 3))
                if len(sig_eval["freqs"]) > 0:
                    ax2.plot(sig_eval["freqs"] * 60, sig_eval["spectrum"], color="#047857", label="Power Spectrum")
                    ax2.axvline(x=target_rr, color="#ef4444", linestyle="--", label=f"Ground Truth ({target_rr} bpm)")
                    if effective_rate:
                        ax2.axvline(x=effective_rate, color="#1e40af", linestyle=":", label=f"Estimated ({effective_rate:.1f} bpm)")
                    ax2.set_xlabel("Respiratory Rate (breaths/min)")
                    ax2.set_ylabel("Power")
                    ax2.grid(True, linestyle="--", alpha=0.5)
                    ax2.legend(loc="upper right")
                st.pyplot(fig2)

            # Metrics
            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            with mcol1:
                st.metric("Ground Truth Rate", f"{target_rr} bpm")
            with mcol2:
                val = f"{effective_rate:.1f} bpm" if effective_rate else "Abstained"
                diff = f"{effective_rate - target_rr:+.1f} bpm" if effective_rate else "N/A"
                st.metric("Estimated Rate", val, delta=diff, delta_color="inverse")
            with mcol3:
                st.metric("Quality Score", f"{final_quality.score * 100:.0f}%")
            with mcol4:
                status_text = "ACCEPTABLE" if final_quality.acceptable else "REFUSED"
                st.metric("Quality Gate", status_text)

            if final_quality.reason_codes:
                st.warning(f"Quality flags active: `{', '.join(final_quality.reason_codes)}`")

# -------------------------------------------------------------
# TAB 2: Video File Upload
# -------------------------------------------------------------
with assessment_tabs[1]:
    st.markdown("Upload a paediatric observation video (chest/abdomen visible) to run optical-flow rate estimation.")
    uploaded_video = st.file_uploader("Select Video File (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        tfile.flush()
        temp_video_path = tfile.name

        cap = cv2.VideoCapture(temp_video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = frame_count / fps if fps > 0 else 0

        st.caption(f"Video detected: {frame_count} frames, {fps:.1f} fps, {duration_s:.1f}s duration.")

        # Read first frame for ROI preview
        ret, first_frame = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        if ret and first_frame is not None:
            h, w = first_frame.shape[:2]
            roi_choice = st.radio("Region of Interest (ROI) Placement", ["Chest ROI (Upper Mid)", "Abdomen ROI (Lower Mid)"], horizontal=True)
            if "Chest" in roi_choice:
                selected_roi = select_chest_roi(w, h)
            else:
                selected_roi = select_abdomen_roi(w, h)

            # Draw preview
            preview_frame = first_frame.copy()
            cv2.rectangle(
                preview_frame,
                (selected_roi.x, selected_roi.y),
                (selected_roi.x + selected_roi.width, selected_roi.y + selected_roi.height),
                (0, 255, 0),
                3,
            )
            st.image(cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB), caption="ROI Bounding Box Preview", width=420)

            if st.button("▶️ Analyze Uploaded Video", type="primary"):
                with st.spinner("Extracting frames and processing optical flow..."):
                    all_frames = []
                    timestamps = []
                    f_idx = 0
                    while True:
                        success, frame = cap.read()
                        if not success or frame is None:
                            break
                        all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                        timestamps.append(f_idx / fps)
                        f_idx += 1
                        if f_idx >= 900:  # Cap at 30 seconds for performance
                            break
                    cap.release()

                    if len(all_frames) < 15:
                        st.error("Video is too short (under 15 frames). Minimum 15-second observation recommended.")
                    else:
                        # Processing
                        camera_eval = estimate_global_motion(all_frames, timestamps, selected_roi)
                        motion_data = extract_lk_motion(all_frames, timestamps, selected_roi)
                        sig_eval = process_motion_signal(motion_data["respiratory_signal"], timestamps)

                        # Quality aggregation
                        reasons = set(camera_eval["quality"].reason_codes) | set(sig_eval["quality"].reason_codes)
                        is_acc = camera_eval["quality"].acceptable and sig_eval["quality"].acceptable
                        final_quality = QualityAssessment(
                            acceptable=is_acc,
                            score=float(min(camera_eval["quality"].score, sig_eval["quality"].score)),
                            reason_codes=frozenset(reasons),
                        )

                        effective_rate = sig_eval["rate_bpm"]
                        effective_quality = final_quality
                        method_used = "Uploaded Video Optical Flow"

                        if is_acc and effective_rate is not None:
                            measurement_result = MeasurementResult(
                                status=MeasurementStatus.ESTIMATE_AVAILABLE,
                                rate_bpm=effective_rate,
                                effective_duration_seconds=float(timestamps[-1] - timestamps[0]),
                                cycle_count=sig_eval.get("cycle_count", 0),
                                quality=final_quality,
                                processing_method="lk_sparse_video",
                            )
                        else:
                            measurement_result = MeasurementResult(
                                status=MeasurementStatus.UNABLE_TO_MEASURE,
                                rate_bpm=None,
                                effective_duration_seconds=float(timestamps[-1] - timestamps[0]),
                                quality=final_quality,
                                failure_reasons=final_quality.reason_codes,
                                processing_method="lk_sparse_video",
                            )

                        # Waveform plot
                        st.markdown("**Extracted Respiratory Waveform**")
                        fig, ax = plt.subplots(figsize=(7, 2.8))
                        ax.plot(timestamps[2:], sig_eval["conditioned_signal"], color="#1e40af")
                        ax.set_xlabel("Time (seconds)")
                        ax.set_ylabel("Motion")
                        ax.grid(True, linestyle="--", alpha=0.5)
                        st.pyplot(fig)

        # Cleanup temporary video file (Privacy Rule NFR-01)
        try:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
        except Exception:
            pass

# -------------------------------------------------------------
# TAB 3: Manual Fallback System (FR-07)
# -------------------------------------------------------------
with assessment_tabs[2]:
    st.markdown(
        "Standard IMNCI 60-second manual breath counter fallback. "
        "Use this when video quality is insufficient, child is moving, or camera cannot stabilize."
    )

    t_col1, t_col2 = st.columns([1, 1.2])

    with t_col1:
        if not st.session_state.manual_active:
            if st.button("⏱️ Start 60-Second Timer", type="primary", use_container_width=True):
                st.session_state.manual_active = True
                st.session_state.manual_start_time = time.time()
                st.session_state.manual_taps = []
                st.rerun()
        else:
            elapsed = time.time() - st.session_state.manual_start_time
            remaining = max(0.0, 60.0 - elapsed)
            st.progress(min(1.0, elapsed / 60.0), text=f"Time Remaining: {remaining:.1f} seconds")

            if st.button("🫁 TAP ON INHALATION", type="primary", use_container_width=True):
                st.session_state.manual_taps.append(time.time() - st.session_state.manual_start_time)
                st.rerun()

            if remaining <= 0 or st.button("⏹️ Finish Count Early", use_container_width=True):
                st.session_state.manual_active = False
                st.rerun()

    with t_col2:
        count = len(st.session_state.manual_taps)
        st.metric("Total Breaths Counted", f"{count} breaths")
        if count > 0 and len(st.session_state.manual_taps) >= 2:
            intervals = np.diff(st.session_state.manual_taps)
            cadence = 60.0 / np.mean(intervals) if np.mean(intervals) > 0 else 0
            st.caption(f"Estimated Cadence: **{cadence:.1f} breaths/min**")

        if not st.session_state.manual_active and count > 0:
            if st.button("✅ Use Manual Count for Assessment Summary"):
                effective_rate = float(count)
                effective_quality = QualityAssessment(acceptable=True, score=1.0)
                method_used = "60-Second Manual Breath Count (Frontline Worker)"
                measurement_result = MeasurementResult(
                    status=MeasurementStatus.ESTIMATE_AVAILABLE,
                    rate_bpm=effective_rate,
                    effective_duration_seconds=60.0,
                    cycle_count=count,
                    quality=effective_quality,
                    processing_method="manual_tap_counter",
                )
                st.success(f"Recorded manual count: {count} breaths/min")

st.divider()

# -------------------------------------------------------------
# STEP 4: Clinical Summary Card & Assessment Report
# -------------------------------------------------------------
st.subheader("Step 4: Clinical Summary & Guidance")

if not consent_obtained:
    st.warning("⚠️ Caregiver consent has not been confirmed in Step 2. Confirm consent to view final clinical assessment.")
else:
    # Evaluate clinical status
    assessment = evaluate_clinical_assessment(
        age_months=int(age_months),
        rate_bpm=effective_rate,
        indrawing=indrawing,
        selected_danger_signs=selected_danger_signs,
    )

    triage_class = "card-normal"
    if assessment["triage_level"] in ("EMERGENCY_REFERRAL", "URGENT_REFERRAL"):
        triage_class = "card-emergency"
    elif assessment["triage_level"] == "FAST_BREATHING":
        triage_class = "card-warning"
    elif assessment["triage_level"] == "UNRELIABLE_MEASUREMENT":
        triage_class = "card-unreliable"

    rate_display = f"{effective_rate:.0f} breaths/min" if effective_rate is not None else "UNABLE TO MEASURE"
    thresh_display = f"{assessment['threshold']} bpm" if assessment["threshold"] else "N/A"

    st.markdown(
        f"""
        <div class="triage-card {triage_class}">
            <div style="font-size: 1.3rem; font-weight: 700; margin-bottom: 6px;">
                {assessment['headline']}
            </div>
            <div style="margin-bottom: 12px; font-size: 1.05rem;">
                <strong>Measured Rate:</strong> {rate_display} &nbsp;|&nbsp;
                <strong>Age:</strong> {age_months} months &nbsp;|&nbsp;
                <strong>Threshold:</strong> {thresh_display} &nbsp;|&nbsp;
                <strong>Method:</strong> {method_used}
            </div>
            <div style="font-size: 0.96rem; line-height: 1.45;">
                {assessment['guidance']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Export / Save Record (Anonymized, no PII)
    with st.expander("📄 Export Anonymized Assessment Record (JSON Audit Trail)"):
        audit_record = {
            "protocol_version": PROTOCOL_VERSION,
            "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()),
            "child_age_months": int(age_months),
            "fast_breathing_threshold_bpm": assessment["threshold"],
            "measured_rate_bpm": effective_rate,
            "chest_indrawing_observed": indrawing,
            "danger_signs_reported": selected_danger_signs,
            "triage_classification": assessment["triage_level"],
            "quality_status": effective_quality.acceptable if effective_quality else False,
            "quality_score": effective_quality.score if effective_quality else 0.0,
            "quality_reasons": list(effective_quality.reason_codes) if effective_quality else [],
            "method": method_used,
            "consent_obtained": consent_obtained,
        }
        st.json(audit_record)
        st.download_button(
            label="💾 Download Audit Record (JSON)",
            data=str(audit_record),
            file_name=f"shwaasassist_assessment_{int(time.time())}.json",
            mime="application/json",
        )

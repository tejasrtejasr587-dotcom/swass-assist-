"""ShwaasAssist 2.0 — Desktop Research Prototype (Streamlit).

An offline-first, quality-aware paediatric respiratory-rate assessment assistant
intended for evaluation with frontline community healthcare workers.

Research prototype – not for clinical use.
"""

from __future__ import annotations

import json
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
from shwaas.domain.types import QualityAssessment  # noqa: E402
from shwaas.simulation.synthetic_video import generate_synthetic_respiratory_video  # noqa: E402
from shwaas.vision.roi_selection import (  # noqa: E402
    estimate_respiratory_rate,
    select_abdomen_roi,
    select_chest_roi,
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
        font-size: 0.95rem;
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
    </style>
    """,
    unsafe_allow_html=True,
)


def _resize_frame(frame: np.ndarray, max_width: int = 480) -> np.ndarray:
    """Downscale wide phone frames while preserving aspect ratio for fast CPU optical flow."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    new_h = max(64, int(round(h * scale)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def _extract_video_frames_and_timestamps(
    cap: cv2.VideoCapture,
    max_duration_s: float = 60.0,
    max_frames: int = 3600,
) -> tuple[list[np.ndarray], list[float]]:
    """Read grayscale frames and prefer real VFR presentation timestamps when valid."""
    nominal_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if nominal_fps <= 0:
        nominal_fps = 30.0

    frames: list[np.ndarray] = []
    pos_sec: list[float] = []
    cfr_sec: list[float] = []

    f_idx = 0
    while f_idx < max_frames:
        success, frame = cap.read()
        if not success or frame is None:
            break
        resized = _resize_frame(frame)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
        frames.append(gray)

        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        pos_sec.append(float(t_ms) / 1000.0 if t_ms is not None else -1.0)
        cfr_t = f_idx / float(nominal_fps)
        cfr_sec.append(cfr_t)
        f_idx += 1

        if cfr_t >= max_duration_s:
            break

    if len(pos_sec) >= 2:
        t0 = pos_sec[0]
        shifted = [t - t0 for t in pos_sec]
        is_monotonic = all(
            np.isfinite(shifted[i]) and shifted[i] > shifted[i - 1]
            for i in range(1, len(shifted))
        )
        if is_monotonic and shifted[-1] > 0.5:
            return frames, shifted

    return frames, cfr_sec


def _render_analysis_results(
    result: dict,
    ground_truth_rr: float | None = None,
) -> None:
    """Display selected ROI, filtered waveform, FFT power spectrum with peak, and metrics."""
    selected_roi_name = result.get("selected_roi_name") or "N/A"
    candidate_snrs = result.get("candidate_snrs", {})
    sig_eval = result.get("signal_eval", {})
    quality = result.get("quality")
    rate_bpm = result.get("rate_bpm")
    fft_rate = sig_eval.get("fft_rate_bpm")
    peak_rate = sig_eval.get("peak_rate_bpm")

    roi_summary = f"**Selected ROI:** `{selected_roi_name.capitalize()}`"
    if len(candidate_snrs) > 1:
        snr_parts = [f"{name.capitalize()}: `{val:.2f}`" for name, val in candidate_snrs.items()]
        roi_summary += f" &nbsp;|&nbsp; **Candidate SNR_proxy:** {' / '.join(snr_parts)}"
    else:
        roi_summary += f" &nbsp;|&nbsp; **In-band SNR_proxy:** `{result.get('snr_proxy', 0.0):.2f}`"
    st.info(roi_summary)

    plot_col1, plot_col2 = st.columns(2)

    with plot_col1:
        st.markdown("**1. Filtered Respiratory Waveform**")
        fig, ax = plt.subplots(figsize=(6, 3))
        sig_ts = sig_eval.get("signal_timestamps", np.array([]))
        cond_sig = sig_eval.get("conditioned_signal", np.array([]))
        if len(sig_ts) == len(cond_sig) and len(cond_sig) > 0:
            ax.plot(sig_ts, cond_sig, label="Filtered Waveform", color="#1e40af", linewidth=1.4)
            peak_times = sig_eval.get("peak_times", [])
            if peak_times:
                peak_vals = np.interp(peak_times, sig_ts, cond_sig)
                ax.scatter(
                    peak_times,
                    peak_vals,
                    color="#dc2626",
                    s=28,
                    zorder=3,
                    label="Breath Peaks",
                )
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Displacement (px)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right")
        st.pyplot(fig)
        plt.close(fig)

    with plot_col2:
        st.markdown("**2. FFT Power Spectrum & Peak**")
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        freqs = sig_eval.get("freqs", np.array([]))
        spectrum = sig_eval.get("spectrum", np.array([]))
        if len(freqs) > 0 and len(spectrum) == len(freqs):
            ax2.plot(freqs * 60.0, spectrum, color="#047857", label="Power Spectrum")
            if fft_rate is not None:
                ax2.axvline(
                    x=fft_rate,
                    color="#1e40af",
                    linestyle="--",
                    linewidth=1.6,
                    label=f"FFT Peak ({fft_rate:.1f} bpm)",
                )
            if ground_truth_rr is not None:
                ax2.axvline(
                    x=ground_truth_rr,
                    color="#ef4444",
                    linestyle=":",
                    linewidth=1.6,
                    label=f"Ground Truth ({ground_truth_rr:.0f} bpm)",
                )
            ax2.set_xlabel("Respiratory Rate (breaths/min)")
            ax2.set_ylabel("Power")
            ax2.grid(True, linestyle="--", alpha=0.5)
            ax2.legend(loc="upper right")
        st.pyplot(fig2)
        plt.close(fig2)

    mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
    with mcol1:
        val = f"{rate_bpm:.1f} bpm" if rate_bpm is not None else "Abstained"
        if ground_truth_rr is not None and rate_bpm is not None:
            st.metric(
                "Estimated Rate",
                val,
                delta=f"{rate_bpm - ground_truth_rr:+.1f} bpm",
                delta_color="inverse",
            )
        else:
            st.metric("Estimated Rate", val)
    with mcol2:
        st.metric("FFT Peak", f"{fft_rate:.1f} bpm" if fft_rate is not None else "N/A")
    with mcol3:
        st.metric("Peak Interval Rate", f"{peak_rate:.1f} bpm" if peak_rate is not None else "N/A")
    with mcol4:
        q_score = quality.score if quality else 0.0
        st.metric("Quality Score", f"{q_score * 100:.0f}%")
    with mcol5:
        status_text = "ACCEPTABLE" if (quality and quality.acceptable) else "REFUSED"
        st.metric("Quality Gate", status_text)

    if quality and quality.reason_codes:
        st.warning(f"Quality flags active: `{', '.join(sorted(quality.reason_codes))}`")
    st.caption("⚠️ Research prototype – not for clinical use.")


# Sidebar (100% offline-first, no external assets)
with st.sidebar:
    st.title("🫁 ShwaasAssist 2.0")
    st.caption("Paediatric Respiratory Assessment Prototype")
    st.markdown(f"**Protocol Version:** `{PROTOCOL_VERSION}`")
    st.markdown("**Target Age:** 2–59 completed months")
    st.markdown("**Engine:** Signed Lucas-Kanade Optical Flow + VFR PCHIP + Dual-ROI SNR Gate")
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

# Top Disclaimer Banner
st.markdown(
    """
    <div class="disclaimer-banner">
        ⚠️ <strong>Research prototype – not for clinical use</strong><br>
        ShwaasAssist 2.0 is NOT a clinically validated medical device. It does
        <strong>NOT</strong> diagnose pneumonia, does <strong>NOT</strong> prescribe treatment,
        and does <strong>NOT</strong> replace clinical judgment.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-header">Paediatric Respiratory Rate Assessment</div>',
    unsafe_allow_html=True,
)
st.write("Quality-aware, offline-first assistive assessment according to IMNCI guidelines.")

# Session State Initialization
for key, default in (
    ("manual_taps", []),
    ("manual_active", False),
    ("manual_start_time", 0.0),
    ("last_rate", None),
    ("last_quality", None),
    ("last_method", "None"),
    ("last_roi_name", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

# -------------------------------------------------------------
# STEP 1: Emergency Danger Signs Checklist (Triage First)
# -------------------------------------------------------------
st.subheader("Step 1: Emergency Danger Signs Check (IMNCI Triage)")
st.info(
    "Check for any worker-reported emergency danger signs BEFORE proceeding with "
    "camera measurement."
)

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
            <p><strong>Action:</strong>
            <strong>Immediate emergency referral to hospital required.</strong>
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
        st.caption(
            f"Fast-breathing threshold for {age_months} months: **>= {threshold} breaths/min**"
        )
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
    "🔬 Synthetic Video Simulation",
    "📁 Upload Video File",
    "⏱️ 60-Second Manual Breath Counter",
])

ROI_MODE_MAP = {
    "Auto (Higher SNR)": "auto",
    "Chest": "chest",
    "Abdomen": "abdomen",
}

# -------------------------------------------------------------
# TAB 1: Synthetic Simulator
# -------------------------------------------------------------
with assessment_tabs[0]:
    st.markdown(
        "Generate controlled synthetic respiratory video to verify the signed "
        "optical-flow engine, dual-ROI selector, and quality gate locally."
    )
    sim_col1, sim_col2 = st.columns([1, 1])

    with sim_col1:
        target_rr = st.slider("Target Breathing Rate (breaths/min)", 20, 80, 44, step=1)
        sim_duration = st.slider("Video Duration (seconds)", 10, 60, 20, step=5)
        sim_fps = st.selectbox("Video Frame Rate (fps)", [15, 30], index=1)
        motion_amp = st.slider("Chest Motion Amplitude (pixels)", 0.5, 10.0, 3.5, step=0.5)

    with sim_col2:
        sim_roi_choice = st.radio(
            "ROI Mode (Simulation)",
            list(ROI_MODE_MAP.keys()),
            index=0,
            horizontal=True,
            key="sim_roi_mode",
        )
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

            if add_camera_shake:
                shake_rng = np.random.RandomState(int(random_seed) + 1)
                for idx in range(1, len(frames)):
                    dx = int(shake_rng.randint(-4, 5))
                    dy = int(shake_rng.randint(-4, 5))
                    frames[idx] = np.roll(frames[idx], (dy, dx), axis=(0, 1))

            result = estimate_respiratory_rate(
                frames,
                timestamps,
                roi_mode=ROI_MODE_MAP[sim_roi_choice],
            )
            st.session_state.last_rate = result["rate_bpm"]
            st.session_state.last_quality = result["quality"]
            st.session_state.last_method = (
                f"Synthetic Optical Flow ({result['selected_roi_name']} ROI)"
            )
            st.session_state.last_roi_name = result["selected_roi_name"]

            st.success("Simulation & optical-flow extraction complete!")
            _render_analysis_results(result, ground_truth_rr=float(target_rr))

# -------------------------------------------------------------
# TAB 2: Video File Upload
# -------------------------------------------------------------
with assessment_tabs[1]:
    st.markdown(
        "Upload a 10–60 s paediatric observation video (chest/abdomen visible) "
        "to run VFR-aware optical-flow rate estimation."
    )
    uploaded_video = st.file_uploader(
        "Select Video File (.mp4, .avi, .mov)",
        type=["mp4", "avi", "mov"],
    )

    if uploaded_video is not None:
        suffix = Path(uploaded_video.name).suffix or ".mp4"
        temp_video_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfile:
                tfile.write(uploaded_video.getbuffer())
                temp_video_path = tfile.name

            cap = cv2.VideoCapture(temp_video_path)
            try:
                nominal_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                est_duration = frame_count / nominal_fps if nominal_fps > 0 else 0.0
                st.caption(
                    f"Video detected: {frame_count} frames, {nominal_fps:.1f} nominal fps, "
                    f"~{est_duration:.1f}s duration."
                )

                ret, first_frame = cap.read()
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                if ret and first_frame is not None:
                    preview_base = _resize_frame(first_frame)
                    h, w = preview_base.shape[:2]
                    roi_choice = st.radio(
                        "Region of Interest (ROI) Mode",
                        list(ROI_MODE_MAP.keys()),
                        index=0,
                        horizontal=True,
                        key="upload_roi_mode",
                    )

                    chest_roi = select_chest_roi(w, h)
                    abdomen_roi = select_abdomen_roi(w, h)
                    preview_img = preview_base.copy()

                    if ROI_MODE_MAP[roi_choice] in ("auto", "chest"):
                        cv2.rectangle(
                            preview_img,
                            (chest_roi.x, chest_roi.y),
                            (chest_roi.x + chest_roi.width, chest_roi.y + chest_roi.height),
                            (0, 220, 0),
                            2,
                        )
                        cv2.putText(
                            preview_img,
                            "Chest",
                            (chest_roi.x + 4, max(16, chest_roi.y + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 220, 0),
                            2,
                        )
                    if ROI_MODE_MAP[roi_choice] in ("auto", "abdomen"):
                        cv2.rectangle(
                            preview_img,
                            (abdomen_roi.x, abdomen_roi.y),
                            (abdomen_roi.x + abdomen_roi.width, abdomen_roi.y + abdomen_roi.height),
                            (255, 165, 0),
                            2,
                        )
                        cv2.putText(
                            preview_img,
                            "Abdomen",
                            (abdomen_roi.x + 4, max(16, abdomen_roi.y + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 165, 0),
                            2,
                        )

                    st.image(
                        cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB),
                        caption="ROI Bounding Box Preview",
                        width=420,
                    )

                    if st.button("▶️ Analyze Uploaded Video", type="primary"):
                        with st.spinner(
                            "Extracting frames, compensating camera motion, and running FFT..."
                        ):
                            all_frames, timestamps = _extract_video_frames_and_timestamps(cap)

                        if len(all_frames) < 15 or (timestamps[-1] - timestamps[0]) < 5.0:
                            st.error(
                                "Video is too short. At least 10 seconds of steady observation "
                                "is recommended."
                            )
                        else:
                            result = estimate_respiratory_rate(
                                all_frames,
                                timestamps,
                                roi_mode=ROI_MODE_MAP[roi_choice],
                            )
                            st.session_state.last_rate = result["rate_bpm"]
                            st.session_state.last_quality = result["quality"]
                            st.session_state.last_method = (
                                f"Uploaded Video Optical Flow ({result['selected_roi_name']} ROI)"
                            )
                            st.session_state.last_roi_name = result["selected_roi_name"]
                            _render_analysis_results(result)
            finally:
                cap.release()
        finally:
            if temp_video_path and os.path.exists(temp_video_path):
                try:
                    os.remove(temp_video_path)
                except OSError:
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
                elapsed_tap = time.time() - st.session_state.manual_start_time
                st.session_state.manual_taps.append(elapsed_tap)
                st.rerun()

            if remaining <= 0 or st.button("⏹️ Finish Count Early", use_container_width=True):
                st.session_state.manual_active = False
                st.rerun()

    with t_col2:
        count = len(st.session_state.manual_taps)
        st.metric("Total Breaths Counted", f"{count} breaths")
        if count >= 2:
            intervals = np.diff(st.session_state.manual_taps)
            cadence = 60.0 / float(np.mean(intervals)) if np.mean(intervals) > 0 else 0.0
            st.caption(f"Estimated Cadence: **{cadence:.1f} breaths/min**")

        if not st.session_state.manual_active and count > 0:
            if st.button("✅ Use Manual Count for Assessment Summary"):
                st.session_state.last_rate = float(count)
                st.session_state.last_quality = QualityAssessment(acceptable=True, score=1.0)
                st.session_state.last_method = "60-Second Manual Breath Count (Frontline Worker)"
                st.session_state.last_roi_name = None
                st.success(f"Recorded manual count: {count} breaths/min")

st.divider()

# -------------------------------------------------------------
# STEP 4: Clinical Summary Card & Assessment Report
# -------------------------------------------------------------
st.subheader("Step 4: Clinical Summary & Guidance")

effective_rate = st.session_state.last_rate
effective_quality = st.session_state.last_quality
method_used = st.session_state.last_method

if not consent_obtained:
    st.warning(
        "⚠️ Caregiver consent has not been confirmed in Step 2. "
        "Confirm consent to view final clinical assessment."
    )
else:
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

    rate_display = (
        f"{effective_rate:.0f} breaths/min" if effective_rate is not None else "UNABLE TO MEASURE"
    )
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
    st.caption("⚠️ Research prototype – not for clinical use.")

    with st.expander("📄 Export Anonymized Assessment Record (JSON Audit Trail)"):
        audit_record = {
            "protocol_version": PROTOCOL_VERSION,
            "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()),
            "child_age_months": int(age_months),
            "fast_breathing_threshold_bpm": assessment["threshold"],
            "measured_rate_bpm": effective_rate,
            "selected_roi": st.session_state.last_roi_name,
            "chest_indrawing_observed": indrawing,
            "danger_signs_reported": selected_danger_signs,
            "triage_classification": assessment["triage_level"],
            "quality_status": effective_quality.acceptable if effective_quality else False,
            "quality_score": effective_quality.score if effective_quality else 0.0,
            "quality_reasons": sorted(effective_quality.reason_codes) if effective_quality else [],
            "method": method_used,
            "consent_obtained": consent_obtained,
        }
        st.json(audit_record)
        st.download_button(
            label="💾 Download Audit Record (JSON)",
            data=json.dumps(audit_record, indent=2),
            file_name=f"shwaasassist_assessment_{int(time.time())}.json",
            mime="application/json",
        )

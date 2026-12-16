<div align="center">

# 🫁 ShwaasAssist 2.0

### Offline-First Non-Contact Paediatric Respiratory Rate Assessment Prototype

[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0.0.93-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.10.1-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40.1-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Offline First](https://img.shields.io/badge/Privacy-100%25%20Offline-2EA043?style=for-the-badge)](#safety-privacy--ethical-guardrails)
[![Status](https://img.shields.io/badge/Stage-6%20Desktop%20Prototype-orange?style=for-the-badge)](#project-roadmap)

*Combining sparse optical flow, dual-domain digital signal processing, active quality gating, and WHO / MoHFW IMNCI triage rules for children aged 2–59 months.*

[Overview](#-overview) • [How It Works](#-how-it-works) • [Quality Gates](#-active-quality-gate--refusal-codes) • [IMNCI Triage](#-imnci-clinical-decision-hierarchy) • [Quickstart](#-quickstart) • [Architecture](#-repository-architecture) • [Roadmap](#-project-roadmap)

</div>

---

> [!CAUTION]
> **RESEARCH PROTOTYPE — NOT A CERTIFIED MEDICAL DEVICE**
>
> **ShwaasAssist 2.0** is an offline-first engineering research prototype. It is **not** cleared or certified by CDSCO, FDA, CE, or any regulatory authority. It does **not** diagnose pneumonia, prescribe antibiotics, measure blood oxygen saturation ($\text{SpO}_2$), or replace clinical assessment by a qualified healthcare worker. Always defer to trained clinical judgment and complete a 60-second manual count whenever automated measurement is unavailable or uncertain.

---

## 🌟 Overview

Infants and children under 5 years breathe primarily through diaphragmatic and abdominal wall motion. When lung compliance drops (for example, in pneumonia or bronchiolitis), tidal volume decreases and breathing frequency increases (**tachypnea**)—the primary community screening indicator under the **WHO / India MoHFW IMNCI** (Integrated Management of Neonatal and Childhood Illnesses) protocol.

Strapping physical sensors onto young children can distress them and artificially elevate their breathing rate. **ShwaasAssist 2.0** explores non-contact optical respiratory tracking from standard video clips while enforcing a core engineering principle:

> **Safe Refusal Over Guessing:** If lighting, texture, camera shake, duration, signal-to-noise ratio, or dual-domain consensus fail quality thresholds, ShwaasAssist refuses to publish a number and routes the user directly to a built-in **60-second manual tap-on-inhalation fallback counter**.

### ✨ Key Capabilities

- **Non-Contact Signed Optical Flow (PCA):** Tracks sparse Shi-Tomasi corners via pyramidal Lucas-Kanade optical flow using signed frame-to-frame displacements $(\Delta x, \Delta y)$ with automatic corner re-detection and PCA projection—eliminating rectification frequency-doubling artifacts.
- **Background Hand-Tremor Compensation:** Masks the exterior background to estimate global camera translation $(\Delta x_{\text{bg}}, \Delta y_{\text{bg}})$ and subtracts operator shake prior to respiratory waveform synthesis.
- **Multi-ROI Chest & Abdomen Tracking:** Evaluates both upper-chest and lower-abdominal ROIs and automatically selects the region with the highest in-band spectral SNR (with manual `Auto` / `Chest` / `Abdomen` override in the UI).
- **VFR-Safe DSP Engine:** Resamples variable-frame-rate phone video timestamps onto a uniform grid via shape-preserving `PchipInterpolator`, applies zero-phase 2nd-order SOS Butterworth bandpass filtering (`0.15–2.0 Hz`), and estimates breathing rate via dual-domain consensus (prominence-based peak detection + zero-padded, parabolic-interpolated FFT).
- **IMNCI Clinical Safety Hierarchy:** Checks universal danger signs before video processing, resolves age-specific fast-breathing cutoffs (`50 bpm` for 2–11 months; `40 bpm` for 12–59 months), records lower chest-wall indrawing, and uses strictly non-diagnostic language.
- **Built-in 60-Second Manual Fallback:** Interactive tap-on-inhalation counter with rolling cadence tracking and progress visualization whenever video conditions are unreliable.
- **Privacy-by-Design Desktop App:** Runs 100% locally on `http://localhost:8501` with zero telemetry, no facial tracking, explicit caregiver consent, immediate temp video deletion (`os.remove` in `finally`), and anonymized JSON audit export.
- **Deterministic Synthetic Verification:** Includes a ground-truth synthetic respiratory video generator (`shwaas.simulation.synthetic_video`) for repeatable regression and boundary testing without human patient data.

---

## 🔬 How It Works

### End-to-End Pipeline

```mermaid
flowchart TD
    A["Input Video Frames F + Timestamps T"] --> B["1. Frame & Monotonic Timestamp Validation"]
    B --> C{"2. IMNCI Danger Signs Check"}
    C -- "Present" --> C1["🚨 EMERGENCY_REFERRAL<br/>Halt Video & Escalate Immediately"]
    C -- "None" --> D["3. Chest & Abdomen ROI Selection + Visibility Check"]
    D --> E["4. Exterior Masking & Global Camera Motion Estimation"]
    E --> F["5. Sparse LK Optical Flow + BG Motion Subtraction"]
    F --> G["6. Signed Displacement Integration + PCA Waveform s(t)"]
    G --> H["7. PCHIP Uniform Resampling + Linear Detrending"]
    H --> I["8. Zero-Phase SOS Butterworth Bandpass (0.15–2.0 Hz)"]
    I --> J["9. Dual-Domain Estimation<br/>Time-Domain Peaks + Zero-Padded Parabolic FFT"]
    J --> K{"10. Active Quality Gate"}
    K -- "Any Gate Fails" --> K1["⚠️ UNABLE_TO_MEASURE<br/>Launch 60s Manual Tap Fallback"]
    K -- "All Gates Pass" --> L["11. IMNCI Triage Classification"]
    L --> M["📊 Waveform/Spectrum Plots + Anonymized JSON Audit"]
```

### Algorithmic Breakdown

1. **Input & Invariant Validation (`shwaas.vision.validation`):** Enforces $\ge 3$ frames, uniform $(H, W)$ dimensions, valid dtypes (`uint8`, `float32`, `float64`), and strictly increasing timestamps ($t_i > t_{i-1}$)—never assuming nominal frame rates.
2. **Emergency Triage First (`shwaas.clinical.rules`):** Evaluates reported IMNCI danger signs before running computer vision. Any danger sign immediately halts automated analysis and emits `EMERGENCY_REFERRAL`.
3. **Anatomical ROI Localization & Visibility (`shwaas.vision.roi_selection`):**
   - **Chest ROI:** Horizontally centered, $30\%$ frame width $\times$ $40\%$ frame height starting $10\%$ from top.
   - **Abdomen ROI:** Horizontally centered, $40\%$ frame width starting $60\%$ from top.
   - Evaluates normalized mean luminance ($\mu_R$) and texture variance ($\sigma_R^2$) to detect poor lighting (`LOW_LIGHT`) or occlusion (`ROI_OCCLUDED`).
4. **Global Camera Motion & Subtraction (`shwaas.vision.camera_motion`):** Dilates and masks out the ROI ($15 \times 15$ kernel, 2 iterations), tracks background Shi-Tomasi corners via pyramidal Lucas-Kanade, computes per-frame median background translation $(\Delta x_{\text{bg}}, \Delta y_{\text{bg}})$, and flags excessive handheld tremor or rotation.
5. **Signed ROI Motion Extraction (`shwaas.vision.motion_extraction`):** Tracks valid (`status == 1`) Shi-Tomasi corners inside the ROI, re-detecting features when surviving tracks drop below $50\%$ (failing gracefully if $< 10$ valid tracks remain). Subtracts per-frame background translation, cumulatively integrates signed $(\Delta x, \Delta y)$, linearly detrends, and extracts the deterministic first PCA component $s(t)$.
6. **VFR Resampling & Zero-Phase Filtering (`shwaas.signals.processing`):**
   - Resamples $s(t)$ from real timestamps onto a uniform grid at $f_s = \text{round}(1 / \text{median}(\Delta t))$ using `scipy.interpolate.PchipInterpolator`.
   - Applies a 2nd-order digital Butterworth bandpass filter (`output="sos"` + `sosfiltfilt`) over $[0.15, 2.0]\text{ Hz}$ ($9\text{–}120\text{ bpm}$) to isolate respiratory harmonics without phase lag while suppressing slow body drift and higher-frequency cardiac noise.
7. **Dual-Domain Rate Consensus (`shwaas.signals.processing`):**
   - **Time-Domain ($RR_{\text{peaks}}$):** Prominence-based peak detection (`scipy.signal.find_peaks`) with minimum inter-peak spacing of $0.5\text{ s}$; computes $RR_{\text{peaks}} = 60 / \Delta t_{\text{median}}$.
   - **Frequency-Domain ($RR_{\text{fft}}$):** Applies a Hamming window, zero-pads to the next power of 2 $\ge 4096$, computes one-sided power spectrum $\vert{}\text{rfft}\vert{}^2$, refines the dominant peak via parabolic interpolation, and computes spectral $\text{SNR}_{\text{proxy}}$.
   - **Auto-ROI Selection:** When set to `Auto`, selects whichever ROI (Chest vs. Abdomen) yields the higher in-band $\text{SNR}_{\text{proxy}}$.
   - **Published Estimate:** Only when all quality gates pass is $RR_{\text{final}} = (RR_{\text{peaks}} + RR_{\text{fft}}) / 2$ published.

---

## 🛡️ Active Quality Gate & Refusal Codes

ShwaasAssist refuses to output a respiratory rate if **any** quality condition fails, returning `UNABLE_TO_MEASURE` with explicit diagnostic reason codes:

| Gate Check | Acceptance Condition | Refusal Code | Action |
| :--- | :--- | :--- | :--- |
| **Ambient Lighting** | $0.1 \le \mu_R \le 0.9$ (normalized ROI intensity) | `LOW_LIGHT` | Adjust lighting / use 60s manual count |
| **ROI Visibility / Texture** | $\sigma_R^2 > \text{threshold}^2$ (default $0.01$) | `ROI_OCCLUDED` | Clear obstruction / verify ROI placement |
| **Camera Stability** | Mean global background translation $\le 3.0\text{ px}$ | `EXCESSIVE_CAMERA_MOTION` | Stabilize device / retry capture |
| **Rotational Stability** | Global rotation $\le 2.0^\circ$ | `SUBJECT_MOVEMENT` | Wait until child is calm & steady |
| **Observation Duration** | Valid signal duration $\ge 10.0\text{ s}$ | `INSUFFICIENT_DURATION` | Capture longer clip or count manually |
| **Spectral Signal Quality** | In-band $\text{SNR}_{\text{proxy}} \ge 0.30$ | `LOW_SIGNAL_QUALITY` | Switch ROI or use 60s manual count |
| **Dual-Domain Agreement** | $\Vert{}RR_{\text{peaks}} - RR_{\text{fft}}\Vert{} \le 8.0\text{ bpm}$ | `ESTIMATORS_DISAGREE` | Use 60s manual tap fallback |
| **Physiological Bounds** | $12.0 \le RR \le 110.0\text{ bpm}$ | `OUT_OF_SUPPORTED_RANGE` | Re-verify visually / manual count |

---

## 🏥 IMNCI Clinical Decision Hierarchy

Clinical evaluation in `shwaas.clinical.rules` follows a strict priority hierarchy aligned with WHO / MoHFW IMNCI screening thresholds:

| Priority | Condition | Output Classification | Guidance Posture |
| :---: | :--- | :--- | :--- |
| **1** | Any IMNCI universal danger sign reported | `EMERGENCY_REFERRAL` | Halt automated measurement; arrange immediate hospital referral |
| **2** | Child age $< 2\text{ months}$ | `NEONATAL_PATHWAY` | Outside 2–59m prototype scope; follow neonatal protocol |
| **3** | Child age $\ge 60\text{ months}$ | `UNSUPPORTED_AGE` | Outside 2–59m pediatric target range |
| **4** | Lower chest-wall indrawing observed | `URGENT_REFERRAL` | Follow severe pneumonia referral protocol per IMNCI |
| **5** | Automated rate unavailable / gate failed | `UNRELIABLE_MEASUREMENT` | Complete 60-second manual breath count |
| **6** | $RR \ge 50\text{ bpm}$ (2–11m) **or** $RR \ge 40\text{ bpm}$ (12–59m) | `FAST_BREATHING` | Flag tachypnea; continue IMNCI clinical assessment |
| **7** | $RR$ below age-specific threshold | `NORMAL_RANGE` | Below IMNCI fast-breathing cutoff; continue routine check |

---

## 🗂️ Repository Architecture

```text
shwaasassist/
├── desktop_demo/
│   └── app.py                          # Local Streamlit UI (upload, ROI toggle, plots, 60s timer, JSON export)
├── src/shwaas/
│   ├── domain/
│   │   └── types.py                    # Immutable (frozen=True) dataclasses: ROI, QualityAssessment, MeasurementResult
│   ├── vision/
│   │   ├── validation.py               # Frame shape/dtype & strict monotonic timestamp checks
│   │   ├── roi_selection.py            # Chest & abdomen ROI geometry + luminance/texture visibility checks
│   │   ├── camera_motion.py            # Background masking & Lucas-Kanade global translation/rotation estimation
│   │   └── motion_extraction.py        # Sparse LK tracking, corner re-detection, BG subtraction & signed PCA waveform
│   ├── signals/
│   │   └── processing.py               # PCHIP VFR resampling, detrending, SOS Butterworth filter, peaks, padded FFT, gates
│   ├── clinical/
│   │   └── rules.py                    # IMNCI age cutoffs & clinical decision priority rules
│   └── simulation/
│       └── synthetic_video.py          # Deterministic synthetic respiratory video generator for verification
├── tests/unit/
│   ├── test_domain_types.py            # Dataclass invariant & boundary tests
│   └── test_signals_and_clinical.py    # Signal accuracy, VFR invariance, quality gates & IMNCI rule tests
├── docs/
│   ├── ARCHITECTURE.md
│   ├── CLINICAL_BOUNDARIES.md
│   ├── DEVELOPMENT_LOG.md
│   ├── REQUIREMENTS.md
│   ├── SYSTEM_ARCHITECTURE_REPORT.md
│   └── TECHNICAL_DEEP_DIVE.md
├── pyproject.toml
└── README.md
```

---

## 🧰 Tech Stack

| Component | Version | Role |
| :--- | :--- | :--- |
| **Python** | `3.11.9` | Core runtime (`dataclasses`, `tempfile`, `pathlib`, `time`) |
| **OpenCV (`cv2`)** | `5.0.0.93` | Video decoding, Shi-Tomasi corners, sparse pyramidal LK optical flow, morphological masking |
| **NumPy** | `1.24.4` | Array math, PCA/SVD projection, windowed `rfft`, rolling synthetic simulation |
| **SciPy** | `1.10.1` | `PchipInterpolator`, `detrend`, `butter(..., output="sos")`, `sosfiltfilt`, `find_peaks` |
| **Matplotlib** | `3.7.5` | Filtered respiratory waveform & spectral power density plots |
| **Streamlit** | `1.40.1` | Localhost reactive UI, interactive 60s fallback counter, JSON audit download |
| **Pytest** | `8.3.5` | Automated unit, regression, VFR, and boundary test suite |

---

## 🚀 Quickstart

### 1. Clone & Set Up Environment

```bash
git clone <your-repo-url>
cd shwaasassist

# Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows (Git Bash):
source .venv/Scripts/activate
# macOS / Linux:
# source .venv/bin/activate

# Install in editable mode
pip install -e .
```

### 2. Run the Automated Test Suite

Verify the signal engine, synthetic respiratory accuracy, VFR resampling, quality gates, and IMNCI clinical rules before running the UI:

```bash
pytest -v
```

### 3. Launch the Local Desktop Prototype

```bash
PYTHONPATH=src streamlit run desktop_demo/app.py
```

*(If installed via `pip install -e .`, `streamlit run desktop_demo/app.py` works directly.)*

Open your browser to **[http://localhost:8501](http://localhost:8501)**.

### 4. Typical Workflow in the App

1. Confirm **caregiver consent** (unchecked by default).
2. Enter child age (`2–59 months`), lower chest-wall indrawing status, and check for **IMNCI danger signs**.
3. Select ROI mode (`Auto`, `Chest`, or `Abdomen`) and upload a short child breathing video clip (10–60 seconds).
4. Inspect the filtered respiratory waveform, FFT power spectrum, selected ROI, and IMNCI threshold comparison—or switch seamlessly to the **60-second manual tap counter** if any quality gate refuses measurement.
5. Export an anonymized **JSON audit record** if needed.

---

## 🔒 Safety, Privacy & Ethical Guardrails

- **Strict Non-Diagnostic Language:** Never claims *"Child has pneumonia"* or recommends antibiotics; prompts healthcare workers to follow IMNCI clinical pathways or perform a 60-second manual count.
- **Immediate Media Deletion:** Uploaded temporary video files are deleted from disk immediately after analysis via `os.remove` inside a `finally` block.
- **No Facial Tracking:** Vision processing is strictly constrained to chest and abdominal rectangular ROIs—faces are neither tracked nor stored.
- **100% Offline Isolation:** Executes entirely on `localhost:8501` with zero external API calls, cloud uploads, or telemetry.
- **Explicit Caregiver Consent:** Consent confirmation defaults to unchecked and requires deliberate confirmation.

---

## 🗺️ Project Roadmap

| Stage | Milestone | Status |
| :---: | :--- | :---: |
| **Stages 0–2** | Repository baseline, mathematical signal engine, and deterministic synthetic video generator | ✅ Complete |
| **Stages 3–5** | Active quality gate with refusal codes, IMNCI decision rules, and 60s manual tap fallback | ✅ Complete |
| **Stage 6** | Integrated Streamlit desktop prototype with signed PCA, BG subtraction, VFR resampling, padded FFT, and dual ROI selection | ✅ Complete |
| **Stage 7** | Native Android application (Kotlin + C++/JNI OpenCV via NDK, CameraX, Jetpack Compose) for entry-level field phones | 🔜 Planned |
| **Stage 8** | Multi-center clinical benchmarking against independent dual-clinician 60-second manual counts (MAE, Bland–Altman, sensitivity/specificity) | 🔜 Planned |
| **Future R&D** | Hybrid Physics + Deep Learning (two-stream chest/abdomen optical flow + context conditioning) for automated chest-indrawing and distress sign prediction | 🔬 Exploratory |

---

## 📚 Additional Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [System Architecture Report](docs/SYSTEM_ARCHITECTURE_REPORT.md)
- [Technical Deep Dive](docs/TECHNICAL_DEEP_DIVE.md)
- [Clinical Boundaries](docs/CLINICAL_BOUNDARIES.md)
- [Requirements Specification](docs/REQUIREMENTS.md)
- [Development Log](docs/DEVELOPMENT_LOG.md)

---

<div align="center">
  <sub><strong>ShwaasAssist 2.0</strong> — Built for transparent, offline-first paediatric respiratory engineering research. Not for clinical diagnosis or treatment.</sub>
</div>

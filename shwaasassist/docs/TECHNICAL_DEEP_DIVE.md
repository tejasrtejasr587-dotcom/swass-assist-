# ShwaasAssist 2.0 — Comprehensive Technical Deep Dive & Algorithmic Blueprint

> **RESEARCH PROTOTYPE — NOT A CLINICALLY VALIDATED MEDICAL DEVICE**
> ShwaasAssist 2.0 is an offline-first engineering research prototype. It is not certified as a medical device by CDSCO, FDA, CE, or any regulatory body. It does not diagnose pneumonia, prescribe antibiotics, estimate blood oxygen saturation (SpO2), or replace the clinical assessment of a qualified healthcare worker.

---

## 1. On What Basis Does It Work?

ShwaasAssist 2.0 operates at the intersection of **paediatric respiratory biomechanics**, **computer vision motion tracking**, **digital signal processing**, and **evidence-based community healthcare protocols (IMNCI)**.

### 1.1. Biological & Physiological Basis
- **Thoracoabdominal Motion**: In infants and young children under 5 years, respiratory effort is predominantly diaphragmatic and abdominal. Inhalation causes a cranial-ventral displacement of the rib cage and an outward protrusion of the anterior abdominal wall. Exhalation causes passive elastic recoil inward and downward.
- **Pathological Fast Breathing (Tachypnea)**: When lung compliance drops due to alveolar consolidation or bronchiolar inflammation (e.g., pneumonia or bronchiolitis), physiological tidal volume decreases. To maintain adequate minute ventilation, the infant's respiratory control center elevates breathing frequency.
- **IMNCI Clinical Framework**: The World Health Organization (WHO) and India's Ministry of Health and Family Welfare (MoHFW) established the **Integrated Management of Neonatal and Childhood Illnesses (IMNCI)**. Under IMNCI, tachypnea is the primary field marker used by Accredited Social Health Activists (ASHA) and Auxiliary Nurse Midwives (ANM) to identify children requiring antibiotic therapy or urgent referral.

### 1.2. Optical & Physical Basis
- **Non-Contact Spatial Tracking**: Instead of strapping sensors (which distress young children and induce crying, altering breathing rates), standard RGB camera frames capture subtle surface displacements.
- **Grayscale Luminance Invariance**: Color information (RGB) is vulnerable to uneven skin tone and ambient lighting variations. Grayscale conversion isolates physical surface radiance changes.
- **Spatial Differentiation**: Motion is captured through the spatial and temporal intensity gradients.

### 1.3. Mathematical & Algorithmic Basis
- **Optical Flow**: Differential Lucas-Kanade feature point tracking tracks sub-pixel movements across consecutive video frames within an anatomically bounded Region of Interest (ROI).
- **Background Motion Decoupling**: Handheld cameras suffer from operator tremor. Tracking exterior background features outside the chest ROI enables estimation of the global camera translation vector, allowing motion suppression.
- **Zero-Phase Harmonic Isolation**: Respiratory motion occurs in a narrow physiological band (0.15 to 2.0 Hz, equivalent to 9 to 120 breaths/min). A forward-backward 2nd-order Butterworth bandpass filter suppresses cardiac ballistocardiogram artifacts (> 2 Hz) and slow body shifting (< 0.15 Hz).
- **Dual-Domain Consensus**: True respiration exhibits coherent periodicity in both the **time domain** (successive peaks) and the **frequency domain** (spectral power peak). The algorithm requires both estimators to agree within an 8 bpm tolerance.

---

## 2. Current Project Stage & Progress

| Stage | Name | Status | Key Deliverables & Achievements |
| :---: | :--- | :---: | :--- |
| **Stage 0** | Repository & Feasibility Audit | **COMPLETE** | Project layout, documentation baseline, Python environment configuration. |
| **Stage 1** | Mathematical Signal Engine | **COMPLETE** | Input validation, ROI selection, sparse Lucas-Kanade tracking, camera motion compensation, linear detrending, Butterworth filtering, dual rate estimation. |
| **Stage 2** | Synthetic Data Generator | **COMPLETE** | Deterministic synthetic respiratory video generator generating ground-truth sinusoidal displacements for verification without patient data. |
| **Stage 3** | Active Quality Gate | **COMPLETE** | Explicit reason codes (LOW_LIGHT, EXCESSIVE_CAMERA_MOTION, LOW_SIGNAL_QUALITY, ESTIMATORS_DISAGREE), quality score heuristic, refusal to fabricate measurements. |
| **Stage 4** | Clinical Safety & Workflow | **COMPLETE** | IMNCI universal danger signs checklist, age-specific cutoff resolution (50 bpm for 2-11m, 40 bpm for 12-59m), chest-wall indrawing recording, non-diagnostic guidance. |
| **Stage 5** | Manual Fallback System | **COMPLETE** | Full 60-second interactive tap-on-inhalation manual counter with rolling cadence tracking and progress bar for cases where video quality is degraded. |
| **Stage 6** | Desktop Research Prototype | **COMPLETE** | Full Streamlit application running live on localhost:8501, connecting all modules with live video analysis and JSON audit export. |
| **Stage 7** | Native Android Application | *Planned* | Porting verified Python engine to Kotlin / C++ (via NDK/OpenCV) with Jetpack Compose UI and CameraX for field deployment on entry-level Android devices. |
| **Stage 8** | Validation & Performance Benchmarking | *Planned* | Multi-center video benchmarking against manual reference counting by two independent expert clinicians; inter-rater reliability assessment. |

---

## 3. Libraries & Dependencies Inventory

| Library / Module | Installed Version | Exact Purpose in ShwaasAssist | Why Selected Over Alternatives |
| :--- | :---: | :--- | :--- |
| **OpenCV** (`opencv-python` / `cv2`) | `5.0.0.93` | Feature extraction (`goodFeaturesToTrack`), pyramidal Lucas-Kanade optical flow (`calcOpticalFlowPyrLK`), video decoding (`VideoCapture`), morphological dilation. | Industry standard for real-time computer vision; operates efficiently on CPU without GPU overhead. Sparse LK chosen over dense Farnebäck due to speed and OpenCV 5 compatibility. |
| **NumPy** (`numpy`) | `1.24.4` | Multi-dimensional frame array storage, vector Euclidean distances, spatial rolling, 1D Fast Fourier Transforms, statistical medians. | Highly optimized C-extensions for low-level matrix and array manipulation. |
| **SciPy** (`scipy`) | `1.10.1` | Digital filter synthesis (`scipy.signal.butter`), zero-phase forward-backward filtering (`scipy.signal.filtfilt`), linear detrending (`scipy.signal.detrend`), local maxima extraction (`scipy.signal.find_peaks`). | Scientifically verified signal processing primitives preventing phase lag in respiratory cycle detection. |
| **Matplotlib** (`matplotlib`) | `3.7.5` | Rendering dynamic respiratory waveform time-series plots and frequency power spectrum density graphs inside the UI. | Reliable graphic rendering integrated with Streamlit. |
| **Streamlit** (`streamlit`) | `1.40.1` | Localhost desktop user interface, reactive state management, file upload parsing, timer controls, interactive plots, and JSON report downloads. | Eliminates complex frontend-backend IPC; provides a pure-Python reactive interface running entirely on localhost. |
| **Pytest** (`pytest`) | `8.3.5` | Automated test suite execution, fixture loading, boundary testing, and regression verification across all 21 test cases. | Industry standard Python testing framework. |
| **Python Standard Library** | `3.11.9` | `dataclasses` (immutable domain structures), `tempfile` (privacy-conscious temporary file handling), `pathlib` (cross-platform filesystem paths), `time` (60s timer cadence). | Built-in reliability without bloated dependencies. |


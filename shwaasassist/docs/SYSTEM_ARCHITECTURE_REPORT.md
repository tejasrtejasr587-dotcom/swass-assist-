# ShwaasAssist 2.0 — Comprehensive System Architecture, Operational Mechanics & Workflow Report

> **RESEARCH PROTOTYPE — NOT A CLINICALLY VALIDATED MEDICAL DEVICE**
> ShwaasAssist 2.0 is an engineering research prototype designed to assist paediatric respiratory-rate assessment for evaluation with Indian frontline community healthcare workers (e.g., ASHA and ANM personnel). It does not diagnose pneumonia or any other medical condition, does not recommend medications or dosages, does not estimate oxygen saturation (SpO2), and must never replace professional clinical judgment.

---

## 1. Executive Summary & Purpose

In resource-constrained and rural healthcare settings, pneumonia remains one of the leading causes of mortality in children under five years of age. The World Health Organization (WHO) and India's **Integrated Management of Neonatal and Childhood Illnesses (IMNCI)** guidelines specify **respiratory rate (breaths per minute)** and **lower chest-wall indrawing** as crucial clinical signs for identifying fast breathing and severe respiratory distress.

However, counting breaths manually for a full 60 seconds on a moving, crying, or swaddled child is notoriously difficult for frontline workers in field conditions. 

**ShwaasAssist 2.0** provides:
1. **Safety-First Emergency Triage**: Upfront screening for universal danger signs that interrupt camera measurement to prevent fatal referral delays.
2. **Quality-Aware Video Processing Engine**: Sparse optical-flow motion extraction with background camera-motion compensation.
3. **Dual-Estimator Signal Conditioning**: Combines time-domain cycle peak detection and frequency-domain FFT power spectral analysis with disagreement detection.
4. **Active Quality Gate State Machine**: Explicitly **abstains** from generating numbers when motion, lighting, or signal-to-noise ratio is inadequate, refusing to fabricate unreliable measurements.
5. **Integrated 60-Second Manual Fallback**: A standardized manual breath counter when automated video assessment cannot meet quality thresholds.
6. **Privacy-Preserving & Offline-First Design**: Zero cloud dependencies, zero external network requests, automatic temporary video unlinking, and no personally identifiable child biometric data storage.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    classDef ui fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    classDef vision fill:#fef3c7,stroke:#d97706,stroke-width:2px;
    classDef signal fill:#e0e7ff,stroke:#4338ca,stroke-width:2px;
    classDef quality fill:#fce7f3,stroke:#db2777,stroke-width:2px;
    classDef clinical fill:#dcfce7,stroke:#16a34a,stroke-width:2px;
    classDef storage fill:#f3f4f6,stroke:#4b5563,stroke-width:2px;

    subgraph UI_Layer["User Interface & Interaction Layer"]
        UI_Triage["Step 1: Emergency Danger Signs Checklist"]:::ui
        UI_Patient["Step 2: Child Age (2-59m) & Consent"]:::ui
        UI_Modes["Step 3: Assessment Method Selection"]:::ui
        UI_Synthetic["Synthetic Video Simulator"]:::ui
        UI_Upload["Video File Upload"]:::ui
        UI_Manual["60s Manual Breath Counter"]:::ui
        UI_Summary["Step 4: Clinical Summary & Audit Card"]:::ui
    end

    subgraph Vision_Layer["Vision Processing Engine (shwaas.vision)"]
        V_Val["Frame & Timestamp Validator (validation.py)"]:::vision
        V_ROI["ROI Selector & Texture Validator (roi_selection.py)"]:::vision
        V_Cam["Camera Motion Compensator (camera_motion.py)"]:::vision
        V_LK["Lucas-Kanade Feature Tracker (motion_extraction.py)"]:::vision
    end

    subgraph Signal_Layer["Signal Processing Engine (shwaas.signals)"]
        S_Detrend["Linear Detrending"]:::signal
        S_Filter["Butterworth Bandpass Filter (0.15 - 2.0 Hz)"]:::signal
        S_Peaks["Peak-to-Peak Cycle Estimator"]:::signal
        S_FFT["FFT Power Spectral Density Estimator"]:::signal
    end

    subgraph Quality_Layer["Quality Gate State Machine (shwaas.domain)"]
        Q_Gate["Quality Assessment Gate"]:::quality
        Q_Rules{"Passes All Quality Thresholds?"}:::quality
        Q_Accept["Status: ESTIMATE_AVAILABLE"]:::quality
        Q_Abstain["Status: UNABLE_TO_MEASURE (With Reason Codes)"]:::quality
    end

    subgraph Clinical_Layer["Clinical Decision Rules (shwaas.clinical)"]
        C_Triage{"Emergency Signs Checked?"}:::clinical
        C_AgeCheck{"Age in 2-59 Months?"}:::clinical
        C_Indraw{"Chest Indrawing Observed?"}:::clinical
        C_FastCheck{"Rate >= IMNCI Threshold?"}:::clinical
        C_Escalate["Emergency Referral Alert"]:::clinical
        C_Fast["Fast Breathing Flagged"]:::clinical
        C_Normal["Normal Breathing for Age"]:::clinical
        C_FallbackAdvise["Advise 60s Manual Count"]:::clinical
    end

    subgraph Storage_Layer["Audit & Privacy Boundary"]
        Audit["JSON Audit Trail (Anonymized)"]:::storage
        Purge["Video Memory Purge / Local File Unlink"]:::storage
    end

    %% UI Connections
    UI_Triage --> C_Triage
    C_Triage -- "Yes (Any Danger Sign)" --> C_Escalate --> UI_Summary
    C_Triage -- "No Danger Signs" --> UI_Patient
    UI_Patient --> C_AgeCheck
    C_AgeCheck -- "Under 2 Months" --> C_Escalate
    C_AgeCheck -- "2 to 59 Months" --> UI_Modes

    UI_Modes --> UI_Synthetic
    UI_Modes --> UI_Upload
    UI_Modes --> UI_Manual

    %% Vision Connections
    UI_Synthetic & UI_Upload --> V_Val
    V_Val --> V_ROI
    V_ROI --> V_Cam
    V_ROI --> V_LK
    V_Cam --> Q_Gate
    V_LK --> S_Detrend

    %% Signal Connections
    S_Detrend --> S_Filter
    S_Filter --> S_Peaks
    S_Filter --> S_FFT
    S_Peaks & S_FFT --> Q_Gate

    %% Quality Evaluation
    Q_Gate --> Q_Rules
    Q_Rules -- "Yes" --> Q_Accept --> C_Indraw
    Q_Rules -- "No" --> Q_Abstain --> C_FallbackAdvise --> UI_Summary

    %% Manual Path
    UI_Manual --> C_Indraw

    %% Clinical Evaluation
    C_Indraw -- "Observed" --> C_Escalate
    C_Indraw -- "Not Observed / Unsure" --> C_FastCheck
    C_FastCheck -- "Rate >= Threshold" --> C_Fast --> UI_Summary
    C_FastCheck -- "Rate < Threshold" --> C_Normal --> UI_Summary

    %% Audit & Cleanup
    UI_Summary --> Audit
    UI_Upload --> Purge
```

---

## 3. Complete Clinical Decision Flowchart

```mermaid
flowchart TD
    Start(["Start Assessment"]) --> Step1["Step 1: Check Universal Danger Signs"]

    Step1 --> DangerCheck{"Any Danger Signs Present?<br>• Unable to drink/breastfeed<br>• Vomits everything<br>• Convulsions/seizures<br>• Lethargic/unconscious<br>• Stridor in calm child<br>• Severe acute distress"}

    DangerCheck -- "YES" --> RedAlert["EMERGENCY ESCALATION<br>• Immediate hospital referral<br>• Keep child warm<br>• Do NOT conduct camera video recording"] --> EndAlert(["Exit to Emergency Protocol"])

    DangerCheck -- "NO" --> Step2["Step 2: Enter Age & Verify Consent"]

    Step2 --> AgeCheck{"Age Evaluation"}
    AgeCheck -- "< 2 months" --> Neonatal["NEONATAL PATHWAY<br>Direct to Young Infant Protocol<br>Automated RR not supported"] --> EndAlert
    AgeCheck -- ">= 60 months" --> OverAge["OVER-AGE WARNING<br>Outside IMNCI 2-59m scope"] --> EndAlert
    AgeCheck -- "2 to 59 months" --> ConsentCheck{"Informed Caregiver<br>Consent Checked?"}

    ConsentCheck -- "NO" --> ConsentWait["Consent Required<br>Assessment halted until verbal consent granted"] --> ConsentCheck
    ConsentCheck -- "YES" --> MethodChoice["Step 3: Select Assessment Method"]

    MethodChoice --> MethodFork{"Method"}
    MethodFork -- "Automated Video / Simulation" --> VideoFlow["Run Optical Flow & Signal Pipeline"]
    MethodFork -- "Manual Tap Counter" --> ManualFlow["Perform 60-Second Timed Tap Count"]

    VideoFlow --> QualCheck{"Quality Gate Check"}
    QualCheck -- "REJECTED (Low SNR / Motion / Illumination)" --> Suppress["ABSTAIN FROM ESTIMATE<br>Status: UNABLE_TO_MEASURE<br>Surface Reason Codes"] --> ManualFallbackAdvise["Switch to 60s Manual Fallback"] --> ManualFlow
    QualCheck -- "PASSED" --> OutputRate["Rate Measured (breaths/min)"]

    ManualFlow --> OutputRate

    OutputRate --> IndrawCheck{"Lower Chest Indrawing?"}
    IndrawCheck -- "Observed" --> UrgentIndraw["URGENT REFERRAL FLAGGED<br>Chest indrawing indicates severe illness"] --> SummaryCard
    IndrawCheck -- "Not Observed / Unsure" --> ThresholdEval{"Age-Specific Threshold Comparison"}

    ThresholdEval -- "2 to 11 months: Rate >= 50 bpm<br>12 to 59 months: Rate >= 40 bpm" --> FastBreath["FAST BREATHING FLAGGED<br>Follow IMNCI fast-breathing protocol"] --> SummaryCard
    ThresholdEval -- "Rate < Age Threshold" --> NormalBreath["NORMAL RANGE FOR AGE<br>Illness not excluded; continue routine care"] --> SummaryCard

    SummaryCard["Step 4: Clinical Summary Card<br>• Provenance & Method<br>• Quality Metrics<br>• Non-Diagnostic Guidance<br>• Anonymized JSON Audit Export"] --> Complete(["Assessment Complete"])
```

---

## 4. Mathematical Formulations & Signal Pipeline

```mermaid
flowchart LR
    classDef math fill:#eff6ff,stroke:#3b82f6,stroke-width:1px;

    F1["Raw Grayscale Video Frames I(x,y,t)"]:::math --> F2["Background Stabilization & Camera Motion Check"]:::math
    F2 --> F3["Sparse Lucas-Kanade Optical Flow on Chest ROI"]:::math
    F3 --> F4["Raw Displacement Signal s(t)"]:::math
    F4 --> F5["Linear Detrending s_detrend(t)"]:::math
    F5 --> F6["Butterworth Bandpass Filter s_band(t) (0.15 - 2.0 Hz)"]:::math
    F6 --> F7["Dual Rate Estimation: Peak Detection + FFT"]:::math
    F7 --> F8["Disagreement & SNR Quality Checks"]:::math
    F8 --> F9["Final Respiratory Rate (bpm)"]:::math
```

### 4.1. Sparse Lucas-Kanade Optical Flow on ROI
Given a sequence of grayscale frames $I(x, y, t)$, features are initialized on the first frame within the selected anatomical Region of Interest (ROI) using the Shi-Tomasi corner detector:

$$\min(\lambda_1, \lambda_2) > \lambda_{\text{threshold}}$$

For each detected feature point $p_i = (x_i, y_i)$, Lucas-Kanade tracking calculates the displacement vector $d_i(t) = (\Delta x_i, \Delta y_i)$ under the brightness constancy assumption:

$$I(x, y, t) = I(x + \Delta x, y + \Delta y, t + \Delta t)$$

Using a 2-level Gaussian image pyramid with a 15x15 pixel window, the optical flow equation is solved via least squares:

$$\begin{bmatrix} \sum I_x^2 & \sum I_x I_y \\ \sum I_x I_y & \sum I_y^2 \end{bmatrix} \begin{bmatrix} \Delta x_i \\ \Delta y_i \end{bmatrix} = - \begin{bmatrix} \sum I_x I_t \\ \sum I_y I_t \end{bmatrix}$$

The per-frame scalar respiratory displacement magnitude $s(t)$ is computed from the mean Euclidean norm across all successfully tracked features:

$$s(t) = \frac{1}{K_t} \sum_{i=1}^{K_t} \sqrt{\Delta x_i(t)^2 + \Delta y_i(t)^2}$$

### 4.2. Exterior Background Motion Compensation
To differentiate physiological respiratory excursions from caregiver or worker hand tremor, feature points are tracked outside the respiratory ROI. A spatial mask $M(x, y)$ excludes the dilated chest/abdomen region. 

The global background translation vector is estimated by the spatial median:

$$\Delta \mathbf{x}_{\text{global}}(t) = \text{median}_{j \notin \text{ROI}} \left( \Delta \mathbf{x}_j(t) \right)$$

If the mean global translation exceeds 3.0 pixels, the frame is flagged with `EXCESSIVE_CAMERA_MOTION`.

### 4.3. Detrending & Butterworth Bandpass Filtering
Low-frequency baseline drift from posture changes or slow illumination shifts is eliminated via linear detrending:

$$s_{\text{detrend}}(t) = s(t) - (\alpha t + \beta)$$

The signal is then filtered through a 2nd-order zero-phase Butterworth bandpass filter:
- **Low cutoff ($f_L$)**: 0.15 Hz (9 breaths/min)
- **High cutoff ($f_H$)**: 2.00 Hz (120 breaths/min)

Forward-backward filtering (`scipy.signal.filtfilt`) ensures zero phase distortion, preserving the exact timing of inhalation and exhalation peaks.

### 4.4. Dual Rate Estimation (Time & Frequency Domains)
1. **Time-Domain Prominence Peak Detection ($RR_{\text{peaks}}$)**:
   The standardized signal $z(t)$ is searched for local maxima. Inter-peak intervals $\Delta t_k$ yield:
   $$RR_{\text{peaks}} = \frac{60}{\text{median}(\Delta t_k)}$$

2. **Frequency-Domain FFT Power Spectral Density ($RR_{\text{fft}}$)**:
   Applying a Hamming window to minimize spectral leakage:
   $$P(f) = \left| \sum_{n=0}^{N-1} s_{\text{band}}[n] w[n] e^{-j 2\pi f n / f_s} \right|^2$$
   The dominant frequency $f_{\text{peak}}$ yields $RR_{\text{fft}} = 60 \cdot f_{\text{peak}}$.

3. **Spectral SNR Proxy**:
   $$\text{SNR}_{\text{proxy}} = \frac{P(f_{\text{peak}})}{\sum_{f \in [0.15, 2.0]} P(f)}$$

4. **Disagreement Validation**:
   If $|RR_{\text{peaks}} - RR_{\text{fft}}| > 8.0\text{ bpm}$, the system flags `ESTIMATORS_DISAGREE`.

---

## 5. Quality Gate State Machine

```mermaid
stateDiagram-v2
    [*] --> Ingestion

    Ingestion --> Validation : Input frames & timestamps
    Validation --> INVALID_INPUT : Missing frames / Negative dt / Non-monotonic
    Validation --> UNSUPPORTED_AGE : Age < 2m or >= 60m
    Validation --> Tracking : Validation passed

    Tracking --> INCOMPLETE_OBSERVATION : Video duration < 10 seconds
    Tracking --> UNABLE_TO_MEASURE : LOW_LIGHT (Mean intensity < 0.1)
    Tracking --> UNABLE_TO_MEASURE : ROI_OCCLUDED (Texture variance < threshold^2)
    Tracking --> UNABLE_TO_MEASURE : EXCESSIVE_CAMERA_MOTION (> 3.0px mean)
    Tracking --> UNABLE_TO_MEASURE : SUBJECT_MOVEMENT (Rotation > 2.0 deg)

    Tracking --> SignalConditioning : Motion signals extracted

    SignalConditioning --> UNABLE_TO_MEASURE : LOW_SIGNAL_QUALITY (SNR proxy < 0.3)
    SignalConditioning --> UNABLE_TO_MEASURE : ESTIMATORS_DISAGREE (|Peak - FFT| > 8 bpm)
    SignalConditioning --> UNABLE_TO_MEASURE : OUT_OF_SUPPORTED_RANGE (Rate < 12 or > 110 bpm)

    SignalConditioning --> ESTIMATE_AVAILABLE : All quality checks passed

    ESTIMATE_AVAILABLE --> [*] : Publish rate & confidence
    UNABLE_TO_MEASURE --> [*] : Suppress rate & trigger manual fallback
    INCOMPLETE_OBSERVATION --> [*] : Prompt repeat observation
    UNSUPPORTED_AGE --> [*] : Route to neonatal/paediatric pathway
    INVALID_INPUT --> [*] : Abort
```

---

## 6. IMNCI Clinical Decision Hierarchy

| Child Age | Fast Breathing Threshold | Clinical Interpretation | Recommended Action |
| :--- | :--- | :--- | :--- |
| **< 2 months** | N/A (Young Infant Protocol) | Automated measurement not supported. High risk of hypothermia, sepsis, apnea. | Immediate referral to young infant clinical pathway / paediatric facility. |
| **2 to 11 months** | >= 50 breaths/min | Fast breathing flagged. Suspicion of pneumonia. | Initiate IMNCI protocol for pneumonia assessment. |
| **12 to 59 months** | >= 40 breaths/min | Fast breathing flagged. Suspicion of pneumonia. | Initiate IMNCI protocol for pneumonia assessment. |
| **Any age (2–59m)** | Any rate + Chest Indrawing | Lower chest-wall indrawing indicates severe respiratory distress. | Urgent hospital referral. |
| **Any age** | Any rate + Danger Sign | Convulsions, vomiting everything, unable to drink, lethargy, stridor. | Emergency hospital referral. Do not delay for breath counting. |

---

## 7. Privacy, Security & Data Governance

1. **Zero External Communication**: All signal extraction, optical flow, and clinical checks execute locally on the device (offline-first).
2. **Immediate Video Purging**: When a video is uploaded or captured, it is processed in local volatile memory. Temporary files on disk are immediately unlinked (`os.remove`) after processing.
3. **No Biometric or Identifying Storage**: Child faces are never cataloged or stored. The system retains only non-identifying engineering metrics.
4. **Caregiver Consent Enforced**: The assessment workflow requires explicit verbal caregiver consent before recording results. Consent checkboxes remain unchecked by default.
5. **Auditable Traceability**: Every assessment exports a standardized, anonymized JSON audit record containing protocol version, timestamps, quality scores, and decision rationale.


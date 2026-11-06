# ShwaasAssist 2.0 — Requirements

## Status

Stage 0 — Repository and feasibility audit. This document captures what is proposed and what is not yet implemented.

## Product Mission

A quality-aware, offline-first paediatric respiratory-rate assessment assistant for Indian frontline community healthcare workers. Target age group: 2–59 completed months.

## Functional Requirements

### FR-01: Emergency warning sign check
The system must check for worker-reported emergency warning signs before measurement. An urgent danger sign must interrupt camera capture and display escalation instructions.

### FR-02: Age input
Accept child's age in completed months, supporting 2–59 months. Children under 2 months must be directed to a separate neonatal pathway.

### FR-03: Camera positioning guidance
Guide the worker to position the camera correctly to capture chest or abdominal motion.

### FR-04: Respiratory rate estimation
Estimate respiratory rate from visible chest or abdominal motion using local processing only.

### FR-05: Quality evaluation
Evaluate measurement quality and suppress unreliable results with explicit reason codes.

### FR-06: Fast-breathing thresholds
Identify measurements crossing age-specific fast-breathing thresholds:
- 2–11 months: >= 50 breaths/minute
- 12–59 months: >= 40 breaths/minute

### FR-07: Manual fallback
Support a complete 60-second manual breath-counting fallback.

### FR-08: Clinical observations
Allow the worker to record lower chest-wall indrawing (observed / not observed / unsure).

### FR-09: Assessment summary
Produce a transparent, privacy-conscious assessment summary with non-diagnostic language.

### FR-10: Offline operation
Function without cloud inference or internet connection in the Android implementation.

## Non-Functional Requirements

### NFR-01: Privacy
No transmission of video or medical data externally. Raw videos temporary and local. Consent unchecked by default.

### NFR-02: Offline-first
All inference and processing on-device. No server, API key, or external inference provider.

### NFR-03: Accessibility
Large tap targets, readable fonts, strong contrast, screen-reader labels, reduced-motion compatibility.

### NFR-04: Localization
Interface strings separated from logic. English, Kannada, Hindi prepared (translations to be reviewed).

### NFR-05: Safety
No autonomous diagnosis, no medication recommendations, no oxygen-saturation estimation, no disease classification.

## What Is Implemented (Stage 0)

- Repository structure
- README.md, AGENTS.md, .gitignore, pyproject.toml
- Initial documentation stubs

## What Is Proposed / Not Implemented

- Python respiratory-rate engine (Stage 1)
- Synthetic data generator (Stage 2)
- Quality gate (Stage 3)
- Clinical workflow module (Stage 4)
- Manual fallback (Stage 5)
- Streamlit desktop demo (Stage 6)
- Android application (Stage 7)
- Evaluation harness (Stage 8)
- Test suite

## Clinical Boundaries

See docs/CLINICAL_BOUNDARIES.md. This software does not diagnose pneumonia or any other condition.
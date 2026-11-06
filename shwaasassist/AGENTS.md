# ShwaasAssist 2.0 — Agent Instructions

## Project Mission

ShwaasAssist 2.0 is a research-grade engineering prototype for paediatric respiratory-rate assessment. It is **NOT a clinically validated medical device**.

## Core Principles

1. **Never claim clinical accuracy** — this is a research prototype
2. **Return measurements only when sufficient evidence exists** — abstain when unreliable
3. **Offline-first** — no cloud inference, no internet required
4. **Privacy-first** — no child-identifiable data, no video retention by default
5. **No autonomous diagnosis** — no medication recommendations, no disease classification

## Development Stages

- Stage 0: Repository and feasibility audit (current)
- Stage 1: Mathematical respiratory signal engine
- Stage 2: High-fidelity synthetic data generator
- Stage 3: Active quality gate
- Stage 4: Clinical safety and workflow
- Stage 5: Manual fallback system
- Stage 6: Working desktop prototype (Streamlit)
- Stage 7: Native offline Android application
- Stage 8: Performance and validation engineering

## Key Files

- `docs/REQUIREMENTS.md` — Feature requirements
- `docs/ARCHITECTURE.md` — System architecture
- `docs/CLINICAL_BOUNDARIES.md` — Clinical claims and limitations
- `docs/DEVELOPMENT_LOG.md` — Progress tracking
- `src/shwaas/` — Python engine source
- `tests/` — Test suite

## Working Directory

`c:\Users\tejas\Documents\swass assist\shwaasassist`

## Python Engine

Preferred stack: Python, NumPy, OpenCV, SciPy, pytest, Ruff, Matplotlib, Streamlit

## Android

Kotlin, Jetpack Compose, CameraX (Stage 7+, after Python engine passes tests)

## Safety Rules

- Never fabricate patient data
- Never include secrets in logs
- Never transmit medical data externally
- Consent unchecked by default
- Keep raw videos temporary and local
- Visible research-prototype disclaimer
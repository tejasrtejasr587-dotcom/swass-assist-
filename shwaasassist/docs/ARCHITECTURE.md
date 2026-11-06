# ShwaasAssist 2.0 — Architecture

## Status

Stage 0 — Repository and feasibility audit. Architecture is proposed, not yet implemented.

## Two-Layer Strategy

### Layer 1 — Python Research and Validation Engine

Location: `src/shwaas/`

Modules:
- `domain/` — Domain models (measurement result, quality assessment, clinical result)
- `vision/` — Video input, ROI handling, optical flow, motion extraction
- `signals/` — Signal conditioning, detrending, filtering, respiratory waveform
- `quality/` — Signal-quality assessment, quality gate state machine
- `clinical/` — Age thresholds, danger signs, clinical interpretation, protocol version
- `simulation/` — Synthetic respiratory-video generator
- `evaluation/` — Evaluation harness, metrics
- `privacy/` — Consent, temporary file handling, data retention

### Layer 2 — Native Android Application

Location: `android/`

Modules:
- `app/` — Jetpack Compose UI, navigation, screens
- `core/` — CameraX integration, local processing, persistence

## Data Flow

1. Worker enters emergency danger-sign checklist
2. If urgent sign → escalation instruction, no camera workflow
3. Worker enters child age (2–59 months) and consent
4. Worker selects measurement method (automated or manual)
5. Automated: camera captures video → ROI selection → motion extraction → signal conditioning → cycle estimation → quality gate → result
6. Manual: 60-second timer, tap per breath → manual count
7. Clinical layer: age-specific threshold comparison → non-diagnostic messaging
8. Summary: assessment card with provenance, quality status, protocol version

## Measurement States

- ESTIMATE_AVAILABLE
- UNABLE_TO_MEASURE
- INCOMPLETE_OBSERVATION
- UNSUPPORTED_AGE
- INVALID_INPUT

## Quality Reason Codes

- LOW_LIGHT, ROI_OCCLUDED, EXCESSIVE_CAMERA_MOTION, SUBJECT_MOVEMENT,
  INSUFFICIENT_DURATION, TIMESTAMP_ERROR, LOW_SIGNAL_QUALITY,
  ESTIMATORS_DISAGREE, OUT_OF_SUPPORTED_RANGE

## What Is Implemented

None yet — Stage 0 only establishes structure and documentation.

## What Is Proposed

All of the above.
# ShwaasAssist 2.0

## Research Prototype — Not a Medical Device

**ShwaasAssist 2.0 is a research-grade engineering prototype, NOT a clinically validated medical device.** It must not be used for clinical diagnosis, treatment decisions, or as a substitute for professional medical assessment.

## Purpose

A quality-aware, offline-first paediatric respiratory-rate assessment assistant intended for future evaluation with Indian frontline community healthcare workers.

## Supported Features (Stage 0)

- Repository structure and baseline documentation
- No functional engine yet

## Repository Structure

```
shwaasassist/
  README.md
  AGENTS.md
  .gitignore
  pyproject.toml
  src/shwaas/
    domain/
    vision/
    signals/
    quality/
    clinical/
    simulation/
    evaluation/
    privacy/
  desktop_demo/
    app.py
  android/
    app/
    core/
  tests/
    unit/
    integration/
    regression/
    fixtures/
  benchmarks/
  docs/
    ARCHITECTURE.md
    CLINICAL_BOUNDARIES.md
    REQUIREMENTS.md
    DECISIONS.md
    THREAT_MODEL.md
    VALIDATION_PLAN.md
    LIMITATIONS.md
    DEVELOPMENT_LOG.md
  scripts/
  reports/
```

## Installation

Not yet available — Stage 0 in progress.

## Testing

Not yet available — Stage 0 in progress.

## Limitations

- No functional respiratory-rate estimation yet
- No Android application yet
- No clinical validation performed

## Clinical Boundaries

See `docs/CLINICAL_BOUNDARIES.md`. This software does not diagnose pneumonia, does not recommend medications, does not estimate oxygen saturation, and does not provide autonomous diagnosis.

## License

Research prototype. All rights reserved.
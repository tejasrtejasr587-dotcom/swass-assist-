# ShwaasAssist 2.0 — Clinical Boundaries

## Status

Stage 0 — Repository and feasibility audit. Clinical boundaries are proposed, not yet reviewed by a clinician.

## Research-Only Status

**ShwaasAssist 2.0 is a research-grade engineering prototype, NOT a clinically validated medical device.** It has not been evaluated for clinical accuracy, safety, or effectiveness.

## What This Software Does NOT Do

- Does NOT diagnose pneumonia or any respiratory illness
- Does NOT recommend medications, antibiotics, or treatment
- Does NOT estimate oxygen saturation (SpO2)
- Does NOT provide autonomous diagnosis
- Does NOT generate AI treatment plans
- Does NOT claim that a normal respiratory rate excludes illness

## Supported Age Group

- 2–59 completed months (initial scope)
- Children under 2 months: directed to a separate neonatal clinical pathway (not implemented in this algorithm)

## Fast-Breathing Thresholds (IMNCI-based, proposed)

- 2–11 completed months: >= 50 breaths/minute
- 12–59 completed months: >= 40 breaths/minute
- A child exactly 12 months uses the second threshold

These thresholds are engineering references and require clinician review.

## Result Language Principles

- "Fast breathing flagged — continue clinical assessment."
- "Fast breathing not flagged in this observation — illness is not excluded."
- "Measurement unreliable — complete manual assessment."

## Worker-Entered Observations

- Emergency danger signs (interrupts workflow if urgent)
- Lower chest-wall indrawing: observed / not observed / unsure (not algorithmically detected)

## Protocol Version

A protocol-version field is included so clinical guidance can be updated and audited.

## Clinician Review Required

All clinical rules, thresholds, danger-sign lists, and result language must be reviewed by a qualified clinician before any field evaluation.

## What Is Implemented

None yet — Stage 0 only establishes documentation.
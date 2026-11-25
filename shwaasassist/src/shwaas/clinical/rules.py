"""Clinical evaluation rules according to IMNCI paediatric guidelines.

NOTE: ShwaasAssist 2.0 is a research prototype, NOT a clinically validated medical device.
All thresholds and guidance are non-diagnostic engineering references.
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any


PROTOCOL_VERSION = "2026.1-IMNCI-RESEARCH"

IMNCI_DANGER_SIGNS = [
    "Unable to drink or breastfeed",
    "Vomiting everything",
    "Convulsions or seizures during this illness",
    "Lethargic or unconscious (abnormally sleepy)",
    "Stridor in a calm child",
    "Severe chest indrawing or acute respiratory distress",
]


def get_fast_breathing_threshold(age_months: int) -> Optional[int]:
    """Get the age-specific fast-breathing threshold in breaths/min (IMNCI criteria).

    - 2 to 11 completed months: >= 50 breaths/minute
    - 12 to 59 completed months: >= 40 breaths/minute
    - < 2 months: Directed to separate neonatal pathway (returns None)
    - >= 60 months: Outside paediatric IMNCI criteria (returns None)

    Args:
        age_months: Child's age in completed months.

    Returns:
        Threshold in breaths per minute, or None if outside supported range.
    """
    if 2 <= age_months <= 11:
        return 50
    elif 12 <= age_months <= 59:
        return 40
    return None


def evaluate_clinical_assessment(
    age_months: int,
    rate_bpm: Optional[float],
    indrawing: str = "Not Observed",
    selected_danger_signs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate respiratory assessment according to IMNCI research protocol.

    Args:
        age_months: Child's age in completed months.
        rate_bpm: Measured respiratory rate in breaths per minute, or None.
        indrawing: "Observed", "Not Observed", or "Unsure".
        selected_danger_signs: List of checked danger signs.

    Returns:
        Structured evaluation dictionary with triage level, classification, and guidance.
    """
    selected_danger_signs = selected_danger_signs or []
    has_danger_signs = len(selected_danger_signs) > 0
    indrawing_observed = indrawing.lower() == "observed"

    # 1. Emergency danger signs interrupt all standard processing
    if has_danger_signs:
        return {
            "triage_level": "EMERGENCY_REFERRAL",
            "badge_color": "red",
            "headline": "URGENT DANGER SIGN DETECTED",
            "fast_breathing_flag": None,
            "threshold": get_fast_breathing_threshold(age_months),
            "indrawing": indrawing,
            "danger_signs": selected_danger_signs,
            "guidance": (
                "EMERGENCY PROTOCOL: One or more general danger signs are present. "
                "Immediately arrange urgent referral to a higher-level healthcare facility / hospital. "
                "Keep the child warm. Do not delay referral for automated rate measurement."
            ),
            "protocol_version": PROTOCOL_VERSION,
        }

    # 2. Age out-of-range checks
    if age_months < 2:
        return {
            "triage_level": "NEONATAL_PATHWAY",
            "badge_color": "orange",
            "headline": "NEONATAL AGE (< 2 MONTHS)",
            "fast_breathing_flag": None,
            "threshold": None,
            "indrawing": indrawing,
            "danger_signs": [],
            "guidance": (
                "Children under 2 months of age require the specialized young infant / neonatal IMNCI pathway. "
                "Automated estimation is not supported for this age. Assess for hypothermia, sepsis, and young infant danger signs."
            ),
            "protocol_version": PROTOCOL_VERSION,
        }

    if age_months >= 60:
        return {
            "triage_level": "UNSUPPORTED_AGE",
            "badge_color": "gray",
            "headline": "OUTSIDE SUPPORTED AGE RANGE (>= 5 YEARS)",
            "fast_breathing_flag": None,
            "threshold": None,
            "indrawing": indrawing,
            "danger_signs": [],
            "guidance": (
                "Child is 5 years or older. The IMNCI paediatric fast-breathing thresholds apply only up to 59 months. "
                "Perform standard clinical assessment."
            ),
            "protocol_version": PROTOCOL_VERSION,
        }

    threshold = get_fast_breathing_threshold(age_months)

    # 3. Chest indrawing with or without fast rate is serious
    if indrawing_observed:
        is_fast = rate_bpm >= threshold if rate_bpm is not None else None
        return {
            "triage_level": "URGENT_REFERRAL",
            "badge_color": "red",
            "headline": "CHEST INDRAWING OBSERVED",
            "fast_breathing_flag": is_fast,
            "threshold": threshold,
            "indrawing": indrawing,
            "danger_signs": [],
            "guidance": (
                "Lower chest wall indrawing is present. Under IMNCI clinical guidelines, chest indrawing indicates "
                "severe pneumonia or serious illness. Urgent referral to a hospital is recommended."
            ),
            "protocol_version": PROTOCOL_VERSION,
        }

    # 4. Measurement failed or abstained
    if rate_bpm is None:
        return {
            "triage_level": "UNRELIABLE_MEASUREMENT",
            "badge_color": "amber",
            "headline": "MEASUREMENT UNRELIABLE / ABSTAINED",
            "fast_breathing_flag": None,
            "threshold": threshold,
            "indrawing": indrawing,
            "danger_signs": [],
            "guidance": (
                "Automated motion extraction could not establish an acceptable quality score. "
                "As per safety rules, no rate is fabricated. Please switch to the 60-Second Manual Breath Counter."
            ),
            "protocol_version": PROTOCOL_VERSION,
        }

    # 5. Fast breathing evaluation
    is_fast = rate_bpm >= threshold
    if is_fast:
        return {
            "triage_level": "FAST_BREATHING",
            "badge_color": "orange",
            "headline": f"FAST BREATHING FLAGGED ({rate_bpm:.0f} bpm >= {threshold} bpm threshold)",
            "fast_breathing_flag": True,
            "threshold": threshold,
            "indrawing": indrawing,
            "danger_signs": [],
            "guidance": (
                f"Respiratory rate of {rate_bpm:.0f} breaths/min meets or exceeds the age-specific threshold of {threshold} bpm. "
                "Fast breathing flagged. Continue clinical assessment for cough and difficult breathing in accordance with IMNCI protocol."
            ),
            "protocol_version": PROTOCOL_VERSION,
        }
    else:
        return {
            "triage_level": "NORMAL_RANGE",
            "badge_color": "green",
            "headline": f"NORMAL RATE FOR AGE ({rate_bpm:.0f} bpm < {threshold} bpm threshold)",
            "fast_breathing_flag": False,
            "threshold": threshold,
            "indrawing": indrawing,
            "danger_signs": [],
            "guidance": (
                f"Respiratory rate of {rate_bpm:.0f} breaths/min is within the expected range for {age_months} months (< {threshold} bpm). "
                "Notice: A normal rate in this observation does not exclude illness. Continue routine clinical assessment."
            ),
            "protocol_version": PROTOCOL_VERSION,
        }


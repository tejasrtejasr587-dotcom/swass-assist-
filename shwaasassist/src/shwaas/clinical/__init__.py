"""Age thresholds, danger signs, clinical interpretation, and protocol version."""

from shwaas.clinical.rules import (
    PROTOCOL_VERSION,
    IMNCI_DANGER_SIGNS,
    get_fast_breathing_threshold,
    evaluate_clinical_assessment,
)

__all__ = [
    "PROTOCOL_VERSION",
    "IMNCI_DANGER_SIGNS",
    "get_fast_breathing_threshold",
    "evaluate_clinical_assessment",
]

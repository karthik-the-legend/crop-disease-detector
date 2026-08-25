# ================================================================
# backend\ood_detection.py
# Phase 2 (Vision Safety) — decide whether a CNN prediction is
# trustworthy enough to present as a diagnosis at all.
#
# IMPORTANT — what this is NOT:
# This is not a trained out-of-distribution detector and the scores
# below are not "calibrated confidence". No temperature scaling or
# validation-set fitting has been done yet (that is the next concrete
# step — see the Phase 2 summary). This module implements the
# Maximum-Softmax-Probability baseline (Hendrycks & Gimpel, 2017) plus
# a margin and entropy check: three cheap, well-understood signals that
# a single classifier can produce without any extra model or data.
# It is a practical stand-in appropriate to the current deployment
# constraints (Section 10 of the upgrade plan explicitly asks for a
# "practical OOD strategy appropriate to existing constraints", not a
# research-grade one), not a claim of rigorous OOD detection.
# ================================================================
from dataclasses import dataclass
from enum import Enum

from backend.config import OOD_CONFIDENCE_MIN, OOD_MARGIN_MIN, OOD_ENTROPY_MAX


class DiagnosisStatus(str, Enum):
    KNOWN_DISEASE = "known_disease"
    HEALTHY       = "healthy"
    UNKNOWN       = "unknown"   # image quality/CNN gate refused to commit to a class


@dataclass
class ConfidenceAssessment:
    status              : DiagnosisStatus
    raw_confidence      : float
    calibrated_confidence: None   # not implemented yet — see module docstring; always None
    margin              : float
    entropy             : float
    failed_checks       : list


def assess_prediction(confidence: float, margin: float, entropy: float, is_healthy: bool) -> ConfidenceAssessment:
    """
    Decide KNOWN_DISEASE / HEALTHY / UNKNOWN from the CNN's own output
    statistics. Never invents a disease label when these checks fail —
    the caller must treat UNKNOWN as "ask for another photo or refer to
    an agriculture officer", per Section 10/81 of the upgrade plan.
    """
    failed = []
    if confidence < OOD_CONFIDENCE_MIN:
        failed.append("low_confidence")
    if margin < OOD_MARGIN_MIN:
        failed.append("low_margin")
    if entropy > OOD_ENTROPY_MAX:
        failed.append("high_entropy")

    if failed:
        status = DiagnosisStatus.UNKNOWN
    elif is_healthy:
        status = DiagnosisStatus.HEALTHY
    else:
        status = DiagnosisStatus.KNOWN_DISEASE

    return ConfidenceAssessment(
        status                = status,
        raw_confidence        = confidence,
        calibrated_confidence = None,
        margin                = margin,
        entropy               = entropy,
        failed_checks         = failed,
    )


UNKNOWN_MESSAGE = (
    "I cannot reliably identify this crop condition from the uploaded image. "
    "Please upload another close-up photo in good daylight, or consult your "
    "local agriculture officer or KVK."
)

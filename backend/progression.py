# ================================================================
# backend\progression.py
# Phase 6 (Advanced Agriculture) — Section 55: disease progression
#
# Compares two diagnosis snapshots of the same plant taken days apart
# (e.g. before/after starting treatment) and classifies the trend as
# improving / worsening / stable / uncertain.
#
# Section 55 explicitly warns: "do not claim treatment effectiveness
# solely from visual similarity." This module does NOT compare raw
# images at all -- it compares the PIPELINE'S OWN structured outputs
# (disease name, rule-based severity, CNN confidence) from two prior
# diagnose() calls, which is a more defensible signal than pixel
# similarity, but still not a clinical measure. A confidence swing of a
# few points is deliberately treated as noise, not a verdict -- see the
# "stable" branches below -- and the result always carries an explicit
# caveat rather than a bare label.
# ================================================================
from dataclasses import dataclass
from enum import Enum
from typing import Optional

CONFIDENCE_NOISE_BAND = 0.05   # smaller confidence swings than this are not treated as a signal

SEVERITY_RANK = {"mild": 1, "moderate": 2, "critical": 3}

CAVEAT = (
    "This compares two AI diagnoses, not a clinical assessment of treatment "
    "effectiveness. For a serious or unclear trend, consult your local "
    "agriculture officer or KVK."
)


class ProgressionVerdict(str, Enum):
    IMPROVING = "improving"
    WORSENING = "worsening"
    STABLE    = "stable"
    UNCERTAIN = "uncertain"


@dataclass
class ProgressionSnapshot:
    disease_name : str
    severity     : str    # "mild" / "moderate" / "critical" / "unknown"
    confidence   : float
    is_healthy   : bool
    date         : Optional[str] = None   # caller-supplied label (e.g. ISO date), for display only


@dataclass
class ProgressionResult:
    verdict     : ProgressionVerdict
    explanation : str
    caveat      : str = CAVEAT


def compare_progression(earlier: ProgressionSnapshot, later: ProgressionSnapshot) -> ProgressionResult:
    """Classify the trend between two diagnoses of (presumably) the same plant over time."""
    if earlier.severity == "unknown" or later.severity == "unknown":
        return ProgressionResult(
            ProgressionVerdict.UNCERTAIN,
            "At least one of the two diagnoses could not be reliably made, so progression cannot be assessed."
        )

    if later.is_healthy and not earlier.is_healthy:
        return ProgressionResult(ProgressionVerdict.IMPROVING, "The plant now appears healthy, compared to disease detected earlier.")
    if earlier.is_healthy and not later.is_healthy:
        return ProgressionResult(ProgressionVerdict.WORSENING, "The plant was healthy earlier but now shows signs of disease.")
    if earlier.is_healthy and later.is_healthy:
        return ProgressionResult(ProgressionVerdict.STABLE, "The plant remained healthy in both photos.")

    if earlier.disease_name != later.disease_name:
        return ProgressionResult(
            ProgressionVerdict.UNCERTAIN,
            f"The diagnosed condition changed ({earlier.disease_name} → {later.disease_name}); "
            f"this may be a new issue rather than progression of the same one."
        )

    rank_earlier = SEVERITY_RANK.get(earlier.severity)
    rank_later   = SEVERITY_RANK.get(later.severity)
    if rank_earlier is None or rank_later is None:
        return ProgressionResult(ProgressionVerdict.UNCERTAIN, "Severity levels could not be compared.")

    if rank_later < rank_earlier:
        return ProgressionResult(ProgressionVerdict.IMPROVING, f"Severity decreased from {earlier.severity} to {later.severity}.")
    if rank_later > rank_earlier:
        return ProgressionResult(ProgressionVerdict.WORSENING, f"Severity increased from {earlier.severity} to {later.severity}.")

    # Same severity band -- confidence is only a weak secondary signal here,
    # and a small swing either way is treated as noise, not a verdict.
    conf_diff = later.confidence - earlier.confidence
    if abs(conf_diff) < CONFIDENCE_NOISE_BAND:
        return ProgressionResult(ProgressionVerdict.STABLE, f"Severity remains {earlier.severity} with no substantial change detected.")
    return ProgressionResult(
        ProgressionVerdict.STABLE,
        f"Severity remains {earlier.severity}. Model confidence shifted "
        f"({earlier.confidence*100:.0f}% → {later.confidence*100:.0f}%), but a confidence change alone "
        f"is not treated as evidence of the condition itself improving or worsening."
    )

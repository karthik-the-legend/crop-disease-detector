# ================================================================
# backend\multi_image.py
# Phase 5 (Multimodal UX) — Section 16: multi-image aggregation
#
# A farmer can upload several photos of the same plant. Each is run
# independently through the full quality/CNN/OOD gate (Phase 2); this
# module then combines the per-image verdicts into one consensus --
# deliberately NOT by blindly averaging confidence scores across images
# (Section 16 explicitly warns against this: a 90% and a 10% "vote" for
# the same class is a very different situation from two 50% votes for
# different classes, and naive averaging conflates them). Instead this
# takes a majority vote among images that produced a usable (non-unknown)
# read, and requires a real majority before committing to a consensus --
# if the images genuinely disagree, the result is "uncertain", asking
# for more evidence rather than picking arbitrarily.
# ================================================================
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

MAJORITY_THRESHOLD = 0.5   # a disease needs >50% of valid votes to be a consensus, not just a plurality


@dataclass
class PerImageDiagnosis:
    """One image's own, independent CNN+OOD result -- see ood_detection.DiagnosisStatus."""
    filename     : Optional[str]
    disease_name : str
    confidence   : float
    status       : str   # "known_disease" / "healthy" / "unknown"


@dataclass
class AggregatedDiagnosis:
    consensus_disease : Optional[str]   # None when uncertain
    is_uncertain      : bool
    consistency       : str             # "High" / "Moderate" / "Uncertain" / "No valid images"
    agreement_ratio   : float           # fraction of VALID (non-unknown) images agreeing with the consensus
    valid_image_count : int
    total_image_count : int
    per_image         : List[PerImageDiagnosis] = field(default_factory=list)


def aggregate_diagnoses(results: List[PerImageDiagnosis]) -> AggregatedDiagnosis:
    """
    Combine independent per-image CNN diagnoses into one consensus.

    Images whose own gate already said "unknown" (bad photo, OOD, low
    margin) are excluded from the vote entirely -- they carry no
    information about what the plant actually has, so including them
    would only dilute a real signal or manufacture a false one.
    """
    total = len(results)
    valid = [r for r in results if r.status != "unknown"]

    if not valid:
        return AggregatedDiagnosis(
            consensus_disease = None,
            is_uncertain      = True,
            consistency       = "No valid images",
            agreement_ratio   = 0.0,
            valid_image_count = 0,
            total_image_count = total,
            per_image         = results,
        )

    counts = Counter(r.disease_name for r in valid)
    top_disease, top_count = counts.most_common(1)[0]
    agreement_ratio = top_count / len(valid)

    if agreement_ratio <= MAJORITY_THRESHOLD and len(counts) > 1:
        # No real majority -- images genuinely disagree (Section 16: "if
        # images disagree strongly: Uncertain... request additional evidence").
        return AggregatedDiagnosis(
            consensus_disease = None,
            is_uncertain      = True,
            consistency       = "Uncertain",
            agreement_ratio   = agreement_ratio,
            valid_image_count = len(valid),
            total_image_count = total,
            per_image         = results,
        )

    consistency = "High" if agreement_ratio >= 0.8 else "Moderate"
    return AggregatedDiagnosis(
        consensus_disease = top_disease,
        is_uncertain      = False,
        consistency       = consistency,
        agreement_ratio   = agreement_ratio,
        valid_image_count = len(valid),
        total_image_count = total,
        per_image         = results,
    )


UNCERTAIN_MULTI_IMAGE_MESSAGE = (
    "Your photos show inconsistent results — they don't agree closely enough on a "
    "single condition for a confident diagnosis. Please take a few more close-up "
    "photos of the same affected leaves in good daylight, or consult your local "
    "agriculture officer or KVK."
)

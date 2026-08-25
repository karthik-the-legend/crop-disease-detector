# ================================================================
# backend\field_survey.py
# Phase 6 (Advanced Agriculture) — Section 56: field-level analysis
#
# Different from multi_image.py's consensus vote (which assumes all
# uploaded photos are of the SAME plant and looks for agreement): this
# is for a batch of photos across POSSIBLY DIFFERENT plants in a field,
# and reports a frequency breakdown -- how many looked healthy, how
# many showed each disease, how many were unusable.
#
# Section 56 explicitly requires this be labeled as a sample statistic,
# not a field-wide prevalence estimate: 25 photos of a 5-acre field is
# not a random, representative sample of every plant in it, and the
# result must not be presented as "24% of your field is infected."
# ================================================================
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

from backend.multi_image import PerImageDiagnosis

SAMPLE_CAVEAT = (
    "This reflects only the photos you uploaded, not a survey of your whole field. "
    "Treat it as a sample, not a precise estimate of how much of your field is affected."
)


@dataclass
class FieldSurveyResult:
    total_images         : int
    valid_image_count    : int
    unknown_image_count  : int
    class_counts         : Dict[str, int]     # disease_name -> count, among valid images
    affected_image_ratio : float              # fraction of VALID images that are diseased (not healthy)
    caveat               : str = SAMPLE_CAVEAT
    per_image            : List[PerImageDiagnosis] = field(default_factory=list)


def summarize_field_survey(results: List[PerImageDiagnosis]) -> FieldSurveyResult:
    total = len(results)
    valid = [r for r in results if r.status != "unknown"]
    unknown_count = total - len(valid)

    class_counts = dict(Counter(r.disease_name for r in valid))
    affected     = [r for r in valid if r.status == "known_disease"]
    ratio        = len(affected) / len(valid) if valid else 0.0

    return FieldSurveyResult(
        total_images         = total,
        valid_image_count    = len(valid),
        unknown_image_count  = unknown_count,
        class_counts         = class_counts,
        affected_image_ratio = round(ratio, 4),
        per_image            = results,
    )

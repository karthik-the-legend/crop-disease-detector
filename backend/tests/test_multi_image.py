# ================================================================
# backend\tests\test_multi_image.py
# Phase 5 (Multimodal UX) — Section 16 multi-image aggregation tests.
# Run: pytest backend/tests/test_multi_image.py -v
# ================================================================
from backend.multi_image import aggregate_diagnoses, PerImageDiagnosis


def _img(disease, confidence=0.9, status="known_disease", filename=None):
    return PerImageDiagnosis(filename=filename, disease_name=disease, confidence=confidence, status=status)


def test_unanimous_agreement_is_high_consistency():
    results = [_img("Tomato___Early_blight") for _ in range(3)]
    agg = aggregate_diagnoses(results)
    assert not agg.is_uncertain
    assert agg.consensus_disease == "Tomato___Early_blight"
    assert agg.consistency == "High"
    assert agg.agreement_ratio == 1.0


def test_clear_majority_is_moderate_consistency_not_forced_high():
    results = [
        _img("Tomato___Early_blight"),
        _img("Tomato___Early_blight"),
        _img("Tomato___Late_blight"),
    ]
    agg = aggregate_diagnoses(results)
    assert not agg.is_uncertain
    assert agg.consensus_disease == "Tomato___Early_blight"
    assert agg.consistency == "Moderate"
    assert round(agg.agreement_ratio, 2) == 0.67


def test_strong_disagreement_is_uncertain_not_forced_to_a_class():
    # Section 16: "If images disagree strongly: Uncertain, and request
    # additional evidence" -- must NOT just pick the numerically-largest group.
    results = [_img("Tomato___Early_blight"), _img("Tomato___Late_blight")]
    agg = aggregate_diagnoses(results)
    assert agg.is_uncertain
    assert agg.consensus_disease is None
    assert agg.consistency == "Uncertain"


def test_unknown_images_are_excluded_from_the_vote():
    results = [
        _img("Tomato___Early_blight"),
        _img("Tomato___Early_blight"),
        _img("Unknown", status="unknown"),   # a blurry photo, say -- carries no signal
    ]
    agg = aggregate_diagnoses(results)
    assert agg.valid_image_count == 2
    assert agg.total_image_count == 3
    assert agg.consensus_disease == "Tomato___Early_blight"
    assert agg.consistency == "High"


def test_all_images_unknown_yields_no_valid_images_not_a_fabricated_consensus():
    results = [_img("Unknown", status="unknown"), _img("Unknown", status="unknown")]
    agg = aggregate_diagnoses(results)
    assert agg.is_uncertain
    assert agg.consensus_disease is None
    assert agg.consistency == "No valid images"
    assert agg.valid_image_count == 0


def test_single_valid_image_is_its_own_consensus():
    agg = aggregate_diagnoses([_img("Potato___Late_blight")])
    assert not agg.is_uncertain
    assert agg.consensus_disease == "Potato___Late_blight"
    assert agg.agreement_ratio == 1.0


def test_healthy_consensus_is_supported():
    results = [_img("Tomato___healthy", status="healthy") for _ in range(3)]
    agg = aggregate_diagnoses(results)
    assert agg.consensus_disease == "Tomato___healthy"
    assert not agg.is_uncertain

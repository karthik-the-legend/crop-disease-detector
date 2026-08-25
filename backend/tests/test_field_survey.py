# ================================================================
# backend\tests\test_field_survey.py
# Phase 6 (Advanced Agriculture) — Section 56 field-survey tests.
# Run: pytest backend/tests/test_field_survey.py -v
# ================================================================
from backend.field_survey import summarize_field_survey
from backend.multi_image import PerImageDiagnosis


def _img(disease, status="known_disease"):
    return PerImageDiagnosis(filename=None, disease_name=disease, confidence=0.9, status=status)


def test_matches_the_spec_worked_example_shape():
    # Section 56's own example: 25 images -> Healthy: 17, Early Blight: 6, Unknown: 2
    results = (
        [_img("Tomato___healthy", status="healthy") for _ in range(17)]
        + [_img("Tomato___Early_blight") for _ in range(6)]
        + [_img("Unknown", status="unknown") for _ in range(2)]
    )
    summary = summarize_field_survey(results)
    assert summary.total_images == 25
    assert summary.valid_image_count == 23
    assert summary.unknown_image_count == 2
    assert summary.class_counts["Tomato___healthy"] == 17
    assert summary.class_counts["Tomato___Early_blight"] == 6
    # affected ratio is over VALID images only: 6/23
    assert round(summary.affected_image_ratio, 2) == round(6 / 23, 2)


def test_multiple_disease_classes_all_counted():
    results = [
        _img("Tomato___Early_blight"),
        _img("Tomato___Early_blight"),
        _img("Tomato___Late_blight"),
        _img("Tomato___healthy", status="healthy"),
    ]
    summary = summarize_field_survey(results)
    assert summary.class_counts == {"Tomato___Early_blight": 2, "Tomato___Late_blight": 1, "Tomato___healthy": 1}
    assert summary.affected_image_ratio == 0.75


def test_all_unknown_gives_zero_ratio_not_a_division_error():
    results = [_img("Unknown", status="unknown"), _img("Unknown", status="unknown")]
    summary = summarize_field_survey(results)
    assert summary.valid_image_count == 0
    assert summary.affected_image_ratio == 0.0


def test_result_always_carries_the_sample_caveat():
    summary = summarize_field_survey([_img("Tomato___healthy", status="healthy")])
    assert "sample" in summary.caveat.lower()
    assert "not" in summary.caveat.lower()

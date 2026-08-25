# ================================================================
# backend\tests\test_ood_detection.py
# Real pytest tests for Phase 2 (Vision Safety) OOD/unknown gate.
# Run: pytest backend/tests/test_ood_detection.py -v
# ================================================================
import math

from backend.ood_detection import assess_prediction, DiagnosisStatus, build_low_margin_message, UNKNOWN_MESSAGE
from backend.config import OOD_CONFIDENCE_MIN, OOD_MARGIN_MIN, OOD_ENTROPY_MAX


def _low_entropy():
    """Entropy value that should always pass the gate regardless of threshold tuning."""
    return 0.05


def test_confident_disease_prediction_is_known_disease():
    result = assess_prediction(confidence=0.97, margin=0.9, entropy=_low_entropy(), is_healthy=False)
    assert result.status == DiagnosisStatus.KNOWN_DISEASE
    assert result.failed_checks == []


def test_confident_healthy_prediction_is_healthy_not_disease():
    result = assess_prediction(confidence=0.97, margin=0.9, entropy=_low_entropy(), is_healthy=True)
    assert result.status == DiagnosisStatus.HEALTHY


def test_low_confidence_is_unknown_never_forced_to_a_class():
    result = assess_prediction(
        confidence=OOD_CONFIDENCE_MIN - 0.01, margin=0.9, entropy=_low_entropy(), is_healthy=False
    )
    assert result.status == DiagnosisStatus.UNKNOWN
    assert "low_confidence" in result.failed_checks


def test_low_margin_between_top_two_classes_is_unknown():
    # High raw confidence but the model was nearly as confident in a second
    # class too -- Section 23's "two diseases are close" case.
    result = assess_prediction(
        confidence=0.9, margin=OOD_MARGIN_MIN - 0.01, entropy=_low_entropy(), is_healthy=False
    )
    assert result.status == DiagnosisStatus.UNKNOWN
    assert "low_margin" in result.failed_checks


def test_high_entropy_spread_across_classes_is_unknown():
    result = assess_prediction(
        confidence=0.9, margin=0.9, entropy=OOD_ENTROPY_MAX + 0.5, is_healthy=False
    )
    assert result.status == DiagnosisStatus.UNKNOWN
    assert "high_entropy" in result.failed_checks


def test_never_silently_downgrades_healthy_to_disease_or_vice_versa_when_confident():
    # A confident result must reflect is_healthy exactly -- the OOD gate must
    # never override that flag on its own.
    disease_result = assess_prediction(confidence=0.99, margin=0.95, entropy=0.01, is_healthy=False)
    healthy_result  = assess_prediction(confidence=0.99, margin=0.95, entropy=0.01, is_healthy=True)
    assert disease_result.status == DiagnosisStatus.KNOWN_DISEASE
    assert healthy_result.status == DiagnosisStatus.HEALTHY


def test_calibrated_confidence_is_always_none_until_calibration_is_implemented():
    # Guards against silently mislabeling raw softmax as "calibrated" later.
    result = assess_prediction(confidence=0.9, margin=0.9, entropy=_low_entropy(), is_healthy=False)
    assert result.calibrated_confidence is None


# ── Section 23: low-margin follow-up questions ──────────────────────────

def test_low_margin_message_names_both_contending_diseases():
    top5 = [
        {"disease": "Tomato___Early_blight", "confidence": 0.52},
        {"disease": "Tomato___Late_blight", "confidence": 0.44},
        {"disease": "Tomato___healthy", "confidence": 0.02},
    ]
    message = build_low_margin_message(top5)
    assert "Early blight" in message
    assert "Late blight" in message
    assert "52%" in message
    assert "44%" in message


def test_low_margin_message_asks_a_clarifying_question():
    top5 = [
        {"disease": "Potato___Early_blight", "confidence": 0.5},
        {"disease": "Potato___Late_blight", "confidence": 0.48},
    ]
    message = build_low_margin_message(top5)
    assert "?" in message   # contains at least one actual question


def test_low_margin_message_falls_back_when_fewer_than_two_predictions():
    assert build_low_margin_message([{"disease": "Tomato___healthy", "confidence": 0.9}]) == UNKNOWN_MESSAGE
    assert build_low_margin_message([]) == UNKNOWN_MESSAGE

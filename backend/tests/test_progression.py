# ================================================================
# backend\tests\test_progression.py
# Phase 6 (Advanced Agriculture) — Section 55 progression tests.
# Run: pytest backend/tests/test_progression.py -v
# ================================================================
from backend.progression import compare_progression, ProgressionSnapshot, ProgressionVerdict


def _snap(disease="Tomato___Early_blight", severity="moderate", confidence=0.9, is_healthy=False):
    return ProgressionSnapshot(disease_name=disease, severity=severity, confidence=confidence, is_healthy=is_healthy)


def test_became_healthy_is_improving():
    earlier = _snap(is_healthy=False)
    later   = _snap(disease="Tomato___healthy", severity="mild", is_healthy=True)
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.IMPROVING


def test_became_diseased_is_worsening():
    earlier = _snap(disease="Tomato___healthy", severity="mild", is_healthy=True)
    later   = _snap(is_healthy=False)
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.WORSENING


def test_healthy_both_times_is_stable():
    earlier = _snap(disease="Tomato___healthy", severity="mild", is_healthy=True)
    later   = _snap(disease="Tomato___healthy", severity="mild", is_healthy=True)
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.STABLE


def test_severity_decrease_is_improving():
    earlier = _snap(severity="critical")
    later   = _snap(severity="moderate")
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.IMPROVING


def test_severity_increase_is_worsening():
    earlier = _snap(severity="mild")
    later   = _snap(severity="critical")
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.WORSENING


def test_different_disease_is_uncertain_not_forced_to_a_verdict():
    earlier = _snap(disease="Tomato___Early_blight")
    later   = _snap(disease="Tomato___Late_blight")
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.UNCERTAIN


def test_unknown_status_snapshot_is_uncertain():
    earlier = _snap(severity="unknown")
    later   = _snap(severity="moderate")
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.UNCERTAIN


def test_small_confidence_swing_at_same_severity_is_stable_not_a_verdict():
    earlier = _snap(severity="moderate", confidence=0.80)
    later   = _snap(severity="moderate", confidence=0.82)   # within the noise band
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.STABLE
    assert "no substantial change" in result.explanation


def test_large_confidence_swing_at_same_severity_is_still_stable_not_a_diagnosis_change():
    # Confidence alone must never flip the verdict to improving/worsening.
    earlier = _snap(severity="moderate", confidence=0.55)
    later   = _snap(severity="moderate", confidence=0.95)
    result  = compare_progression(earlier, later)
    assert result.verdict == ProgressionVerdict.STABLE


def test_result_always_carries_the_caveat():
    result = compare_progression(_snap(), _snap())
    assert "not a clinical assessment" in result.caveat

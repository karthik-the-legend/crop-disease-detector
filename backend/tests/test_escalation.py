# ================================================================
# backend\tests\test_escalation.py
# Phase 6 (Advanced Agriculture) — Section 71 escalation tests.
# Run: pytest backend/tests/test_escalation.py -v
# ================================================================
from backend.escalation import decide_escalation


def test_unknown_diagnosis_always_escalates():
    d = decide_escalation(status="unknown", evidence_status=None, severity="unknown", low_confidence=True)
    assert d.requires_escalation
    assert d.reason == "diagnosis_unknown"


def test_insufficient_evidence_escalates():
    d = decide_escalation(status="known_disease", evidence_status="insufficient_evidence", severity="moderate", low_confidence=False)
    assert d.requires_escalation
    assert d.reason == "evidence_insufficient_evidence"


def test_unsupported_claim_escalates():
    d = decide_escalation(status="known_disease", evidence_status="unsupported_claim", severity="moderate", low_confidence=False)
    assert d.requires_escalation
    assert d.reason == "evidence_unsupported_claim"


def test_low_confidence_escalates_even_with_supported_evidence():
    d = decide_escalation(status="known_disease", evidence_status="supported", severity="mild", low_confidence=True)
    assert d.requires_escalation
    assert d.reason == "low_confidence"


def test_critical_severity_escalates_even_when_confident_and_supported():
    # A fast-spreading disease warrants a second opinion regardless of
    # model confidence -- the cost of being wrong is high.
    d = decide_escalation(status="known_disease", evidence_status="supported", severity="critical", low_confidence=False)
    assert d.requires_escalation
    assert d.reason == "critical_severity"


def test_confident_supported_mild_case_does_not_escalate():
    d = decide_escalation(status="known_disease", evidence_status="supported", severity="mild", low_confidence=False)
    assert not d.requires_escalation
    assert d.reason is None


def test_healthy_confident_case_does_not_escalate():
    d = decide_escalation(status="healthy", evidence_status="healthy", severity="mild", low_confidence=False)
    assert not d.requires_escalation

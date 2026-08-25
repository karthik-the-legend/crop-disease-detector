# ================================================================
# backend\escalation.py
# Phase 6 (Advanced Agriculture) — Section 71: human-in-the-loop
#
# Every refusal path already TELLS the farmer to consult a local
# agriculture officer or KVK -- that text has existed since Phase 2.
# What was missing is a machine-readable signal saying the same thing:
# a downstream system (a call-centre dashboard, an SMS gateway, a
# partner app) can't reliably regex-parse free text across 5 languages
# to decide whether to flag a case for a human. This module makes that
# decision once, centrally, and exposes it as two response fields
# (requires_escalation, escalation_reason) instead of leaving every
# caller to re-derive it from prose.
#
# This does NOT implement an actual escalation workflow (ticketing,
# notifying an officer, routing) -- there is no such system to route to
# in this deployment. It only makes the "should a human get involved"
# decision explicit and testable, per Section 71's core point: the AI
# should not pretend to replace an agricultural professional.
# ================================================================
from dataclasses import dataclass
from typing import Optional

# Any evidence_status other than these means the treatment recommendation
# itself was withheld -- a human is the only source of guidance at that point.
_EVIDENCE_STATUSES_NEEDING_ESCALATION = {"insufficient_evidence", "unsupported_claim"}


@dataclass
class EscalationDecision:
    requires_escalation : bool
    reason              : Optional[str]   # short machine-readable code, or None


def decide_escalation(
    status         : str,
    evidence_status: Optional[str],
    severity       : str,
    low_confidence : bool,
) -> EscalationDecision:
    """
    Decide whether this diagnosis should be flagged for a human expert.

    Escalates when:
    - the vision gate never committed to a class ("unknown")
    - the treatment recommendation was withheld (insufficient evidence or
      an unverified claim -- see Phase 3/4)
    - the CNN's own confidence was below the low-confidence threshold
    - the disease is CRITICAL severity, regardless of how confident the
      CNN was -- a fast-spreading disease warrants a second opinion even
      when the model is sure, since the cost of being wrong is high
    """
    if status == "unknown":
        return EscalationDecision(True, "diagnosis_unknown")
    if evidence_status in _EVIDENCE_STATUSES_NEEDING_ESCALATION:
        return EscalationDecision(True, f"evidence_{evidence_status}")
    if low_confidence:
        return EscalationDecision(True, "low_confidence")
    if severity == "critical":
        return EscalationDecision(True, "critical_severity")
    return EscalationDecision(False, None)

# ================================================================
# backend\treatment_facts.py
# Phase 4 (Treatment Safety) — verify the LLM's claims against evidence
#
# Section 34's core change: the LLM must never assert a pesticide name
# or dosage that isn't actually in the retrieved context. The SYSTEM_PROMPT
# in treatment_pipeline.py already instructs it not to — but an instruction
# is not a guarantee. This module is the code-level check: after the LLM
# generates treatment text, we independently re-parse both the LLM's
# output and the retrieved context for pesticide names and dosage
# numbers/units, and require every claim the LLM made to actually appear
# in the context. This is deliberately NOT another LLM call asking "is
# this grounded?" (self-report is not verification) — it's a deterministic
# text check, the same class of guarantee a farmer could do by hand.
#
# What this does NOT do: verify the *disease* or *crop* the treatment is
# for is correct (that's the CNN + severity classifier's job), or catch
# a claim that's technically present in some OTHER, unrelated document
# than the one it was retrieved from (the check only requires presence
# in the context actually passed to the LLM this call).
# ================================================================
import re
from dataclasses import dataclass, field
from typing import List

from backend.config import KNOWN_PESTICIDES, DOSAGE_REGEX_PATTERN

_DOSAGE_RE = re.compile(DOSAGE_REGEX_PATTERN, re.IGNORECASE)
_NUMBER_RE = re.compile(r'\d+\.?\d*')


@dataclass
class ClaimVerificationResult:
    is_supported        : bool
    unsupported_pesticides : List[str] = field(default_factory=list)
    unsupported_dosages    : List[str] = field(default_factory=list)


def _pesticides_mentioned(text: str) -> List[str]:
    """Which known pesticide names appear (case-insensitive) in this text."""
    lowered = text.lower()
    return [p for p in KNOWN_PESTICIDES if p.lower() in lowered]


def _dosage_numbers(text: str) -> List[str]:
    """
    All standalone numeric values found immediately before a dosage-style
    unit (%, g/l, kg/ha, ...). We check the NUMBER, not the full matched
    string verbatim, because context and LLM phrasing legitimately differ
    in spacing/pluralization ("175 gm/100 Lt." vs "175g/100L") even when
    the underlying figure is identical and correctly grounded. The number
    itself is the safety-critical part -- a wrong number is a wrong dose;
    reformatted units around a correct number are not a hallucination.
    """
    numbers = []
    for match in _DOSAGE_RE.finditer(text):
        num_match = _NUMBER_RE.search(match.group())
        if num_match:
            numbers.append(num_match.group())
    return numbers


def verify_claims(llm_output: str, context: str) -> ClaimVerificationResult:
    """
    Check every pesticide name and dosage number the LLM's treatment text
    asserts is actually present in the retrieved context it was given.

    Returns is_supported=False (with the specific unsupported items listed)
    if the LLM named a pesticide not in the context, or stated a dosage
    number not in the context. Caller (treatment_pipeline.ask()) must
    withhold the treatment text rather than show it when this fails --
    see Section 42: "never silently show unsupported treatment information."
    """
    claimed_pesticides = set(_pesticides_mentioned(llm_output))
    context_pesticides  = set(_pesticides_mentioned(context))
    unsupported_pesticides = sorted(claimed_pesticides - context_pesticides)

    claimed_numbers = set(_dosage_numbers(llm_output))
    context_numbers = set(_dosage_numbers(context))
    unsupported_dosages = sorted(claimed_numbers - context_numbers)

    return ClaimVerificationResult(
        is_supported            = not (unsupported_pesticides or unsupported_dosages),
        unsupported_pesticides  = unsupported_pesticides,
        unsupported_dosages     = unsupported_dosages,
    )


UNSUPPORTED_CLAIM_MESSAGE = (
    "I found related agricultural guidance, but could not verify that the "
    "specific treatment details match the source documents closely enough "
    "to share with confidence. Please consult your local agriculture "
    "officer or Krishi Vigyan Kendra (KVK) before applying any pesticide."
)

# ================================================================
# backend\tests\test_severity_classifier.py
# Phase 7 (Evaluation, filling a Section 63 gap) — severity tests.
# Previously the ONLY check for this module was a manually-run
# __main__ block with 10 hand-picked cases; this is a real pytest
# suite covering all 38 classes exhaustively, not just a sample.
# Run: pytest backend/tests/test_severity_classifier.py -v
# ================================================================
import io
import json
from pathlib import Path

from backend.severity_classifier import classify_severity
from backend.config import DISEASE_SEVERITY_MAP, SEVERITY_CRITICAL, SEVERITY_MODERATE, SEVERITY_MILD, CLASS_NAMES_PATH


def _real_class_names():
    return json.load(io.open(CLASS_NAMES_PATH, encoding="utf-8"))


# ── key-integrity guards ────────────────────────────────────────
# These exist because four map keys were once misspelled relative to the
# model's real class names ("Tomato__Tomato_YellowLeaf__Curl_Virus" vs
# "Tomato___Tomato_Yellow_Leaf_Curl_Virus"). The lookup silently missed and
# fell through to the MODERATE default, downgrading two CRITICAL diseases --
# the precise failure this rule-based table is supposed to make impossible.

def test_every_predictable_class_has_an_explicit_severity():
    missing = [c for c in _real_class_names() if c not in DISEASE_SEVERITY_MAP]
    assert not missing, f"classes the model can predict but that have no explicit severity: {missing}"


def test_severity_map_has_no_dead_keys():
    real = set(_real_class_names())
    dead = [k for k in DISEASE_SEVERITY_MAP if k not in real]
    assert not dead, f"severity map keys matching no real class (they never apply): {dead}"


def test_every_disease_in_the_severity_map_classifies_without_error():
    # Exhaustive, not a 10-case sample -- every one of the 38 classes.
    for disease, expected_level in DISEASE_SEVERITY_MAP.items():
        result = classify_severity(disease)
        assert result.level == expected_level, f"{disease}: expected {expected_level}, got {result.level}"


def test_every_critical_disease_stays_critical():
    critical_diseases = [d for d, level in DISEASE_SEVERITY_MAP.items() if level == SEVERITY_CRITICAL]
    assert len(critical_diseases) > 0   # guard against an empty map silently passing this test
    for disease in critical_diseases:
        result = classify_severity(disease)
        assert result.level == SEVERITY_CRITICAL


def test_every_healthy_class_is_mild():
    healthy_diseases = [d for d in DISEASE_SEVERITY_MAP if "healthy" in d.lower()]
    assert len(healthy_diseases) > 0
    for disease in healthy_diseases:
        result = classify_severity(disease)
        assert result.level == SEVERITY_MILD


def test_unrecognized_disease_name_defaults_to_moderate_not_critical_or_mild():
    # A class the map doesn't know about must never silently become CRITICAL
    # (false alarm) or MILD (dangerously understated) -- MODERATE is the
    # deliberate, documented default (see severity_classifier.py).
    result = classify_severity("Some_Future_Disease___Not_Yet_Mapped")
    assert result.level == SEVERITY_MODERATE


def test_result_has_all_display_fields_populated():
    result = classify_severity("Tomato___Late_blight")
    assert result.message
    assert result.colour.startswith("#")
    assert result.action


def test_critical_and_mild_have_visibly_different_colours():
    # A cheap guard against a copy-paste bug making two severities look identical in the UI.
    critical = classify_severity("Tomato___Late_blight")
    mild     = classify_severity("Tomato___healthy")
    assert critical.colour != mild.colour

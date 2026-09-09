# ================================================================
# backend\tests\test_disease_relevance.py
# Tests for the off-target retrieval filter -- see
# backend/disease_relevance.py for why it exists.
# Run: pytest backend/tests/test_disease_relevance.py -v
# ================================================================
from backend.disease_relevance import (
    disease_aliases, sibling_aliases, classify_passage, filter_passages,
    ON_TARGET, OFF_TARGET, NEUTRAL,
)
from backend.config import DISEASE_SEVERITY_MAP

ALL_CLASSES = list(DISEASE_SEVERITY_MAP.keys())


# ── alias extraction ────────────────────────────────────────────

def test_simple_disease_name():
    assert disease_aliases("Tomato___Early_blight") == ["early blight"]


def test_healthy_class_has_no_disease_aliases():
    assert disease_aliases("Tomato___healthy") == []
    assert disease_aliases("Apple___healthy") == []


def test_parenthetical_names_become_separate_aliases():
    aliases = disease_aliases("Orange___Haunglongbing_(Citrus_greening)")
    assert "citrus greening" in aliases
    assert "haunglongbing" in aliases


def test_multiword_compound_name():
    aliases = disease_aliases("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")
    assert any("cercospora leaf spot" in a for a in aliases)


# ── sibling derivation ──────────────────────────────────────────

def test_siblings_are_same_crop_other_diseases():
    sibs = sibling_aliases("Tomato___Early_blight", ALL_CLASSES)
    assert "late blight" in sibs          # the disease that caused the real bug
    assert "early blight" not in sibs     # never its own sibling


def test_siblings_exclude_other_crops():
    sibs = sibling_aliases("Tomato___Early_blight", ALL_CLASSES)
    # Potato also has Early/Late blight, but it's a different crop -- a
    # potato passage isn't what makes tomato advice wrong here.
    assert "black rot" not in sibs        # grape disease
    assert "apple scab" not in sibs       # apple disease


# ── passage classification ──────────────────────────────────────

def test_passage_naming_target_is_on_target():
    target = disease_aliases("Tomato___Early_blight")
    sibs = sibling_aliases("Tomato___Early_blight", ALL_CLASSES)
    text = "Mancozeb 40% + Azoxystrobin 7% OS Tomato Early Blight 600g+105g 500 L"
    assert classify_passage(text, target, sibs) == ON_TARGET


def test_passage_naming_only_a_sibling_is_off_target():
    # This is verbatim the passage that the reranker put at rank #1 for an
    # early-blight query, and which produced late-blight treatment advice.
    target = disease_aliases("Tomato___Early_blight")
    sibs = sibling_aliases("Tomato___Early_blight", ALL_CLASSES)
    text = ("Application of research: The fungicide Cymoxanil 8% + Mancozeb 64% WP @ "
            "3.0 g/litre of water will be very effective for management of late blight "
            "disease of tomato.")
    assert classify_passage(text, target, sibs) == OFF_TARGET


def test_passage_naming_both_counts_as_on_target():
    # A combined dosage row genuinely covers the target disease and must
    # not be discarded just because it also lists a sibling.
    target = disease_aliases("Tomato___Early_blight")
    sibs = sibling_aliases("Tomato___Early_blight", ALL_CLASSES)
    text = "Mancozeb35%SC Tomato Early blight& Late blight 0.175% or175 gm/100 Lt. water"
    assert classify_passage(text, target, sibs) == ON_TARGET


def test_passage_naming_neither_is_neutral():
    target = disease_aliases("Tomato___Early_blight")
    sibs = sibling_aliases("Tomato___Early_blight", ALL_CLASSES)
    text = "Fig-4 Influence of fungicides on yield increase in tomato"
    assert classify_passage(text, target, sibs) == NEUTRAL


def test_matching_tolerates_pdf_line_breaks():
    # PDF extraction splits phrases across newlines; the match must survive it.
    target = disease_aliases("Tomato___Early_blight")
    sibs = sibling_aliases("Tomato___Early_blight", ALL_CLASSES)
    assert classify_passage("Tomato  Early\n  Blight & spray", target, sibs) == ON_TARGET


def test_blight_alone_does_not_match_either_disease():
    # Guards the core discrimination: the shared word must not decide it.
    target = disease_aliases("Tomato___Early_blight")
    sibs = sibling_aliases("Tomato___Early_blight", ALL_CLASSES)
    assert classify_passage("general blight management in tomato", target, sibs) == NEUTRAL


# ── end-to-end filtering ────────────────────────────────────────

def test_reproduces_and_fixes_the_real_early_blight_case():
    """The actual 5 passages retrieved for Tomato Early blight, in rank order."""
    passages = [
        "Application of research: The fungicide Cymoxanil 8% + Mancozeb 64% WP @ 3.0 g/litre "
        "of water will be very effective for management of late blight disease of tomato.",
        "Mancozeb 40% + Azoxystrobin 7% OS Tomato Early Blight & light blight 600g+105g 1500 g 500 L 5",
        "Mancozeb35%SC Tomato Early blight& Late blight 0.175% or175 gm/100 Lt. water",
        "Fig-4 Influence of fungicides on yield increase in tomato 61.25% WP @ 2.0 g/litre",
        "In the absence of resistant cultivars, the management of tomato late blight disease "
        "has relied principally on the application of chemical fungicides.",
    ]
    report = filter_passages(passages, "Tomato___Early_blight", ALL_CLASSES)

    # The two purely-late-blight passages are dropped...
    assert 0 in report.dropped
    assert 4 in report.dropped
    # ...the two that actually name early blight are kept and promoted first...
    assert report.kept[0] == 1
    assert report.kept[1] == 2
    # ...and the generic one is kept but ranked after them.
    assert report.kept[-1] == 3


def test_healthy_class_is_passthrough():
    passages = ["anything at all", "tomato late blight advice"]
    report = filter_passages(passages, "Tomato___healthy", ALL_CLASSES)
    assert report.kept == [0, 1]
    assert report.dropped == []


def test_filter_never_drops_everything_when_a_target_match_exists():
    passages = ["tomato late blight only", "tomato early blight dosage 2g/litre"]
    report = filter_passages(passages, "Tomato___Early_blight", ALL_CLASSES)
    assert report.kept == [1]
    assert report.dropped == [0]


def test_every_real_class_produces_usable_aliases_or_is_healthy():
    """Regression guard across the model's full class list."""
    for cls in ALL_CLASSES:
        aliases = disease_aliases(cls)
        if "healthy" in cls.lower():
            assert aliases == []
        else:
            assert aliases, f"{cls} produced no aliases"
            assert all(a.strip() for a in aliases)

# ================================================================
# backend\tests\test_treatment_facts.py
# Phase 4 (Treatment Safety) — claim verification tests.
# Run: pytest backend/tests/test_treatment_facts.py -v
# ================================================================
from backend.treatment_facts import verify_claims


CONTEXT = (
    "Mancozeb35%SC \nTomato Early blight& \nLate blight \n0.175% \nor175 \ngm/100 \n"
    "Lt. water \napplied at 10-day intervals. Copper Oxychloride 3g/litre is also "
    "effective for late blight management."
)


def test_grounded_pesticide_and_dosage_pass():
    llm_output = "Apply Mancozeb 35% SC at 175g per 100L of water."
    result = verify_claims(llm_output, CONTEXT)
    assert result.is_supported
    assert result.unsupported_pesticides == []
    assert result.unsupported_dosages == []


def test_reformatted_but_same_number_still_passes():
    # Different spacing/units around the SAME number must not be flagged --
    # only the underlying figure is safety-critical.
    llm_output = "Use Mancozeb at a rate of 175 g in 100 litres of water."
    result = verify_claims(llm_output, CONTEXT)
    assert result.is_supported


def test_invented_pesticide_not_in_context_is_flagged():
    llm_output = "Apply Carbendazim 50% WP at 175g per 100L of water."
    result = verify_claims(llm_output, CONTEXT)
    assert not result.is_supported
    assert "Carbendazim" in result.unsupported_pesticides


def test_invented_dosage_number_is_flagged():
    # Same pesticide, but a dosage number that never appears in the context
    # -- exactly the dangerous "confident wrong number" failure mode.
    llm_output = "Apply Mancozeb 35% SC at 500g per 100L of water."
    result = verify_claims(llm_output, CONTEXT)
    assert not result.is_supported
    assert "500" in result.unsupported_dosages


def test_qualitative_response_with_no_claims_trivially_passes():
    llm_output = "I do not have specific treatment information for this disease."
    result = verify_claims(llm_output, CONTEXT)
    assert result.is_supported
    assert result.unsupported_pesticides == []
    assert result.unsupported_dosages == []


def test_multiple_pesticides_all_grounded():
    llm_output = "Options include Mancozeb 35% SC (175g/100L) or Copper Oxychloride at 3g/litre."
    result = verify_claims(llm_output, CONTEXT)
    assert result.is_supported


def test_one_grounded_one_invented_pesticide_flags_only_the_invented_one():
    llm_output = "Use Mancozeb 35% SC, or alternatively Thiram 75% WP at 175g/100L."
    result = verify_claims(llm_output, CONTEXT)
    assert not result.is_supported
    assert result.unsupported_pesticides == ["Thiram"]


def test_singular_and_plural_lb_unit_are_both_recognized_the_same_way():
    # Phase 7 evaluation found this exact case as a false positive: a real,
    # correct dosage ("4 lb"/"4 lbs") was flagged as unsupported purely
    # because the LLM happened to write the singular "lb" one run and the
    # plural "lbs" another, and only "lbs" was recognized by the regex --
    # meaning identical, correct output passed or failed non-deterministically
    # depending on wording alone, not on whether the number was grounded.
    imperial_context = "Fungicide rates: Maneb, 1.5 lbs per 100 gal. BCS, 4 lbs per 100 gal."
    singular = "Apply Maneb at 1.5 lb per 100 gal, or BCS at 4 lb per 100 gal."
    plural   = "Apply Maneb at 1.5 lbs per 100 gal, or BCS at 4 lbs per 100 gal."

    assert verify_claims(singular, imperial_context).is_supported
    assert verify_claims(plural, imperial_context).is_supported

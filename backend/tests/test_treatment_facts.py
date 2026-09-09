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


def test_table_with_unit_in_column_header_is_supported():
    """
    The real Tomato bacterial spot failure: the source is a table whose unit
    sits in the column header above bare values, so a correct answer was
    being rejected as unsupported and the farmer got a refusal instead.
    """
    context = (
        "Table 2. Control of bacterial spot in tomato plantbeds with certain fungicides "
        "alone and in combination with BCS.\nFungicide and Bacterial spot ratings2\n"
        "lbs/100 gals\nManeb, 1.5\nMancozeb, 1.5\nAnilazene, 1.5\nBCS, 4\nManeb, 1.5 + BCS, 4"
    )
    llm_output = (
        "For bacterial spot on tomato: Maneb 1.5 lb per 100 gal, "
        "Mancozeb 1.5 lb per 100 gal, or BCS 4 lb per 100 gal."
    )
    result = verify_claims(llm_output, context)
    assert result.is_supported, f"unexpectedly unsupported: {result.unsupported_dosages}"


def test_number_only_in_a_table_cell_still_counts_as_present():
    result = verify_claims("Apply at 2.5 g/litre.", "Product A, 2.5\nProduct B, 3.0")
    assert result.is_supported


def test_invented_number_absent_from_the_table_is_still_flagged():
    # The relaxation must not stop catching genuinely fabricated figures.
    result = verify_claims("Apply at 9.9 g/litre.", "Product A, 2.5\nProduct B, 3.0")
    assert not result.is_supported
    assert "9.9" in result.unsupported_dosages


def test_equivalent_numeric_forms_are_not_treated_as_fabricated():
    # "3" vs "3.0" is the same dose written differently, not a hallucination.
    assert verify_claims("Use 3 g/litre.", "rate of 3.0 g/litre").is_supported
    assert verify_claims("Use 3.0 g/litre.", "rate of 3 g/litre").is_supported


def test_gal_is_not_misread_as_a_gram_dose():
    # "100 gal" previously matched the bare 'g' of 'gal' and was extracted as
    # a 100-gram dose -- a phantom claim invented by the regex itself.
    from backend.treatment_facts import _dosage_numbers
    assert _dosage_numbers("apply in 100 gal of water") == []
    assert _dosage_numbers("apply 100 g of product") == ["100"]


def test_full_unit_is_matched_not_just_a_prefix():
    from backend.treatment_facts import _dosage_numbers
    assert _dosage_numbers("3.0 g/litre of water") == ["3.0"]
    assert _dosage_numbers("2.5 kg/ha") == ["2.5"]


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

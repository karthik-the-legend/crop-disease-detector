# ================================================================
# backend\tests\test_source_metadata.py
# Phase 3 (RAG Safety) — source authority classification tests.
# Run: pytest backend/tests/test_source_metadata.py -v
# ================================================================
from backend.source_metadata import classify_source, TIER_ICAR_GOVT, TIER_FAO_INTL, TIER_OTHER


def test_icar_prefixed_filename_is_tier_1():
    meta = classify_source("01_icar_tomato_diseases.pdf")
    assert meta.organization == "ICAR"
    assert meta.source_tier == TIER_ICAR_GOVT
    assert meta.category == "tomato diseases"


def test_fao_prefixed_filename_is_tier_2():
    meta = classify_source("03_fao_pesticide_guide.pdf")
    assert meta.organization == "FAO"
    assert meta.source_tier == TIER_FAO_INTL
    assert meta.category == "pesticide guide"


def test_unrecognized_organization_is_tier_other_not_guessed():
    meta = classify_source("08_organic_pest_management.pdf")
    assert meta.organization is None   # must not invent an organization
    assert meta.source_tier == TIER_OTHER
    assert "organic" in meta.category


def test_all_real_repo_filenames_classify_without_error():
    # The actual 10 files in data/agri_pdfs/ as of Phase 3 -- a light
    # regression guard against the parser crashing on a real filename.
    real_filenames = [
        "01_icar_tomato_diseases.pdf",
        "02_icar_potato_diseases.pdf",
        "03_fao_pesticide_guide.pdf",
        "04_fao_plant_disease_management.pdf",
        "05_icar_fruit_diseases.pdf",
        "06_icar_cereal_diseases.pdf",
        "07_icar_vegetable_diseases.pdf",
        "08_organic_pest_management.pdf",
        "09_chemical_pesticide_guide.pdf",
        "10_disease_resistant_varieties.pdf",
    ]
    for name in real_filenames:
        meta = classify_source(name)
        assert meta.filename == name
        assert meta.source_tier in (TIER_ICAR_GOVT, TIER_FAO_INTL, TIER_OTHER)
        assert meta.publication_date is None   # never fabricated


def test_never_fabricates_publication_date():
    meta = classify_source("01_icar_tomato_diseases.pdf")
    assert meta.publication_date is None


def test_empty_or_unusual_filename_falls_back_gracefully():
    meta = classify_source(".pdf")
    assert meta.organization is None
    assert meta.source_tier == TIER_OTHER

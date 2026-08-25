# ================================================================
# backend\tests\test_farm_history.py
# Phase 6 (Advanced Agriculture) — Section 57 farm-history extension
# point. This is schema-only (see farm_history.py's module docstring
# for why no storage is wired up) -- these tests just guard the schema
# and the consent-notice wording, not a working feature.
# Run: pytest backend/tests/test_farm_history.py -v
# ================================================================
from backend.farm_history import FarmHistoryRecord, consent_required_notice


def test_record_does_not_require_any_personally_identifying_field():
    record = FarmHistoryRecord(farmer_ref="anon-1234", crop="Tomato")
    assert record.diagnoses == []
    assert record.severities == []


def test_record_has_no_name_phone_or_gps_fields():
    # A schema guard: these fields must never exist on this dataclass,
    # per Section 59 (privacy) -- catches a future accidental addition.
    field_names = FarmHistoryRecord.__dataclass_fields__.keys()
    for forbidden in ("name", "phone", "phone_number", "gps", "latitude", "longitude", "address"):
        assert forbidden not in field_names


def test_consent_notice_mentions_deletion_and_what_is_stored():
    notice = consent_required_notice()
    assert "delete" in notice.lower()
    assert "name" in notice.lower()   # explicitly says it won't store your name

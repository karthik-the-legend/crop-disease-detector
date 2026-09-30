# ================================================================
# backend\tests\test_retrieval_cache.py
# Guards the precomputed per-disease retrieval (backend/retrieval_cache.py).
#
# The lightweight (512MB) server can't run live retrieval at all, so a
# missing or stale cache would silently turn every diagnosis into an
# "insufficient evidence" referral there. These tests fail first instead.
# If the fingerprint test fails, rebuild the cache:
#     python -m backend.retrieval_cache
# Run: pytest backend/tests/test_retrieval_cache.py -v
# ================================================================
import json

from backend import retrieval_cache
from backend.config import RETRIEVAL_CACHE_PATH
from backend.treatment_pipeline import TreatmentPipeline, _class_names, retrieval_query


def _data():
    return json.loads(RETRIEVAL_CACHE_PATH.read_text(encoding="utf-8"))


def test_cache_is_fresh():
    assert _data()["fingerprint"] == retrieval_cache.fingerprint(), (
        "vectorstore/retrieval_cache.json is stale -- the index, retrieval settings or "
        "retrieval code changed. Rebuild: python -m backend.retrieval_cache"
    )


def test_every_diagnosable_disease_is_covered_with_its_current_query():
    entries  = _data()["entries"]
    diseases = [c for c in _class_names() if "healthy" not in c.lower()]
    assert sorted(entries) == sorted(diseases)
    for disease in diseases:
        assert entries[disease]["query"] == retrieval_query(disease)


def test_lookup_needs_the_exact_query():
    disease = "Tomato___Early_blight"
    hit = retrieval_cache.lookup(retrieval_query(disease), disease)
    assert hit is not None
    context, sources, score = hit
    assert context and sources and 0.0 <= score <= 1.0
    assert retrieval_cache.lookup(retrieval_query(disease) + " extra", disease) is None
    assert retrieval_cache.lookup(retrieval_query(disease), None) is None


def test_retrieve_serves_the_cache_without_loading_any_model():
    pipe = TreatmentPipeline.__new__(TreatmentPipeline)   # skip __init__'s Groq client
    pipe._vectorstore = None

    def _no_live_retrieval():
        raise AssertionError("live retrieval ran despite a fresh cache entry")
    pipe._get_vectorstore = _no_live_retrieval

    disease = "Potato___Late_blight"
    context, sources, score = pipe._retrieve(retrieval_query(disease), disease_name=disease)
    assert (context, sources, score) == retrieval_cache.lookup(retrieval_query(disease), disease)

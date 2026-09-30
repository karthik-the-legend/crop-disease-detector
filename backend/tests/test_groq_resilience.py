# ================================================================
# backend\tests\test_groq_resilience.py
# Groq rate-limit / outage handling (Section 60).
#
# Found by running the Phase 7 safety evaluation: 38 sequential calls
# exhausted Groq's free-tier tokens-per-minute cap and the resulting 429
# propagated out as an HTTP 500. A farmer hitting a busy minute would
# have seen a crash instead of a usable message.
#
# These tests drive the retry/backoff logic directly with a fake client
# so they need no network and no API quota.
# Run: pytest backend/tests/test_groq_resilience.py -v
# ================================================================
import pytest

import backend.treatment_pipeline as tp
from backend.treatment_pipeline import TreatmentPipeline, _retry_after_seconds, LLM_UNAVAILABLE_MESSAGE


class _FakeRateLimitError(tp.RateLimitError):
    """Constructs a RateLimitError without needing a real httpx response."""
    def __init__(self, message):
        Exception.__init__(self, message)
        self.message = message

    def __str__(self):
        return self.message


def _pipeline_without_init() -> TreatmentPipeline:
    """A TreatmentPipeline shell -- __init__ loads FAISS/embeddings we don't need here."""
    return TreatmentPipeline.__new__(TreatmentPipeline)


# ── parsing Groq's own stated wait ──────────────────────────────

def test_parses_the_wait_groq_states():
    err = _FakeRateLimitError(
        "Error code: 429 - rate_limit_exceeded ... Please try again in 8.6475s. Upgrade..."
    )
    wait = _retry_after_seconds(err)
    assert wait is not None
    assert 8.6 < wait < 10.0        # stated value plus a small margin


def test_returns_none_when_no_wait_is_stated():
    assert _retry_after_seconds(_FakeRateLimitError("some other failure")) is None


def test_caps_an_absurd_stated_wait():
    # A malformed or hostile value must not stall a request for minutes.
    assert _retry_after_seconds(_FakeRateLimitError("try again in 99999s")) == 30.0


# ── retry behaviour ─────────────────────────────────────────────

def test_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(tp.time, "sleep", lambda s: None)   # no real waiting
    pipe = _pipeline_without_init()

    calls = {"n": 0}

    class _Completions:
        def create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                raise _FakeRateLimitError("429 ... Please try again in 0.01s")
            class _Msg:  content = "recovered answer"
            class _Choice: message = _Msg()
            class _Resp:  choices = [_Choice()]
            return _Resp()

    pipe._groq = type("G", (), {"chat": type("C", (), {"completions": _Completions()})()})()

    assert pipe._call_groq("sys", "user") == "recovered answer"
    assert calls["n"] == 3          # failed twice, succeeded on the third


def test_gives_up_after_max_retries_and_raises(monkeypatch):
    monkeypatch.setattr(tp.time, "sleep", lambda s: None)
    pipe = _pipeline_without_init()

    calls = {"n": 0}

    class _Completions:
        def create(self, **kwargs):
            calls["n"] += 1
            raise _FakeRateLimitError("429 ... Please try again in 0.01s")

    pipe._groq = type("G", (), {"chat": type("C", (), {"completions": _Completions()})()})()

    with pytest.raises(tp.RateLimitError):
        pipe._call_groq("sys", "user")
    assert calls["n"] == tp.GROQ_MAX_RETRIES + 1     # initial attempt + retries, then stops


# ── graceful degradation ────────────────────────────────────────

def test_translation_failure_falls_back_to_english_rather_than_losing_the_answer():
    pipe = _pipeline_without_init()

    def _boom(text, lang_code):
        raise RuntimeError("translation service down")
    pipe._translate = _boom

    result = pipe._finish("Apply Mancozeb 2g/litre.", [], 0.9, "supported", "Telugu")
    assert result["treatment"] == "Apply Mancozeb 2g/litre."   # English kept, not dropped
    assert result["status"] == "supported"


def test_llm_unavailable_message_tells_the_farmer_what_to_do():
    assert "try again" in LLM_UNAVAILABLE_MESSAGE.lower()
    assert "kvk" in LLM_UNAVAILABLE_MESSAGE.lower() or "agriculture officer" in LLM_UNAVAILABLE_MESSAGE.lower()


def test_from_english_falls_back_to_english_when_groq_fails(monkeypatch):
    """
    multimodal_pipeline translates via translate.from_english(), which had no
    fallback: a Groq failure there turned every Hindi/Telugu/Tamil/Kannada
    diagnosis into an HTTP 500 (seen live with a bad key on Render).
    """
    import backend.translate as translate

    def _boom(text, lang_code):
        raise RuntimeError("groq down")
    monkeypatch.setattr(translate, "_cached_translate", _boom)

    text = "Apply Mancozeb 2g/litre. Consult your local agriculture officer."
    assert translate.from_english(text, "hi") == text
    assert f"hi::{text}" not in translate._translation_cache   # a failure is never cached


def test_voice_diagnosis_survives_a_transcription_failure(monkeypatch):
    from fastapi.testclient import TestClient
    import backend.main as main
    from backend.models import DiagnosisResponse

    def _boom(audio_bytes, ext):
        raise RuntimeError("groq down")

    seen = {}
    class _Pipeline:
        def diagnose(self, image_bytes, lang_code="en"):
            seen["lang_code"] = lang_code
            return DiagnosisResponse(
                disease_name="Tomato___Late_blight", confidence=0.99, severity="critical",
                top3=[], is_healthy=False, treatment="t", sources=[], latency_ms=1, lang_code=lang_code,
            )

    monkeypatch.setattr(main, "transcribe_bytes", _boom)
    monkeypatch.setattr(main, "get_pipeline", lambda: _Pipeline())
    response = TestClient(main.app).post(
        "/diagnose-voice",
        files={"image": ("leaf.jpg", b"img", "image/jpeg"), "audio": ("note.wav", b"wav", "audio/wav")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["disease_name"] == "Tomato___Late_blight" and body["transcript"] == ""
    assert seen["lang_code"] == "en"

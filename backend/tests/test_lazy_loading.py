# ================================================================
# backend\tests\test_lazy_loading.py
# Guards the deploy fix in backend/main.py.
#
# uvicorn does not bind $PORT until FastAPI's lifespan startup returns.
# When that block downloaded a 271MB checkpoint and loaded four models,
# a cold host saw no port for minutes, declared the boot failed, and
# restarted the container -- a loop that never served a request. Models
# now load on first use instead.
#
# These tests use a stubbed pipeline, so they never load a real model.
# Run: pytest backend/tests/test_lazy_loading.py -v
# ================================================================
import threading

import backend.main as main


def _reset():
    main._pipeline = None


def test_no_models_are_loaded_before_the_first_request(monkeypatch):
    _reset()
    # Fail loudly if anything tries to load during import/startup.
    monkeypatch.setattr(main, "load_cnn_model", lambda: pytest_fail("CNN loaded too early"))
    assert main.models_loaded() is False


def test_health_never_triggers_a_load(monkeypatch):
    """
    A health probe that loaded models would block for minutes and get the
    container killed -- the exact failure this design avoids.
    """
    _reset()
    calls = {"n": 0}
    monkeypatch.setattr(main, "load_cnn_model", lambda: calls.__setitem__("n", calls["n"] + 1))
    monkeypatch.setattr(main, "MultimodalPipeline", lambda: object())

    assert main.models_loaded() is False
    assert calls["n"] == 0


def test_pipeline_is_built_once_and_reused(monkeypatch):
    _reset()
    built = {"n": 0}

    def _fake_pipeline():
        built["n"] += 1
        return object()

    monkeypatch.setattr(main, "load_cnn_model", lambda: None)
    monkeypatch.setattr(main, "MultimodalPipeline", _fake_pipeline)

    first = main.get_pipeline()
    second = main.get_pipeline()

    assert first is second
    assert built["n"] == 1
    assert main.models_loaded() is True
    _reset()


def test_concurrent_first_requests_do_not_load_two_copies(monkeypatch):
    """
    FastAPI runs sync endpoints in a thread pool, so two requests can hit an
    unloaded pipeline at once. Without the lock each would build its own,
    putting a second copy of every model in memory -- fatal on a small host.
    """
    _reset()
    built = {"n": 0}

    def _slow_pipeline():
        built["n"] += 1
        threading.Event().wait(0.05)   # widen the race window
        return object()

    monkeypatch.setattr(main, "load_cnn_model", lambda: None)
    monkeypatch.setattr(main, "MultimodalPipeline", _slow_pipeline)

    results = []
    threads = [threading.Thread(target=lambda: results.append(main.get_pipeline())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert built["n"] == 1, f"pipeline built {built['n']} times under concurrency"
    assert len(set(map(id, results))) == 1, "threads received different pipeline instances"
    _reset()


def pytest_fail(msg):
    raise AssertionError(msg)

# ================================================================
# backend\tests\test_lightweight_serving.py
# Guards LIGHTWEIGHT_SERVING (config.py): the 512MB server path.
#
# Importing torch + torchvision + transformers alone holds ~380MB, so one
# stray module-level `import torch` anywhere under backend.main is enough
# to get the free Render instance OOM-killed on its first request. The
# import check runs in a fresh interpreter because this test process has
# usually imported torch already.
#
# The parity tests compare the ONNX model against the torch checkpoint and
# only run where both exist (after `python -m backend.prefetch_models`
# with LIGHTWEIGHT_SERVING=1).
# Run: pytest backend/tests/test_lightweight_serving.py -v
# ================================================================
import io
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

import backend.predict as predict
import backend.gradcam as gradcam
from backend.config import BASE_DIR, MODEL_PATH, ONNX_MODEL_PATH

HEAVY_MODULES = ("torch", "torchvision", "transformers", "sentence_transformers", "whisper")


def _leaf_like_image(seed=0, size=(300, 260)):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    arr[..., 1] = np.maximum(arr[..., 1], 140)   # mostly green
    return Image.fromarray(arr)


def test_serving_imports_no_torch_stack():
    code = (
        "import sys, backend.main; "
        f"loaded = [m for m in {HEAVY_MODULES!r} if m in sys.modules]; "
        "print(loaded); sys.exit(1 if loaded else 0)"
    )
    env = {**os.environ, "LIGHTWEIGHT_SERVING": "1"}
    result = subprocess.run([sys.executable, "-c", code], cwd=BASE_DIR, env=env,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"lightweight server imported: {result.stdout.strip()} {result.stderr[-500:]}"


def test_numpy_preprocess_matches_torchvision_transform():
    """predict.preprocess() stands in for transforms.INFERENCE_TRANSFORM on both backends."""
    pytest.importorskip("torchvision")
    from backend.transforms import INFERENCE_TRANSFORM
    for seed in range(3):
        img = _leaf_like_image(seed, size=(300 + 40 * seed, 260))
        expected = INFERENCE_TRANSFORM(img).unsqueeze(0).numpy()
        assert np.abs(predict.preprocess(img) - expected).max() < 1e-6


needs_both_models = pytest.mark.skipif(
    not (MODEL_PATH.exists() and ONNX_MODEL_PATH.exists()),
    reason="needs models/best_model.pth and models/best_model.onnx (python -m backend.prefetch_models)",
)


@needs_both_models
def test_onnx_logits_match_torch():
    torch_model, names = predict._load_torch()
    session, onnx_names = predict._load_onnx()
    assert onnx_names == names
    import torch
    for seed in range(3):
        batch = predict.preprocess(_leaf_like_image(seed))
        with torch.no_grad():
            expected = torch_model(torch.from_numpy(batch)).numpy()[0]
        got = session.run([predict.ONNX_LOGITS], {predict.ONNX_INPUT: batch})[0][0]
        assert np.abs(got - expected).max() < 1e-3
        assert got.argmax() == expected.argmax()


@needs_both_models
def test_onnx_cam_equals_torch_gradcam(monkeypatch):
    torch_model, names = predict._load_torch()
    session, _ = predict._load_onnx()
    for seed in range(3):
        img = _leaf_like_image(seed)
        monkeypatch.setattr(gradcam, "load_model", lambda: (torch_model, names))
        grad_cam, idx_t = gradcam._cam_torch(img)
        monkeypatch.setattr(gradcam, "load_model", lambda: (session, names))
        cam, idx_o = gradcam._cam_onnx(img)
        assert idx_t == idx_o
        assert np.abs(cam - grad_cam).max() < 1e-4


def test_groq_transcription_maps_language_names(monkeypatch, tmp_path):
    import groq
    import backend.voice_handler as voice

    class _FakeTranscriptions:
        def create(self, file, model, response_format):
            assert model and response_format == "verbose_json" and file[1] == b"audio-bytes"
            return type("R", (), {"text": " meri tamatar ki pattiyan ", "language": "Hindi"})()

    class _FakeGroq:
        def __init__(self, api_key):
            self.audio = type("A", (), {"transcriptions": _FakeTranscriptions()})()

    monkeypatch.setattr(groq, "Groq", _FakeGroq)
    monkeypatch.setattr(voice, "LIGHTWEIGHT_SERVING", True)
    path = tmp_path / "note.wav"
    path.write_bytes(b"audio-bytes")

    assert voice.transcribe(str(path)) == {"text": "meri tamatar ki pattiyan", "language": "hindi", "lang_code": "hi"}

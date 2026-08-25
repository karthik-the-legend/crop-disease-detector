# ================================================================
# backend\tests\test_gradcam.py
# Phase 5 (Multimodal UX) — Grad-CAM explainability tests.
# Run: pytest backend/tests/test_gradcam.py -v
# NOTE: these load the real trained CNN checkpoint (same one predict.py
# uses) and run an actual forward+backward pass -- not mocked. Requires
# models/best_model.pth to be present, same as every other CNN test in
# this repo already does.
# ================================================================
import glob
import io

import pytest
from PIL import Image

from backend.gradcam import generate_gradcam
from backend.predict import load_model


def _sample_image_bytes() -> bytes:
    paths = glob.glob("data/processed/test/**/*.JPG", recursive=True) + \
            glob.glob("data/processed/test/**/*.jpg", recursive=True)
    if not paths:
        pytest.skip("no sample test images found under data/processed/test/")
    with open(paths[0], "rb") as f:
        return f.read()


def test_gradcam_returns_valid_png_matching_input_size():
    image_bytes = _sample_image_bytes()
    original_size = Image.open(io.BytesIO(image_bytes)).convert("RGB").size

    overlay_bytes, class_idx = generate_gradcam(image_bytes)

    overlay = Image.open(io.BytesIO(overlay_bytes))
    assert overlay.format == "PNG"
    assert overlay.size == original_size

    _, class_names = load_model()
    assert 0 <= class_idx < len(class_names)


def test_gradcam_explains_a_specific_requested_class_not_only_top1():
    image_bytes = _sample_image_bytes()

    # Explicitly request class index 0 and confirm it's honoured rather
    # than silently substituted with the model's own top-1 prediction.
    _, returned_idx = generate_gradcam(image_bytes, target_class_idx=0)
    assert returned_idx == 0


def test_gradcam_does_not_mutate_model_gradient_state_for_next_call():
    # Two consecutive calls must both succeed cleanly -- a leaked
    # .grad/.requires_grad state from the first call must not break the
    # second (this pipeline calls generate_gradcam per-request).
    image_bytes = _sample_image_bytes()
    generate_gradcam(image_bytes)
    overlay_bytes, _ = generate_gradcam(image_bytes)
    assert len(overlay_bytes) > 0

# ================================================================
# backend\tests\test_image_quality.py
# Real pytest tests for Phase 2 (Vision Safety) image quality gate.
# Run: pytest backend/tests/test_image_quality.py -v
# ================================================================
import numpy as np
import pytest
from PIL import Image

from backend.image_quality import check_image_quality, quality_failure_message


def _solid_image(size=(300, 300), color=(30, 140, 40)) -> Image.Image:
    """A flat-colour image — sharp edges don't exist, so this is
    deliberately used as a 'too blurry' stand-in (no texture at all)."""
    return Image.new("RGB", size, color)


def _noisy_leaf_image(size=(300, 300), seed=0) -> Image.Image:
    """Green-dominant image with random per-pixel noise, so it has strong
    high-frequency edges (passes blur) and a green hue (passes leaf heuristic)."""
    rng = np.random.default_rng(seed)
    base = np.zeros((*size, 3), dtype=np.uint8)
    base[..., 0] = rng.integers(10, 60, size)     # low red
    base[..., 1] = rng.integers(110, 200, size)   # high green
    base[..., 2] = rng.integers(10, 60, size)      # low blue
    return Image.fromarray(base, mode="RGB")


def test_accepts_a_plausible_leaf_photo():
    result = check_image_quality(_noisy_leaf_image())
    assert result.is_acceptable
    assert result.reasons == []


def test_rejects_too_small_image():
    result = check_image_quality(_noisy_leaf_image(size=(32, 32)))
    assert not result.is_acceptable
    assert "resolution_too_low" in result.reasons


def test_rejects_too_dark_image():
    result = check_image_quality(_solid_image(color=(2, 2, 2)))
    assert not result.is_acceptable
    assert "too_dark" in result.reasons


def test_rejects_too_bright_image():
    result = check_image_quality(_solid_image(color=(250, 250, 250)))
    assert not result.is_acceptable
    assert "too_bright" in result.reasons


def test_rejects_flat_color_as_blurry():
    # A perfectly flat image has zero edge variance regardless of colour.
    result = check_image_quality(_solid_image(color=(30, 140, 40)))
    assert not result.is_acceptable
    assert "too_blurry" in result.reasons


def test_rejects_non_green_scene_as_no_plant():
    # Red-dominant noise (skin tone / brick / soil colour range) — sharp
    # (passes blur) but its hue sits well outside the green/yellow-green band.
    rng = np.random.default_rng(1)
    arr = np.zeros((300, 300, 3), dtype=np.uint8)
    arr[..., 0] = rng.integers(150, 220, (300, 300))  # high red
    arr[..., 1] = rng.integers(60, 110, (300, 300))   # low-mid green
    arr[..., 2] = rng.integers(60, 110, (300, 300))   # low-mid blue
    image = Image.fromarray(arr, mode="RGB")
    result = check_image_quality(image)
    assert "no_plant_detected" in result.reasons


def test_failure_message_is_non_empty_and_mentions_kvk_referral():
    result = check_image_quality(_solid_image(color=(2, 2, 2)))
    message = quality_failure_message(result)
    assert message
    assert "agriculture officer" in message.lower() or "kvk" in message.lower()


def test_acceptable_image_has_empty_failure_message():
    result = check_image_quality(_noisy_leaf_image())
    assert quality_failure_message(result) == ""

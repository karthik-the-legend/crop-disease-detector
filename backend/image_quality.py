# ================================================================
# backend\image_quality.py
# Phase 2 (Vision Safety) — reject unusable photos before diagnosis
#
# This module answers ONE question: "is this photo even worth running
# the CNN on?" It does NOT try to detect a leaf with a trained model —
# that would need a labeled dataset and a second model we don't have.
# Instead it uses cheap, dependency-free heuristics (numpy + PIL only)
# that catch the clear failure cases described in the upgrade spec:
# blur, extreme exposure, too-small images, and photos with no
# plant-like colour in them at all (people, walls, documents, sky).
#
# These thresholds are NOT empirically validated against real farmer
# photos (see Section 65 of the upgrade plan) — they are reasonable
# starting points. Treat GREEN_RATIO_MIN especially as a coarse filter,
# not a leaf detector: it will not catch "person holding a green shirt"
# and may reject a real leaf photo dominated by disease discolouration.
# ================================================================
from dataclasses import dataclass, field
from typing import List

import numpy as np
from PIL import Image

from backend.config import (
    MIN_IMAGE_WIDTH,
    MIN_IMAGE_HEIGHT,
    BLUR_VARIANCE_MIN,
    BRIGHTNESS_MIN,
    BRIGHTNESS_MAX,
    GREEN_RATIO_MIN,
)


@dataclass
class ImageQualityResult:
    is_acceptable : bool
    width         : int
    height        : int
    blur_variance : float   # higher = sharper; low = likely out of focus
    brightness    : float   # mean grayscale value, 0-255
    green_ratio   : float   # fraction of pixels in a plant-like green hue band
    reasons       : List[str] = field(default_factory=list)   # machine-readable failure codes


def _laplacian_variance(gray: np.ndarray) -> float:
    """
    Variance of the Laplacian (edge response) — a standard, dependency-free
    blur proxy: sharp images have strong, varied edges; blurry images don't.
    Implemented by hand (numpy only) so we don't need to add opencv just
    for this one operation.
    """
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    # 'valid' convolution via manual shifting — gray is small enough
    # (photos get downscaled below) that this is fast without scipy.
    padded = np.pad(gray, 1, mode="edge").astype(np.float32)
    lap = (
        kernel[0, 1] * padded[:-2, 1:-1] + kernel[1, 0] * padded[1:-1, :-2]
        + kernel[1, 1] * padded[1:-1, 1:-1]
        + kernel[1, 2] * padded[1:-1, 2:] + kernel[2, 1] * padded[2:, 1:-1]
    )
    return float(lap.var())


def _green_ratio(rgb: np.ndarray) -> float:
    """
    Fraction of pixels whose hue falls in a broad plant-green band.
    Computed via a cheap approximate HSV hue (no colorsys per-pixel loop).
    """
    r, g, b = rgb[..., 0].astype(np.int16), rgb[..., 1].astype(np.int16), rgb[..., 2].astype(np.int16)
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = (maxc - minc).astype(np.float32)
    delta[delta == 0] = 1e-6  # avoid div-by-zero for greyscale pixels (they simply won't match "green")

    hue = np.zeros_like(delta)
    is_max_g = (maxc == g)
    is_max_r = (maxc == r) & ~is_max_g
    is_max_b = (maxc == b) & ~is_max_g & ~is_max_r

    hue[is_max_r] = (60 * ((g[is_max_r] - b[is_max_r]) / delta[is_max_r]) + 360) % 360
    hue[is_max_g] = (60 * ((b[is_max_g] - r[is_max_g]) / delta[is_max_g]) + 120) % 360
    hue[is_max_b] = (60 * ((r[is_max_b] - g[is_max_b]) / delta[is_max_b]) + 240) % 360

    saturation = np.where(maxc == 0, 0, delta / np.maximum(maxc, 1))
    # broad green/yellow-green/blue-green band; require a little saturation
    # so grey/white/black pixels (backgrounds) never count as "green"
    is_green = (hue >= 60) & (hue <= 170) & (saturation > 0.15)
    return float(is_green.mean())


def check_image_quality(image: Image.Image) -> ImageQualityResult:
    """
    Run all quality checks on a PIL image and return a single verdict.
    Caller should skip CNN inference (or at least not present it as a
    confident diagnosis) when is_acceptable is False.
    """
    width, height = image.size
    reasons: List[str] = []

    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
        reasons.append("resolution_too_low")

    # Downscale a copy for the pixel-level checks — keeps blur/green-ratio
    # math fast and roughly scale-invariant; doesn't affect CNN inference,
    # which uses the original image separately via its own transform.
    small = image.convert("RGB").resize((256, 256))
    rgb = np.asarray(small)
    gray = np.asarray(small.convert("L"), dtype=np.float32)

    brightness = float(gray.mean())
    if brightness < BRIGHTNESS_MIN:
        reasons.append("too_dark")
    elif brightness > BRIGHTNESS_MAX:
        reasons.append("too_bright")

    blur_variance = _laplacian_variance(gray)
    if blur_variance < BLUR_VARIANCE_MIN:
        reasons.append("too_blurry")

    green_ratio = _green_ratio(rgb)
    if green_ratio < GREEN_RATIO_MIN:
        reasons.append("no_plant_detected")

    return ImageQualityResult(
        is_acceptable = len(reasons) == 0,
        width         = width,
        height        = height,
        blur_variance = round(blur_variance, 2),
        brightness    = round(brightness, 2),
        green_ratio   = round(green_ratio, 4),
        reasons       = reasons,
    )


# Localized (English-authored, run through the existing from_english()
# translator for other languages — see multimodal_pipeline.py) messages
# for each failure reason. Kept here so the wording lives next to the
# checks that produce it.
QUALITY_MESSAGES = {
    "resolution_too_low": "The image resolution is too low to analyse reliably.",
    "too_dark"          : "The photo is too dark to identify the crop condition reliably.",
    "too_bright"        : "The photo is overexposed (too bright/washed out) to identify the crop condition reliably.",
    "too_blurry"        : "The photo is too blurry to identify the crop condition reliably.",
    "no_plant_detected" : "This does not look like a photo of a plant leaf.",
}


def quality_failure_message(result: ImageQualityResult) -> str:
    """Build a single farmer-facing English message from one or more failure reasons."""
    if not result.reasons:
        return ""
    specific = " ".join(QUALITY_MESSAGES[r] for r in result.reasons if r in QUALITY_MESSAGES)
    return (
        f"{specific} Please: take the photo in good daylight, focus the camera on the "
        f"affected leaf, and make sure the leaf fills most of the frame. If the problem "
        f"continues, consult your local agriculture officer or KVK."
    )

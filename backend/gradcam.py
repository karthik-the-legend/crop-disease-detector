# ================================================================
# backend\gradcam.py
# Phase 5 (Multimodal UX) — visual explainability (Section 15/51)
#
# Grad-CAM (Selvaraju et al., 2017) highlights which regions of the input
# image most influenced the CNN's chosen class. It uses the gradient of
# the predicted class score with respect to the last convolutional layer's
# activations (layer4 in this ResNet-50) to weight each channel's spatial
# contribution.
#
# IMPORTANT — what this is NOT, per Section 15 of the upgrade plan:
# a heatmap does not PROVE the diagnosis is correct. It shows what the
# model attended to, which can be the actual lesion, or can just as
# easily be a leaf edge, a shadow, or background texture the model
# happens to correlate with the class. Use it for transparency and
# debugging, not as evidence of correctness -- the UI must not present
# it that way (see frontend/streamlit_app.py's caption).
#
# Two backends, one result. After layer4 this network is only global
# average pooling and a linear layer (dropout is off at inference), so the
# gradient of class c's score w.r.t. layer4 channel k is the constant
# w[c,k] / (H*W) everywhere. Grad-CAM's channel weights are therefore
# w[c,k] / (H*W), and after the ReLU and max-normalisation below the map
# is exactly CAM (Zhou et al., 2016): relu(sum_k w[c,k] * A_k). The ONNX
# export computes that per class as its "cams" output, so the lightweight
# (torch-free) server can produce the same heatmap without autograd.
# ================================================================
import io
from typing import Tuple

import numpy as np
from PIL import Image

from backend.config import LIGHTWEIGHT_SERVING
from backend.predict import load_model, preprocess, ONNX_INPUT, ONNX_LOGITS, ONNX_CAMS


def _colorize(heatmap: np.ndarray) -> np.ndarray:
    """
    Map a [0,1] heatmap to an RGB "hot" colormap (black -> red -> yellow ->
    white) without needing matplotlib/opencv as a dependency.
    """
    r = np.clip(heatmap * 3.0, 0, 1)
    g = np.clip(heatmap * 3.0 - 1.0, 0, 1)
    b = np.clip(heatmap * 3.0 - 2.0, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _cam_torch(original: Image.Image, target_class_idx: int = None) -> Tuple[np.ndarray, int]:
    """Grad-CAM via autograd hooks on layer4. Returns (cam [H,W] in [0,1], class_idx)."""
    import torch
    import torch.nn.functional as F
    from backend.predict import DEVICE

    model, _ = load_model()

    activations = {}
    gradients   = {}

    def _forward_hook(_module, _input, output):
        activations["value"] = output

    def _backward_hook(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    target_layer = model.layer4
    fwd_handle = target_layer.register_forward_hook(_forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(_backward_hook)

    try:
        tensor = torch.from_numpy(preprocess(original)).to(DEVICE)
        tensor.requires_grad_(False)  # only layer4's activations need grad tracking, not the input pixels

        model.zero_grad(set_to_none=True)
        logits = model(tensor)

        if target_class_idx is None:
            target_class_idx = int(logits.argmax(dim=1).item())

        logits[0, target_class_idx].backward()

        acts = activations["value"][0]           # [C, H, W]
        grads = gradients["value"][0]            # [C, H, W]
        weights = grads.mean(dim=(1, 2))         # global-average-pool gradients per channel -> [C]

        cam = F.relu((weights[:, None, None] * acts).sum(dim=0))  # [H, W]
        cam = cam.detach().cpu().numpy()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)

    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, target_class_idx


def _cam_onnx(original: Image.Image, target_class_idx: int = None) -> Tuple[np.ndarray, int]:
    """CAM from the ONNX model's "cams" output -- equal to Grad-CAM here (see header)."""
    session, _ = load_model()
    logits, cams = session.run([ONNX_LOGITS, ONNX_CAMS], {ONNX_INPUT: preprocess(original)})

    if target_class_idx is None:
        target_class_idx = int(logits[0].argmax())

    cam = np.maximum(cams[0, target_class_idx], 0.0)
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, target_class_idx


def generate_gradcam(image_bytes: bytes, target_class_idx: int = None) -> Tuple[bytes, int]:
    """
    Compute a Grad-CAM overlay for one image.

    Args:
        image_bytes      : raw JPEG/PNG bytes
        target_class_idx : which class to explain; defaults to the model's
                            own top-1 prediction for this image if omitted

    Returns:
        (overlay_png_bytes, class_idx_explained)

    Raises whatever the underlying model/PIL calls raise -- callers (e.g.
    multimodal_pipeline.py) must catch and degrade gracefully, the same
    pattern already used for the Groq vision explanation, since this is a
    "nice to have" transparency aid, not a step the core diagnosis depends on.
    """
    original = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    compute  = _cam_onnx if LIGHTWEIGHT_SERVING else _cam_torch
    cam, target_class_idx = compute(original, target_class_idx)

    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(original.size, Image.BILINEAR)
    cam_resized = np.asarray(cam_img).astype(np.float32) / 255.0

    heatmap_rgb = (_colorize(cam_resized) * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(heatmap_rgb).convert("RGB")

    overlay = Image.blend(original, heatmap_img, alpha=0.45)

    buf = io.BytesIO()
    overlay.save(buf, format="PNG")
    return buf.getvalue(), target_class_idx

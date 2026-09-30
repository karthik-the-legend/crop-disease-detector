# ================================================================
# backend\predict.py
# Loads trained ResNet-50, predicts disease from any crop image
# Singleton pattern: model loaded once at startup, reused
#
# Two interchangeable backends behind the same load_model()/predict():
#   torch (default)          -- the training checkpoint, via PyTorch
#   ONNX Runtime             -- with LIGHTWEIGHT_SERVING=1 (see config.py);
#                               the same weights exported by prefetch_models.py
# Pre- and post-processing are shared numpy code, so both backends see
# identical inputs and report identically. torch is only imported when the
# torch backend is actually used -- the ONNX path must never load it.
# ================================================================
import io, json, glob, os
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

from backend.config import (
    MODEL_PATH, MODEL_DOWNLOAD_URL, CNN_CONFIDENCE_LOW,
    LIGHTWEIGHT_SERVING, ONNX_MODEL_PATH,
)

CONF_THRESHOLD = CNN_CONFIDENCE_LOW

# ONNX export contract (written by prefetch_models.export_onnx):
#   input  "input"  [N, 3, 224, 224] float32
#   output "logits" [N, num_classes]
#   output "cams"   [N, num_classes, 7, 7]   class activation maps (gradcam.py)
#   metadata "class_names" (JSON list), "val_acc"
ONNX_INPUT, ONNX_LOGITS, ONNX_CAMS = "input", "logits", "cams"

# ImageNet normalisation -- the same constants as transforms.INFERENCE_TRANSFORM
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Singleton ───────────────────────────────────────────────────
_MODEL       = None
_CLASS_NAMES = None


def _torch_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def __getattr__(name):
    # `from backend.predict import DEVICE` (gradcam.py, evaluation/) keeps
    # working without this module importing torch when it's imported.
    if name == "DEVICE":
        return _torch_device()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def preprocess(img: Image.Image) -> np.ndarray:
    """
    Resize(256x256) -> CenterCrop(224) -> ToTensor -> Normalize, as a
    [1, 3, 224, 224] float32 array.

    Numerically identical to transforms.INFERENCE_TRANSFORM (torchvision
    resizes a PIL image with PIL's own bilinear filter; a test pins the
    equality) but needs no torch, so the ONNX backend never loads it.
    """
    img = img.convert("RGB").resize((256, 256), Image.BILINEAR).crop((16, 16, 240, 240))
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)


def build_torch_model(num_classes: int):
    """The fine-tuned ResNet-50 architecture (weights not loaded)."""
    import torch
    from torchvision.models import resnet50
    model = resnet50()
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(2048, num_classes),
    )
    return model


def _ensure_model_downloaded():
    """
    The checkpoint is 271MB -- too large to commit to git, so it isn't in
    this repo. On a host with ephemeral disk (e.g. Render's free tier) it
    won't exist yet on first boot; fetch it once from MODEL_DOWNLOAD_URL
    (config.py) if missing. A no-op when the file is already present
    (e.g. local development), so this adds no cost there beyond one
    existence check.
    """
    if MODEL_PATH.exists():
        return
    import gdown
    print(f"[Predictor] {MODEL_PATH} not found -- downloading from {MODEL_DOWNLOAD_URL}...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(MODEL_DOWNLOAD_URL, str(MODEL_PATH), quiet=False)
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model download failed -- {MODEL_PATH} still does not exist.")
    print("[Predictor] Model downloaded successfully.")


def _load_torch():
    import torch
    _ensure_model_downloaded()
    print("[Predictor] Loading best_model.pth...")
    # mmap=True maps the file instead of reading all of it into RAM. The
    # training checkpoint also carries ~170MB of optimizer/scheduler state
    # the API never touches; mapped, only the weights are paged in.
    checkpoint  = torch.load(MODEL_PATH, map_location=_torch_device(), mmap=True)
    class_names = checkpoint["class_names"]
    model = build_torch_model(len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(_torch_device())
    model.eval()
    print(f"[Predictor] Loaded. Classes: {len(class_names)}, Val Acc: {checkpoint['val_acc']:.3f}")
    del checkpoint   # weights are copied into the model; drop the mapping
    return model, class_names


def _load_onnx():
    import onnxruntime as ort
    if not ONNX_MODEL_PATH.exists():
        raise RuntimeError(
            f"{ONNX_MODEL_PATH} is missing -- LIGHTWEIGHT_SERVING needs the ONNX export. "
            "Run: python -m backend.prefetch_models"
        )
    print("[Predictor] Loading best_model.onnx...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.getenv("OMP_NUM_THREADS", "0") or 0)   # 0 = ORT's default
    opts.inter_op_num_threads = 1
    # The arena keeps freed activation buffers for reuse; on a 512MB host the
    # memory matters more than the allocation speed.
    opts.enable_cpu_mem_arena = False
    # prefetch_models.py saves this file already optimized. Optimizing again
    # at load keeps a second copy of the weights: measured ~240MB resident
    # instead of ~95MB for this model.
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(ONNX_MODEL_PATH), opts, providers=["CPUExecutionProvider"])
    meta        = session.get_modelmeta().custom_metadata_map
    class_names = json.loads(meta["class_names"])
    print(f"[Predictor] Loaded ONNX model. Classes: {len(class_names)}, Val Acc: {float(meta['val_acc']):.3f}")
    return session, class_names


def load_model():
    """
    (model, class_names). `model` is a torch ResNet-50, or an ONNX Runtime
    session when LIGHTWEIGHT_SERVING is set.
    """
    global _MODEL, _CLASS_NAMES
    if _MODEL is None:
        _MODEL, _CLASS_NAMES = _load_onnx() if LIGHTWEIGHT_SERVING else _load_torch()
    return _MODEL, _CLASS_NAMES


def _logits(model, batch: np.ndarray) -> np.ndarray:
    """Raw class scores for a [1, 3, 224, 224] batch, as a 1-D float32 array."""
    if LIGHTWEIGHT_SERVING:
        return model.run([ONNX_LOGITS], {ONNX_INPUT: batch})[0][0]
    import torch
    with torch.no_grad():
        return model(torch.from_numpy(batch).to(_torch_device()))[0].float().cpu().numpy()


def predict(image_input: Union[str, Path, bytes], top_k: int = 5) -> dict:
    """
    Predict crop disease from image.
    Args:
        image_input: file path (str/Path) OR raw bytes (from API upload)
        top_k: how many top predictions to return (default 5 — see Section 14
               of the upgrade plan: internally compute top-5, UI may show top-3)
    Returns dict with disease, confidence, top3, top5, margin, entropy,
    is_healthy, low_confidence. `margin` and `entropy` are computed over the
    FULL class distribution (not just top_k) — they feed the OOD/unknown
    gate in ood_detection.py and must not be truncated by top_k.
    """
    model, class_names = load_model()

    if isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input)).convert("RGB")
    else:
        img = Image.open(image_input).convert("RGB")

    logits = _logits(model, preprocess(img)).astype(np.float32)
    exp    = np.exp(logits - logits.max())
    probs  = exp / exp.sum()

    order        = np.argsort(-probs, kind="stable")
    sorted_probs = probs[order]
    margin       = float(sorted_probs[0] - sorted_probs[1])
    # entropy over the FULL 38-class distribution, in nats (natural log),
    # matching config.OOD_ENTROPY_MAX's ln(38) reference point
    entropy      = float(-(probs * np.log(np.clip(probs, 1e-12, None))).sum())

    top5 = [
        {"disease": class_names[int(i)], "confidence": round(float(probs[i]), 4)}
        for i in order[:top_k]
    ]
    best = top5[0]

    return {
        "disease"       : best["disease"],
        "confidence"    : best["confidence"],
        "top3"          : top5[:3],
        "top5"          : top5,
        "margin"        : round(margin, 4),
        "entropy"       : round(entropy, 4),
        "is_healthy"    : "healthy" in best["disease"].lower(),
        "low_confidence": best["confidence"] < CONF_THRESHOLD,
    }

if __name__ == "__main__":
    test_images = glob.glob("data/processed/test/**/*.jpg", recursive=True)[:10]
    for img_path in test_images:
        result     = predict(img_path)
        true_label = Path(img_path).parent.name
        correct    = true_label == result["disease"]
        print(f"{'✓' if correct else '✗'} True: {true_label[:40]:<40} Pred: {result['disease'][:35]} ({result['confidence']:.2f})")

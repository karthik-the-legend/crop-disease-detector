# ================================================================
# backend\predict.py
# Loads trained ResNet-50, predicts disease from any crop image
# Singleton pattern: model loaded once at startup, reused
# ================================================================
import io, json, glob
from pathlib import Path
from typing import Union
import torch
import torch.nn.functional as F
from torchvision.models import resnet50
from PIL import Image
from backend.transforms import INFERENCE_TRANSFORM
from backend.config import MODEL_PATH, MODEL_DOWNLOAD_URL, CNN_CONFIDENCE_LOW

DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONF_THRESHOLD = CNN_CONFIDENCE_LOW

# ── Singleton ───────────────────────────────────────────────────
_MODEL       = None
_CLASS_NAMES = None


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


def load_model():
    global _MODEL, _CLASS_NAMES
    if _MODEL is None:
        _ensure_model_downloaded()
        print("[Predictor] Loading best_model.pth...")
        # mmap=True maps the file instead of reading all of it into RAM. The
        # training checkpoint also carries ~170MB of optimizer/scheduler state
        # the API never touches; reading it onto the heap was a large share of
        # Render's 512MB free-plan budget. Mapped, only the weights are paged in.
        checkpoint   = torch.load(MODEL_PATH, map_location=DEVICE, mmap=True)
        _CLASS_NAMES = checkpoint["class_names"]

        model = resnet50()
        model.fc = torch.nn.Sequential(
            torch.nn.Dropout(0.3),
            torch.nn.Linear(2048, len(_CLASS_NAMES))
        )
        model.load_state_dict(checkpoint["model_state"])
        model.to(DEVICE)
        model.eval()
        _MODEL = model
        print(f"[Predictor] Loaded. Classes: {len(_CLASS_NAMES)}, Val Acc: {checkpoint['val_acc']:.3f}")
        del checkpoint   # weights are copied into the model; drop the mapping
    return _MODEL, _CLASS_NAMES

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

    tensor = INFERENCE_TRANSFORM(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits              = model(tensor)
        probs               = F.softmax(logits, dim=1)[0]
        top_probs, top_idxs = torch.topk(probs, k=top_k)
        sorted_probs, _     = torch.sort(probs, descending=True)
        margin              = (sorted_probs[0] - sorted_probs[1]).item()
        # entropy over the FULL 38-class distribution, in nats (natural log),
        # matching config.OOD_ENTROPY_MAX's ln(38) reference point
        entropy             = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()

    top5 = [
        {"disease": class_names[i.item()], "confidence": round(p.item(), 4)}
        for p, i in zip(top_probs, top_idxs)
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
# ================================================================
# backend\prefetch_models.py
# Downloads every model the API loads, at BUILD time, so a cold
# start never waits on the network (render.yaml's buildCommand runs it).
# Run: python -m backend.prefetch_models
#
# Where things land:
#   CNN checkpoint -> MODEL_PATH (models/best_model.pth)
#   HF models      -> $HF_HOME, else $XDG_CACHE_HOME/huggingface
#   Whisper        -> $XDG_CACHE_HOME/whisper
# render.yaml points XDG_CACHE_HOME inside the project directory, the
# part of a Render build that is kept for runtime. Anything this misses
# still downloads on first use, exactly as before -- this only moves the
# wait from the first farmer request to the build.
#
# Memory: a build may run under the same 512MB cap as a free service, and
# `import torch` alone costs ~150MB. So each step runs in its own process,
# imports only what it needs, and downloads files rather than loading
# models wherever it can. Keep heavy imports out of module level -- the
# parent process that runs the steps must stay light.
# ================================================================
import os
import subprocess
import sys

# config.py refuses to import without GROQ_API_KEY. Nothing here calls Groq,
# and a build step may not be given runtime secrets, so don't require it.
os.environ.setdefault("GROQ_API_KEY", "unused-during-prefetch")

from backend.config import EMBEDDING_MODEL, MODEL_PATH, RERANKER_MODEL, WHISPER_MODEL_SIZE

# Checkpoint keys predict.load_model() actually reads. The rest (optimizer and
# scheduler state, ~170MB) only matters for resuming training.
_INFERENCE_KEYS = ("model_state", "class_names", "num_classes", "val_acc", "epoch")

# Everything sentence-transformers reads for these two models, and none of the
# ONNX/OpenVINO/TF/Flax copies their repos also carry. A file missing here is
# simply fetched on first use.
_HF_FILES = ["*.json", "*.txt", "*.safetensors", "1_Pooling/*"]


def prefetch_cnn():
    import torch
    from backend.predict import _ensure_model_downloaded

    _ensure_model_downloaded()
    # mmap: don't pull the optimizer state into RAM just to throw it away.
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", mmap=True)
    val_acc    = checkpoint["val_acc"]
    if set(checkpoint) - set(_INFERENCE_KEYS):
        before   = MODEL_PATH.stat().st_size
        tmp_path = MODEL_PATH.with_suffix(".tmp")
        torch.save({k: checkpoint[k] for k in _INFERENCE_KEYS if k in checkpoint}, tmp_path)
        del checkpoint   # unmap before replacing the file (Windows refuses to replace a mapped file)
        os.replace(tmp_path, MODEL_PATH)
        print(f"[Prefetch] Slimmed checkpoint {before >> 20}MB -> {MODEL_PATH.stat().st_size >> 20}MB")
    print(f"[Prefetch] CNN ready (val_acc {val_acc:.4f})")


def prefetch_hf_models():
    from huggingface_hub import snapshot_download
    for repo_id in (EMBEDDING_MODEL, RERANKER_MODEL):
        snapshot_download(repo_id, allow_patterns=_HF_FILES)
        print(f"[Prefetch] Downloaded {repo_id}")


def prefetch_whisper():
    # Download only -- loading it would add ~300MB. Same cache path
    # whisper.load_model() uses by default.
    import whisper
    root = os.path.join(os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")), "whisper")
    whisper._download(whisper._MODELS[WHISPER_MODEL_SIZE], root, False)
    print(f"[Prefetch] Whisper ready: {WHISPER_MODEL_SIZE}")


STEPS = {"cnn": prefetch_cnn, "hf": prefetch_hf_models, "whisper": prefetch_whisper}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        STEPS[sys.argv[1]]()
    else:
        for step in STEPS:
            subprocess.run([sys.executable, "-m", "backend.prefetch_models", step], check=True)
        print("[Prefetch] Done.")

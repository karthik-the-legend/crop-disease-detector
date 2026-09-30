# ================================================================
# backend\prefetch_models.py
# Downloads/prepares every model the API loads, at BUILD time, so a
# cold start never waits on the network (render.yaml's buildCommand
# runs it).
# Run: python -m backend.prefetch_models
#
# Steps depend on the serving mode (config.LIGHTWEIGHT_SERVING):
#   full        cnn -> hf -> whisper
#   lightweight cnn -> onnx_weights -> onnx_reference -> onnx_build -> onnx_finish
#               (no HF/Whisper models: retrieval is precomputed and voice
#               goes to Groq)
#
# Where things land:
#   CNN checkpoint -> MODEL_PATH (models/best_model.pth)
#   ONNX model     -> ONNX_MODEL_PATH (models/best_model.onnx)
#   HF models      -> $HF_HOME, else $XDG_CACHE_HOME/huggingface
#   Whisper        -> $XDG_CACHE_HOME/whisper
# render.yaml points XDG_CACHE_HOME inside the project directory, the
# part of a Render build that is kept for runtime.
#
# Memory: a build may run under the same 512MB cap as a free service, and
# `import torch` alone costs ~150MB (~235MB with torchvision). So each step
# runs in its own process and imports only what it needs; keep heavy
# imports out of module level -- the parent that runs the steps must stay
# light.
# ================================================================
import json
import os
import subprocess
import sys

# config.py refuses to import without GROQ_API_KEY. Nothing here calls Groq,
# and a build step may not be given runtime secrets, so don't require it.
os.environ.setdefault("GROQ_API_KEY", "unused-during-prefetch")

from backend.config import (
    EMBEDDING_MODEL, MODEL_PATH, RERANKER_MODEL, WHISPER_MODEL_SIZE,
    LIGHTWEIGHT_SERVING, ONNX_MODEL_PATH,
)

# Checkpoint keys predict.load_model() actually reads. The rest (optimizer and
# scheduler state, ~170MB) only matters for resuming training.
_INFERENCE_KEYS = ("model_state", "class_names", "num_classes", "val_acc", "epoch")

# Everything sentence-transformers reads for these two models, and none of the
# ONNX/OpenVINO/TF/Flax copies their repos also carry. A file missing here is
# simply fetched on first use.
_HF_FILES = ["*.json", "*.txt", "*.safetensors", "1_Pooling/*"]

# Hand-off files between the ONNX steps; removed by onnx_finish.
_WEIGHTS   = ONNX_MODEL_PATH.with_suffix(".weights.npz")
_REFERENCE = ONNX_MODEL_PATH.with_suffix(".reference.npz")
_RAW_ONNX  = ONNX_MODEL_PATH.with_suffix(".raw.onnx")
_RAW_DATA  = ONNX_MODEL_PATH.with_suffix(".raw.onnx.data")   # its weights (external data)

# torchvision's ResNet-50: (layer, bottleneck blocks, stride of its first block)
_RESNET50_LAYERS = (("layer1", 3, 1), ("layer2", 4, 2), ("layer3", 6, 2), ("layer4", 3, 2))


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


# ── ONNX (lightweight serving) ──────────────────────────────────────────────
# torch.onnx.export needs torch + torchvision + the traced graph + a
# serialized copy of the weights at once: it was OOM-killed under 512MB
# even without constant folding. So the graph is written directly with the
# onnx library from the checkpoint's weights, and a separate torchvision
# forward pass supplies reference outputs the result must reproduce before
# onnx_finish will install it. The graph also outputs per-class activation
# maps for gradcam.py: a 1x1 convolution of layer4's features with the
# classifier weights, i.e. CAM, which equals Grad-CAM for this architecture
# (see gradcam.py's header).

def onnx_weights():
    """torch side: dump the checkpoint's float tensors, plus metadata, to npz."""
    import numpy as np
    import torch

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", mmap=True)
    tensors = {k: v.numpy() for k, v in checkpoint["model_state"].items() if v.is_floating_point()}
    meta    = json.dumps({"class_names": checkpoint["class_names"], "val_acc": float(checkpoint["val_acc"])})
    np.savez(_WEIGHTS, meta=np.array(meta), **tensors)
    print(f"[Prefetch] Dumped {len(tensors)} weight tensors")


def onnx_reference():
    """torchvision side: logits + CAMs for a fixed input, for onnx_finish to check against."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from backend.predict import build_torch_model

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", mmap=True)
    # meta device + assign: no fresh ~95MB of randomly initialised weights,
    # the memory-mapped checkpoint tensors are used in place.
    with torch.device("meta"):
        model = build_torch_model(len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model_state"], assign=True)
    model.eval()

    feats = {}
    model.layer4.register_forward_hook(lambda _m, _i, out: feats.__setitem__("layer4", out))
    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(x))
        cams   = F.conv2d(feats["layer4"], model.fc[1].weight[:, :, None, None])
    np.savez(_REFERENCE, x=x, logits=logits.numpy(), cams=cams.numpy())
    print("[Prefetch] Computed torchvision reference outputs")


def onnx_build():
    """Torch-free: write torchvision's ResNet-50 (+ CAM output) as an ONNX graph."""
    import numpy as np
    from onnx import TensorProto, helper, save_model
    from backend.predict import ONNX_INPUT, ONNX_LOGITS, ONNX_CAMS

    weights = np.load(_WEIGHTS)   # lazy: each array is read when first used
    nodes, initializers, shapes = [], [], {}
    # Weights are streamed to a side file as ONNX "external data" instead of
    # living inside the model proto: holding them all in the proto and then
    # serializing it peaked at ~407MB; this way one tensor is in memory at a time.
    data_file = open(_RAW_DATA, "wb")

    def add_initializer(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        tensor = TensorProto(name=name, data_type=TensorProto.FLOAT, dims=arr.shape)
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (("location", _RAW_DATA.name), ("offset", str(data_file.tell())), ("length", str(arr.nbytes))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        data_file.write(arr.tobytes())
        initializers.append(tensor)
        shapes[name] = arr.shape

    def param(key):
        if key not in shapes:
            add_initializer(key, weights[key])
        return key

    def node(op, inputs, name, **attrs):
        nodes.append(helper.make_node(op, inputs, [name], name=name, **attrs))
        return name

    def conv(x, key, stride, pad):
        w = param(f"{key}.weight")
        k = shapes[w][-1]
        return node("Conv", [x, w], key, kernel_shape=[k, k], strides=[stride, stride], pads=[pad] * 4)

    def bn(x, key):
        stats = [param(f"{key}.{s}") for s in ("weight", "bias", "running_mean", "running_var")]
        return node("BatchNormalization", [x, *stats], key, epsilon=1e-5)

    def relu(x):
        return node("Relu", [x], f"{x}.relu")

    x = relu(bn(conv(ONNX_INPUT, "conv1", 2, 3), "bn1"))
    x = node("MaxPool", [x], "maxpool", kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
    for layer, blocks, first_stride in _RESNET50_LAYERS:
        for b in range(blocks):
            p, stride = f"{layer}.{b}", (first_stride if b == 0 else 1)
            out = relu(bn(conv(x, f"{p}.conv1", 1, 0), f"{p}.bn1"))
            out = relu(bn(conv(out, f"{p}.conv2", stride, 1), f"{p}.bn2"))   # torchvision strides the 3x3
            out = bn(conv(out, f"{p}.conv3", 1, 0), f"{p}.bn3")
            identity = x
            if f"{p}.downsample.0.weight" in weights.files:
                identity = bn(conv(x, f"{p}.downsample.0", stride, 0), f"{p}.downsample.1")
            x = relu(node("Add", [out, identity], f"{p}.add"))

    pooled = node("GlobalAveragePool", [x], "avgpool")
    flat   = node("Flatten", [pooled], "flatten", axis=1)
    # fc = Sequential(Dropout, Linear); dropout is the identity at inference
    node("Gemm", [flat, param("fc.1.weight"), param("fc.1.bias")], ONNX_LOGITS, transB=1)
    add_initializer("cam.weight", weights["fc.1.weight"][:, :, None, None])
    node("Conv", [x, "cam.weight"], ONNX_CAMS, kernel_shape=[1, 1])
    data_file.close()

    n_classes = shapes["fc.1.weight"][0]
    graph = helper.make_graph(
        nodes, "resnet50_with_cams",
        inputs =[helper.make_tensor_value_info(ONNX_INPUT, TensorProto.FLOAT, ["batch", 3, 224, 224])],
        outputs=[helper.make_tensor_value_info(ONNX_LOGITS, TensorProto.FLOAT, ["batch", n_classes]),
                 helper.make_tensor_value_info(ONNX_CAMS, TensorProto.FLOAT, ["batch", n_classes, 7, 7])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    meta  = json.loads(str(weights["meta"]))
    for key, value in (("class_names", json.dumps(meta["class_names"])), ("val_acc", str(meta["val_acc"]))):
        model.metadata_props.add(key=key, value=value)
    weights.close()
    save_model(model, str(_RAW_ONNX))
    print(f"[Prefetch] Built ONNX graph ({len(nodes)} nodes, {_RAW_DATA.stat().st_size >> 20}MB of weights)")


def onnx_finish():
    """
    Torch-free: optimize the graph once and install it only if it reproduces
    the torchvision reference. Optimizing here rather than at load is what
    keeps the runtime session at ~95MB instead of ~240MB (predict._load_onnx).
    """
    import numpy as np
    import onnx
    import onnxruntime as ort
    from backend.predict import ONNX_INPUT, ONNX_LOGITS, ONNX_CAMS

    optimized = ONNX_MODEL_PATH.with_suffix(".opt.onnx")
    candidate = ONNX_MODEL_PATH.with_suffix(".candidate.onnx")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    opts.optimized_model_filepath = str(optimized)
    ort.InferenceSession(str(_RAW_ONNX), opts, providers=["CPUExecutionProvider"])

    # ORT's optimized copy still points at _RAW_DATA for any weight the
    # optimizer didn't rewrite. Pull every weight inline into one file, drop
    # the build files, and only then verify -- so the check sees exactly what
    # the server will load, with nothing else on disk to lean on.
    model = onnx.load(str(optimized), load_external_data=True)
    onnx.save(model, str(candidate), save_as_external_data=False)
    del model
    for path in (optimized, _WEIGHTS, _RAW_ONNX, _RAW_DATA):
        path.unlink()

    with np.load(_REFERENCE) as npz:   # closed before the unlink below (Windows)
        ref = {k: npz[k] for k in npz.files}
    check = ort.SessionOptions()
    check.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL   # as predict._load_onnx
    session = ort.InferenceSession(str(candidate), check, providers=["CPUExecutionProvider"])
    logits, cams = session.run([ONNX_LOGITS, ONNX_CAMS], {ONNX_INPUT: ref["x"]})
    meta = session.get_modelmeta().custom_metadata_map
    del session
    logit_err = float(np.abs(logits - ref["logits"]).max())
    cam_err   = float(np.abs(cams - ref["cams"]).max() / np.abs(ref["cams"]).max())
    if logit_err > 1e-3 or cam_err > 1e-4:
        raise RuntimeError(f"ONNX model diverges from torchvision: logits {logit_err:.2e}, cams {cam_err:.2e}")
    if "class_names" not in meta:
        raise RuntimeError("ONNX optimization dropped the model metadata")

    os.replace(candidate, ONNX_MODEL_PATH)
    _REFERENCE.unlink()
    print(f"[Prefetch] ONNX ready ({ONNX_MODEL_PATH.stat().st_size >> 20}MB; "
          f"max logit diff vs torchvision {logit_err:.1e}, cams {cam_err:.1e})")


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


STEPS = {
    "cnn": prefetch_cnn,
    "onnx_weights": onnx_weights, "onnx_reference": onnx_reference,
    "onnx_build": onnx_build, "onnx_finish": onnx_finish,
    "hf": prefetch_hf_models, "whisper": prefetch_whisper,
}
LIGHTWEIGHT_STEPS = ("cnn", "onnx_weights", "onnx_reference", "onnx_build", "onnx_finish")
FULL_STEPS        = ("cnn", "hf", "whisper")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        STEPS[sys.argv[1]]()
    else:
        for step in (LIGHTWEIGHT_STEPS if LIGHTWEIGHT_SERVING else FULL_STEPS):
            subprocess.run([sys.executable, "-m", "backend.prefetch_models", step], check=True)
        print("[Prefetch] Done.")

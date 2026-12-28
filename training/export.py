"""
Export best.pt for the app and measure it honestly.

Writes app/public/model/{leaf.onnx,meta.json} and training/results.json.
Weights are stored as int8 (per channel) and expanded when the app loads them,
so the download is ~4x smaller while the arithmetic stays float32.
"""
import json, sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, MEAN, ROOT, SIZE, STD, crop_of
from train import batch, build, evaluate, load_cache

OUT = ROOT / "app" / "public" / "model"


class WithCam(torch.nn.Module):
    """Logits plus each class's activation map (exact for a pooled linear head)."""
    def __init__(self, m):
        super().__init__()
        self.features, self.fc = m.features, m.classifier[1]

    def forward(self, x):
        f = self.features(x)
        return self.fc(f.mean((2, 3))), F.conv2d(f, self.fc.weight[:, :, None, None])


def pack(path):
    m = onnx.load(path)
    g = m.graph
    uses = {i for n in g.node if n.op_type in ("Conv", "Gemm", "MatMul") for i in n.input}
    keep, nodes = [], []
    for t in g.initializer:
        a = numpy_helper.to_array(t)
        if t.name not in uses or a.dtype != np.float32 or a.ndim < 2 or a.size < 2000:
            keep.append(t); continue
        s = np.maximum(np.abs(a).reshape(len(a), -1).max(1), 1e-8) / 127
        q = np.clip(np.round(a / s.reshape(-1, *[1] * (a.ndim - 1))), -127, 127).astype(np.int8)
        keep += [numpy_helper.from_array(q, t.name + "_q"), numpy_helper.from_array(s.astype(np.float32), t.name + "_s"),
                 numpy_helper.from_array(np.zeros(len(a), np.int8), t.name + "_z")]
        nodes.append(helper.make_node("DequantizeLinear", [t.name + "_q", t.name + "_s", t.name + "_z"], [t.name], axis=0))
    del g.initializer[:]
    g.initializer.extend(keep)
    body = list(g.node)
    del g.node[:]
    g.node.extend(nodes + body)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def main():
    torch.set_num_threads(4)
    ck = torch.load(CACHE.parent / "best.pt", map_location="cpu", weights_only=True)
    classes = ck["classes"]
    model = build(len(classes)); model.load_state_dict(ck["model"]); model.eval()
    imgs, rows, names = load_cache()
    assert names == classes
    ids = {s: [i for i, r in enumerate(rows) if r[1] == s] for s in ("val", "test")}

    # Temperature and thresholds from validation photos only
    zv = evaluate(model, imgs, rows, ids["val"]); yv = torch.tensor([rows[i][2] for i in ids["val"]])
    field = torch.tensor([rows[i][0] == "plantdoc" for i in ids["val"]])
    grid = torch.linspace(.4, 3, 53)
    T = float(min(grid, key=lambda t: float(F.cross_entropy(zv[field] / t, yv[field]))))
    crops = np.array([crop_of(c) for c in classes])

    def by_crop(z, y):
        """(share of probability on the true crop, best class within it, its share)"""
        p = (z / T).softmax(1).numpy()
        own = crops[None] == crops[y.numpy()][:, None]
        mass = (p * own).sum(1)
        cond = np.where(own, p, 0) / np.maximum(mass, 1e-9)[:, None]
        return mass, cond.argmax(1), cond.max(1)

    mv, tv, cv = by_crop(zv[field], yv[field]); ok = tv == yv[field].numpy()
    crop_t = round(float(np.quantile(mv, .05)), 3)                      # 95% of real field leaves pass
    sure = next((t for t in np.arange(.6, .985, .01) if (cv >= t).sum() >= 25 and ok[cv >= t].mean() >= .9), .97)
    thr = {"crop": max(.03, crop_t), "sure": round(float(sure), 2), "likely": .5}

    OUT.mkdir(parents=True, exist_ok=True)
    path = str(OUT / "leaf.onnx")
    torch.onnx.export(WithCam(model).eval(), (torch.zeros(1, 3, SIZE, SIZE),), path, input_names=["input"],
                      output_names=["logits", "cams"], opset_version=17, dynamo=False)
    pack(path)

    # Everything below is measured on the packed file the app ships, on test photos.
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    s = ort.InferenceSession(path, so)
    M, S = np.array(MEAN, np.float32)[None, :, None, None], np.array(STD, np.float32)[None, :, None, None]
    z = []
    for i in ids["test"]:
        x = F.interpolate(batch(imgs, [i]), (SIZE, SIZE), mode="bilinear", antialias=True).numpy()
        z.append(s.run(["logits"], {"input": ((x - M) / S).astype(np.float32)})[0][0])
    z = torch.tensor(np.stack(z)); y = torch.tensor([rows[i][2] for i in ids["test"]])
    src = np.array([rows[i][0] for i in ids["test"]])
    mass, best, share = by_crop(z, y)
    right = best == y.numpy()
    res = {"temperature": T, "thresholds": thr, "bytes": Path(path).stat().st_size, "sources": {}}
    for name in sorted(set(src)):
        k = src == name
        named = k & (mass >= thr["crop"]) & (share >= thr["likely"])
        strong = named & (share >= thr["sure"])
        res["sources"][name] = {
            "photos": int(k.sum()),
            "top1_all_classes": float((z.argmax(1) == y).numpy()[k].mean()),
            "top1_crop_chosen": float(right[k].mean()),
            "answered": float(named[k].mean()), "right_when_answered": float(right[named].mean()),
            "strong": float(strong[k].mean()), "right_when_strong": float(right[strong].mean()) if strong.any() else None}
    per = {}
    for c in sorted(set(y.tolist())):
        k = (y == c).numpy()
        per[classes[c]] = [int(k.sum()), round(float(right[k].mean()), 3)]
    res["per_class"] = per
    (ROOT / "training" / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    f, l = res["sources"]["plantdoc"], res["sources"]["plantvillage"]
    (OUT / "meta.json").write_text(json.dumps({
        "version": "2.0", "size": SIZE, "temperature": T, "classes": classes, "thresholds": thr,
        "metrics": {"field": f["top1_crop_chosen"], "fieldPhotos": f["photos"],
                    "lab": l["top1_crop_chosen"], "labPhotos": l["photos"]}}) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, indent=1))
    import per_crop; per_crop.main()                                     # the figures the app and website quote


if __name__ == "__main__":
    main()

"""
Field accuracy that is fair to quote. Reads the shipped model, changes no weights.

PlantDoc's 236 test photos include crops the app does not offer and crops with a
single condition, where "crop chosen" cannot be wrong. This counts only offered
crops, and sick leaves on their own, and writes both into results.json and meta.json.
"""
import collections, json, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import MEAN, ROOT, SIZE, STD, crop_of
from train import batch, load_cache

HIDDEN = {"Blueberry", "Raspberry", "Soybean"}      # not offered in the app's crop picker
NO_HEALTHY = {"Rice", "Orange", "Squash"}           # the app never says "strong match" for these


def main():
    torch.set_num_threads(3)
    imgs, rows, classes = load_cache()
    meta_path, res_path = ROOT / "app/public/model/meta.json", ROOT / "training/results.json"
    meta, res = json.loads(meta_path.read_text()), json.loads(res_path.read_text())
    T, t = meta["temperature"], meta["thresholds"]
    s = ort.InferenceSession(str(ROOT / "app/public/model/leaf.onnx"))
    M, S = np.array(MEAN)[None, :, None, None], np.array(STD)[None, :, None, None]
    by, tot = {}, collections.Counter()
    for i, (src, split, y, *_) in enumerate(rows):
        c = classes[y]; crop = crop_of(c)
        if split != "test" or src == "plantvillage" or crop in HIDDEN: continue
        x = F.interpolate(batch(imgs, [i]), (SIZE, SIZE), mode="bilinear", antialias=True).numpy()
        p = (torch.tensor(s.run(["logits"], {"input": ((x - M) / S).astype(np.float32)})[0][0]) / T).softmax(0).numpy()
        own = {k: float(p[j]) for j, k in enumerate(classes) if crop_of(k) == crop}
        mass, top = sum(own.values()), max(own, key=own.get)
        ok, sick = top == c, not c.endswith("healthy")
        d = by.setdefault(crop, {"source": src, "photos": 0, "right": 0, "sick": 0, "sick_right": 0, "diseases": set()})
        d["photos"] += 1; d["right"] += ok; d["sick"] += sick; d["sick_right"] += sick and ok
        if sick: d["diseases"].add(c)
        if src == "plantdoc":
            strong = mass >= t["crop"] and own[top] / mass >= t["sure"] and crop not in NO_HEALTHY
            tot.update(photos=1, right=int(ok), sick=int(sick), sick_right=int(sick and ok), strong=int(strong), strong_right=int(strong and ok))
    for d in by.values(): d["diseases"] = sorted(d["diseases"])
    res["offered_crops"] = {**tot, "crops": by}
    res_path.write_text(json.dumps(res, indent=1) + "\n")
    m = meta["metrics"]
    m.update(field=tot["right"] / tot["photos"], fieldPhotos=tot["photos"], sick=tot["sick_right"] / tot["sick"], sickPhotos=tot["sick"])
    meta_path.write_text(json.dumps(meta) + "\n")
    print(dict(tot)); print({k: (d["right"], d["photos"]) for k, d in by.items()})


if __name__ == "__main__":
    main()

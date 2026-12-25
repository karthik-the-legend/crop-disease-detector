"""
Save 60 held-out field photos with the shipped model's answers, so
`npm run e2e parity` can confirm the real app gives the same ones.
"""
import json, random, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, MEAN, ROOT, SIZE, STD, crop_of
from train import batch, load_cache

HIDDEN = ("Blueberry", "Raspberry", "Soybean")      # not offered in the app's crop picker
out = CACHE / "parity"; out.mkdir(exist_ok=True)
imgs, rows, classes = load_cache()
T = json.loads((ROOT / "app/public/model/meta.json").read_text())["temperature"]
s = ort.InferenceSession(str(ROOT / "app/public/model/leaf.onnx"))
ids = [i for i, r in enumerate(rows) if r[1] == "test" and r[0] != "plantvillage" and crop_of(classes[r[2]]) not in HIDDEN]
M, S = np.array(MEAN)[None, :, None, None], np.array(STD)[None, :, None, None]
want = []
for i in sorted(random.Random(5).sample(ids, 60)):
    x = F.interpolate(batch(imgs, [i]), (SIZE, SIZE), mode="bilinear", antialias=True).numpy()
    p = (torch.tensor(s.run(["logits"], {"input": ((x - M) / S).astype(np.float32)})[0][0]) / T).softmax(0).numpy()
    crop = crop_of(classes[rows[i][2]])
    own = {c: float(p[k]) for k, c in enumerate(classes) if crop_of(c) == crop}
    top = max(own, key=own.get)
    Image.fromarray(np.array(imgs[i])).save(out / f"{i}.png")
    want.append({"file": f"{i}.png", "crop": crop, "truth": classes[rows[i][2]], "top": top, "p": own[top] / sum(own.values())})
(out / "want.json").write_text(json.dumps(want))

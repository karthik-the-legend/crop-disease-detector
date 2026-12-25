"""How the server's existing ResNet-50 does on PlantDoc's official test photos."""
import json, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from common import FIELD, MEAN, PLANTDOC, ROOT, STD, crop_of
from fetch_plantdoc import tree

o = ort.SessionOptions(); o.intra_op_num_threads = 3; o.enable_cpu_mem_arena = False
s = ort.InferenceSession(str(ROOT / "models" / "best_model.onnx"), o)
names = json.loads(s.get_modelmeta().custom_metadata_map["class_names"])
crop = np.array([crop_of(n) for n in names])
hit = hit_crop = n = conf_wrong = 0
for b in tree():
    p = b["path"].split("/")
    if len(p) != 3 or p[0] != "test":
        continue
    y = PLANTDOC[p[1].strip().lower()]
    img = ImageOps.exif_transpose(Image.open(FIELD / "plantdoc" / "files" / b["sha"])).convert("RGB")
    img = ImageOps.fit(img, (256, 256), Image.BILINEAR).crop((16, 16, 240, 240))
    x = ((np.asarray(img, np.float32) / 255 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)).transpose(2, 0, 1)[None]
    z = s.run(["logits"], {"input": x})[0][0]
    pr = np.exp(z - z.max()); pr /= pr.sum()
    top = names[int(z.argmax())]
    n += 1; hit += top == y; conf_wrong += top != y and pr.max() > .85
    hit_crop += names[int(np.where(crop == crop_of(y), z, -1e9).argmax())] == y
print(json.dumps({"n": n, "top1": hit / n, "top1_crop_known": hit_crop / n, "wrong_but_over_85pct_confident": conf_wrong / n}, indent=1))

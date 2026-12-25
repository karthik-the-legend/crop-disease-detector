"""
Choose one example photo per condition: the training photo the model is most
certain about, among those it gets right. Writes ../field-data/cache/refs.json
and a contact sheet to look over before running make_images.py refs.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, SIDE
from train import build, evaluate, load_cache

torch.set_num_threads(4)
ck = torch.load(CACHE.parent / "best.pt", map_location="cpu", weights_only=True)
imgs, rows, classes = load_cache()
model = build(len(classes)); model.load_state_dict(ck["model"])
pick, sheet = {}, Image.new("RGB", (8 * 130, 6 * 130))
for c, name in enumerate(classes):
    ids = [i for i, r in enumerate(rows) if r[2] == c and r[1] == "train" and r[0] in ("plantvillage", "rice", "cotton")][:40]
    p = evaluate(model, imgs, rows, ids).softmax(1)
    hit = p.argmax(1) == c
    pick[name] = ids[int((p[:, c] + hit).argmax())]
    sheet.paste(Image.fromarray(np.array(imgs[pick[name]])).resize((128, 128)), (c % 8 * 130, c // 8 * 130))
(CACHE / "refs.json").write_text(json.dumps(pick, indent=1))
sheet.save(CACHE / "refs.png")

"""Crop tiles and example photos for app/public, from the openly licensed datasets."""
import io, json, re, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, PV, ROOT, SIDE, class_names, crop_of

PUB = ROOT / "app" / "public"
REF = PUB / "ref"
TINT = (230, 239, 217)
CROP_FROM = {"Orange": "Orange___Haunglongbing_(Citrus_greening)", "Squash": "Squash___Powdery_mildew"}


def crop_tile(crop, label):
    """The cleanest cut-out leaf: a good share of the frame, touching no edge."""
    d = PV / "raw" / "PlantVillage2" / "plantvillage dataset" / "segmented" / label
    best = None
    for p in sorted(d.iterdir())[:90]:
        a = np.asarray(Image.open(p).convert("RGB"))
        m = a.max(2) > 30
        edge = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()
        sat = (a.max(2).astype(int) - a.min(2))[m].mean() if m.any() else 0
        score = min(m.mean(), .6) - 3 * edge + sat / 400
        if best is None or score > best[0]:
            best = (score, a, m)
    _, a, m = best
    mask = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(7)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1))
    out = Image.new("RGB", (256, 256), TINT)
    out.paste(Image.fromarray(a), (0, 0), mask)
    out.save(REF / f"crop-{re.sub('[^A-Za-z]', '', crop)}.webp", quality=80)


def from_cache(pick):
    """pick: label -> row number in the training cache"""
    imgs = np.memmap(CACHE / "images.u8", np.uint8, "r").reshape(-1, SIDE, SIDE, 3)
    for label, i in pick.items():
        im = Image.fromarray(np.array(imgs[i]))
        im.save(REF / f"{re.sub('[^A-Za-z_]', '', label)}.webp", quality=80)
        if label in ("Cotton___healthy", "Rice___Bacterial_leaf_blight"):
            im.save(REF / f"crop-{label.split('_')[0]}.webp", quality=80)


if __name__ == "__main__":
    REF.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:] or ["crops", "refs"]
    if "crops" in what:
        for c in sorted({crop_of(n) for n in class_names()} - {"Rice", "Cotton", "Blueberry", "Raspberry", "Soybean"}):
            crop_tile(c, CROP_FROM.get(c, f"{c}___healthy"))
    if "refs" in what:
        from_cache(json.loads((CACHE / "refs.json").read_text()))

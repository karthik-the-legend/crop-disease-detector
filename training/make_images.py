"""Crop tiles, example photos and app icons for app/public, from the openly licensed datasets."""
import io, json, re, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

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


def icons():
    def mark(size, pad, bg):
        k = 4; n = size * k
        im = Image.new("RGBA", (n, n), bg)
        d = ImageDraw.Draw(im); s = (n - 2 * pad * n) / 64; o = pad * n
        q = lambda *v: [o + x * s for x in v]
        d.rounded_rectangle(q(8, 8, 56, 56), radius=23 * s, fill="#f7b520", corners=(True, False, True, False))
        for line in [(8, 56, 44, 20), (22, 42, 22, 27), (22, 42, 37, 42), (32, 32, 32, 21), (32, 32, 43, 32)]:
            a = q(*line); w = 4 * s
            d.line(a, fill="#14281a", width=int(w))
            for x, y in (a[:2], a[2:]):
                d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill="#14281a")
        return im.resize((size, size), Image.LANCZOS)
    (PUB / "icons").mkdir(exist_ok=True)
    mark(192, .04, "#1e6b3c").save(PUB / "icons" / "192.png")
    mark(512, .04, "#1e6b3c").save(PUB / "icons" / "512.png")
    mark(512, .18, "#1e6b3c").save(PUB / "icons" / "maskable.png")
    res = ROOT / "app" / "android" / "app" / "src" / "main" / "res"
    if res.is_dir():
        for name, px in {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}.items():
            f = res / f"mipmap-{name}"
            mark(px, .1, "#1e6b3c").save(f / "ic_launcher.png")
            mark(px, .16, "#1e6b3c").save(f / "ic_launcher_round.png")
            mark(int(px * 2.25), .27, (0, 0, 0, 0)).save(f / "ic_launcher_foreground.png")
        for f in res.glob("drawable*/splash.png"):
            w, h = Image.open(f).size
            side = min(w, h) // 3; im = Image.new("RGB", (w, h), "#fbfcf8")
            m = mark(side, 0, (0, 0, 0, 0)); im.paste(m, ((w - side) // 2, (h - side) // 2), m); im.save(f)


if __name__ == "__main__":
    REF.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:] or ["crops", "refs", "icons"]
    if "icons" in what:
        icons()
    if "crops" in what:
        for c in sorted({crop_of(n) for n in class_names()} - {"Rice", "Cotton", "Blueberry", "Raspberry", "Soybean"}):
            crop_tile(c, CROP_FROM.get(c, f"{c}___healthy"))
    if "refs" in what:
        from_cache(json.loads((CACHE / "refs.json").read_text()))

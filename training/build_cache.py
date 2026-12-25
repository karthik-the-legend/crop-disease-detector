"""
Decode every training image once into one uint8 array on disk.

Each row of index.json: source, split (train/val/test), label. Near-duplicate
photos (difference hash) always share a split, so a copy of a training photo
can't inflate the validation or test score.
"""
import io, json, random, sys, zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, COTTON, FIELD, PLANTDOC, PV, RICE, SIDE, class_names
from fetch_plantdoc import tree

Image.MAX_IMAGE_PIXELS = 80_000_000
PV_TRAIN, PV_VAL, PV_TEST = 220, 12, 25     # images per class
rng = random.Random(7)
NAMES = class_names()
IDX = {n: i for i, n in enumerate(NAMES)}


def square(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    return ImageOps.fit(img, (SIDE, SIDE), Image.BILINEAR)


def dhash(img):
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).ravel()), 2)


class Writer:
    def __init__(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        self.f = open(CACHE / "images.u8", "wb")
        self.rows = []

    def add(self, img, source, split, label):
        self.f.write(np.asarray(img, dtype=np.uint8).tobytes())
        self.rows.append([source, split, IDX[label]])


def near(h, seen, limit=5):
    return next((i for i, o in enumerate(seen) if bin(h ^ o).count("1") <= limit), None)


def plantdoc(w):
    """Official test folder stays test; train images resembling a test image are dropped."""
    files = FIELD / "plantdoc" / "files"
    todo = {"test": [], "train": []}
    for b in tree():
        p = b["path"].split("/")
        if b["type"] == "blob" and len(p) == 3 and p[0] in todo and (files / b["sha"]).exists():
            label = PLANTDOC.get(p[1].strip().lower())
            if label is None:
                raise SystemExit(f"unmapped PlantDoc folder: {p[1]!r}")
            todo[p[0]].append((b["sha"], label))
    test_hashes, backgrounds, dropped, bad = [], [], 0, 0
    for split in ("test", "train"):
        seen = []
        for n, label in todo[split]:
            try:
                img = square(Image.open(files / n))
            except Exception:
                bad += 1
                continue
            h = dhash(img)
            if split == "test":
                test_hashes.append(h)
                w.add(img, "plantdoc", "test", label)
                continue
            if near(h, test_hashes) is not None or near(h, seen, 2) is not None:
                dropped += 1
                continue
            seen.append(h)
            val = zlib.crc32(n.encode()) % 100 < 12
            w.add(img, "plantdoc", "val" if val else "train", label)
            if not val and len(backgrounds) < 400 and rng.random() < .3:
                backgrounds.append(img.resize((128, 128)))
    print(f"plantdoc: dropped {dropped} duplicates, {bad} unreadable", flush=True)
    return backgrounds


def composite(seg, backgrounds):
    """A lab leaf cut out and placed on a blurred field background."""
    leaf = seg.convert("RGB")
    a = np.asarray(leaf).max(axis=2)
    mask = Image.fromarray(((a > 28) * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    if np.asarray(mask).mean() < 25:
        return None
    s = int(SIDE * rng.uniform(.6, 1.05))
    ang = rng.uniform(-40, 40)
    leaf = leaf.resize((s, s)).rotate(ang, Image.BILINEAR)
    mask = mask.resize((s, s)).rotate(ang, Image.BILINEAR).filter(ImageFilter.GaussianBlur(1))
    bg = rng.choice(backgrounds).resize((SIDE, SIDE), Image.BICUBIC).filter(
        ImageFilter.GaussianBlur(rng.uniform(4, 10)))
    bg.paste(leaf, (rng.randint(-20, max(-19, SIDE - s + 20)), rng.randint(-20, max(-19, SIDE - s + 20))), mask)
    return bg


def plantvillage(w, backgrounds):
    seg_root = PV / "raw" / "PlantVillage2" / "plantvillage dataset" / "segmented"
    for label in NAMES:
        if label.startswith(("Rice", "Cotton")):
            continue
        for split, count in (("train", PV_TRAIN), ("val", PV_VAL), ("test", PV_TEST)):
            files = sorted(p for p in (PV / "processed" / split / label).iterdir() if p.is_file())
            rng.shuffle(files)
            for p in files[:count]:
                w.add(square(Image.open(p)), "plantvillage", split, label)
                if split == "train" and rng.random() < .6:
                    s = seg_root / label / f"{p.stem}_final_masked.jpg"
                    if s.exists():
                        c = composite(Image.open(s), backgrounds)
                        if c:
                            w.add(c, "composite", "train", label)
        print("plantvillage", label, len(w.rows), flush=True)


def parquet(w, path, mapping, source, per_class):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    meta = json.loads(f.schema_arrow.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    groups, taken = {}, {}
    for batch in f.iter_batches(batch_size=16, columns=["image", "label"]):
        for row in batch.to_pylist():
            label = mapping.get(names[row["label"]])
            if label is None or taken.get(label, 0) >= per_class:
                continue
            img = square(Image.open(io.BytesIO(row["image"]["bytes"])))
            seen = groups.setdefault(label, ([], []))
            h = dhash(img)
            twin = near(h, seen[0], 6)
            r = rng.random()
            split = seen[1][twin] if twin is not None else "test" if r < .12 else "val" if r < .2 else "train"
            seen[0].append(h)
            seen[1].append(split)
            taken[label] = taken.get(label, 0) + 1
            w.add(img, source, split, label)
    print(source, taken, flush=True)


if __name__ == "__main__":
    w = Writer()
    backgrounds = plantdoc(w)
    parquet(w, FIELD / "rice" / "rice.parquet", RICE, "rice", 800)
    parquet(w, FIELD / "cotton" / "cotton.parquet", COTTON, "cotton", 800)
    plantvillage(w, backgrounds)
    w.f.close()
    (CACHE / "index.json").write_text(json.dumps({"classes": NAMES, "rows": w.rows}))
    print("total", len(w.rows))

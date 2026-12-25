"""
Fetch PlantDoc photo by photo from its GitHub repo (CC BY 4.0). Resumable.

Takes every official test photo, and training photos up to 1 MB: images are
cached at 256 px, so the 200-odd multi-megabyte originals (57% of the bytes)
add nothing but download time.
"""
import json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import FIELD

REPO = "pratikkayal/PlantDoc-Dataset"
OUT = FIELD / "plantdoc" / "files"
UA = {"User-Agent": "dataset-fetch"}


def tree():
    p = FIELD / "plantdoc" / "tree.json"
    if not p.exists():
        r = urllib.request.Request(f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1", headers=UA)
        p.write_bytes(urllib.request.urlopen(r, timeout=60).read())
    return json.loads(p.read_text(encoding="utf-8"))["tree"]


def get(blob):
    dest = OUT / blob["sha"]          # names contain characters Windows rejects
    if dest.exists() and dest.stat().st_size == blob["size"]:
        return 0
    url = f"https://raw.githubusercontent.com/{REPO}/master/" + urllib.parse.quote(blob["path"])
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            if len(data) == blob["size"]:
                dest.write_bytes(data)
                return len(data)
        except Exception as e:
            err = e
        time.sleep(2 ** attempt)
    print("failed", blob["path"], flush=True)
    return 0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    blobs = [b for b in tree() if b["type"] == "blob" and b["path"].count("/") == 2]
    want = [b for b in blobs if b["path"].startswith("test/") or b["size"] <= 1_000_000]
    want.sort(key=lambda b: (not b["path"].startswith("test/"), b["size"]))
    print(len(want), "files", round(sum(b["size"] for b in want) / 1e6), "MB", flush=True)
    done, t = 0, time.time()
    with ThreadPoolExecutor(8) as ex:
        for i, n in enumerate(ex.map(get, want), 1):
            done += n
            if i % 100 == 0:
                print(i, f"{done / 1e6:.0f} MB, {done / 1e6 / (time.time() - t):.2f} MB/s", flush=True)
    print("complete", flush=True)

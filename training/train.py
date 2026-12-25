"""
Fine-tune an ImageNet EfficientNet-B0 on lab + field photos (CPU friendly).

Selection metric: macro-ish mean of per-source validation accuracy, with
PlantDoc (field photos) counted twice. Test splits are not touched here.
Resumable: rerun the same command after an interruption.
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import efficientnet_b0

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, FIELD, MEAN, SIDE, SIZE, STD

M = torch.tensor(MEAN).view(1, 3, 1, 1)
S = torch.tensor(STD).view(1, 3, 1, 1)


def build(n):
    m = efficientnet_b0()
    m.classifier = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(1280, n))
    return m


def load_cache():
    idx = json.loads((CACHE / "index.json").read_text())
    imgs = np.memmap(CACHE / "images.u8", np.uint8, "r").reshape(-1, SIDE, SIDE, 3)
    assert len(imgs) == len(idx["rows"])
    return imgs, idx["rows"], idx["classes"]


def batch(imgs, ids):
    return torch.from_numpy(np.stack([imgs[i] for i in ids])).permute(0, 3, 1, 2).float().div_(255)


def augment(x):
    """Random resized crop + rotation + flips + colour, for a whole batch at once."""
    n = len(x)
    s = torch.empty(n).uniform_(.35, 1).sqrt()
    r = torch.empty(n).uniform_(-.2, .2).exp()
    a = torch.empty(n).uniform_(-.6, .6)
    fx, fy = (torch.randint(0, 2, (2, n)) * 2 - 1).float()
    sx, sy = s * r * fx, s / r * fy
    t = torch.empty(2, n).uniform_(-1, 1) * (1 - s)
    th = torch.stack([torch.stack([sx * a.cos(), -sy * a.sin(), t[0]], 1),
                      torch.stack([sx * a.sin(), sy * a.cos(), t[1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, (n, 3, SIZE, SIZE), align_corners=False),
                      padding_mode="reflection", align_corners=False)
    u = lambda lo, hi: torch.empty(n, 1, 1, 1).uniform_(lo, hi)
    x = x * u(.65, 1.4)
    x = (x - x.mean((1, 2, 3), keepdim=True)) * u(.7, 1.35) + x.mean((1, 2, 3), keepdim=True)
    g = x.mean(1, keepdim=True)
    x = (x - g) * u(.7, 1.3) + g
    x = x * torch.empty(n, 3, 1, 1).uniform_(.92, 1.08)          # white balance
    if random.random() < .25:                                    # soft focus
        x = F.avg_pool2d(x, 3, 1, 1)
    x = x.clamp(0, 1)
    if random.random() < .5:                                     # cutout
        c = random.randint(30, 70); i, j = random.randint(0, SIZE - c), random.randint(0, SIZE - c)
        x[:, :, i:i + c, j:j + c] = .5
    return (x - M) / S


def evaluate(model, imgs, rows, ids, bs=32):
    model.eval()
    out = []
    with torch.inference_mode():
        for k in range(0, len(ids), bs):
            x = F.interpolate(batch(imgs, ids[k:k + bs]), (SIZE, SIZE), mode="bilinear", antialias=True)
            out.append(model((x - M) / S))
    return torch.cat(out)


def by_source(logits, rows, ids):
    ok = logits.argmax(1).numpy() == np.array([rows[i][2] for i in ids])
    src = np.array([rows[i][0] for i in ids])
    return {str(s): float(ok[src == s].mean()) for s in sorted(set(src))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=11)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--freeze", type=int, default=4, help="keep the first N stages as pretrained (3x faster)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N steps (speed check)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    random.seed(1); torch.manual_seed(1)
    imgs, rows, classes = load_cache()
    train = [i for i, r in enumerate(rows) if r[1] == "train"]
    val = [i for i, r in enumerate(rows) if r[1] == "val"]
    field = {}
    for i in train:
        field.setdefault((rows[i][2], rows[i][0]), []).append(i)

    def epoch_ids():
        """Per class: up to 55 lab, 55 composites, 130 field photos (repeating at most twice)."""
        want = {"plantvillage": 55, "composite": 55, "plantdoc": 130, "rice": 170, "cotton": 170}
        ids = []
        for (_, s), pool in field.items():
            ids += random.sample(pool * 2, min(want[s], len(pool) * (2 if s == "plantdoc" else 1)))
        random.shuffle(ids)
        return ids

    model = build(len(classes))
    w = torch.load(FIELD / "backbone" / "efficientnet_b0.pth", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v for k, v in w.items() if not k.startswith("classifier")}, strict=False)
    model = model.to(memory_format=torch.channels_last)
    frozen = model.features[:a.freeze].requires_grad_(False)
    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr * .4}, {"params": head, "lr": a.lr * 3}], weight_decay=.02)
    ema = build(len(classes)); ema.load_state_dict(model.state_dict())
    per = len(epoch_ids()) // a.bs
    total = per * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min((t + 1) / 150, .5 * (1 + math.cos(math.pi * min(t / total, 1))) + .01))
    ck, start, best, step = CACHE.parent / "last.pt", 0, 0, 0
    if ck.exists() and not a.limit:
        c = torch.load(ck, map_location="cpu", weights_only=True)
        model.load_state_dict(c["model"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"]); start, best, step = c["epoch"], c["best"], c["step"]
        print("resumed at epoch", start, flush=True)
    print(f"train {len(train)} val {len(val)} steps/epoch {per}", flush=True)
    for ep in range(start, a.epochs):
        model.train(); frozen.eval(); t = time.time(); run = 0
        ids = epoch_ids()[:per * a.bs]
        for k in range(0, len(ids), a.bs):
            b = sorted(ids[k:k + a.bs])
            loss = F.cross_entropy(model(augment(batch(imgs, b)).contiguous(memory_format=torch.channels_last)), torch.tensor([rows[i][2] for i in b]),
                                   label_smoothing=.08)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); step += 1
            d = min(.998, (step + 1) / (step + 10))
            with torch.no_grad():
                for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
                    e.lerp_(m, 1 - d) if e.is_floating_point() else e.copy_(m)
            run += loss.item()
            if step % 50 == 0 or a.limit:
                n = k // a.bs + 1
                print(f"ep {ep} {n}/{per} loss {run / n:.3f} {n * a.bs / (time.time() - t):.1f} img/s", flush=True)
            if a.limit and step >= a.limit:
                return
        acc = by_source(evaluate(ema, imgs, rows, val), rows, val)
        score = (sum(acc.values()) + acc["plantdoc"]) / (len(acc) + 1)
        print(f"== epoch {ep} score {score:.4f} {acc} {time.time() - t:.0f}s", flush=True)
        if score > best:
            best = score
            torch.save({"model": ema.state_dict(), "classes": classes, "val": acc}, CACHE.parent / "best.pt")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep + 1, "best": best, "step": step}, ck)


if __name__ == "__main__":
    main()

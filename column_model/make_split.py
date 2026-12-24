"""Location-aware train/val/test split for the column-segmentation dataset.

Sites      A = factory  (IMG_1911..IMG_2243 + uuid-named photos) - has ALL Under Construction columns
           B = street-side building (IMG_2576..IMG_2812)         - Complete columns only
Scenes     photos that show the same spot are found by SIFT matching and always share a split.
Balance    each site, and the Under Construction class, is spread 70/15/15 over the splits.
"""
import csv
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SITE_B_FIRST = 2500          # IMG numbers from here on were taken at site B
STRONG, WEAK = 20, 15        # geometric inliers: same scene / same scene if also shot back to back
RARE = 1                     # class id of Under Construction Column


def original_name(p):
    """IMG_2185_HEIC.rf.<hash>.jpg -> IMG_2185_HEIC"""
    return Path(p).name.split(".rf.")[0]


def number(name):
    m = re.match(r"IMG_(\d+)", name)
    return int(m.group(1)) if m else None


def site_of(name):
    n = number(name)
    return "B" if n is not None and n >= SITE_B_FIRST else "A"


def read_label(path):
    """[(class, Nx2 normalised polygon)]. A plain box is turned into a 4-point polygon:
    a box row in a segmentation dataset makes Ultralytics misread or drop the masks."""
    out = []
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        v = line.split()
        if len(v) == 5:
            x, y, w, h = map(float, v[1:])
            pts = np.array([[x - w/2, y - h/2], [x + w/2, y - h/2], [x + w/2, y + h/2], [x - w/2, y + h/2]])
        elif len(v) >= 7:
            pts = np.array(v[1:], float).reshape(-1, 2)
        else:
            continue
        out.append((int(v[0]), pts.clip(0, 1)))
    return out


def collect(raw):
    items, dropped = [], []
    paths = [p for p in sorted(Path(raw).rglob("*")) if p.suffix.lower() in IMG_EXT and p.parent.name == "images"]
    names = {original_name(p) for p in paths}
    for p in paths:
        name = original_name(p)
        m = re.match(r"(IMG_\d+)-1-_", name)     # "IMG_1911-1-_jpg" is a second copy of IMG_1911_HEIC
        if m and m.group(1) + "_HEIC" in names:
            dropped.append(name)
            continue
        lbl = p.parent.parent / "labels" / (p.stem + ".txt")
        items.append({"img": p, "lbl": lbl, "name": name, "site": site_of(name),
                      "classes": [c for c, _ in read_label(lbl)]})
    return items, dropped


def match_scenes(items):
    """Pairs of photos of the same spot: [(i, j, inliers)]."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sift, K, D = cv2.SIFT_create(1500), [], []
    for it in items:
        im = cv2.imdecode(np.fromfile(it["img"], np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        k = 900 / max(im.shape)
        kp, d = sift.detectAndCompute(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), None)
        d = np.zeros((2, 128), np.float32) if d is None or len(d) < 2 else np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7))
        K.append(np.array([q.pt for q in kp], np.float32))
        D.append(torch.tensor(d, device=dev))
    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            s = D[i] @ D[j].T
            v, ix = s.topk(2, 1)
            dist = (2 - 2 * v).clamp(min=0).sqrt()
            ok = (dist[:, 0] < .78 * dist[:, 1]) & (s.argmax(0)[ix[:, 0]] == torch.arange(len(s), device=dev))
            a = ok.nonzero()[:, 0]
            if len(a) < WEAK:
                continue
            b = ix[a, 0].cpu().numpy()
            _, inl = cv2.findFundamentalMat(K[i][a.cpu().numpy()], K[j][b], cv2.FM_RANSAC, 2.0, .99, 1000)
            n = int(inl.sum()) if inl is not None else 0
            if n >= WEAK:
                pairs.append((i, j, n))
    return pairs


def same_scene(a, b, n):
    na, nb = number(a["name"]), number(b["name"])
    return n >= STRONG or (na is not None and nb is not None and abs(na - nb) <= 5)


def scenes_from(items, pairs):
    par = list(range(len(items)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for i, j, n in pairs:
        if same_scene(items[i], items[j], n):
            par[find(i)] = find(j)
    g = defaultdict(list)
    for i in range(len(items)):
        g[find(i)].append(i)
    return sorted(g.values())


def assign(items, scenes, seed=42, tries=40, steps=4000):
    """Local search for the scene -> split assignment closest to 70/15/15 in every quantity."""
    # columns: site A images, site B images, site A columns, site B columns, UC images, UC columns
    W = np.array([3, 3, 1, 1, 3, 3], float)
    F = np.array([[sum(items[i]["site"] == "A" for i in s), sum(items[i]["site"] == "B" for i in s),
                   sum(items[i]["classes"].count(0) for i in s if items[i]["site"] == "A"),
                   sum(items[i]["classes"].count(0) for i in s if items[i]["site"] == "B"),
                   sum(RARE in items[i]["classes"] for i in s),
                   sum(items[i]["classes"].count(RARE) for i in s)] for s in scenes], float)
    F /= F.sum(0).clip(min=1)
    # uuid-named photos carry no number, so a scene made only of them cannot be placed: keep it in train
    free = [k for k, s in enumerate(scenes) if any(number(items[i]["name"]) is not None for i in s)]
    target, rng, best = np.array(RATIOS)[:, None], random.Random(seed), (1e9, None)
    cost = lambda T: float((((T - target) ** 2) * W).sum())
    for _ in range(tries):
        a = np.zeros(len(scenes), int)
        for k in free:
            a[k] = rng.choices(range(3), RATIOS)[0]
        T = np.stack([F[a == s].sum(0) for s in range(3)])
        c = cost(T)
        for _ in range(steps):
            k, s = rng.choice(free), rng.randrange(3)
            if s == a[k]:
                continue
            T2 = T.copy()
            T2[a[k]] -= F[k]
            T2[s] += F[k]
            c2 = cost(T2)
            if c2 < c:
                a[k], T, c = s, T2, c2
        if c < best[0]:
            best = (c, a.copy())
    return best[1]


def load_or_make(raw, manifest="split_manifest.csv", remake=False):
    """Items with 'split' and 'scene' filled in. The split is saved, so fixing labels keeps it unchanged."""
    items, dropped = collect(raw)
    manifest = Path(manifest)
    if manifest.exists() and not remake:
        rows = {r["image"]: r for r in csv.DictReader(open(manifest, encoding="utf-8"))}
        if set(rows) == {it["name"] for it in items}:
            for it in items:
                it["split"], it["scene"] = rows[it["name"]]["split"], int(rows[it["name"]]["scene"])
            return items, dropped
        print("The images changed, so the split is being rebuilt (test results are not comparable with earlier ones).")
    print("Matching photos to find the ones taken at the same spot (a few minutes)...")
    pairs = match_scenes(items)
    scenes = scenes_from(items, pairs)
    for k, (s, a) in enumerate(zip(scenes, assign(items, scenes))):
        for i in s:
            items[i]["scene"], items[i]["split"] = k, SPLITS[a]
    left = [(items[i]["name"], items[j]["name"], n) for i, j, n in pairs if items[i]["split"] != items[j]["split"]]
    assert not any(n >= STRONG for *_, n in left), "leakage!"
    print(f"{len(scenes)} scenes | weak matches left across splits: {len(left)}")
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "site", "scene", "split", "complete", "under_construction"])
        for it in items:
            w.writerow([it["name"], it["site"], it["scene"], it["split"],
                        it["classes"].count(0), it["classes"].count(RARE)])
    return items, dropped


def report(items):
    print(f"{'':6s} {'images':>6s} {'site A':>7s} {'site B':>7s} {'Complete':>9s} {'UnderCon':>9s} {'UC imgs':>8s}")
    for s in SPLITS:
        its = [i for i in items if i["split"] == s]
        site = Counter(i["site"] for i in its)
        print(f"{s:6s} {len(its):6d} {site['A']:7d} {site['B']:7d} {sum(i['classes'].count(0) for i in its):9d} "
              f"{sum(i['classes'].count(RARE) for i in its):9d} {sum(RARE in i['classes'] for i in its):8d}")


def write_dataset(items, out, names, oversample=3, max_side=1280):
    """Writes resized images + labels, data.yaml, and one yaml per site for the test set."""
    out = Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True)
        (out / s / "labels").mkdir(parents=True)
    per_site = defaultdict(list)
    for it in items:
        im = cv2.imdecode(np.fromfile(it["img"], np.uint8), cv2.IMREAD_COLOR)
        k = max_side / max(im.shape[:2])
        if k < 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        txt = "\n".join(f"{c} " + " ".join(f"{v:.6f}" for v in p.ravel()) for c, p in read_label(it["lbl"]))
        for r in range(oversample if it["split"] == "train" and RARE in it["classes"] else 1):
            stem = it["name"] + (f"_dup{r}" if r else "")
            dst = out / it["split"] / "images" / (stem + ".jpg")
            buf.tofile(dst)
            (out / it["split"] / "labels" / (stem + ".txt")).write_text(txt)
        if it["split"] == "test":
            per_site[it["site"]].append(dst.as_posix())
    cfg = {"path": out.as_posix(), "train": "train/images", "val": "val/images", "test": "test/images",
           "names": dict(enumerate(names))}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    for s, files in per_site.items():
        (out / f"test_site{s}.txt").write_text("\n".join(files), encoding="utf-8")
        (out / f"data_site{s}.yaml").write_text(
            yaml.safe_dump({**cfg, "test": f"test_site{s}.txt"}, sort_keys=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    raw = Path(__file__).parent / "column-segmentation.v4i.yolov8"
    items, dropped = load_or_make(raw, Path(__file__).parent / "split_manifest.csv", remake=True)
    print("dropped duplicates:", len(dropped))
    report(items)
    names = yaml.safe_load(open(raw / "data.yaml", encoding="utf-8"))["names"]
    print(write_dataset(items, Path(__file__).parent / "data", names))

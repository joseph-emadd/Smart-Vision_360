"""Smart Vision 360 inspection pipeline.

360 photo -> 6 perspective views -> column model (+ person model) -> each column counted once
-> 3D tilt per column -> camera tilt correction -> cracks at full panorama resolution -> images + JSON + CSV

Run:  python smart_vision_pipeline.py --input photos --out results
      python smart_vision_pipeline.py --input photos --out results --crack-model path/to/crack_model.pt

Reads JPG, PNG and HEIC. A 2:1 image is treated as a 360 panorama, anything else as a normal photo.

Notes
  1) Views overlap, so each view only counts the columns in its central 60 degrees.
  2) Tilt is computed in 3D. Camera tilt is estimated from the columns and removed.
     Assumption: columns are vertical on average. If the whole building leans the same way, this hides it.
  3) Tilt is rejected when a person covers the column, its width is not constant, the mask is not close to a
     rectangle, or the column is too small. Every reading has an approximate uncertainty.
  4) Cracks are searched only on close columns, in 640 px tiles. Cracks along the column edge are dropped.
"""
import argparse, csv, hashlib, json, math, re
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ===================== Settings =====================
ROOT = Path(__file__).resolve().parent.parent            # repository root
COLUMN_MODEL = ROOT / "column-segmentation-model" / "weights" / "best.pt"
CRACK_MODEL  = None             # set with --crack-model, None = skip the crack step
PERSON_MODEL = "yolo26m-seg.pt"  # downloaded by Ultralytics, COCO (class 0 = person), None to disable
INPUT_DIR    = Path("photos")
OUT_DIR      = Path("pipeline_results")

MODE = "auto"                   # auto: 2:1 image = 360 panorama, otherwise normal photo | pano | photo
DEFAULT_FOCAL_35MM = 26         # used when the photo has no EXIF (26 mm = typical phone main camera)
SAVE_MAX = 2400                 # longest side of the saved images
YAWS = list(range(0, 360, 60))  # view directions
VIEW_W, HFOV, VFOV = 2048, 90, 110
CONF_COL, CONF_CRACK, CONF_PERSON = 0.4, 0.3, 0.35
IMGSZ_COL, IMGSZ_CRACK, IMGSZ_PERSON = 1024, 640, 640

TILT_CLASS_HINT = "complete"    # tilt is measured on complete columns only
TILT_WARN_DEG = 1.0             # above this the column is drawn in orange (the accepted limit is an engineer's decision)
MIN_TILT_ROWS = 300             # minimum column height in pixels (view height is ~2900)
MIN_TILT_WIDTH = 25             # minimum width in pixels
MIN_RECTANGULARITY = 0.80       # mask area / area of its minimum rectangle
WIDTH_TOL = 0.12                # a row is accepted if its width is within 12% of the median
MAX_PERSON_OVERLAP = 0.03       # tilt is not reliable if a person covers more than 3% of the column box
DROP_ON_PERSON = 0.5            # not a column if more than 50% of the mask is on a person

LEVELING = True                 # correct camera tilt using the columns
LEVEL_MIN_COLUMNS = 8
LEVEL_MAX_DEG = 5.0             # larger corrections are not applied

CRACK_MIN_COL_AREA_PCT = 2.0    # only columns covering at least 2% of the view (close ones)
CRACK_TILE, CRACK_STRIDE = 640, 512
CRACK_EDGE_FRAC = 0.6           # mostly along the column edge = probably the edge, not a crack
# ====================================================

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".jfif", ".bmp", ".heic", ".heif"}
UP0 = np.array([0.0, -1.0, 0.0])            # up (y axis points down)


def read_img(p):
    """Returns (BGR image, 35mm-equivalent focal length or None). Reads HEIC and applies EXIF orientation."""
    from PIL import Image, ImageOps
    if Path(p).suffix.lower() in {".heic", ".heif"}:
        import pillow_heif
        pillow_heif.register_heif_opener()
    try:
        with Image.open(p) as im:
            f35 = im.getexif().get_ifd(0x8769).get(41989)        # FocalLengthIn35mmFilm
            if Path(p).suffix.lower() in {".heic", ".heif"}:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), f35
    except Exception:
        f35 = None
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR), f35   # imdecode applies EXIF orientation


def save_img(p, img, q=90, max_side=None):
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tofile(str(p))


# ---------------- Panorama geometry ----------------
def rot_y(yaw_deg):
    a = math.radians(yaw_deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def render(eq, R, f, w, h, cx, cy):
    """Perspective view from the panorama. Camera axes: x right, y down, z forward. R: camera to world."""
    xs = (np.arange(w, dtype=np.float32) + 0.5 - cx) / f
    ys = (np.arange(h, dtype=np.float32) + 0.5 - cy) / f
    X, Y = np.meshgrid(xs, ys)
    Rf = R.astype(np.float32)
    dx = Rf[0, 0] * X + Rf[0, 1] * Y + Rf[0, 2]
    dy = Rf[1, 0] * X + Rf[1, 1] * Y + Rf[1, 2]
    dz = Rf[2, 0] * X + Rf[2, 1] * Y + Rf[2, 2]
    lon = np.arctan2(dx, dz)
    lat = np.arcsin(np.clip(-dy / np.sqrt(dx * dx + dy * dy + dz * dz), -1, 1))
    He, We = eq.shape[:2]
    mx = ((lon / (2 * np.pi) + 0.5) * We - 0.5).astype(np.float32)
    my = np.clip((0.5 - lat / np.pi) * He - 0.5, 0, He - 1).astype(np.float32)
    return cv2.remap(eq, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


class View:
    def __init__(self, name, img, R, f, yaw=None, own_half=None):
        self.name, self.img, self.R, self.f, self.yaw, self.own_half = name, img, R, f, yaw, own_half
        self.H, self.W = img.shape[:2]
        self.cx, self.cy = self.W / 2, self.H / 2

    def ray(self, x, y):
        d = self.R @ np.array([(x - self.cx) / self.f, (y - self.cy) / self.f, 1.0])
        return d / np.linalg.norm(d)

    def azimuth(self, x, y):
        d = self.ray(x, y)
        return math.degrees(math.atan2(d[0], d[2])) % 360

    def owns(self, x):
        if self.own_half is None:
            return True
        off = math.degrees(math.atan((x - self.cx) / self.f))
        return -self.own_half <= off < self.own_half


# ---------------- Models ----------------
def run_model(model, img, conf, imgsz, device, classes=None):
    """List of (class_id, conf, bbox, polygon) in image coordinates."""
    r = model.predict(img, conf=conf, imgsz=imgsz, device=device, verbose=False, classes=classes, retina_masks=True)[0]
    out = []
    if r.masks is not None and r.boxes is not None and len(r.boxes):
        for poly, c, cf, b in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                  r.boxes.xyxy.cpu().numpy()):
            if len(poly) >= 3:
                out.append((int(c), float(cf), [float(v) for v in b], np.asarray(poly, dtype=np.float32)))
    return out


def person_mask(model, img, device):
    m = np.zeros(img.shape[:2], np.uint8)
    if model is None:
        return m
    for _, _, _, poly in run_model(model, img, CONF_PERSON, IMGSZ_PERSON, device, classes=[0]):
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m


def local_mask(poly, x0, y0, w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly - np.array([x0, y0], dtype=np.float32)).astype(np.int32)], 1)
    return m


# ---------------- Tilt ----------------
def centerline(poly, W, H, trim=0.10):
    """Column centerline without the covered rows. Returns (dict or None, note)."""
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if x0 <= 1 or x1 >= W - 2:
        return None, "column is cut by the image border"
    if h < MIN_TILT_ROWS:
        return None, "column is too short in the image (far away)"
    if w < MIN_TILT_WIDTH:
        return None, "column is too thin in the image (far away)"
    if h < 1.5 * w:
        return None, "not elongated enough"
    (rw, rh) = cv2.minAreaRect(poly)[1]
    rect = cv2.contourArea(poly) / max(rw * rh, 1)
    if rect < MIN_RECTANGULARITY:
        return None, f"mask is not rectangular ({rect:.2f}), probably covered or merged with something"
    m = local_mask(poly, x0, y0, w, h)
    rows = np.arange(int(h * trim), int(h * (1 - trim)))
    ys, cx, wd, contig = [], [], [], []
    for y in rows:
        xs = np.flatnonzero(m[y])
        if len(xs) < 3:
            continue
        span = xs[-1] - xs[0] + 1
        ys.append(y); cx.append((xs[0] + xs[-1]) / 2); wd.append(span); contig.append(len(xs) >= 0.95 * span)
    if len(ys) < 0.6 * len(rows):
        return None, "mask is broken"
    ys, cx, wd, contig = map(np.asarray, (ys, cx, wd, contig))
    med = np.median(wd)
    good = (np.abs(wd - med) <= WIDTH_TOL * med) & contig
    if good.sum() < 0.6 * len(rows):
        return None, "width is not constant (partly covered or bad mask)"
    Y, X = ys[good].astype(float), cx[good]
    k = np.ones(len(Y), bool)
    for _ in range(3):                                  # robust fit: drops outlier rows
        a, b = np.polyfit(Y[k], X[k], 1)
        r = X - (a * Y + b)
        s = 1.4826 * np.median(np.abs(r[k]))
        k = np.abs(r) <= max(1.0, 3 * s)
    if k.sum() < 0.5 * len(rows):
        return None, "centerline is not regular"
    a, b = np.polyfit(Y[k], X[k], 1)
    r = X[k] - (a * Y[k] + b)
    L = Y[k].max() - Y[k].min()
    sig_a = np.sqrt(np.mean(r ** 2) / max(np.sum((Y[k] - Y[k].mean()) ** 2), 1))
    unc = math.degrees(math.sqrt(sig_a ** 2 + (1.5 / L) ** 2))     # statistical error + pixel error at each end
    yt, yb = Y[k].min(), Y[k].max()
    return {"top": (a * yt + b + x0, yt + y0), "bot": (a * yb + b + x0, yb + y0), "unc": unc}, "ok"


def plane_normal(view, cl):
    """The column and the camera centre define a plane. For a vertical column its normal is perpendicular to up."""
    n = np.cross(view.ray(*cl["bot"]), view.ray(*cl["top"]))
    return n / np.linalg.norm(n)


def tilt_from_normal(n, up):
    """Positive = the top leans right, as seen by the camera."""
    return -math.degrees(math.asin(float(np.clip(n @ up, -1, 1))))


def estimate_up(normals):
    """True up = the direction closest to lying in all column planes (smallest eigenvector)."""
    N = np.asarray(normals)
    lam = 0.05 * len(N)                                  # weak prior towards a level camera
    P = lam * (np.eye(3) - np.outer(UP0, UP0))
    keep = np.ones(len(N), bool)
    u = UP0.copy()
    for _ in range(5):
        _, V = np.linalg.eigh(N[keep].T @ N[keep] + P)
        u = V[:, 0] * (1 if V[:, 0] @ UP0 > 0 else -1)
        res = np.degrees(np.arcsin(np.clip(N @ u, -1, 1)))
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) <= max(1.5, 3 * mad)
    return u, keep


# ---------------- One view ----------------
def analyze_view(view, col_model, person_model, device):
    img, W, H = view.img, view.W, view.H
    pm = person_mask(person_model, img, device)
    cols, dropped = [], 0
    for c, cf, bbox, poly in run_model(col_model, img, CONF_COL, IMGSZ_COL, device):
        x0, y0 = np.clip(np.floor(poly.min(0)).astype(int), 0, [W - 1, H - 1])
        x1, y1 = np.clip(np.ceil(poly.max(0)).astype(int), 0, [W - 1, H - 1])
        cm = local_mask(poly, x0, y0, x1 - x0 + 1, y1 - y0 + 1)
        pl = pm[y0:y1 + 1, x0:x1 + 1]
        if (cm & pl).sum() > DROP_ON_PERSON * max(cm.sum(), 1):
            dropped += 1                                 # mask is on a person, not a column
            continue
        pad = int(0.05 * (x1 - x0))
        bx = pm[y0:y1 + 1, max(0, x0 - pad):min(W, x1 + pad + 1)]
        p_ov = float(bx.mean()) if bx.size else 0.0
        mx, my = poly.mean(0)
        cname = str(col_model.names[c])
        col = {"class": cname, "conf": round(cf, 3), "bbox": [round(v, 1) for v in bbox],
               "mask_area_pct": round(100 * cv2.contourArea(poly) / (H * W), 2),
               "azimuth_deg": round(view.azimuth(mx, my), 1),
               "person_overlap": round(p_ov, 3),
               "tilt_raw_deg": None, "tilt_deg": None, "tilt_unc_deg": None, "tilt_reliable": False,
               "tilt_note": "not measured for this class",
               "crack_checked": False, "cracks": [],
               "_poly": poly, "_owned": view.owns(mx), "_view": view.name, "_n": None, "_cl": None}
        if TILT_CLASS_HINT in cname.lower():
            if p_ov > MAX_PERSON_OVERLAP:
                col["tilt_note"] = f"a person is in front of or next to the column ({100 * p_ov:.0f}%)"
            else:
                cl, note = centerline(poly, W, H)
                col["tilt_note"] = note
                if cl is not None:
                    n = plane_normal(view, cl)
                    col.update(_n=n, _cl=cl, tilt_raw_deg=round(tilt_from_normal(n, UP0), 2),
                               tilt_unc_deg=round(cl["unc"], 2), tilt_reliable=True)
        cols.append(col)
    return cols, dropped, pm


# ---------------- Cracks ----------------
def tile_starts(n, T, S):
    if n <= T:
        return [0]
    s = list(range(0, n - T + 1, S))
    if s[-1] + T < n:
        s.append(n - T)
    return s


def find_cracks(col, view, eq, crack_model, pm, device, crack_ids, crack_dir, tag):
    """Cracks inside one column, on a crop at the original panorama resolution."""
    poly = col["_poly"]
    x0, y0 = poly.min(0); x1, y1 = poly.max(0)
    mg = 0.05 * (x1 - x0)
    X1, Y1 = max(0.0, x0 - mg), max(0.0, y0 - mg)
    X2, Y2 = min(view.W, x1 + mg), min(view.H, y1 + mg)
    if eq is not None:                                   # same direction as the view, larger f = more detail
        s = max(1.0, eq.shape[1] / (2 * math.pi) / view.f)
        cw, ch = int(round((X2 - X1) * s)), int(round((Y2 - Y1) * s))
        crop = render(eq, view.R, view.f * s, cw, ch, (view.cx - X1) * s, (view.cy - Y1) * s)
    else:
        s = 1.0
        crop = view.img[int(Y1):int(Y2), int(X1):int(X2)]
        ch, cw = crop.shape[:2]
    off = np.array([X1, Y1], dtype=np.float32)
    cmask = local_mask((poly - off) * s, 0, 0, cw, ch)
    dist = cv2.distanceTransform(cmask, cv2.DIST_L2, 5)
    col_w = np.median(np.sum(cmask, axis=1)[np.sum(cmask, axis=1) > 0])
    edge_d = max(8.0, 0.06 * col_w)
    found = []
    for ty in tile_starts(ch, CRACK_TILE, CRACK_STRIDE):
        for tx in tile_starts(cw, CRACK_TILE, CRACK_STRIDE):
            tile = crop[ty:ty + CRACK_TILE, tx:tx + CRACK_TILE]
            if cmask[ty:ty + CRACK_TILE, tx:tx + CRACK_TILE].mean() < 0.15:
                continue
            for cc, ccf, _, cp in run_model(crack_model, tile, CONF_CRACK, IMGSZ_CRACK, device):
                if cc not in crack_ids:
                    continue
                cp = cp + np.array([tx, ty], dtype=np.float32)
                km = local_mask(cp, 0, 0, cw, ch).astype(bool)
                npx = km.sum()
                if npx < 10:
                    continue
                inside = cmask[km].mean()
                if inside < 0.5:
                    continue                             # outside the column
                edge = (dist[km] < edge_d).mean()
                if edge >= CRACK_EDGE_FRAC:
                    continue                             # column edge, not a crack
                vp = cp / s + off                        # view coordinates
                vx, vy = np.clip(vp.mean(0).astype(int), 0, [view.W - 1, view.H - 1])
                if pm[vy, vx]:
                    continue                             # on a person
                found.append({"conf": round(ccf, 3), "area_px_hires": int(npx),
                              "area_pct_of_column": round(100 * npx / max(cmask.sum(), 1), 3),
                              "length_px_hires": round(float(max(cv2.minAreaRect(cp)[1])), 1),
                              "edge_frac": round(float(edge), 2), "_km": km, "_hp": cp, "_poly": vp})
    # merge duplicates from overlapping tiles
    found.sort(key=lambda d: -d["conf"])
    kept = []
    for d in found:
        if all((d["_km"] & k["_km"]).sum() < 0.3 * min(d["_km"].sum(), k["_km"].sum()) for k in kept):
            kept.append(d)
    if kept:
        vis = crop.copy()
        cv2.polylines(vis, [np.round((poly - off) * s).astype(np.int32)], True, (255, 255, 255), 2)
        for d in kept:
            cv2.polylines(vis, [np.round(d["_hp"]).astype(np.int32)], True, (0, 0, 255), 3)
        save_img(crack_dir / f"{tag}.jpg", vis, max_side=3000)
    return [{k: v for k, v in d.items() if not k.startswith("_")} | {"_poly": d["_poly"]} for d in kept]


# ---------------- Drawing ----------------
def draw(view, cols):
    vis = view.img.copy(); H, W = vis.shape[:2]
    th = max(2, max(H, W) // 400)
    fs = max(0.5, max(H, W) / 1600)
    overlay = vis.copy()
    mine = [c for c in cols if c["_owned"]]
    for c in mine:
        t = c["tilt_deg"]
        if not c["tilt_reliable"]:
            clr = (160, 160, 160)                       # grey: tilt not measured
        elif t is None:
            clr = (230, 160, 40)                        # blue: raw tilt, camera tilt not corrected
        else:
            clr = (0, 140, 255) if abs(t) > TILT_WARN_DEG else (0, 200, 0)
        cv2.fillPoly(overlay, [c["_poly"].astype(np.int32)], clr)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    if view.own_half is not None:                      # limits of the area this view counts
        for sgn in (-1, 1):
            x = int(view.cx + sgn * view.f * math.tan(math.radians(view.own_half)))
            for y in range(0, H, 60):
                cv2.line(vis, (x, y), (x, y + 30), (255, 255, 0), 2)
    for c in cols:
        pts = c["_poly"].astype(np.int32).reshape(-1, 1, 2)
        if not c["_owned"]:
            cv2.polylines(vis, [pts], True, (120, 120, 120), 1)   # counted in another view
            continue
        cv2.polylines(vis, [pts], True, (255, 255, 255), 1)
        if c["_cl"] is not None:
            (xt, yt), (xb, yb) = c["_cl"]["top"], c["_cl"]["bot"]
            cv2.line(vis, (int(xt), int(yt)), (int(xb), int(yb)), (255, 0, 255), th)
        for cr in c["cracks"]:
            cv2.polylines(vis, [cr["_poly"].astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), th)
        x, y = int(c["_poly"][:, 0].min()), int(c["_poly"][:, 1].min())
        lab = c["id"]
        if c["tilt_reliable"]:
            t = c["tilt_deg"] if c["tilt_deg"] is not None else c["tilt_raw_deg"]
            lab += f" {t:+.1f}+-{c['tilt_unc_deg']:.1f}deg" + (" raw" if c["tilt_deg"] is None else "")
        if c["cracks"]:
            lab += f" | {len(c['cracks'])} crack"
        cv2.putText(vis, lab, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, th) + 3, cv2.LINE_AA)
        cv2.putText(vis, lab, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, th), cv2.LINE_AA)
    return vis


# ---------------- One photo or panorama ----------------
def process(f, models, device, crack_dir):
    col_model, crack_model, person_model, crack_ids = models
    img, f35 = read_img(f)
    if img is None:
        print("cannot read:", f.name); return None
    views, eq = [], None
    h, w = img.shape[:2]
    pano = (MODE == "pano") or (MODE == "auto" and abs(w / h - 2) <= 0.05)
    if pano:
        if abs(w / h - 2) > 0.1:
            print(f"skipped {f.name}: {w}x{h} is not 2:1"); return None
        eq = img
        fpx = (VIEW_W / 2) / math.tan(math.radians(HFOV / 2))
        vh = int(round(2 * fpx * math.tan(math.radians(VFOV / 2)) / 2)) * 2
        half = 180 / len(YAWS)
        for yaw in YAWS:
            R = rot_y(yaw)
            views.append(View(f"{f.stem}_yaw{yaw:03d}", render(eq, R, fpx, VIEW_W, vh, VIEW_W / 2, vh / 2), R, fpx, yaw, half))
    else:                                                 # normal photo: focal length from EXIF (36 mm = long side)
        views.append(View(f.stem, img, np.eye(3), float(f35 or DEFAULT_FOCAL_35MM) / 36 * max(w, h)))

    allcols, pmasks, dropped = [], {}, 0
    for v in views:
        cols, d, pmasks[v.name] = analyze_view(v, col_model, person_model, device)
        dropped += d
        allcols += cols
    owned = sorted([c for c in allcols if c["_owned"]], key=lambda c: c["azimuth_deg"])
    for i, c in enumerate(owned):
        c["id"] = f"C{i + 1:02d}"

    # camera tilt correction
    lev = {"applied": False, "camera_tilt_deg": 0.0, "toward_azimuth_deg": None, "columns_used": 0, "note": ""}
    rel = [c for c in owned if c["tilt_reliable"]]
    up = None                                             # set only when camera tilt is corrected
    if not pano:
        lev["note"] = "normal photo: camera tilt is unknown, so only the raw tilt (tilt_raw_deg) is given"
        up = None
    elif LEVELING and len(rel) >= LEVEL_MIN_COLUMNS:
        u, keep = estimate_up([c["_n"] for c in rel])
        ang = math.degrees(math.acos(float(np.clip(u @ UP0, -1, 1))))
        lev.update(camera_tilt_deg=round(ang, 2), columns_used=int(keep.sum()),
                   toward_azimuth_deg=round(math.degrees(math.atan2(u[0], u[2])) % 360, 1))
        if ang <= LEVEL_MAX_DEG:
            up = u; lev["applied"] = True
            lev["note"] = "estimated from the columns, assuming they are vertical on average"
        else:
            lev["note"] = f"estimated correction ({ang:.1f} deg) is too large, not applied"
    else:
        lev["note"] = f"too few reliable columns ({len(rel)}), no correction applied"
    if pano and up is None:                               # camera tilt is still in the reading: keep raw, mark as not reliable
        for c in rel:
            c.update(tilt_reliable=False, tilt_note="camera tilt was not corrected in this photo, so tilt is not reliable")
    if up is not None:
        for c in rel:
            c["tilt_deg"] = round(tilt_from_normal(c["_n"], up), 2)

    # cracks
    vmap = {v.name: v for v in views}
    for c in owned:
        if crack_model is not None and c["mask_area_pct"] >= CRACK_MIN_COL_AREA_PCT:
            v = vmap[c["_view"]]
            c["crack_checked"] = True
            c["cracks"] = find_cracks(c, v, eq, crack_model, pmasks[v.name], device, crack_ids,
                                      crack_dir, f"{f.stem}_{c['id']}")

    for v in views:
        save_img(OUT_DIR / f"{v.name}_pred.jpg", draw(v, [c for c in allcols if c["_view"] == v.name]), max_side=SAVE_MAX)

    out_cols = [{"id": c["id"], "view": c["_view"], **{k: v for k, v in c.items() if not k.startswith("_") and k != "id"},
                 "cracks": [{k: v for k, v in cr.items() if k != "_poly"} for cr in c["cracks"]]} for c in owned]
    return {"source": f.name, "type": "panorama" if pano else "photo", "views": [v.name for v in views], "leveling": lev,
            "dropped_on_person": dropped, "duplicates_removed": len(allcols) - len(owned), "columns": out_cols}


def main():
    global INPUT_DIR, OUT_DIR, MODE
    ap = argparse.ArgumentParser(description="Smart Vision 360 pipeline")
    ap.add_argument("--input", type=Path, default=INPUT_DIR, help="folder with the photos")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    ap.add_argument("--mode", choices=["auto", "pano", "photo"], default=MODE)
    ap.add_argument("--column-model", type=Path, default=COLUMN_MODEL)
    ap.add_argument("--crack-model", type=Path, default=CRACK_MODEL, help="without it the crack step is skipped")
    a = ap.parse_args()
    INPUT_DIR, OUT_DIR, MODE = a.input, a.out, a.mode
    device = 0 if torch.cuda.is_available() else "cpu"
    for p in (a.column_model, a.crack_model):
        assert p is None or p.exists(), f"model not found: {p}"
    col_model = YOLO(str(a.column_model))
    crack_model = YOLO(str(a.crack_model)) if a.crack_model else None
    person_model = YOLO(PERSON_MODEL) if PERSON_MODEL else None
    crack_ids = {i for i, n in crack_model.names.items() if "crack" in str(n).lower()} if crack_model else set()
    print("device:", "GPU" if device == 0 else "CPU", "| person model:", "yes" if person_model else "no")

    files, seen, n_dup = [], set(), 0
    base = lambda p: (str(p.parent), re.sub(r"\s*\(\d+\)$", "", p.stem), p.stem)   # original before "(1)"
    for f in sorted(INPUT_DIR.rglob("*"), key=base):
        if f.is_file() and f.suffix.lower() in IMG_EXT:
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if h in seen:
                n_dup += 1; continue                    # exact copy, such as "IMG_1(1).HEIC"
            seen.add(h); files.append(f)
    assert files, f"no images in {INPUT_DIR}"
    print(f"{len(files)} images" + (f" ({n_dup} exact copies skipped)" if n_dup else ""))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    crack_dir = OUT_DIR / "cracks"; crack_dir.mkdir(exist_ok=True)

    results = []
    for f in files:
        r = process(f, (col_model, crack_model, person_model, crack_ids), device, crack_dir)
        if r is None:
            continue
        results.append(r)
        cl, lv = r["columns"], r["leveling"]
        print(f"{f.stem[-14:]}: columns {len(cl):2d} ({r['duplicates_removed']} duplicates, {r['dropped_on_person']} on people removed)"
              f" | tilt measured {sum(c['tilt_reliable'] for c in cl):2d} | checked for cracks {sum(c['crack_checked'] for c in cl):2d}"
              f" | with cracks {sum(bool(c['cracks']) for c in cl)}"
              + (f" | camera tilt {lv['camera_tilt_deg']} deg ({'corrected' if lv['applied'] else 'not corrected'})"
                 if r["type"] == "panorama" else " | raw tilt"), flush=True)

    (OUT_DIR / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["source", "column_id", "view", "azimuth_deg", "class", "conf", "mask_area_pct", "tilt_raw_deg",
                     "tilt_deg", "tilt_unc_deg", "tilt_reliable", "tilt_note", "person_overlap", "crack_checked",
                     "cracks", "crack_conf_max"])
        for r in results:
            for c in r["columns"]:
                wr.writerow([r["source"], c["id"], c["view"], c["azimuth_deg"], c["class"], c["conf"], c["mask_area_pct"],
                             c["tilt_raw_deg"], c["tilt_deg"], c["tilt_unc_deg"], c["tilt_reliable"], c["tilt_note"],
                             c["person_overlap"], c["crack_checked"], len(c["cracks"]),
                             max((x["conf"] for x in c["cracks"]), default="")])
    allc = [c for r in results for c in r["columns"]]
    print(f"\ndone: {len(results)} images | {len(allc)} columns | reliable tilt {sum(c['tilt_reliable'] for c in allc)}"
          f" | with cracks {sum(bool(c['cracks']) for c in allc)}")
    print("saved to:", OUT_DIR)


if __name__ == "__main__":
    main()

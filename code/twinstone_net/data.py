"""TwinStone-Net, part 1: slices, kidney windows, inserted stones, splits.

Originals, YOLO results and earlier runs are only read. Everything new goes in cache/ and runs/.

Each slice becomes TWO kidney windows, cut at the original resolution (never shrunk) and
turned so that the spine side is always on the left. Windows are centred on the YOLO boxes.
Only the 3,364 original slices are used, never the pre-made augmented copies.
"""
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, Sampler

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
S6 = HERE.parent / "final_paper_manuscript/results_code6_stone_context/run_20261120_194759_6ea82dfb"
YOLO_DIR = Path(r"E:\Research\Preprocessed_Kidney_Stone_Dataset_Final\Kidney_YOLO")
RAW = 320            # window kept in the cache, in original pixels
VIEW = 224           # window shown to the network, in original pixels
OUT = 448            # the same window after enlarging, in network pixels
HOSPITALS = ("FA", "ME", "RA")


def read_gray(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)


def body_window(gray, pad=0.03):     # same rule as Kidney_YOLO/common.py
    h, w = gray.shape
    k = max(3, round(max(h, w) / 250) | 1)
    mask = (cv2.GaussianBlur(gray, (k, k), 0) > 22).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return 0, 0, w, h
    x, y, bw, bh = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), :4]
    if bw * bh < 0.05 * w * h:
        return 0, 0, w, h
    p = round(pad * max(bw, bh))
    return max(0, int(x) - p), max(0, int(y) - p), min(w, int(x + bw) + p), min(h, int(y + bh) + p)


# ---------------------------------------------------------------- table of slices
def linked_groups(keys, pairs):
    """Patients that share near-identical slices are kept together in every split."""
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for a, b in pairs:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    return {k: find(k) for k in keys}


def build_table():
    fit = pd.read_csv(S6 / "refit_manifest.csv")
    cal = pd.read_csv(S6 / "calibration_manifest.csv")
    ra = pd.read_csv(S6 / "external_integrity_audit.csv")
    keep = ["path", "hospital_code", "patient_key", "split_group", "label"]
    d = pd.concat([fit[~fit.is_augmented][keep], cal[keep], ra[ra.exclude_reason.fillna("").eq("")][keep]],
                  ignore_index=True).rename(columns={"hospital_code": "hospital"})
    d["file"] = d.path.map(lambda p: Path(p).name)
    assert len(d) == 853 + 376 + 1876 and d.file.is_unique

    # Link patients by the paper's groups AND by the near-duplicate list of the YOLO work.
    twins = pd.read_csv(YOLO_DIR / "same_person_different_id.csv")
    key = lambda f: "{1}:{0}".format(*re.match(r"(P\d+)_(FA|ME|RA)", f).groups())
    pairs = [(key(a), key(b)) for a, b in zip(twins.example_slice_a, twins.example_slice_b)]
    for _, g in d.groupby("split_group"):
        k = g.patient_key.unique()
        pairs += [(k[0], x) for x in k[1:]]
    groups = linked_groups(d.patient_key.unique(), pairs)
    d["group"] = d.patient_key.map(groups)

    k = pd.read_csv(YOLO_DIR / "whole_dataset/kidneys.csv").set_index("file").loc[d.file]
    for n in (1, 2):
        for c in ("x0", "y0", "x1", "y1"):
            d[f"k{n}_{c}"] = k[f"k{n}_{c}"].to_numpy()
    d["kidneys_found"] = k.kidneys_found.to_numpy()
    d["both_sides"] = k.crop.eq("kidneys").to_numpy()
    return d.sort_values("file").reset_index(drop=True)


def build_cache():
    """Cut both kidney windows of every slice. Runs once, about a minute."""
    CACHE.mkdir(exist_ok=True)
    if (CACHE / "slices.csv").exists():
        return
    d = build_table()
    n = len(d)
    body = np.empty((n, 4))
    boxes = np.full((n, 2, 4), np.nan)                       # [slice, side, box] in original pixels
    for i, r in enumerate(d.itertuples()):
        a, b, c, e = body_window(read_gray(r.path))
        body[i] = a, b, c, e
        found = [[getattr(r, f"k{j}_{c_}") for c_ in ("x0", "y0", "x1", "y1")] for j in (1, 2)]
        found = [f for f in found if np.isfinite(f).all()]
        if len(found) == 2 and not r.both_sides:
            found = []                                        # both on one side: not trusted
        for f in found:
            boxes[i, int((f[0] + f[2]) / 2 > (a + c) / 2)] = f
    size = np.stack([body[:, 2] - body[:, 0], body[:, 3] - body[:, 1]] * 2, 1)
    origin = np.concatenate([body[:, :2]] * 2, 1)
    rel = (boxes - origin[:, None]) / size[:, None]           # position inside the body
    source = np.where(np.isfinite(boxes[..., 0]), "detector", "")
    typical = np.nanmedian(rel, axis=0)                       # box geometry only, no stone labels
    for i, p in enumerate(d.patient_key):
        for s in (0, 1):
            if not np.isfinite(rel[i, s, 0]):
                same = rel[(d.patient_key == p).to_numpy(), s]
                ok = np.isfinite(same[:, 0])
                rel[i, s] = np.median(same[ok], axis=0) if ok.any() else typical[s]
                source[i, s] = "same patient" if ok.any() else "typical position"
    boxes = rel * size[:, None] + origin[:, None]

    px = np.lib.format.open_memmap(CACHE / "windows.npy", "w+", np.uint8, (n, 2, RAW, RAW))
    kb = np.empty((n, 2, 4), np.float32)                      # kidney box inside its window
    for i, r in enumerate(d.itertuples()):
        g = read_gray(r.path)
        for s in (0, 1):
            x0, y0, x1, y1 = boxes[i, s]
            toward_spine = (1 if s == 0 else -1) * 0.15 * (x1 - x0)
            cx, cy = (x0 + x1) / 2 + toward_spine, (y0 + y1) / 2
            l, t = round(cx) - RAW // 2, round(cy) - RAW // 2
            pad = cv2.copyMakeBorder(g, RAW, RAW, RAW, RAW, cv2.BORDER_CONSTANT, value=0)
            w = pad[t + RAW:t + 2 * RAW, l + RAW:l + 2 * RAW]
            b = np.array([x0 - l, y0 - t, x1 - l, y1 - t], np.float32)
            if s == 0:                                        # mirror: spine side always left
                w, b = w[:, ::-1], np.array([RAW - b[2], b[1], RAW - b[0], b[3]], np.float32)
            px[i, s], kb[i, s] = w, b
    px.flush()
    np.save(CACHE / "boxes.npy", kb)
    d["box_source_side0"], d["box_source_side1"] = source[:, 0], source[:, 1]
    d.to_csv(CACHE / "slices.csv", index=False)               # written last: marks the cache as complete


def load_table():
    build_cache()
    return pd.read_csv(CACHE / "slices.csv")


# ---------------------------------------------------------------- inserted stones
def blob(rng, diameter, canvas):
    """Irregular stone shape with soft edges; peak 1. `diameter` in original pixels."""
    up = 4
    m = np.zeros((canvas * up, canvas * up), np.float32)
    c = canvas * up / 2
    parts = 1 if diameter < 6 else int(rng.integers(1, 5))
    for _ in range(parts):
        r = diameter * up / 2 * (1 if parts == 1 else rng.uniform(0.4, 0.75))
        off = 0 if parts == 1 else diameter * up / 2 * 0.6
        ax = (max(1, round(r * rng.uniform(0.75, 1.25))), max(1, round(r * rng.uniform(0.75, 1.25))))
        cv2.ellipse(m, (round(c + rng.uniform(-off, off)), round(c + rng.uniform(-off, off))), ax,
                    float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    m = cv2.resize(m, (canvas, canvas), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(m, (0, 0), float(rng.uniform(0.5, 0.9)))     # scanner blur


def draw_diameter(rng):
    """Mostly small stones, because those are the ones the earlier models miss."""
    return float(np.exp(rng.uniform(np.log(1.8), np.log(8)) if rng.random() < 0.75 else rng.uniform(np.log(8), np.log(45))))


def insert_pair(window, box, rng, diameter=None):
    """Return (with stone, without stone, stone mask).

    The 'without' picture gets the same soft patch at the same place, filled with this kidney's
    own tissue and noise (noise turned by 180 degrees). Both twins are edited, so a trace of
    editing can never be mistaken for a stone.
    """
    d = draw_diameter(rng) if diameter is None else float(diameter)
    x0, y0, x1, y1 = box
    n = int(np.ceil(d * 1.6)) + 9
    base = window.astype(np.float32)
    smooth = cv2.GaussianBlur(base, (0, 0), 2.0)
    for _ in range(40):                                       # inside the kidney, on soft tissue or fat
        a, q = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1)) * 0.75
        cx = (x0 + x1) / 2 + q * np.cos(a) * (x1 - x0) / 2
        cy = (y0 + y1) / 2 + q * np.sin(a) * (y1 - y0) / 2
        l, t = int(round(cx - n / 2)), int(round(cy - n / 2))
        if l < 0 or t < 0 or l + n > RAW or t + n > RAW:
            continue
        here = smooth[t:t + n, l:l + n]
        if 25 < np.median(here) < 175 and here.max() < 205:
            break
    else:
        return None
    m = blob(rng, d, n)
    region = base[t:t + n, l:l + n]
    grain = region - here                                     # keep the picture's own noise
    tissue = float(np.median(here))
    bright = min(255 + 40, tissue + rng.uniform(70, 260))     # above 255 = saturated, as real stones are
    stone, plain = base.copy(), base.copy()
    stone[t:t + n, l:l + n] = region * (1 - m) + m * (bright + 0.7 * grain)
    plain[t:t + n, l:l + n] = region * (1 - m) + m * (here + grain[::-1, ::-1])
    mask = np.zeros_like(base)
    mask[t:t + n, l:l + n] = m
    to8 = lambda z: np.clip(np.rint(z), 0, 255).astype(np.uint8)
    return to8(stone), to8(plain), mask


# ---------------------------------------------------------------- views for the network
def draw_view(rng):
    """One random change of geometry and grey levels, shared by both twins."""
    return dict(angle=rng.uniform(-15, 15), scale=np.exp(rng.uniform(-0.28, 0.28)), shift=rng.uniform(-12, 12, 2),
                gain=rng.uniform(0.75, 1.35), bias=rng.uniform(-20, 20), gamma=rng.uniform(0.8, 1.25),
                blur=rng.uniform(0.3, 0.9) if rng.random() < 0.3 else 0.0,
                noise=rng.uniform(0, 8) if rng.random() < 0.5 else 0.0, seed=int(rng.integers(2**31)),
                jpeg=int(rng.integers(45, 95)) if rng.random() < 0.25 else 0)


PLAIN = dict(angle=0.0, scale=1.0, shift=(0.0, 0.0), gain=1.0, bias=0.0, gamma=1.0, blur=0.0, noise=0.0, seed=0, jpeg=0)


def matrix(v, enlarge):
    m = cv2.getRotationMatrix2D((RAW / 2, RAW / 2), v["angle"], enlarge * v["scale"])
    m[:, 2] += OUT / 2 - RAW / 2 + enlarge * np.asarray(v["shift"])
    return m


def view(window, v, enlarge):
    x = cv2.warpAffine(window, matrix(v, enlarge), (OUT, OUT), flags=cv2.INTER_CUBIC, borderValue=0)
    if v is PLAIN:
        return x
    z = np.clip((x.astype(np.float32) - 100) * v["gain"] + 100 + v["bias"], 0, 255)
    z = 255 * (z / 255) ** v["gamma"]
    if v["blur"]:
        z = cv2.GaussianBlur(z, (0, 0), v["blur"] * 2)
    if v["noise"]:
        g = np.random.default_rng(v["seed"]).normal(0, v["noise"], (OUT // 2, OUT // 2)).astype(np.float32)
        z = z + cv2.resize(g, (OUT, OUT), interpolation=cv2.INTER_LINEAR)
    z = np.clip(np.rint(z), 0, 255).astype(np.uint8)
    if v["jpeg"]:
        z = cv2.imdecode(cv2.imencode(".jpg", z, [cv2.IMWRITE_JPEG_QUALITY, v["jpeg"]])[1], 0)
    return z


def supports(box, v, enlarge):
    """Two masks: the kidney itself (for its typical grey level) and the area where stones count
    (kidney plus margin, wider on the spine side because of the renal pelvis)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    k, s = np.zeros((RAW, RAW), np.uint8), np.zeros((RAW, RAW), np.uint8)
    cv2.ellipse(k, (round((x0 + x1) / 2), round((y0 + y1) / 2)), (max(2, round(0.4 * w)), max(2, round(0.4 * h))), 0, 0, 360, 255, -1)
    cv2.rectangle(s, (round(x0 - 0.45 * w), round(y0 - 0.2 * h)), (round(x1 + 0.2 * w), round(y1 + 0.2 * h)), 255, -1)
    m = matrix(v, enlarge)
    return [cv2.warpAffine(z, m, (OUT, OUT), flags=cv2.INTER_LINEAR) for z in (k, s)]


class Slices(Dataset):
    """One item = one slice (two kidney windows). In training, slices without stones also
    return a twin of one kidney with an inserted stone."""

    def __init__(self, table, train, pairs=True, enlarge=OUT / VIEW, seed=0, diameter=None):
        self.t, self.train, self.pairs, self.enlarge, self.seed, self.diameter = table, train, pairs, enlarge, seed, diameter
        self.row = table.index.to_numpy()                    # row number in the cache
        self.y = table.label.to_numpy(np.float32)
        self.box = np.load(CACHE / "boxes.npy")
        self.px = None

    def __len__(self):
        return len(self.t)

    def __getitem__(self, item):
        i, draw = item if isinstance(item, tuple) else (item, 0)
        if self.px is None:
            self.px = np.load(CACHE / "windows.npy", mmap_mode="r")
        rng = np.random.default_rng([self.seed, int(self.row[i]), draw])
        w, b = [np.array(z) for z in self.px[self.row[i]]], self.box[self.row[i]]
        views = [draw_view(rng) if self.train else PLAIN for _ in (0, 1)]
        side, twin, mask = 0, None, None
        want = (self.train and self.pairs and self.y[i] == 0) or self.diameter is not None
        if want:
            side = int(rng.integers(2))
            made = insert_pair(w[side], b[side], rng, self.diameter)
            if made is not None:
                twin, w[side], mask = made
        x = np.stack([view(w[s], views[s], self.enlarge) for s in (0, 1)])
        sup = np.stack([np.stack(supports(b[s], views[s], self.enlarge)) for s in (0, 1)])
        tx, tm = np.zeros((OUT, OUT), np.uint8), np.zeros((OUT, OUT), np.uint8)
        if twin is not None:
            tx = view(twin, views[side], self.enlarge)
            tm = np.clip(255 * cv2.warpAffine(mask, matrix(views[side], self.enlarge), (OUT, OUT), flags=cv2.INTER_LINEAR), 0, 255).astype(np.uint8)
        return dict(x=x, support=sup, y=self.y[i], twin=tx, twin_mask=tm, side=side, has_twin=twin is not None, index=i)


class Balanced(Sampler):
    """Equal chance for each hospital x class, then each linked patient group, then each slice."""

    def __init__(self, table, n, seed):
        self.n, self.seed, self.epoch = n, seed, 0
        t = table.reset_index(drop=True)
        self.cells = [[g.index.to_numpy() for _, g in c.groupby("group")] for _, c in t.groupby(["hospital", "label"])]

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1
        order = rng.permutation(np.arange(self.n) % len(self.cells))
        for j, c in enumerate(order):
            cell = self.cells[c]
            g = cell[rng.integers(len(cell))]
            yield int(g[rng.integers(len(g))]), int(self.epoch * 1_000_000 + j)


# ---------------------------------------------------------------- splits
def grouped_folds(t, k, seed):
    """Folds of linked patient groups, balanced for hospital and class."""
    from sklearn.model_selection import StratifiedGroupKFold
    s = t.hospital + t.label.astype(str)
    fold = np.empty(len(t), int)
    for f, (_, v) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(t, s, t.group)):
        fold[v] = f
    assert t.assign(f=fold).groupby("group").f.nunique().max() == 1
    return fold
